"""Fast tests: no model download, no GPU, no assessment footage."""
import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import benchmark, rejection  # noqa: E402
from main import cmd_search, load_queries, main  # noqa: E402
from videosearch.delta_rule import gated_delta_rule, speed_up  # noqa: E402
from videosearch.index import Index, build  # noqa: E402
from videosearch.rerank import fit, rerank, to_patches  # noqa: E402
from videosearch.search import around, find  # noqa: E402
from videosearch.text import drop_command, main_event, split_order  # noqa: E402
from videosearch.video import find_videos, sample_frames, view_boxes  # noqa: E402
from videosearch.weights import WordTable, build_model, read_weights  # noqa: E402


def grey(level):
    return np.full((64, 96, 3), round(level), np.uint8)


def write_clip(path, times_ms, brightness=lambda ms: ms / 20, draw=None):
    """Clip whose brightness encodes each frame's own presentation time, or any drawing."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=1000)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.options = {"crf": "1", "bf": "0"}
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for ms in times_ms:
            image = draw(ms) if draw else grey(brightness(ms))
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = ms, stream.time_base
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


class FakeSpec:
    repo, revision, logit_scale = "fake", "0", 10.0


class FakeEncoder:
    """Embeds mean brightness as an angle, so the right frame is known exactly."""
    name, device, spec = "fake", "cpu", FakeSpec()

    @staticmethod
    def vector(value):
        return np.array([np.cos(value / 100), np.sin(value / 100)], np.float32)

    def views(self, frame, boxes):
        import torch
        return torch.tensor([[float(frame[y0:y1, x0:x1].mean())] for x0, y0, x1, y1 in boxes])

    def encode_views(self, batch):
        return np.stack([self.vector(float(v)) for v in batch[:, 0]])


def test_sampling_reports_the_time_of_the_returned_frame(tmp_path):
    times = [0, 100, 130, 480, 700, 1040, 1500, 1990, 2600, 3000]  # variable frame rate
    write_clip(tmp_path / "a.mp4", times)
    got = list(sample_frames(tmp_path / "a.mp4", fps=2))
    assert [round(t * 1000) for t, _ in got] == [0, 700, 1040, 1500, 2600, 3000]
    for t, frame in got:
        assert abs(frame.mean() - t * 1000 / 20) < 4


def test_time_is_relative_to_the_first_frame(tmp_path):
    write_clip(tmp_path / "a.mkv", [2000, 2500, 3000])
    assert [t for t, _ in sample_frames(tmp_path / "a.mkv", fps=2)] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (640, 640), (3840, 1080)])
def test_tiles_cover_the_whole_frame(size):
    width, height = size
    boxes = view_boxes(width, height, tiles=True)
    assert boxes[0] == (0, 0, width, height)
    seen = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in boxes[1:]:
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        seen[y0:y1, x0:x1] = True
    assert seen.all()
    assert view_boxes(width, height, tiles=False) == boxes[:1]


@pytest.mark.parametrize("tiles", [False, True])
def test_index_round_trip_finds_the_right_video_and_time(tmp_path, tiles):
    clips = tmp_path / "clips"
    clips.mkdir()
    write_clip(clips / "dark.mp4", range(0, 2001, 100), lambda ms: 10 + ms / 50)
    write_clip(clips / "light.mp4", range(0, 2001, 100), lambda ms: 100 + ms / 20)
    build(clips, tmp_path / "idx", FakeEncoder(), fps=2, tiles=tiles, batch_size=4).save()
    index = Index.load(tmp_path / "idx")
    assert index.meta["frames"] == 10
    assert len(index.embeddings) == index.meta["vectors"] == len(index.time_s)
    answer = index.best(FakeEncoder.vector(150))
    assert (answer["video_id"], answer["time_s"]) == ("light", 1.0)


RED, BLUE = (200, 30, 30), (30, 30, 200)


def patch(image, colour, x, y, size):
    image[y:y + size, x:x + size] = colour
    return image


def is_colour(image, colour):
    return (np.abs(image.astype(int) - colour) < 60).all(-1)


class PresentThings(FakeEncoder):
    """Like the first model on Q11: knows which colours are there, not what belongs to whom."""

    def views(self, frame, boxes):
        import torch
        crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
        return torch.tensor([[is_colour(c, RED).mean(), is_colour(c, BLUE).mean(), 0.05] for c in crops])

    def encode_views(self, batch):
        return (batch / batch.norm(dim=1, keepdim=True)).numpy().astype(np.float32)


class WornJacket:
    """Stands in for the second model: looks at the pixels and asks if red sits right on top of blue."""

    name = "worn jacket"

    def __init__(self, device="cpu"):
        self.questions, self.checked = [], []

    def log_odds(self, question, pictures, pixels):
        self.questions.append(question)
        worn = [(is_colour(p, RED)[:-4] & is_colour(p, BLUE)[4:]).any() for p in pictures]
        return np.where(worn, 5.0, -5.0)

    def confirm(self, question, scene, crop):
        self.checked.append(question)
        return float(WornJacket().log_odds(question, [crop], 0)[0])


class SeesRed(WornJacket):
    """A second model that says yes to every picture with something red in it."""

    def log_odds(self, question, pictures, pixels):
        self.questions.append(question)
        return np.where([is_colour(p, RED).any() for p in pictures], 5.0, -5.0)

    def confirm(self, question, scene, crop):
        return float(SeesRed().log_odds(question, [crop], 0)[0])


def jacket_clip(folder, worn_at_ms):
    """A red jacket lies far from a blue person, except when the person wears it."""
    def draw(ms):
        image = grey(128)
        if ms == worn_at_ms:
            return patch(patch(image, RED, 40, 20, 12), BLUE, 40, 32, 12)
        return patch(patch(image, RED, 0, 36, 28), BLUE, 68, 4, 28)

    (folder / "clips").mkdir()
    write_clip(folder / "clips/a.mp4", range(0, 4001, 1000), draw=draw)
    build(folder / "clips", folder / "idx", PresentThings(), fps=1, tiles=True).save()
    return Index.load(folder / "idx")


@pytest.fixture
def jacket_index(tmp_path):
    return jacket_clip(tmp_path, worn_at_ms=2000)


@pytest.fixture
def unworn_index(tmp_path_factory):
    """The near miss: the same jacket and the same person, but nobody ever wears it."""
    return jacket_clip(tmp_path_factory.mktemp("unworn"), worn_at_ms=None)


JACKET_QUERY = np.array([1, 1, 0], np.float32) / np.sqrt(2)


def test_an_unworn_jacket_does_not_beat_a_worn_one(jacket_index):
    """The Q11 miss: a jacket on a chair outscored the person wearing one (see NOTES.md)."""
    assert jacket_index.best(JACKET_QUERY)["time_s"] != 2.0  # the first model alone repeats the miss
    answer = rerank(jacket_index, JACKET_QUERY, "a blue person in a red jacket", WornJacket())[0]
    assert (answer["video_id"], answer["time_s"]) == ("a", 2.0)


def test_the_second_model_reads_the_whole_question(jacket_index):
    """Q05: without "after the bus is gone", a walker in the gym was as good as one in the car park."""
    judge = WornJacket()
    rerank(jacket_index, JACKET_QUERY, "Show a person in a jacket after the bus is gone.", judge)
    assert set(judge.questions) == {"a person in a jacket after the bus is gone"}


def test_a_shorter_shortlist_never_reaches_the_right_frame(jacket_index):
    """The known limit: the second model can only choose from what the first one hands it."""
    answers = rerank(jacket_index, JACKET_QUERY, "a blue person in a red jacket", WornJacket(), shortlist=4)
    assert len(answers) == 4 and 2.0 not in [a["time_s"] for a in answers]


def test_a_near_miss_is_rejected_although_the_first_model_likes_it_as_much(jacket_index, unworn_index):
    assert unworn_index.best(JACKET_QUERY)["score"] == jacket_index.best(JACKET_QUERY)["score"]
    question = "a blue person in a red jacket"
    assert find(jacket_index, JACKET_QUERY, question, WornJacket()) == {"video_id": "a", "time_s": 2.0, "score": 0.9933}
    assert find(unworn_index, JACKET_QUERY, question, WornJacket()) is None


def test_the_threshold_decides_and_zero_never_rejects(jacket_index, unworn_index):
    question = "a blue person in a red jacket"
    assert find(jacket_index, JACKET_QUERY, question, WornJacket(), min_score=0.9934) is None
    assert find(unworn_index, JACKET_QUERY, question, WornJacket(), min_score=0)["score"] == 0.0067


def test_the_check_leaves_out_what_one_picture_cannot_show(jacket_index):
    """A frame of the walker cannot show that the bus left before, so asking for that loses real matches."""
    judge = WornJacket()
    find(jacket_index, JACKET_QUERY, "Show a person in a jacket after the bus is gone.", judge)
    assert judge.checked == ["a person in a jacket"]
    assert set(judge.questions) == {"a person in a jacket after the bus is gone"}


def test_without_reordering_the_first_choice_is_still_checked(jacket_index):
    """What runs without a GPU: the first model picks an unworn jacket, and the check catches it."""
    judge = WornJacket()
    assert find(jacket_index, JACKET_QUERY, "a blue person in a red jacket", judge, reorder=False) is None
    assert judge.questions == [] and len(judge.checked) == 1


def row_clip(folder, colours):
    """One second per entry: a red, a blue or no square."""
    (folder / "clips").mkdir()
    write_clip(folder / "clips/a.mp4", range(0, 1000 * len(colours), 1000), draw=lambda ms: (
        grey(128) if colours[ms // 1000] is None else patch(grey(128), colours[ms // 1000], 8, 8, 48)))
    build(folder / "clips", folder / "idx", PresentThings(), fps=1, tiles=False).save()
    return Index.load(folder / "idx")


RED_QUERY, BLUE_QUERY = np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32)


@pytest.mark.parametrize("question, time_s", [
    ("a red square after the blue square", 5.0), ("a red square before the blue square", 1.0)])
def test_the_other_event_decides_which_of_two_equal_moments_is_meant(tmp_path, question, time_s):
    index = row_clip(tmp_path, [None, RED, None, BLUE, None, RED, None])
    for reorder in (True, False):
        answer = find(index, RED_QUERY, question, SeesRed(), reorder=reorder, other_vector=BLUE_QUERY)
        assert (answer["time_s"], answer["score"]) == (time_s, 0.9933)


def test_an_event_that_only_happens_in_the_wrong_order_is_rejected(tmp_path):
    index, judge = row_clip(tmp_path, [None, RED, None, BLUE, None]), SeesRed()
    ask = {"index": index, "query_vector": RED_QUERY, "judge": judge, "other_vector": BLUE_QUERY}
    assert find(question="Show a red square after the blue square.", **ask) is None
    assert find(question="Show a red square before the blue square.", **ask)["time_s"] == 1.0
    assert set(judge.questions) == {"a red square"}  # the frames around it show the other event, not this one


def test_a_lasting_state_still_counts_as_the_past(tmp_path):
    """"After the bag was left there" stays true while the bag can still be seen."""
    index = row_clip(tmp_path, [None, None, BLUE, BLUE, BLUE, BLUE])
    evidence, order = around(index, BLUE_QUERY, "after")
    assert order[3:].tolist() == [0, 0, 0] and (order[:2] < -0.9).all()
    assert evidence[4] > evidence[0]


@pytest.mark.parametrize("options, found", [
    (["--rerank"], True), (["--rerank", "--min-score", "0.9999"], False), ([], False), (["--no-check"], True)])
def test_search_writes_the_required_format(jacket_index, tmp_path, monkeypatch, options, found):
    class SearchEncoder(PresentThings):
        def __init__(self, name, device):
            pass

        def encode_text(self, text):
            return JACKET_QUERY

        def unload(self):
            pass

    monkeypatch.setattr("videosearch.encoder.Encoder", SearchEncoder)
    monkeypatch.setattr("videosearch.rerank.Judge", WornJacket)
    (tmp_path / "q.json").write_text(json.dumps([{"id": "demo", "text": "Find a blue person in a red jacket."}]))
    monkeypatch.setattr(sys, "argv", ["main.py", "search", "--index", str(tmp_path / "idx"), "--queries",
                                      str(tmp_path / "q.json"), "--out", str(tmp_path / "a.json"), *options])
    main()
    answers = json.loads((tmp_path / "a.json").read_text())
    if found:
        assert [list(a) for a in answers] == [["id", "status", "video_id", "time_s", "score"]]
        assert answers[0]["status"] == "FOUND"
    else:
        assert answers == [{"id": "demo", "status": "NOT_FOUND"}]


def test_rejections_are_counted_against_the_labels():
    """A mistake here would falsify every number in the notes, so each outcome is counted once by hand."""
    labels = [{"where": {"V1": [[3, 5]]}}] * 4 + [{"where": {}}] * 2
    answers = [{"video_id": v, "time_s": t} for v, t in
               (("V1", 5), ("V1", 3), ("V1", 6), ("V2", 4), ("V1", 4), ("V2", 0))]
    kinds = [rejection.kind(label, answer) for label, answer in zip(labels, answers)]
    assert kinds == ["right", "right", "wrong", "wrong", "impossible", "impossible"]
    scores = np.array([0.9, 0.5, 0.8, 0.2, 0.7, 0.1])
    assert rejection.count(kinds, scores, 0.6) == dict.fromkeys(rejection.OUTCOMES.values(), 1)
    assert rejection.separation(kinds, scores) == 0.75
    # 0.1 to 0.5 keeps both right answers, 0.7 to 0.9 rejects both impossible ones: a tie, the wider one wins.
    assert rejection.choose(kinds, scores) == (3, 0.1, 0.5)
    # At 0.6 one of four genuine questions is answered rightly and one of two impossible ones rejected.
    assert rejection.expected(kinds, scores, 0.6, share=0.2) == pytest.approx(0.8 * 1 / 4 + 0.2 * 1 / 2)


def test_the_benchmark_summary():
    times = np.array([[1000, 2000, 3000, 9000], [1000, 2000, 3000, 5000]], float)  # two passes of four questions
    assert benchmark.summary(times) == {"median_ms": 2500, "p95_ms": 7600, "median_ms_of_each_pass": [2500, 2500]}
    found, moved = {"video_id": "a", "time_s": 1.0, "score": 0.9}, {"video_id": "a", "time_s": 2.0, "score": 0.7}
    assert benchmark.compare([found, found, None, found], [found, moved, None, None]) == {
        "questions": 4, "same_decision": 3, "same_frame": 1, "found_by_both": 2, "largest_score_change": 0.2}


def test_the_index_keeps_the_picture_of_every_frame(tmp_path):
    write_clip(tmp_path / "a clip.mp4", [0, 700, 1040, 2500], lambda ms: 40 + ms / 20)
    build(tmp_path, tmp_path / "idx", FakeEncoder(), fps=1, tiles=True).save()
    index = Index.load(tmp_path / "idx")
    frames = index.shortlist(FakeEncoder.vector(100), k=99)
    assert sorted(f.time_s for f in frames) == [0, 1.04, 2.5]
    for frame, picture in zip(frames, index.pictures(frames)):
        assert picture.shape == (64, 96, 3)
        assert abs(picture.mean() - (40 + frame.time_s * 50)) < 4


def test_patches_match_the_reference_preprocessing():
    """A wrong patch order would not crash, it would only make the second model worse."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    image = np.random.default_rng(0).integers(0, 256, (64, 96, 3), np.uint8)
    reference = Qwen2VLImageProcessor(
        patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
        size={"shortest_edge": 32 * 32, "longest_edge": 960 * 960})(image, return_tensors="np")
    patches, grid = to_patches([image, image], (96, 64), "cpu")
    assert grid.tolist() == [reference["image_grid_thw"][0].tolist()] * 2
    assert np.allclose(patches[: len(patches) // 2], reference["pixel_values"], atol=1e-5)
    assert np.array_equal(patches[: len(patches) // 2], patches[len(patches) // 2:])


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 290])
def test_the_faster_attention_equals_the_library_version(tokens):
    """Only the way the triangular system is solved differs, so the numbers have to agree."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    draw = torch.Generator().manual_seed(tokens)
    query, key, value = (torch.randn(2, tokens, 4, 32, generator=draw) for _ in range(3))
    log_gate, beta = -torch.rand(2, tokens, 4, generator=draw), torch.rand(2, tokens, 4, generator=draw)
    settings = {"g": log_gate, "beta": beta, "use_qk_l2norm_in_kernel": True}
    slow, _ = torch_chunk_gated_delta_rule(query, key, value, **settings)
    fast, _ = gated_delta_rule(query, key, value, **settings)
    assert fast.shape == slow.shape and torch.allclose(fast, slow, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("width, height", [(1920, 1080), (512, 512), (1080, 1920), (3000, 100), (40, 30)])
def test_pictures_are_fitted_to_the_pixel_budget(width, height):
    w, h = fit(width, height, 512 * 512)
    assert w % 32 == h % 32 == 0 and w >= 32 and h >= 32
    assert 0.8 < w * h / 512 ** 2 < 1.25


def test_weights_are_read_as_stored_and_a_missing_one_is_an_error(tmp_path):
    import torch
    from safetensors.torch import save_file
    source = torch.nn.Linear(3, 2)
    save_file({"weight": source.weight.data.contiguous(), "bias": source.bias.data.to(torch.bfloat16), "unused": torch.ones(5)},
              tmp_path / "m.safetensors")
    for piece in (2 ** 24, 4, 1):  # numbers copied at a time: all at once, in part, or fewer than one row
        target = torch.nn.Linear(3, 2)
        read_weights(target, tmp_path / "m.safetensors", piece)
        assert torch.equal(target.weight, source.weight)
        assert torch.equal(target.bias, source.bias.to(torch.bfloat16).float())
    save_file({"weight": source.weight.data.contiguous()}, tmp_path / "broken.safetensors")
    with pytest.raises(RuntimeError, match="bias"):
        read_weights(target, tmp_path / "broken.safetensors")


def test_word_vectors_are_taken_from_the_file_when_needed(tmp_path):
    import torch
    from safetensors.torch import save_file
    table = torch.randn(50, 4)
    save_file({"words": table}, tmp_path / "m.safetensors")
    ids = torch.tensor([[7, 3, 3], [49, 0, 7]])
    assert torch.equal(WordTable(tmp_path / "m.safetensors", "words", torch.float16)(ids),
                       torch.nn.functional.embedding(ids, table.half()))


def tiny_settings():
    """Qwen3.5 with two layers, one of each kind."""
    from transformers import Qwen3_5Config
    return Qwen3_5Config(
        text_config=dict(vocab_size=40, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                         layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
                         num_key_value_heads=1, head_dim=32, linear_key_head_dim=8, linear_value_head_dim=8,
                         linear_num_key_heads=2, linear_num_value_heads=2,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_interleaved=True,
                                              mrope_section=[2, 1, 1], partial_rotary_factor=0.25)),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16,
                           num_position_embeddings=16))


def test_every_linear_attention_layer_uses_the_faster_version():
    import torch
    from transformers import Qwen3_5Model
    model = Qwen3_5Model._from_config(tiny_settings(), dtype=torch.float32).eval()
    ids = torch.randint(0, 40, (2, 100), generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        before = model(input_ids=ids).last_hidden_state
        assert speed_up(model) == 1
        assert model.language_model.layers[0].linear_attn.chunk_gated_delta_rule is gated_delta_rule
        assert torch.allclose(model(input_ids=ids).last_hidden_state, before, atol=1e-5)


def test_a_model_uses_the_requested_number_format_throughout(tmp_path):
    """Qwen3.5's settings ask for 16-bit numbers in its language half only, which crashed on a CPU."""
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5Model
    config = tiny_settings()
    original = Qwen3_5Model._from_config(config, dtype=torch.float32).eval()
    save_file({name: p.detach() for name, p in original.named_parameters()}, tmp_path / "m.safetensors")
    ids = torch.tensor([[5, 39, 5, 0]])
    with torch.inference_mode():
        expected = original(input_ids=ids).last_hidden_state
        config.text_config.dtype = torch.bfloat16
        model = build_model(Qwen3_5Model, config, tmp_path / "m.safetensors", "cpu", torch.float32)
        assert torch.equal(model(input_ids=ids).last_hidden_state, expected)


def test_a_damaged_video_does_not_stop_the_others(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"this is not a video" * 50)
    with pytest.raises(ValueError, match="no decodable video"):
        build(tmp_path, tmp_path / "idx", FakeEncoder(), fps=2, tiles=False)
    write_clip(tmp_path / "good.mp4", range(0, 1001, 100))
    index = build(tmp_path, tmp_path / "idx", FakeEncoder(), fps=2, tiles=False)
    assert [v["id"] for v in index.meta["videos"]] == ["good"]
    assert index.best(FakeEncoder.vector(25))["video_id"] == "good"


def test_drop_command_only_drops_a_leading_command():
    assert drop_command("Find the indoor waiting area.") == "the indoor waiting area."
    assert drop_command("Show me a man who tries to find a seat") == "a man who tries to find a seat"
    assert drop_command("A showroom") == "A showroom"
    assert drop_command("Find ") == "Find"


@pytest.mark.parametrize("text, event", [
    ("a dog running after the car is gone", "a dog running"),
    ("a red van, before it turns left", "a red van"),
    ("After the lights go out, find a man with a torch", "find a man with a torch"),
    ("Show me what happens after the bus leaves", "Show me what happens after the bus leaves"),
    ("a man waiting while a bus passes", "a man waiting while a bus passes"),  # both are visible
    ("the moment before the door opens", "the moment before the door opens"),  # nothing left to search
    ("Show the moment just before the door opens", "Show the moment just before the door opens"),
    ("a man sitting down shortly after the bell", "a man sitting down"),
    ("a man following a cyclist", "a man following a cyclist"),  # an action, not an order
    ("an afternoon crowd", "an afternoon crowd"),
])
def test_main_event_drops_only_ordering_clauses(text, event):
    assert main_event(text) == event


@pytest.mark.parametrize("text, parts", [
    ("a dog running after the car is gone.", ("a dog running", "after", "the car is gone")),
    ("Show a red van, just before it turns left", ("Show a red van", "before", "it turns left")),
    ("After the lights go out, find a man with a torch", ("find a man with a torch", "after", "the lights go out")),
    ("Once the gate opens, show a horse", ("show a horse", "after", "the gate opens")),
    ("a crowd waiting until the doors open", ("a crowd waiting", "before", "the doors open")),
    ("a man following a cyclist", None),
    ("the moment before the door opens", None),  # no event to look for besides the door
])
def test_an_order_question_names_two_events(text, parts):
    assert split_order(text) == parts


def test_bad_inputs_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_videos(tmp_path)
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path)
    (tmp_path / "q.json").write_text(json.dumps([{"id": "x"}]))
    with pytest.raises(ValueError):
        load_queries(str(tmp_path / "q.json"))
    with pytest.raises(ValueError, match="shortlist"):
        cmd_search(argparse.Namespace(shortlist=0))
    with pytest.raises(ValueError, match="min-score"):  # 61 would silently reject every question
        cmd_search(argparse.Namespace(shortlist=20, min_score=61))


def test_cli_reports_a_missing_index_without_a_traceback(tmp_path):
    (tmp_path / "q.json").write_text("[]")
    run = subprocess.run([sys.executable, str(ROOT / "main.py"), "search", "--index", str(tmp_path / "no"),
                          "--queries", str(tmp_path / "q.json"), "--out", str(tmp_path / "a.json")],
                         capture_output=True, text=True)
    assert run.returncode == 1 and "error: no index" in run.stderr and "Traceback" not in run.stderr

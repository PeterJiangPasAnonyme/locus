import numpy as np

from ml.clues import Clue, countries, country_index, dist_from_scores
from ml.fusion.v0 import fuse


def one_hot(code, p=0.9):
    probs = np.full(len(countries()), (1 - p) / (len(countries()) - 1))
    probs[country_index(code)] = p
    return probs


def test_clue_json_roundtrip():
    c = Clue(type="text_language", source="ocr", probs=one_hot("FR"), box=(1, 2, 3, 4), raw="Boulangerie")
    back = Clue.from_json(c.to_json())
    assert back.top(1)[0][0] == "FR" and back.box == (1, 2, 3, 4) and back.raw == "Boulangerie"


def test_dist_from_scores_ignores_unknown():
    p = dist_from_scores({"BR": 3, "PT": 1, "XX": 5})
    assert np.isclose(p[country_index("BR")], 0.75) and np.isclose(p.sum(), 1)


def test_fuse_agreeing_clues_get_sharper():
    a = Clue(type="scene", source="t", probs=one_hot("JP", 0.6))
    assert fuse([a, a])[country_index("JP")] > fuse([a])[country_index("JP")]


def test_fuse_weight_zero_ignores_clue():
    a = Clue(type="scene", source="t", probs=one_hot("JP"))
    b = Clue(type="text_language", source="t", probs=one_hot("TH"))
    assert np.argmax(fuse([a, b], weights={"text_language": 0})) == country_index("JP")


def test_cache_drops_other_versions(tmp_path):
    import json
    from scripts.run_extractors import done_ids
    f = tmp_path / "x.jsonl"
    f.write_text("".join(json.dumps({"id": i, "version": v}) + "\n" for i, v in [("a", "1"), ("b", "2"), ("c", "2")]))
    assert done_ids(f, "2") == {"b", "c"}
    assert len(f.read_text().splitlines()) == 2


def test_owlv2_kept_uses_class_thresholds():
    from ml.extractors.owlv2 import kept
    boxes = [Clue(type="box", source="owlv2", probs=None, raw="bollard", score=s, box=(0, 0, 1, 1)) for s in (0.2, 0.35)]
    boxes.append(Clue(type="box", source="owlv2", probs=None, raw="chevron", score=0.9, box=(0, 0, 1, 1)))
    assert [c.score for c in kept(boxes)] == [0.35]


def test_fuse_skips_boxes():
    a = Clue(type="scene", source="t", probs=one_hot("JP"))
    box = Clue(type="box", source="owlv2", probs=None, raw="bollard", score=0.5)
    assert np.allclose(fuse([a, box]), fuse([a]))

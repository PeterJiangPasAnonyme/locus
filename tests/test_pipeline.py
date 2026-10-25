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


def test_text_script_share_and_phone():
    from ml.extractors.text import own_script_share, phone_dist
    assert own_script_share("улица Ленина", "cyrillic") == 1.0
    assert own_script_share("electrical com au", "cyrillic") == 0.0
    p, _ = phone_dist("Tel: +48 22 123 45 67")
    assert countries()[int(np.argmax(p))] == "PL"
    assert phone_dist("Open 9-17") is None


def test_language_table():
    from ml.data.languages import country_dist_for_language
    p = country_dist_for_language({"hi": 1.0})
    assert countries()[int(np.argmax(p))] == "IN"
    p = country_dist_for_language({"ru": 1.0})
    assert countries()[int(np.argmax(p))] == "RU"


def test_overlay_text_patterns():
    from ml.extractors.text import OSD_RE, PHONE_RE
    for t in ["N14.547990 94km/h", "MIC OFF/HDR", "2018/11/29 11:11:53", "PAPAGO ! S37", "107 Kmh"]:
        assert OSD_RE.search(t), t
    for t in ["LANE ENDS", "Cuci Motor", "TÜRKMENBAŞY"]:
        assert not OSD_RE.search(t), t
    assert not PHONE_RE.search("14.547990")


def test_expected_pin_stays_in_a_certain_country():
    from ml.data.geo import haversine_km
    from ml.fusion.pin import Pinner
    pin = Pinner()
    P = np.zeros(len(countries()))
    P[country_index("JP")] = 1
    lat, lon = pin(P)
    jp_lat, jp_lon = pin.country_point(np.array([country_index("JP")]))
    assert haversine_km(lat, lon, jp_lat, jp_lon)[0] < 500


def test_expected_pin_beats_either_country_point_when_split():
    from ml.fusion.pin import Pinner
    pin = Pinner()
    P = np.zeros(len(countries()))
    P[[country_index("AR"), country_index("PY")]] = 0.5
    best = (P @ pin.S).max()  # expected score of the chosen pin
    for c in ("AR", "PY"):  # vs pinning the nearest candidate to each country's point
        assert best >= (P @ pin.S)[pin.S[country_index(c)].argmax()]

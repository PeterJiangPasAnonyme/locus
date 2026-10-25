import numpy as np
import pandas as pd

from ml.data.geo import haversine_km
from ml.eval.continents import REGION
from ml.eval.metrics import geoguessr_score, summarize


def test_haversine_paris_london():
    assert abs(haversine_km(48.8566, 2.3522, 51.5074, -0.1278) - 343.5) < 1.0


def test_haversine_across_dateline():
    assert haversine_km(0, 179.5, 0, -179.5) < 112  # 1 degree of longitude, not 359


def test_geoguessr_score():
    assert geoguessr_score(0) == 5000
    assert np.isclose(geoguessr_score(1492.7), 5000 / np.e)


def test_summarize_topk():
    m = summarize([0, 0, 0], [0, 0, 0], [0, 0, 10], [0, 0, 0],
                  true_country=["US", "FR", "FR"],
                  topk_countries=[["US", "CA"], ["DE", "FR"], ["DE", "IT"]])
    assert m["top1"] == 1 / 3 and m["top5"] == 2 / 3
    assert m["top1_macro"] == 0.5  # US 1/1, FR 0/2
    assert m["within_25km"] == 2 / 3 and m["median_km"] == 0


def test_every_country_has_region():
    countries = set(pd.read_parquet("data/osv5m/test.parquet", columns=["country"]).country) | \
        set(pd.read_parquet("data/osv5m/train.parquet", columns=["country"]).country)
    assert countries - set(REGION) == set()

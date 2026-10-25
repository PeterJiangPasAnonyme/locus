"""Language -> country lookup table (not ML), built from Unicode CLDR data shipped with `babel`.

We need P(language on a sign | country). CLDR gives, per country, each language's share of
speakers and its official status. Speaker share is a poor proxy for signage (CLDR lists
Paraguay as 80% Guaraní / 3% Spanish, but its signs are mostly Spanish; it lists English for 64%
of Germans), so official status drives the weight:

    official / de facto official   1.0 each
    official in a region           0.3 in total, split by speaker share
    anything else                  0.05 * speaker share

Regional languages share one budget because some countries list dozens (Russia: Tatar,
Bashkir, ...); at 0.3 each they would drown out the national language. Each country's weights
are then normalized to sum to 1. Reading a language L then gives
    P(country | L) ∝ P(L | country)
with no country-size factor: fusion adds the prior separately, and counting it here too would
double-count it.
"""

from functools import cache

import numpy as np
from babel.languages import get_territory_language_info

from ml.clues import countries

OFFICIAL, REGIONAL, OTHER = 1.0, 0.3, 0.05
STATUS_RANK = {"official": 3, "de_facto_official": 3, "official_regional": 2}


def _merged_info(country: str) -> dict[str, dict]:
    """CLDR entries with script suffixes merged ("hi" + "hi_Latn" -> "hi"), keeping the
    strongest official status and the largest speaker share."""
    out = {}
    for lang, v in get_territory_language_info(country).items():
        base = lang.split("_")[0]
        old = out.get(base)
        if old is None:
            out[base] = dict(v)
            continue
        if STATUS_RANK.get(v["official_status"], 0) > STATUS_RANK.get(old["official_status"], 0):
            old["official_status"] = v["official_status"]
        old["population_percent"] = max(old["population_percent"], v["population_percent"])
    return out


@cache
def sign_language_table() -> dict[str, dict[str, float]]:
    """country -> {language: P(language on a sign | country)}. Languages are 2-3 letter codes
    with script/region suffixes dropped ("zh_Hant" -> "zh", "sr_Latn" -> "sr")."""
    table = {}
    for c in countries():
        info = _merged_info(c)
        regional = {l: v["population_percent"] for l, v in info.items() if v["official_status"] == "official_regional"}
        reg_total = sum(regional.values()) or 1
        w = {}
        for lang, v in info.items():
            status, pct = v["official_status"], v["population_percent"] / 100
            if status in ("official", "de_facto_official"):
                weight = OFFICIAL
            elif status == "official_regional":
                weight = REGIONAL * max(regional[lang], 1e-3) / reg_total
            else:
                weight = OTHER * pct
            w[lang] = max(w.get(lang, 0), weight)
        total = sum(w.values())
        table[c] = {k: v / total for k, v in w.items()} if total else {}
    return table


def country_dist_for_language(lang_probs: dict[str, float]) -> np.ndarray | None:
    """{language: P(language | text)} -> distribution over countries(), or None if no country
    uses any of these languages. P(c) ∝ sum_L P(L | text) * P(L on signs | c)."""
    t = sign_language_table()
    p = np.array([sum(pl * t[c].get(lang, 0) for lang, pl in lang_probs.items()) for c in countries()])
    return p / p.sum() if p.sum() > 0 else None

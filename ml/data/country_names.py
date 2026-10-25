"""Country code -> everyday English name, for text prompts.

pycountry gives official ISO names ("Russian Federation", "Virgin Islands, British"). CLIP-style
models learned from web captions, where people write "Russia" and "British Virgin Islands",
so those are overridden. Turkey/Czech Republic use the older names that dominate web text.
"""

from functools import cache

import pycountry

OVERRIDES = {
    "BN": "Brunei", "BQ": "Caribbean Netherlands", "CD": "Democratic Republic of the Congo",
    "CG": "Republic of the Congo", "CI": "Ivory Coast", "CZ": "Czech Republic", "FK": "Falkland Islands",
    "FM": "Micronesia", "MF": "Saint Martin", "PS": "Palestine", "RU": "Russia", "SX": "Sint Maarten",
    "TR": "Turkey", "VA": "Vatican City", "VG": "British Virgin Islands", "VI": "US Virgin Islands",
    "XK": "Kosovo",
}


@cache
def country_name(code: str) -> str:
    if code in OVERRIDES:
        return OVERRIDES[code]
    c = pycountry.countries.get(alpha_2=code)
    return getattr(c, "common_name", None) or c.name

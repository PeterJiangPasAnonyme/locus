"""Extractor name -> class, so scripts can pick extractors from the command line.

Imports happen inside the loader functions so heavy libraries (torch, OCR) only load when used.
"""

def _prior():
    from ml.extractors.prior import PriorExtractor
    return PriorExtractor


def _streetclip():
    from ml.extractors.streetclip import StreetCLIPExtractor
    return StreetCLIPExtractor


def _owlv2():
    from ml.extractors.owlv2 import OWLv2Extractor
    return OWLv2Extractor


EXTRACTORS = {
    "prior": _prior,
    "streetclip": _streetclip,
    "owlv2": _owlv2,
}


def get_extractor(name: str):
    return EXTRACTORS[name]()()

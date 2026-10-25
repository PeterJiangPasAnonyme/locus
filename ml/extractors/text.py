"""Text specialists (step 2): OCR -> language ID -> country, plus phone numbers. All tagged TOOL.

Input: the detector's text-bearing boxes (owlv2 `TEXT_CLASSES`), passed in as `upstream`.

1. OCR (EasyOCR, Apache 2.0). Each sign crop is padded, upscaled (crops are ~20-30 px), and run
   through EasyOCR's text detector once. If it finds text lines, every script's recognizer reads
   them (Latin, Cyrillic, Arabic, Thai, CJK, Indic, ...) and the script with the highest mean
   confidence wins. Readings below MIN_CONF or with fewer than MIN_LETTERS letters are dropped.
2. Language ID (fastText lid.176, CC BY-SA 3.0) on all of the photo's kept text joined together,
   lowercased (the model was trained on normal-case text; all-caps signs fool it).
3. Language -> country with the CLDR sign-language table (ml/data/languages.py). The result is
   mixed with a uniform distribution in proportion to how unsure language ID was:
       p = conf * p_language + (1 - conf) * uniform,   conf = top language probability
   so "en 0.36" on a short brand name barely moves fusion, while "th 0.99" does.
   One clue per photo: five Spanish signs in one street are one piece of evidence, not five.
4. Phone numbers (libphonenumber via `phonenumbers`, Apache 2.0) on the same text: a number with
   a +country code points to the countries sharing that code; a local-format number points to
   every country where it is a valid number.

Dashcam overlays: many cameras burn speed, GPS coordinates, timestamps and labels ("PAPAGO! S37
94km/h", "MIC OFF/HDR") into every frame, and the detector boxes them as signs. Lines matching
OSD_RE, or read from boxes centred in the bottom BOTTOM_BAND of the frame, are kept as "overlay"
clues (for inspection) but never reach language ID or the phone parser.

Clues out: one "ocr" clue per text line read (probs None, for inspection and the UI), at most one
"text_language" clue and one "phone_number" clue per photo.
"""

import re
import unicodedata
from pathlib import Path

import easyocr
import fasttext
import numpy as np
import phonenumbers
from PIL import Image

from ml.clues import Clue, countries, country_index
from ml.data.languages import country_dist_for_language
from ml.extractors.base import Extractor
from ml.extractors.owlv2 import TEXT_CLASSES, kept

ROOT = Path(__file__).resolve().parents[2]
LID_PATH = ROOT / "data/models/lid.176.bin"
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"  # 126 MB, CC BY-SA 3.0
# One EasyOCR recognizer per script. Languages in a group share one model; listing several only
# widens the allowed character set. EasyOCR has no Georgian, Armenian, Greek, Hebrew, Khmer,
# Lao, Burmese, Sinhala or Ethiopic model, so those scripts can't be read. Its Tamil model is
# left out: the published weights don't match the network definition (EasyOCR bug).
SCRIPTS = {
    "latin": ["en", "fr", "de", "es", "pt", "it", "nl", "pl", "tr", "cs", "ro", "hu", "sv", "da", "no",
              "id", "ms", "vi", "tl", "sq", "hr", "sk", "sl", "lt", "lv", "et", "is", "mt", "az", "uz", "sw", "af"],
    "cyrillic": ["ru", "uk", "be", "bg", "rs_cyrillic", "mn", "tjk", "en"],
    "arabic": ["ar", "fa", "ur", "ug", "en"],
    "devanagari": ["hi", "mr", "ne", "en"],
    "bengali": ["bn", "as", "en"],
    "thai": ["th", "en"],
    "ch_sim": ["ch_sim", "en"],
    "ch_tra": ["ch_tra", "en"],
    "japanese": ["ja", "en"],
    "korean": ["ko", "en"],
    "telugu": ["te", "en"],
    "kannada": ["kn", "en"],
}
MAX_BOXES = 8        # text boxes per photo, highest detector score first
PAD = 0.10           # context margin around each box
MIN_HEIGHT = 64      # upscale crops to at least this many pixels tall
MIN_CONF = 0.3       # OCR confidence floor for a reading (legible Turkmen sign lines score 0.39-0.61)
MIN_LETTERS = 3      # readings with fewer letters are dropped ("A", "50", "->")
MIN_LID_LETTERS = 4  # language ID needs at least this many letters in total
PHONE_RE = re.compile(r"\+?\d[\d\s()-]{5,}\d")  # no '.', ':' or '/': those are coordinates, times, dates
OSD_RE = re.compile(
    r"km\s?/?\s?h|\bkmh|mph|\b[NSEW]\s?\d{1,3}[.,]\d{3,}|\d{1,2}:\d{2}|\d{4}[/.-]\d{1,2}[/.-]\d{1,2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}|\bMIC\b|PAPAGO|\bHDR\b|\bGPS\b|\bDR\d{3}", re.IGNORECASE)
BOTTOM_BAND = 0.15   # boxes centred in the bottom 15% of the frame are treated as overlay
# Unicode character-name prefixes for each non-Latin script. Every recognizer also knows English
# letters, so a non-Latin script only counts as the reading if most of its letters are its own.
SCRIPT_NAMES = {
    "cyrillic": ("CYRILLIC",), "arabic": ("ARABIC",), "devanagari": ("DEVANAGARI",), "bengali": ("BENGALI",),
    "thai": ("THAI",), "ch_sim": ("CJK",), "ch_tra": ("CJK",), "japanese": ("CJK", "HIRAGANA", "KATAKANA"),
    "korean": ("HANGUL",), "telugu": ("TELUGU",), "kannada": ("KANNADA",),
}


def letters(s: str) -> int:
    return sum(unicodedata.category(ch).startswith("L") for ch in s)


def own_script_share(text: str, script: str) -> float:
    """Share of the letters in `text` that belong to `script` (1.0 for latin)."""
    if script == "latin":
        return 1.0
    ls = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not ls:
        return 0.0
    names = SCRIPT_NAMES[script]
    return sum(unicodedata.name(ch, "").startswith(names) for ch in ls) / len(ls)


def crop_for_ocr(img: Image.Image, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * PAD + 2, (y1 - y0) * PAD + 2
    c = img.crop((max(0, x0 - dx), max(0, y0 - dy), min(img.width, x1 + dx), min(img.height, y1 + dy)))
    if c.height < MIN_HEIGHT:
        s = MIN_HEIGHT / c.height
        c = c.resize((int(c.width * s), MIN_HEIGHT), Image.LANCZOS)
    return np.asarray(c)


def phone_dist(text: str) -> tuple[np.ndarray, str] | None:
    """Distribution over countries from phone-number-looking digit runs, or None."""
    for cand in PHONE_RE.findall(text):
        digits = re.sub(r"[^\d+]", "", cand)
        if len(digits.lstrip("+")) < 7:
            continue
        if digits.startswith("+"):
            try:
                n = phonenumbers.parse(digits, None)
            except phonenumbers.NumberParseException:
                continue
            if not phonenumbers.is_valid_number(n):
                continue
            regions = phonenumbers.region_codes_for_country_code(n.country_code)
        else:
            regions = []
            for r in countries():
                try:
                    if phonenumbers.is_valid_number(phonenumbers.parse(digits, r)):
                        regions.append(r)
                except phonenumbers.NumberParseException:
                    pass
        regions = [r for r in regions if r in countries()]
        if regions:
            p = np.zeros(len(countries()))
            p[[country_index(r) for r in regions]] = 1 / len(regions)
            return p, cand
    return None


class TextExtractor(Extractor):
    name = "text"
    version = "2"
    needs = ("owlv2",)

    def __init__(self):
        gpu = "mps"
        self.readers = {}
        for i, (script, langs) in enumerate(SCRIPTS.items()):
            # only the first reader loads the text detector; the rest only recognize
            self.readers[script] = easyocr.Reader(langs, gpu=gpu, detector=(i == 0), verbose=False)
        self.detector = self.readers["latin"]
        if not LID_PATH.exists():
            import urllib.request
            LID_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(LID_URL, LID_PATH)
        self.lid = fasttext.load_model(str(LID_PATH))

    def read(self, crop: np.ndarray) -> tuple[str, list[tuple[str, float]]]:
        """Best script and its (text, confidence) lines for one crop; ("", []) if no text found."""
        horiz, free = self.detector.detect(crop)
        horiz, free = horiz[0], free[0]
        if not horiz and not free:
            return "", []
        gray = np.asarray(Image.fromarray(crop).convert("L"))
        best, best_conf = ("", []), -1.0
        for script, reader in self.readers.items():
            res = reader.recognize(gray, horizontal_list=horiz, free_list=free, detail=1)
            lines = [(t, float(c)) for _, t, c in res if t.strip()]
            if lines and own_script_share("".join(t for t, _ in lines), script) >= 0.5:
                conf = float(np.mean([c for _, c in lines]))
                if conf > best_conf:
                    best, best_conf = (script, lines), conf
        return best

    def __call__(self, image: Image.Image, upstream=None) -> list[Clue]:
        boxes = sorted((c for c in kept(upstream or []) if c.raw in TEXT_CLASSES), key=lambda c: -c.score)
        clues, texts = [], []
        for b in boxes[:MAX_BOXES]:
            script, lines = self.read(crop_for_ocr(image, b.box))
            in_bottom = (b.box[1] + b.box[3]) / 2 > image.height * (1 - BOTTOM_BAND)
            for t, conf in lines:
                if conf >= MIN_CONF and (letters(t) >= MIN_LETTERS or PHONE_RE.search(t)):
                    overlay = in_bottom or bool(OSD_RE.search(t))
                    clues.append(Clue(type="overlay" if overlay else "ocr", source=self.name, probs=None, box=b.box,
                                      raw=t, score=round(conf, 3), extra={"script": script, "box_class": b.raw}))
                    if not overlay:
                        texts.append(t)
        text = " ".join(texts)

        if letters(text) >= MIN_LID_LETTERS:
            labels, probs = self.lid.predict(text.lower().replace("\n", " "), k=5)
            lang_probs = {l.replace("__label__", ""): float(p) for l, p in zip(labels, probs)}
            p_lang = country_dist_for_language(lang_probs)
            if p_lang is not None:
                conf = max(lang_probs.values())
                p = conf * p_lang + (1 - conf) / len(p_lang)
                clues.append(Clue(type="text_language", source=self.name, probs=p, raw=text,
                                  score=round(conf, 3), extra={"languages": {k: round(v, 3) for k, v in lang_probs.items()}}))

        phone = phone_dist(text)
        if phone is not None:
            p, cand = phone
            clues.append(Clue(type="phone_number", source=self.name, probs=0.9 * p + 0.1 / len(p), raw=cand))
        return clues

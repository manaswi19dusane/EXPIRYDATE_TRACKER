"""
=============================================================
STEP 3 — OCR ENGINE  (Model B: Read the expiry text)
=============================================================
Purpose : Given an image (or a YOLO-cropped region), extract
          the expiry date string using EasyOCR + regex parser.

Covers  :
  Step C — scan / capture image
  Step D — OCR extract raw text
  Step E — parse and normalise date
=============================================================
"""

import re
import cv2
import numpy as np
from datetime import datetime, date
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("ocr_engine")


# ── Expiry date patterns (Indian packaging) ───────────────
# Handles: EXP 06/2025 · BB: 30-06-2025 · JUN 2025 etc.

DATE_PATTERNS = [
    # DD/MM/YYYY  or  DD-MM-YYYY
    r"(\d{1,2})[\/\-\.](\d{2})[\/\-\.](\d{4})",
    # MM/YYYY  or  MM-YYYY
    r"(\d{2})[\/\-](\d{4})",
    # DD MMM YYYY  e.g. 30 JUN 2025
    r"(\d{1,2})\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+(\d{4})",
    # MMM YYYY  e.g. JUN 2025
    r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?\s*(\d{4})",
    # YYYY-MM-DD
    r"(\d{4})[\/\-](\d{2})[\/\-](\d{2})",
    # MM/YY   e.g. 06/25
    r"(\d{2})[\/\-](\d{2})(?!\d)",
    # MMYYYY  e.g. 062025 (no separator)
    r"(?<!\d)(\d{2})(\d{4})(?!\d)",
]

MONTH_MAP = {
    "JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
    "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12
}


# ── Image Preprocessor ────────────────────────────────────

class ImagePreprocessor:
    """
    OpenCV pipeline to improve OCR accuracy on packaging text.
    Handles: embossed ink, foil labels, low contrast, blur.
    """

    def process(self, img: np.ndarray) -> np.ndarray:
        # Upscale if too small — OCR struggles below 100px height
        h, w = img.shape[:2]
        if h < 100:
            scale = 120 / h
            img = cv2.resize(img, (int(w*scale), int(h*scale)),
                             interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Denoise
        gray = cv2.fastNlMeansDenoising(gray, h=10)

        # CLAHE — adaptive contrast (handles dark ink on dark packaging)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray  = clahe.apply(gray)

        # Adaptive threshold — works on varied backgrounds
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 10
        )

        # Mild sharpening
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        sharp  = cv2.filter2D(binary, -1, kernel)

        return sharp

    def try_all(self, img: np.ndarray) -> list:
        """
        Return multiple preprocessed versions — OCR runs on each,
        best result wins.
        """
        gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results = []

        # Version 1: CLAHE + adaptive threshold (main pipeline)
        results.append(self.process(img))

        # Version 2: Simple Otsu threshold
        _, otsu = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(otsu)

        # Version 3: Inverted (for light text on dark background)
        results.append(cv2.bitwise_not(self.process(img)))

        # Version 4: Original colour (EasyOCR sometimes prefers colour)
        results.append(img)

        return results


# ── OCR Runner ────────────────────────────────────────────

class OCREngine:
    """
    Wraps EasyOCR. Handles model loading, multi-version inference,
    text cleaning, and date extraction.
    """

    def __init__(self, gpu: bool = False, languages: list = None):
        self._reader = None
        self._gpu    = gpu
        self._langs  = languages or ["en"]
        self._prep   = ImagePreprocessor()

    def _load(self):
        """Lazy-load EasyOCR (heavy import)."""
        if self._reader is None:
            import easyocr
            log.info("Loading EasyOCR model...")
            self._reader = easyocr.Reader(
                self._langs, gpu=self._gpu, verbose=False
            )
            log.info("EasyOCR ready")

    # ── Step C+D: Extract all text from image ────────────

    def extract_text(self, img: np.ndarray) -> list[dict]:
        """
        Run OCR on image. Returns list of:
        { 'text': str, 'confidence': float, 'bbox': [(x,y)...] }
        """
        self._load()

        versions = self._prep.try_all(img)
        all_results = []

        for v_img in versions:
            raw = self._reader.readtext(v_img, detail=1,
                                        paragraph=False,
                                        min_size=10,
                                        text_threshold=0.6,
                                        contrast_ths=0.1,
                                        adjust_contrast=0.5)
            for (bbox, text, conf) in raw:
                all_results.append({
                    "text"       : text,
                    "confidence" : round(float(conf), 3),
                    "bbox"       : bbox,
                })

        # Deduplicate by similar text
        seen = set()
        deduped = []
        for r in sorted(all_results, key=lambda x: -x["confidence"]):
            key = re.sub(r"\s+", "", r["text"]).upper()
            if key not in seen and len(key) > 1:
                seen.add(key)
                deduped.append(r)

        return deduped

    # ── Step D: Find best date candidate ─────────────────

    def find_expiry_date(self, img: np.ndarray) -> dict:
        """
        Full pipeline: extract text → clean → parse → return best date.
        Returns:
            { 'raw_text': str, 'parsed_date': date|None,
              'date_str': str, 'confidence': float, 'all_text': list }
        """
        text_blocks = self.extract_text(img)
        full_text   = " ".join(b["text"] for b in text_blocks)

        log.info(f"OCR raw text: {full_text!r}")

        # Try to find date in each block (shorter = more focused)
        candidates = []
        all_strings = [b["text"] for b in text_blocks] + [full_text]

        for text in all_strings:
            cleaned = _clean_ocr(text)
            parsed  = _parse_date(cleaned)
            if parsed:
                conf = next((b["confidence"] for b in text_blocks
                             if b["text"] == text), 0.7)
                candidates.append({
                    "raw_text"   : text,
                    "date_str"   : cleaned,
                    "parsed_date": parsed,
                    "confidence" : conf,
                })

        if not candidates:
            return {
                "raw_text"   : full_text,
                "parsed_date": None,
                "date_str"   : "",
                "confidence" : 0.0,
                "all_text"   : text_blocks,
            }

        # Pick candidate with highest confidence
        best = max(candidates, key=lambda c: c["confidence"])
        best["all_text"] = text_blocks
        log.info(f"Best date: {best['parsed_date']}  (conf={best['confidence']:.2f})")
        return best


# ── Step D helpers ────────────────────────────────────────

def _clean_ocr(text: str) -> str:
    """
    Fix common OCR mistakes on packaging:
      O → 0,  l/I → 1,  S → 5,  B → 8
    Normalise separators.
    """
    t = text.upper().strip()
    # Common OCR substitution errors
    replacements = {
        "O": "0", "Q": "0",          # letter O → digit 0
        "l": "1", "I": "1",          # lowercase L / uppercase I → 1
        "S": "5",                     # S → 5
        "B": "8",                     # B → 8
        "\\.": "/", ",": "/",         # normalise separators
    }
    for bad, good in replacements.items():
        # Only replace when surrounded by digits (not inside month names)
        t = re.sub(rf"(?<=\d){re.escape(bad)}(?=\d)", good, t)

    # Remove non-date characters
    t = re.sub(r"[^\w\s\/\-\.]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _parse_date(text: str) -> date | None:
    """
    Try all date patterns against cleaned text.
    Returns a date object (normalised to end of month if no day given).
    """
    text = text.upper()

    for pattern in DATE_PATTERNS:
        m = re.search(pattern, text)
        if not m:
            continue
        groups = m.groups()

        try:
            d = _groups_to_date(groups, pattern)
            if d:
                # Sanity check: date must be within ±5 years of today
                today = date.today()
                if abs((d - today).days) < 365 * 5:
                    return d
        except Exception:
            continue

    return None


def _groups_to_date(groups: tuple, pattern: str) -> date | None:
    """Convert regex groups to a Python date object."""
    today = date.today()
    g = list(groups)

    # DD/MM/YYYY
    if len(g) == 3 and g[0].isdigit() and g[1].isdigit() and len(g[2]) == 4:
        try:
            return date(int(g[2]), int(g[1]), int(g[0]))
        except ValueError:
            # Maybe YYYY/MM/DD
            try: return date(int(g[0]), int(g[1]), int(g[2]))
            except ValueError: pass

    # MM/YYYY
    if len(g) == 2 and g[0].isdigit() and g[1].isdigit() and len(g[1]) == 4:
        import calendar
        mo = int(g[0]); yr = int(g[1])
        if 1 <= mo <= 12:
            last_day = calendar.monthrange(yr, mo)[1]
            return date(yr, mo, last_day)

    # DD MMM YYYY
    if len(g) == 3 and not g[0].isdigit() is False and g[1] in MONTH_MAP:
        day = int(g[0]); mo = MONTH_MAP[g[1][:3]]; yr = int(g[2])
        return date(yr, mo, day)

    # MMM YYYY
    if len(g) == 2 and g[0] in MONTH_MAP:
        import calendar
        mo = MONTH_MAP[g[0][:3]]; yr = int(g[1])
        last_day = calendar.monthrange(yr, mo)[1]
        return date(yr, mo, last_day)

    # YYYY-MM-DD
    if len(g) == 3 and len(g[0]) == 4:
        return date(int(g[0]), int(g[1]), int(g[2]))

    # MM/YY
    if len(g) == 2 and len(g[1]) == 2:
        import calendar
        mo = int(g[0])
        yr = 2000 + int(g[1])
        if 1 <= mo <= 12 and 2020 <= yr <= 2040:
            last_day = calendar.monthrange(yr, mo)[1]
            return date(yr, mo, last_day)

    return None


# ── Quick CLI test ────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("\n" + "="*55)
    print("  STEP 3 — OCR ENGINE TEST")
    print("="*55)

    engine = OCREngine(gpu=False)

    # Test 1: Synthetic rendered image
    test_img = np.ones((80, 400, 3), dtype=np.uint8) * 245
    cv2.putText(test_img, "EXP 06/2025", (20,55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20,20,20), 2)

    result = engine.find_expiry_date(test_img)
    print(f"\n[TEST 1 — Synthetic]")
    print(f"  Raw OCR     : {result['raw_text']}")
    print(f"  Parsed date : {result['parsed_date']}")
    print(f"  Confidence  : {result['confidence']:.2f}")

    # Test 2: User-supplied image
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        img = cv2.imread(img_path)
        if img is not None:
            result = engine.find_expiry_date(img)
            print(f"\n[TEST 2 — {img_path}]")
            print(f"  Raw OCR     : {result['raw_text']}")
            print(f"  Parsed date : {result['parsed_date']}")
            print(f"  Confidence  : {result['confidence']:.2f}")
        else:
            print(f"[ERROR] Could not load image: {img_path}")

    print("\n  Next step → python step4_date_comparator.py")

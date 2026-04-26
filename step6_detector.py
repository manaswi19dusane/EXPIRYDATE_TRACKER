"""
=============================================================
STEP 6 — YOLO DETECTOR  (Step A+B of the app workflow)
=============================================================
Purpose : Use trained YOLOv8 model to locate the expiry date
          region in a full product image.
          Crops the region and passes to OCR engine.

Fallback: If model not trained yet, falls back to full-image OCR.
=============================================================
"""

import cv2
import numpy as np
from pathlib import Path
import logging

log = logging.getLogger("detector")

WEIGHTS_PATH = Path("model/expiry_detector_best.pt")
CONF_THRESH  = 0.30   # minimum detection confidence
IOU_THRESH   = 0.45   # NMS threshold


# ── Detector ──────────────────────────────────────────────

class ExpiryDetector:
    """
    Wraps YOLOv8 for expiry date region detection.
    Falls back gracefully to full-image OCR if model unavailable.
    """

    def __init__(self, weights: Path = WEIGHTS_PATH):
        self.weights = weights
        self._model  = None
        self._loaded = False

    def _load(self):
        if self._loaded: return
        if not self.weights.exists():
            log.warning(f"Model weights not found: {self.weights}")
            log.warning("Running in fallback mode (full-image OCR)")
            self._loaded = True
            return
        try:
            from ultralytics import YOLO
            self._model  = YOLO(str(self.weights))
            self._loaded = True
            log.info(f"YOLO model loaded: {self.weights}")
        except ImportError:
            log.error("ultralytics not installed: pip install ultralytics")
            self._loaded = True

    # ── Step A: Detect region ─────────────────────────────

    def detect(self, img: np.ndarray) -> list[dict]:
        """
        Run YOLO detection on image.
        Returns list of detected regions sorted by confidence:
          [{ 'crop': np.ndarray, 'bbox': (x1,y1,x2,y2), 'conf': float }, ...]

        If no model: returns [{'crop': full_image, 'bbox': None, 'conf': 1.0}]
        """
        self._load()

        if self._model is None:
            # Fallback: use full image as single "region"
            return [{"crop": img, "bbox": None, "conf": 1.0, "fallback": True}]

        try:
            results = self._model.predict(
                img,
                conf    = CONF_THRESH,
                iou     = IOU_THRESH,
                verbose = False,
            )
            regions = []
            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])

                    # Add padding around detected region
                    pad = 10
                    h, w = img.shape[:2]
                    x1p = max(0, x1-pad); y1p = max(0, y1-pad)
                    x2p = min(w, x2+pad); y2p = min(h, y2+pad)

                    crop = img[y1p:y2p, x1p:x2p]
                    regions.append({
                        "crop"    : crop,
                        "bbox"    : (x1p, y1p, x2p, y2p),
                        "conf"    : conf,
                        "fallback": False,
                    })

            if not regions:
                log.info("No expiry region detected — using full image")
                return [{"crop": img, "bbox": None, "conf": 0.5, "fallback": True}]

            return sorted(regions, key=lambda r: -r["conf"])

        except Exception as e:
            log.error(f"Detection error: {e}")
            return [{"crop": img, "bbox": None, "conf": 1.0, "fallback": True}]

    # ── Step B: Draw detections on image ─────────────────

    def draw_detections(self, img: np.ndarray,
                        regions: list[dict]) -> np.ndarray:
        """
        Draw bounding boxes on image for display.
        Returns annotated image (does not modify original).
        """
        out = img.copy()
        for r in regions:
            if r["bbox"] is None: continue
            x1,y1,x2,y2 = r["bbox"]
            conf = r["conf"]
            color = (46, 204, 113)  # green
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            label = f"Expiry {conf:.0%}"
            cv2.putText(out, label, (x1, max(0,y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color, 2, cv2.LINE_AA)
        return out


# ── CLI test ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("\n" + "="*55)
    print("  STEP 6 — YOLO DETECTOR TEST")
    print("="*55)

    detector = ExpiryDetector()

    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        if img is not None:
            regions = detector.detect(img)
            print(f"\n  Detected {len(regions)} region(s)")
            for i, r in enumerate(regions):
                print(f"  Region {i+1}: bbox={r['bbox']}  conf={r['conf']:.2f}  fallback={r['fallback']}")
            annotated = detector.draw_detections(img, regions)
            cv2.imwrite("model/detection_test.jpg", annotated)
            print("  Annotated image → model/detection_test.jpg")
        else:
            print(f"[ERROR] Cannot read image: {sys.argv[1]}")
    else:
        # Test with synthetic image
        test_img = np.ones((200,500,3), dtype=np.uint8)*230
        cv2.putText(test_img, "Product Label", (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50,50,50), 2)
        cv2.putText(test_img, "EXP: 06/2025", (20,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2)
        regions = detector.detect(test_img)
        print(f"\n  Detected {len(regions)} region(s) [fallback={regions[0]['fallback']}]")
        print(f"  Crop shape: {regions[0]['crop'].shape}")

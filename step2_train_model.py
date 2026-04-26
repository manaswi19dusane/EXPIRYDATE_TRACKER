"""
=============================================================
STEP 2 — MODEL TRAINING (YOLOv8 + EasyOCR fine-tune)
=============================================================
Purpose : Train two models:
          Model A — YOLOv8 to DETECT the expiry date region
          Model B — EasyOCR to READ text from the crop

Run     : python step2_train_model.py
          (Use Google Colab for free GPU — ~2hr training)
Output  : model/expiry_detector.pt
          model/expiry_detector.tflite  (for Android)
=============================================================
"""

import os
import sys
import json
import time
import shutil
from pathlib import Path

import cv2
import numpy as np


# ── Config ────────────────────────────────────────────────

DATASET_YAML = "data/augmented/dataset.yaml"
MODEL_DIR    = Path("model")
EPOCHS       = 50          # increase to 100 for better accuracy
IMG_SIZE     = 640
BATCH_SIZE   = 16          # reduce to 8 if GPU runs out of memory
YOLO_BASE    = "yolov8n.pt" # nano — fastest; use yolov8s.pt for better acc


# ── Training ──────────────────────────────────────────────

def train_yolo():
    """
    Train YOLOv8 on the expiry-date detection dataset.
    Requires: pip install ultralytics
    """
    print("\n── Training Model A: YOLOv8 (Expiry Region Detector) ──")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Install ultralytics:  pip install ultralytics")
        sys.exit(1)

    MODEL_DIR.mkdir(exist_ok=True)

    # Load pretrained base weights (downloads automatically if missing)
    model = YOLO(YOLO_BASE)

    results = model.train(
        data    = DATASET_YAML,
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH_SIZE,
        name    = "expiry_detector",
        project = str(MODEL_DIR),
        patience= 10,          # early stop if val/loss doesn't improve
        save    = True,
        device  = "0" if _gpu_available() else "cpu",
        workers = 4,
        verbose = True,
        # Augmentation already done in Step 1 — keep YOLO augmentation minimal
        degrees    = 5,
        translate  = 0.05,
        scale      = 0.3,
        flipud     = 0.0,
        fliplr     = 0.3,
        mosaic     = 0.5,
    )

    # Copy best weights to easy-to-find location
    best_weights = MODEL_DIR / "expiry_detector/weights/best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, MODEL_DIR / "expiry_detector_best.pt")
        print(f"\n[OK] Best model saved → {MODEL_DIR}/expiry_detector_best.pt")

    # Print final metrics
    metrics = results.results_dict
    print(f"\n── Validation Metrics ──")
    print(f"  mAP50     : {metrics.get('metrics/mAP50(B)', 0):.3f}")
    print(f"  Precision : {metrics.get('metrics/precision(B)', 0):.3f}")
    print(f"  Recall    : {metrics.get('metrics/recall(B)', 0):.3f}")

    return MODEL_DIR / "expiry_detector_best.pt"


# ── Export to TFLite (for Android) ───────────────────────

def export_tflite(weights_path):
    """
    Export trained PyTorch model to TFLite format.
    The .tflite file can be bundled directly into an Android APK.
    """
    print("\n── Exporting Model A → TFLite ──")
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights_path))
        model.export(format="tflite", imgsz=IMG_SIZE, int8=False)
        tflite_path = str(weights_path).replace(".pt", "_saved_model/expiry_detector_best_float32.tflite")
        print(f"[OK] TFLite model → {tflite_path}")
        return tflite_path
    except Exception as e:
        print(f"[WARN] TFLite export failed: {e}")
        print("       The .pt model still works for Python/Streamlit deployment")


# ── Export to ONNX (cross-platform) ──────────────────────

def export_onnx(weights_path):
    """
    Export to ONNX — runs on Windows/Mac/Linux/edge devices.
    """
    print("\n── Exporting Model A → ONNX ──")
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights_path))
        model.export(format="onnx", imgsz=IMG_SIZE, simplify=True)
        onnx_path = str(weights_path).replace(".pt", ".onnx")
        print(f"[OK] ONNX model → {onnx_path}")
        return onnx_path
    except Exception as e:
        print(f"[WARN] ONNX export failed: {e}")


# ── Validate detection on sample images ──────────────────

def validate_on_samples(weights_path, n_samples=10):
    """
    Quick visual check — draw predicted bounding boxes on sample images.
    Saves results to model/validation_samples/
    """
    print("\n── Running validation on sample images ──")
    try:
        from ultralytics import YOLO
        model  = YOLO(str(weights_path))
        val_imgs = list(Path("data/augmented/images/val").glob("*.jpg"))[:n_samples]

        out_dir = MODEL_DIR / "validation_samples"
        out_dir.mkdir(exist_ok=True)

        for img_path in val_imgs:
            results = model.predict(str(img_path), conf=0.25, verbose=False)
            for r in results:
                annotated = r.plot()
                cv2.imwrite(str(out_dir / img_path.name), annotated)

        print(f"[OK] {len(val_imgs)} validation images → {out_dir}/")
    except Exception as e:
        print(f"[WARN] Validation failed: {e}")


# ── EasyOCR fine-tune helper ──────────────────────────────

def setup_ocr():
    """
    EasyOCR comes with pretrained weights that work well out-of-the-box.
    This function verifies the setup and warms up the model.
    For full fine-tuning see: https://github.com/JaidedAI/EasyOCR/blob/master/trainer/
    """
    print("\n── Setting up Model B: EasyOCR ──")
    try:
        import easyocr
        print("  Downloading EasyOCR English model weights (first run only)...")
        reader = easyocr.Reader(["en"], gpu=_gpu_available(), verbose=False)
        # Quick test
        test_img = np.ones((60, 300, 3), dtype=np.uint8) * 255
        cv2.putText(test_img, "EXP 06/2025", (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 2)
        result = reader.readtext(test_img)
        if result:
            print(f"  EasyOCR test: '{result[0][1]}' (conf: {result[0][2]:.2f})")
        print("[OK] EasyOCR ready")
        return reader
    except ImportError:
        print("[ERROR] Install EasyOCR:  pip install easyocr")
        return None


# ── Save model metadata ───────────────────────────────────

def save_metadata(weights_path):
    meta = {
        "model_version" : "1.0.0",
        "trained_on"    : time.strftime("%Y-%m-%d"),
        "base_model"    : YOLO_BASE,
        "epochs"        : EPOCHS,
        "img_size"      : IMG_SIZE,
        "classes"       : ["expiry_date"],
        "weights_path"  : str(weights_path),
        "notes"         : "YOLOv8n trained on synthetic + real expiry date images"
    }
    meta_path = MODEL_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[OK] Model metadata → {meta_path}")


# ── GPU check ─────────────────────────────────────────────

def _gpu_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ── Main ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  STEP 2 — MODEL TRAINING")
    print("="*55)

    if not Path(DATASET_YAML).exists():
        print(f"[ERROR] Dataset not found: {DATASET_YAML}")
        print("        Run step1_data_prep.py first!")
        sys.exit(1)

    gpu = _gpu_available()
    print(f"\n  GPU available : {gpu}")
    if not gpu:
        print("  [HINT] For faster training, use Google Colab (free GPU)")
        print("         Upload this project, run the same command there")

    # Train YOLOv8 detection model
    weights = train_yolo()

    # Export formats
    if weights and weights.exists():
        export_tflite(weights)
        export_onnx(weights)
        validate_on_samples(weights)
        save_metadata(weights)

    # Setup OCR model
    setup_ocr()

    print("\n" + "="*55)
    print("  TRAINING COMPLETE")
    print("  Next step → python step3_test_model.py")
    print("="*55)

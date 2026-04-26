# 🔍 Expiry Scanner — Python ML App

> Scan any product → instantly know: 🟢 Safe · 🟡 Near Expiry · 🔴 Expired
> Built with YOLOv8 + EasyOCR + Streamlit. Works 100% offline.

## Project Files

| File | Purpose | App Step |
|------|---------|----------|
| step1_data_prep.py | Generate & augment training data | Training |
| step2_train_model.py | Train YOLOv8 detection model | Training |
| step3_ocr_engine.py | EasyOCR text extraction | Steps C & D |
| step4_date_comparator.py | Date comparison logic | Step E |
| step5_voice_alert.py | Text-to-speech voice alerts | Step G |
| step6_detector.py | YOLO detector wrapper | Steps A & B |
| app.py | MAIN Streamlit App (Steps A to G) | All |

## Quick Start (3 commands)

  pip install -r requirements.txt
  python step1_data_prep.py
  python step2_train_model.py
  streamlit run app.py

Open http://localhost:8501 in your browser.

## Build Order

### 1. Generate training data
  python step1_data_prep.py
  - Creates 500 synthetic expiry label images
  - Add real product photos to data/raw/ for better accuracy
  - Uses LabelImg to annotate real images

### 2. Train on Google Colab (free GPU, ~20 min)
  - Open ExpiryScanner_Training.ipynb in Colab
  - Runtime > Change runtime > T4 GPU
  - Run all cells, download model zip
  - Extract to model/ folder

### 3. Test each module
  python step3_ocr_engine.py
  python step4_date_comparator.py
  python step5_voice_alert.py

### 4. Run the app
  streamlit run app.py

## App Steps (A to G)

  Step A  Upload photo or use camera
  Step B  YOLOv8 detects expiry region
  Step C  Region crop shown to user
  Step D  EasyOCR reads expiry text
  Step E  DateComparator vs today
  Step F  Show result (Green/Yellow/Red)
  Step G  Voice alert in English/Hindi/Marathi

## Voice Languages

  en - English  - "Product is safe. 120 days remaining."
  hi - Hindi    - "यह उत्पाद सुरक्षित है।"
  mr - Marathi  - "हे उत्पाद सुरक्षित आहे."

## License
MIT — free to use for social good and rural health projects.

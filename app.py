"""
=============================================================
EXPIRY SCANNER — STREAMLIT APP  (Steps A → G)
=============================================================
Run     : streamlit run app.py
Browser : http://localhost:8501

Workflow:
  Step A — Upload / capture product image
  Step B — YOLO detects expiry date region
  Step C — Show detected region to user
  Step D — EasyOCR reads text from region
  Step E — DateComparator checks vs today
  Step F — Show 🟢/🟡/🔴 result
  Step G — Voice alert (TTS)
=============================================================
"""

import time
import io
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Local modules ─────────────────────────────────────────
from step3_ocr_engine    import OCREngine
from step4_date_comparator import DateComparator, Status
from step5_voice_alert   import VoiceAlert
from step6_detector      import ExpiryDetector


# ── Page config ───────────────────────────────────────────

st.set_page_config(
    page_title = "Expiry Scanner",
    page_icon  = "🔍",
    layout     = "centered",
    initial_sidebar_state = "collapsed",
)

# ── Custom CSS ────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  .stApp { background: #0f1a0f; }

  /* Header */
  .app-header {
    background: linear-gradient(135deg,#1a4a2a,#0d2e1a);
    border-radius: 18px; padding: 28px 32px 22px;
    margin-bottom: 24px; text-align: center;
    border: 1px solid #2a5a3a;
  }
  .app-header h1 { color:#2ecc71; font-size:2.2rem; font-weight:700; margin:0; }
  .app-header p  { color:#88c9a0; font-size:1rem; margin:6px 0 0; }

  /* Step badge */
  .step-badge {
    display: inline-block; background: #1a3a2a;
    border: 1px solid #2ecc71; color: #2ecc71;
    border-radius: 20px; padding: 4px 14px;
    font-size: 0.78rem; font-weight: 600; margin-bottom: 12px;
  }

  /* Result card */
  .result-card {
    border-radius: 18px; padding: 32px 28px;
    text-align: center; margin: 16px 0;
  }
  .result-safe    { background:#0d2e1a; border: 2px solid #2ecc71; }
  .result-near    { background:#2e2400; border: 2px solid #f39c12; }
  .result-expired { background:#2e0d0d; border: 2px solid #e74c3c; }
  .result-unknown { background:#1a1a1a; border: 2px solid #888888; }

  .result-status {
    font-size: 2.2rem; font-weight: 700; margin-bottom: 8px;
  }
  .result-days { font-size: 1.1rem; opacity: 0.85; }

  /* Detail row */
  .detail-row {
    background: #162b1e; border-radius: 10px;
    padding: 14px 18px; margin: 8px 0;
    display: flex; justify-content: space-between;
    border: 0.5px solid #2a4a35;
  }

  /* Step card */
  .step-card {
    background: #162b1e; border-radius: 12px;
    padding: 16px 20px; margin: 8px 0;
    border: 0.5px solid #2a4a35;
  }

  /* Progress bar custom */
  .step-progress {
    display: flex; gap: 6px; justify-content: center;
    margin: 16px 0;
  }
  .step-dot {
    width: 28px; height: 6px; border-radius: 3px;
    background: #1a3a2a;
  }
  .step-dot.done   { background: #2ecc71; }
  .step-dot.active { background: #2ecc71; width: 40px; }

  /* Upload zone */
  [data-testid="stFileUploader"] > div {
    background: #162b1e !important;
    border: 2px dashed #2a4a35 !important;
    border-radius: 14px !important;
  }

  /* Button */
  .stButton > button {
    background: #2ecc71 !important; color: #0d2e1a !important;
    border: none !important; border-radius: 12px !important;
    font-weight: 700 !important; font-size: 1rem !important;
    padding: 12px 28px !important; width: 100% !important;
  }
  .stButton > button:hover { background: #27ae60 !important; }

  /* Sidebar */
  .stSidebar { background: #0f1a0f !important; }

  /* Metric cards */
  [data-testid="stMetric"] {
    background: #162b1e; border-radius: 12px; padding: 14px;
    border: 0.5px solid #2a4a35;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────

def init_state():
    defaults = {
        "step"        : 0,
        "image"       : None,
        "regions"     : None,
        "selected_crop": None,
        "ocr_result"  : None,
        "date_result" : None,
        "product_name": "",
        "language"    : "en",
        "scan_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Load ML models (cached) ───────────────────────────────

@st.cache_resource(show_spinner=False)
def load_models():
    detector = ExpiryDetector()
    ocr      = OCREngine(gpu=False)
    comp     = DateComparator()
    voice    = VoiceAlert()
    return detector, ocr, comp, voice

with st.spinner("Loading models..."):
    detector, ocr_engine, comparator, voice_alert = load_models()


# ── Helper functions ──────────────────────────────────────

def pil_to_cv2(pil_img):
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv_img):
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

def progress_html(current_step: int, total: int = 7) -> str:
    dots = ""
    for i in range(total):
        if i < current_step:
            dots += '<div class="step-dot done"></div>'
        elif i == current_step:
            dots += '<div class="step-dot active"></div>'
        else:
            dots += '<div class="step-dot"></div>'
    return f'<div class="step-progress">{dots}</div>'

def result_card_html(result) -> str:
    cls_map = {
        Status.SAFE       : "result-safe",
        Status.NEAR_EXPIRY: "result-near",
        Status.EXPIRED    : "result-expired",
        Status.UNKNOWN    : "result-unknown",
    }
    return f"""
    <div class="result-card {cls_map[result.status]}">
      <div style="font-size:3rem">{result.emoji}</div>
      <div class="result-status" style="color:{result.color}">
        {result.status.value.replace("_"," ")}
      </div>
      <div class="result-days" style="color:#ccc">{result.days_label}</div>
    </div>
    """

def step_badge(step_no: int, label: str) -> str:
    return f'<div class="step-badge">Step {step_no} — {label}</div>'


# ── Sidebar ───────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")

    lang = st.selectbox(
        "Voice Language",
        ["English", "Hindi (हिंदी)", "Marathi (मराठी)"],
        index=0,
    )
    lang_code = {"English": "en", "Hindi (हिंदी)": "hi",
                 "Marathi (मराठी)": "mr"}[lang]
    st.session_state["language"] = lang_code

    st.session_state["product_name"] = st.text_input(
        "Product Name (optional)", value=st.session_state["product_name"],
        placeholder="e.g. Amul Milk"
    )

    st.divider()
    st.markdown("### 📊 About this model")
    st.markdown("""
- **Detector**: YOLOv8n (expiry region)
- **OCR**: EasyOCR (text reader)
- **TTS**: pyttsx3 / gTTS
- **Works offline** ✓
    """)

    if st.button("🔄 Reset / Scan Again", use_container_width=True):
        for key in ["step","image","regions","selected_crop",
                    "ocr_result","date_result"]:
            st.session_state[key] = None if key != "step" else 0
        st.rerun()

    if st.session_state["scan_history"]:
        st.divider()
        st.markdown("### 🕘 Scan History")
        for h in reversed(st.session_state["scan_history"][-5:]):
            st.markdown(
                f"{h['emoji']} **{h['product']}** — {h['expiry']} "
                f"({h['status']})"
            )


# ── Header ────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
  <h1>🔍 Expiry Scanner</h1>
  <p>Scan any product — instant Safe / Near Expiry / Expired result</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# STEP A — Upload / Capture image
# ═══════════════════════════════════════════════════════════

if st.session_state["step"] == 0:
    st.markdown(progress_html(0), unsafe_allow_html=True)
    st.markdown(step_badge(1, "Upload or Capture Product Image"),
                unsafe_allow_html=True)

    tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Use Camera"])

    uploaded = None

    with tab_upload:
        f = st.file_uploader(
            "Upload a product photo",
            type=["jpg","jpeg","png","webp"],
            help="Upload a photo of the product showing the expiry date",
        )
        if f:
            uploaded = Image.open(f)
            st.image(uploaded, caption="Uploaded image", use_container_width=True)

    with tab_camera:
        cam = st.camera_input("Take a photo of the product")
        if cam:
            uploaded = Image.open(cam)

    if uploaded:
        st.session_state["image"] = uploaded
        col1, col2 = st.columns([2,1])
        with col1:
            if st.button("▶  Start Scanning", use_container_width=True):
                st.session_state["step"] = 1
                st.rerun()
        with col2:
            st.info("Tip: Make sure the expiry date is visible and in focus")


# ═══════════════════════════════════════════════════════════
# STEP B — YOLO: Detect expiry region
# ═══════════════════════════════════════════════════════════

elif st.session_state["step"] == 1:
    st.markdown(progress_html(1), unsafe_allow_html=True)
    st.markdown(step_badge(2, "Detecting Expiry Date Region (YOLOv8)"),
                unsafe_allow_html=True)

    img_pil = st.session_state["image"]
    img_cv2 = pil_to_cv2(img_pil)

    with st.spinner("🔍 YOLO scanning for expiry date region..."):
        time.sleep(0.4)
        regions = detector.detect(img_cv2)
        annotated = detector.draw_detections(img_cv2, regions)
        st.session_state["regions"] = regions

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original image**")
        st.image(img_pil, use_container_width=True)
    with col2:
        st.markdown("**Detected regions**")
        st.image(cv2_to_pil(annotated), use_container_width=True)

    n = len(regions)
    fallback = regions[0].get("fallback", False)

    if fallback:
        st.info("ℹ️ Model not trained yet — using full image for OCR (fallback mode)")
    else:
        st.success(f"✅ Found **{n}** expiry date region(s)")

    st.markdown(progress_html(2), unsafe_allow_html=True)
    st.markdown(step_badge(3, "Expiry Region Selected — Ready for OCR"),
                unsafe_allow_html=True)

    # Show best crop
    best = regions[0]
    st.session_state["selected_crop"] = best["crop"]

    crop_pil = cv2_to_pil(best["crop"])
    st.markdown("**Expiry region crop (will be passed to OCR):**")
    st.image(crop_pil, use_container_width=True)

    if st.button("▶  Read Expiry Date (OCR)", use_container_width=True):
        st.session_state["step"] = 2
        st.rerun()


# ═══════════════════════════════════════════════════════════
# STEP C+D — EasyOCR: Extract date text
# ═══════════════════════════════════════════════════════════

elif st.session_state["step"] == 2:
    st.markdown(progress_html(3), unsafe_allow_html=True)
    st.markdown(step_badge(4, "OCR — Extracting Expiry Date Text"),
                unsafe_allow_html=True)

    crop = st.session_state["selected_crop"]

    with st.spinner("🔠 EasyOCR reading expiry text..."):
        result = ocr_engine.find_expiry_date(crop)
        st.session_state["ocr_result"] = result

    # Show all OCR findings
    st.markdown('<div class="step-card">', unsafe_allow_html=True)
    st.markdown("**All text detected by OCR:**")
    for block in result.get("all_text", []):
        col1, col2 = st.columns([4,1])
        with col1: st.code(block["text"])
        with col2: st.caption(f"{block['confidence']:.0%}")
    st.markdown('</div>', unsafe_allow_html=True)

    if result["parsed_date"]:
        st.success(f"✅ Expiry date extracted: **{result['date_str']}** → `{result['parsed_date']}`")
    else:
        st.warning("⚠️ Could not extract a clear date. Try a clearer photo.")

    if st.button("▶  Compare With Today's Date", use_container_width=True):
        st.session_state["step"] = 3
        st.rerun()


# ═══════════════════════════════════════════════════════════
# STEP E — DateComparator: Check status
# ═══════════════════════════════════════════════════════════

elif st.session_state["step"] == 3:
    st.markdown(progress_html(4), unsafe_allow_html=True)
    st.markdown(step_badge(5, "Comparing Expiry Date with Today"),
                unsafe_allow_html=True)

    ocr_result   = st.session_state["ocr_result"]
    product_name = st.session_state["product_name"] or "This product"
    parsed_date  = ocr_result.get("parsed_date")

    with st.spinner("📅 Comparing dates..."):
        time.sleep(0.3)
        date_result = comparator.check(parsed_date, product_name)
        st.session_state["date_result"] = date_result

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown("**Today's date**")
        st.markdown(f"## {date_result.today.strftime('%d %b %Y')}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown("**Expiry date**")
        d = date_result.expiry_date
        color = date_result.color
        label = d.strftime('%d %b %Y') if d else "Not found"
        st.markdown(f"## <span style='color:{color}'>{label}</span>",
                    unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Computation log
    with st.expander("📋 Date comparison log"):
        st.code(f"""
Today       = {date_result.today}
Expiry      = {date_result.expiry_date}
Difference  = {date_result.days_diff} days
Status      = {date_result.status.value}
Message     = {date_result.message}
""")

    if st.button("▶  Show Final Result", use_container_width=True):
        st.session_state["step"] = 4
        st.rerun()


# ═══════════════════════════════════════════════════════════
# STEP F+G — Result display + Voice alert
# ═══════════════════════════════════════════════════════════

elif st.session_state["step"] == 4:
    st.markdown(progress_html(6), unsafe_allow_html=True)
    st.markdown(step_badge("F+G", "Result & Voice Alert"),
                unsafe_allow_html=True)

    result       = st.session_state["date_result"]
    product_name = st.session_state["product_name"] or "Product"
    ocr_result   = st.session_state["ocr_result"]
    language     = st.session_state["language"]

    # ── STEP F: Visual result ──────────────────────────────
    st.markdown(result_card_html(result), unsafe_allow_html=True)

    # Detail cards
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Product",      product_name)
        st.metric("Expiry Date",  str(result.expiry_date) or "Unknown")
    with col2:
        st.metric("Scanned On",   str(result.today))
        st.metric(result.days_label.split(" ")[0].title(),
                  result.days_label, delta=None)

    st.markdown(f"""
    <div class="step-card">
      <strong>OCR Raw Text:</strong>
      <code style="color:#2ecc71">{ocr_result.get('raw_text','')}</code><br>
      <strong>Parsed:</strong>
      <code style="color:#88c9a0">{ocr_result.get('date_str','')}</code>
    </div>
    """, unsafe_allow_html=True)

    # ── STEP G: Voice alert ────────────────────────────────
    st.divider()
    st.markdown("### 🔊 Step G — Voice Alert")

    voice_msg = voice_alert.get_message(
        status   = result.status.value,
        product  = product_name,
        days     = result.days_diff,
        language = language,
    )

    st.info(f"💬 {voice_msg}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔊 Speak Result", use_container_width=True):
            with st.spinner("Speaking..."):
                audio_path = voice_alert.speak_result(
                    status  = result.status.value,
                    message = voice_msg,
                    product = product_name,
                )
                if audio_path and Path(audio_path).exists():
                    audio_bytes = open(audio_path, "rb").read()
                    st.audio(audio_bytes, format="audio/mp3")
                st.success("Voice alert played!")

    with col2:
        lang_options = {
            "en": "🇬🇧 English",
            "hi": "🇮🇳 Hindi",
            "mr": "🇮🇳 Marathi",
        }
        st.caption(f"Language: {lang_options.get(language,'English')}")

    # Save to scan history
    history_entry = {
        "emoji"  : result.emoji,
        "product": product_name,
        "expiry" : str(result.expiry_date),
        "status" : result.status.value,
        "date"   : str(result.today),
    }
    if history_entry not in st.session_state["scan_history"]:
        st.session_state["scan_history"].append(history_entry)

    st.divider()
    if st.button("🔄 Scan Another Product", use_container_width=True):
        for key in ["step","image","regions","selected_crop",
                    "ocr_result","date_result"]:
            st.session_state[key] = None if key != "step" else 0
        st.rerun()


# ── Footer ────────────────────────────────────────────────

st.markdown("""
<div style="text-align:center; color:#2a4a35; font-size:0.78rem; margin-top:40px; padding:16px">
  Expiry Scanner · Works offline · No data leaves your device<br>
  Built with YOLOv8 · EasyOCR · Streamlit · pyttsx3
</div>
""", unsafe_allow_html=True)

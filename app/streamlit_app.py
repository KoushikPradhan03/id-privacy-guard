"""Web demo:  streamlit run app/streamlit_app.py"""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # lets the app run even without `pip install -e .`

from idguard.pipeline import DEFAULT_ANGLES  # noqa: E402
from idguard.service import redact_bytes  # noqa: E402

ENGINE = os.environ.get("IDGUARD_ENGINE", "rapidocr")
SAMPLES = {"Sample Aadhaar-style card": ROOT / "app" / "samples" / "sample_aadhaar.jpg",
           "Sample PAN-style card": ROOT / "app" / "samples" / "sample_pan.jpg"}

st.set_page_config(page_title="ID Privacy Guard", page_icon="🛡️", layout="wide")
st.title("🛡️ ID Privacy Guard")
st.caption("Masks Aadhaar, PAN, phone numbers and dates of birth in ID images and PDFs, "
           "and stamps the purpose on the copy so it is harder to misuse.")
st.warning("**Demo only - please upload sample or fake documents here.** "
           "For real documents, run the tool on your own computer (instructions on GitHub) "
           "so the file never leaves your device.")

with st.sidebar:
    st.header("Settings")
    purpose = st.text_input("Purpose watermark", value="SIM verification",
                            help="Printed across the whole copy. Leave empty for no watermark.")
    mask_qr = st.checkbox("Mask QR codes", value=True)
    mask_faces = st.checkbox("Mask face photos (experimental)", value=False)
    thorough = st.checkbox("Thorough mode for tilted photos (slower)", value=False)
    st.caption(f"OCR engine: {ENGINE}")

source = st.radio("Input", ["Use a sample card", "Upload a file"], horizontal=True)
data, name = None, None
if source == "Use a sample card":
    choice = st.selectbox("Sample", list(SAMPLES))
    data, name = SAMPLES[choice].read_bytes(), SAMPLES[choice].name
else:
    up = st.file_uploader("Image or PDF (max 10 MB, PDFs up to 5 pages)", type=["jpg", "jpeg", "png", "pdf"])
    if up:
        data, name = up.getvalue(), up.name

if st.button("Redact", type="primary", disabled=data is None):
    try:
        with st.spinner("Reading and masking..."):
            st.session_state["result"] = redact_bytes(
                data, name, purpose=purpose.strip() or None, engine=ENGINE,
                angles=DEFAULT_ANGLES if thorough else (0,), mask_qr=mask_qr, mask_faces=mask_faces)
            st.session_state["original"] = data if not name.lower().endswith(".pdf") else None
    except ValueError as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    except Exception as e:  # keep the demo alive and show something useful
        st.session_state.pop("result", None)
        st.error(f"Something went wrong while processing the file: {e}")

result = st.session_state.get("result")
if result:
    summary = result.report.summary()
    if summary:
        st.success("Masked: " + ", ".join(f"{n} x {f}" for f, n in summary.items()))
    else:
        st.warning("Nothing sensitive was detected. Check the file yourself before sharing it. "
                   "Try Thorough mode if the photo is tilted.")
    if mask_faces and not result.report.faces:
        st.info("No face was masked. Face detection is experimental and may be unavailable "
                "in this OpenCV version, or no face was found.")
    left, right = st.columns(2)
    if st.session_state.get("original"):
        left.subheader("Before")
        left.image(st.session_state["original"])
    right.subheader("After")
    right.image(result.preview_png)
    st.download_button("Download redacted file", result.data, file_name=result.filename, mime=result.mime)
    st.caption("Nothing is stored on the server: the file is processed in memory and discarded.")

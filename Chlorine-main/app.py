import streamlit as st
import cv2
import numpy as np
import joblib
import tempfile
import os

from feature_extractor import extract_features, is_blurry

# ===============================
# LOAD MODEL (ONLY ONCE)
# ===============================
model = joblib.load("ppm_model.pkl")

# ===============================
# LABEL MAPPING
# ===============================
def get_display_values(ppm):

    if ppm < 0.5:
        return 0.0, "0–0.5 ppm (Safe)"

    elif ppm < 1:
        return 0.5, "0.5–1 ppm"

    elif ppm < 1.5:
        return 1.0, "1–1.5 ppm"

    elif ppm < 2:
        return 1.5, "1.5–2 ppm"

    elif ppm < 2.5:
        return 2.0, "2–2.5 ppm"

    elif ppm < 3:
        return 2.5, "2.5–3 ppm"

    elif ppm < 3.5:
        return 3.0, "3–3.5 ppm"

    elif ppm < 4:
        return 3.5, "3.5–4 ppm"

    else:
        return 4.0, "Above 4 ppm (Over Chlorinated)"


# ===============================
# UI
# ===============================
st.set_page_config(page_title="Universal Chlorine Detector",layout="wide")

st.title("💧 Universal Chlorine Detection System")
st.write("Upload any container image (tube / bottle / cup)")

uploaded = st.file_uploader("Upload Chlorine Image",type=["jpg","png","jpeg"])

# ===============================
# PROCESS
# ===============================
if uploaded:

    # save temp image
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded.read())
    tfile.close()
    img_path = tfile.name

    img = cv2.imread(img_path)

    col1,col2 = st.columns(2)

    with col1:
        st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),
                 caption="Uploaded Image",
                 use_container_width=True)

    # ===============================
    # QUALITY CHECK
    # ===============================
    blur_status, blur_score = is_blurry(img)

    if blur_status == "very_blurry":
        st.warning(f"⚠️ Image is very blurry (score={blur_score:.1f}) - prediction may be inaccurate")
    elif blur_status == "slightly_blurry":
        st.info(f"ℹ️ Slight blur detected (score={blur_score:.1f})")
    else:
        st.success(f"✅ Good image quality (score={blur_score:.1f})")

    # ===============================
    # FEATURE EXTRACTION
    # ===============================
    features = extract_features(img_path)

    if features is None:
        st.error("❌ Liquid not detected properly.")
        st.stop()

    # ===============================
    # PREDICTION
    # ===============================
    ppm = float(model.predict([features])[0])

    display_ppm, label = get_display_values(ppm)

    # ===============================
    # DISPLAY RESULT
    # ===============================
    with col2:

        st.success("✅ Prediction Complete")

        st.metric("Chlorine ppm", display_ppm)
        st.metric("Label Range", label)

        # SAFETY MESSAGE
        if ppm < 0.5:
            st.info("Water may be under-chlorinated.")
        elif ppm > 4:
            st.error("Over chlorinated water detected.")
        else:
            st.success("Chlorine level within usable range.")

    #os.unlink(img_path)
    try:
        os.remove(img_path)
    except PermissionError:
        pass

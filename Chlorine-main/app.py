import streamlit as st
import cv2
import tempfile
import os

from pipeline import predict_from_image_path
from feature_extractor import is_blurry

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Universal Chlorine Detector",
    layout="wide"
)

# ===============================
# UI
# ===============================
st.title("💧 Universal Chlorine Detection System")
st.write("Upload any container image (tube / bottle / cup)")

uploaded = st.file_uploader(
    "Upload Chlorine Image",
    type=["jpg", "jpeg", "png"]
)

# ===============================
# PROCESS
# ===============================
if uploaded:

    # Save uploaded image temporarily (EXACT same as API)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded.read())
        img_path = tmp.name

    try:
        img = cv2.imread(img_path)

        if img is None:
            st.error("❌ Invalid image file.")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                caption="Uploaded Image",
                use_container_width=True
            )

        # ===============================
        # QUALITY CHECK (UI only)
        # ===============================
        blur_status, blur_score = is_blurry(img)

        if blur_status == "very_blurry":
            st.warning(f"⚠️ Image is very blurry (score={blur_score:.1f})")
        elif blur_status == "slightly_blurry":
            st.info(f"ℹ️ Slight blur detected (score={blur_score:.1f})")
        else:
            st.success(f"✅ Good image quality (score={blur_score:.1f})")

        # ===============================
        # PREDICTION (SINGLE SOURCE)
        # ===============================
        result = predict_from_image_path(img_path)

        # ===============================
        # DISPLAY RESULT
        # ===============================
        with col2:
            st.success("✅ Prediction Complete")

            st.metric("Chlorine ppm", result["ppm_display"])
            st.metric("Label Range", result["label"])

            ppm = result["ppm_raw"]

            if ppm < 0.5:
                st.info("Water may be under-chlorinated.")
            elif ppm > 4:
                st.error("Over chlorinated water detected.")
            else:
                st.success("Chlorine level within usable range.")

    except Exception as e:
        st.error(f"❌ Prediction failed: {str(e)}")

    finally:
        # Cleanup temp file
        try:
            os.remove(img_path)
        except Exception:
            pass

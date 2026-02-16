import cv2
import joblib
from feature_extractor import extract_features, is_blurry

model = joblib.load("ppm_model.pkl")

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

def predict_from_image_path(img_path):
    # 🔒 EXACT same logic as Streamlit
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Invalid image")

    blur_status, blur_score = is_blurry(img)

    features = extract_features(img_path)
    if features is None:
        raise ValueError("Liquid not detected")

    ppm = float(model.predict([features])[0])
    display_ppm, label = get_display_values(ppm)

    return {
        "ppm": round(ppm, 2),
        "ppm_display": display_ppm,
        "label": label,
        "blur_status": blur_status,
        "blur_score": round(float(blur_score), 2),
    }

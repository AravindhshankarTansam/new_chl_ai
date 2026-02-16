import os
from feature_extractor import extract_features
from ppm_model import predict_ppm

# ===============================
# CONFIG
# ===============================
INPUT_FOLDER = r"E:\cd_img_folder\light"

# ===============================
# PROCESS SINGLE IMAGE
# ===============================
def process_image(path):

    feat = extract_features(path)

    if feat is None:
        print(f"❌ Skipped (bad liquid detection): {os.path.basename(path)}")
        return

    ppm = predict_ppm(feat)

    print(f"{os.path.basename(path)} → {ppm} ppm")

# ===============================
# RUN FOLDER
# ===============================
for file in os.listdir(INPUT_FOLDER):

    if file.lower().endswith((".jpg",".png",".jpeg")):
        process_image(os.path.join(INPUT_FOLDER,file))

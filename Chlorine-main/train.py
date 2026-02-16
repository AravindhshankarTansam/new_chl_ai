import os
import numpy as np
import joblib
from lightgbm import LGBMRegressor
from feature_extractor import extract_features

DATASET = r"E:\chln_new_clean"

label_map = {
"0_to_0.5_PPM":0.25,
"0.5_to_1_PPM":0.75,
"1_to_1.5_PPM":1.25,
"1.5_to_2_PPM":1.75,
"2_to_2.5_PPM":2.25,
"2.5_to_3_PPM":2.75,
"3_to_3.5_PPM":3.25,
"3.5_to_4_PPM":3.75,
"above_4":4.5
}

X=[]
y=[]
counts={}

for folder,label in label_map.items():

    path=os.path.join(DATASET,folder)
    files=os.listdir(path)

    counts[folder]=len(files)

    for file in files:
        if file.lower().endswith((".jpg",".png",".jpeg")):

            feat=extract_features(os.path.join(path,file))

            if feat is not None:
                X.append(feat)
                y.append(label)

X=np.array(X)
y=np.array(y)

# ===============================
# SAMPLE WEIGHT FOR IMBALANCE
# ===============================
weights=[]

for val in y:
    for k,v in label_map.items():
        if v==val:
            weights.append(1/counts[k])

weights=np.array(weights)

# ===============================
# TRAIN MODEL
# ===============================
model=LGBMRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=6
)

model.fit(X,y,sample_weight=weights)

joblib.dump(model,"ppm_model.pkl")

print("✅ TRAINING COMPLETE")

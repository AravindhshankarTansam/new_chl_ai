import joblib
import numpy as np

model=joblib.load("ppm_model.pkl")

def predict_ppm(features):

    pred=model.predict(np.array(features).reshape(1,-1))[0]

    if pred<0:
        pred=0

    if pred>5:
        pred=5

    return round(pred,2)

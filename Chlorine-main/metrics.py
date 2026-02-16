import os
import numpy as np
import joblib
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from feature_extractor import extract_features

warnings.filterwarnings('ignore')  # Suppress JPEG warnings

print("🔄 Loading model...")
model = joblib.load("ppm_model.pkl")
print("✅ Model loaded successfully!\n")

TEST_DATASET = r"E:\chln_new_clean"

label_map = {
    "0_to_0.5_PPM": 0.25,
    "0.5_to_1_PPM": 0.75,
    "1_to_1.5_PPM": 1.25,
    "1.5_to_2_PPM": 1.75,
    "2_to_2.5_PPM": 2.25,
    "2.5_to_3_PPM": 2.75,
    "3_to_3.5_PPM": 3.25,
    "3.5_to_4_PPM": 3.75,
    "above_4": 4.5
}

# ===============================
# LOAD TEST DATA
# ===============================
print("🔄 Loading test data...")
X_test = []
y_test = []
class_indices = []
total_processed = 0
total_skipped = 0

for folder, label in label_map.items():
    path = os.path.join(TEST_DATASET, folder)

    if not os.path.exists(path):
        print(f"⚠️ Folder not found: {folder}")
        continue

    files = os.listdir(path)
    print(f"   Processing {folder}: {len(files)} files...")

    for file in files:
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            try:
                feat = extract_features(os.path.join(path, file))

                if feat is not None:
                    X_test.append(feat)
                    y_test.append(label)
                    class_indices.append(folder)
                    total_processed += 1
                else:
                    total_skipped += 1
            except Exception as e:
                print(f"      ⚠️ Error in {file}: {str(e)}")
                total_skipped += 1
                continue

print(f"\n✅ Data loaded: {total_processed} images processed, {total_skipped} skipped\n")

if total_processed == 0:
    print("❌ ERROR: No images were processed!")
    exit()

X_test = np.array(X_test)
y_test = np.array(y_test)
class_indices = np.array(class_indices)

print(f"📊 Test set shape: X={X_test.shape}, y={y_test.shape}\n")

# ===============================
# PREDICTIONS
# ===============================
print("🔄 Making predictions...")
y_pred = model.predict(X_test)
print("✅ Predictions complete!\n")

# ===============================
# OVERALL METRICS
# ===============================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("=" * 50)
print("OVERALL METRICS")
print("=" * 50)
print(f"MAE:  {mae:.4f} PPM")
print(f"RMSE: {rmse:.4f} PPM")
print(f"R²:   {r2:.4f}")
print(f"MAPE: {mape:.2f}%")
print()

# ===============================
# PER-CLASS METRICS
# ===============================
print("=" * 50)
print("PER-CLASS METRICS")
print("=" * 50)

for folder, label in label_map.items():
    mask = class_indices == folder

    if mask.sum() > 0:
        class_mae = mean_absolute_error(y_test[mask], y_pred[mask])
        class_rmse = np.sqrt(mean_squared_error(y_test[mask], y_pred[mask]))

        print(f"\n{folder}:")
        print(f"  Samples: {mask.sum()}")
        print(f"  MAE:     {class_mae:.4f} PPM")
        print(f"  RMSE:    {class_rmse:.4f} PPM")

# ===============================
# ERROR DISTRIBUTION
# ===============================
errors = np.abs(y_test - y_pred)

print("\n" + "=" * 50)
print("ERROR DISTRIBUTION")
print("=" * 50)
print(f"Min error:    {errors.min():.4f} PPM")
print(f"Max error:    {errors.max():.4f} PPM")
print(f"Median error: {np.median(errors):.4f} PPM")
print(f"90th percentile: {np.percentile(errors, 90):.4f} PPM")
print(f"95th percentile: {np.percentile(errors, 95):.4f} PPM")

# ===============================
# WORST PREDICTIONS
# ===============================
worst_indices = np.argsort(errors)[-10:]

print("\n" + "=" * 50)
print("TOP 10 WORST PREDICTIONS")
print("=" * 50)
for idx in reversed(worst_indices):
    print(f"True: {y_test[idx]:.2f} | Pred: {y_pred[idx]:.2f} | Error: {errors[idx]:.4f} | Class: {class_indices[idx]}")

print("\n✅ EVALUATION COMPLETE")
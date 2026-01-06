import pandas as pd
import numpy as np
import os
import cv2
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# ================= CONFIGURATION =================
IMG_DIR = "satellite_images"
IMG_SIZE = 224
BATCH_SIZE = 16

NUM_COLS = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
    'floors', 'view', 'condition', 'grade', 'yr_built', 'cluster_id'
]

# ================= 1. LOAD & FILTER DATA (CRITICAL FIX) =================
print("Loading Data...")
df = pd.read_csv("train_processed.csv")

# Drop CSV rows with missing values
df = df.dropna(subset=NUM_COLS + ['price'])

# Filter: Keep ONLY rows where the image actually exists
print("Filtering for valid images...")
valid_indices = []
for idx, row in df.iterrows():
    img_path = f"{IMG_DIR}/{int(row['id'])}.jpg"
    if os.path.exists(img_path):
        valid_indices.append(idx)

df = df.loc[valid_indices].reset_index(drop=True)
print(f"Final Dataset Size: {len(df)} samples")

# ================= 2. PREPARE IMAGE DATA =================
print("Loading Images into Memory...")
X_img = []
# Pre-load all images (Ensure you have RAM for this, otherwise use a generator)
for idx, row in df.iterrows():
    img_path = f"{IMG_DIR}/{int(row['id'])}.jpg"
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img.astype("float32"))
    X_img.append(img)

X_img = np.array(X_img)
X_tab = df[NUM_COLS].values
y = df['price'].values

# ================= 3. SPLIT DATA (COMMON SPLIT) =================
# We use the same random_state to ensure both models see the exact same validation set
X_img_train, X_img_val, X_tab_train, X_tab_val, y_train, y_val = train_test_split(
    X_img, X_tab, y, test_size=0.2, random_state=42
)

# ================= 4. BASELINE: RANDOM FOREST =================
print("\n--- Evaluating Tabular Only (Random Forest) ---")

# RF does not need scaling, so we use X_tab_train directly
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_tab_train, y_train)
y_pred_tab = rf.predict(X_tab_val)

rmse_tab = np.sqrt(mean_squared_error(y_val, y_pred_tab))
r2_tab = r2_score(y_val, y_pred_tab)

print(f"Tabular RMSE: {rmse_tab:,.2f}")
print(f"Tabular R²:   {r2_tab:.4f}")

# ================= 5. HYBRID MODEL =================
print("\n--- Evaluating Hybrid Model (Images + Tabular) ---")

# Scale features properly (Fit on Train, Transform Validation)
scaler = StandardScaler()
X_tab_train_scaled = scaler.fit_transform(X_tab_train)
X_tab_val_scaled = scaler.transform(X_tab_val) # <--- NO DATA LEAKAGE

# Load your pre-trained model
# NOTE: Ideally, this model should have been trained on the SAME split (random_state=42).
model = load_model("final_model.h5", compile=False)

y_pred_hybrid = model.predict(
    [X_img_val, X_tab_val_scaled], # Pass the Scaled Tabular Data
    batch_size=BATCH_SIZE
).flatten()

rmse_hybrid = np.sqrt(mean_squared_error(y_val, y_pred_hybrid))
r2_hybrid = r2_score(y_val, y_pred_hybrid)

print(f"Hybrid RMSE:  {rmse_hybrid:,.2f}")
print(f"Hybrid R²:    {r2_hybrid:.4f}")

# ================= FINAL SUMMARY =================
print("\n=== FINAL COMPARISON ===")
print(f"RMSE Improvement: ${rmse_tab - rmse_hybrid:,.2f}")
print(f"R² Improvement:   {r2_hybrid - r2_tab:.4f}")
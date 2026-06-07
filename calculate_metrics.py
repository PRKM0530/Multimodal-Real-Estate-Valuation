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

IMG_DIR = "satellite_images"
IMG_SIZE = 224
BATCH_SIZE = 16

NUM_COLS = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
    'floors', 'view', 'condition', 'grade', 'yr_built', 'cluster_id'
]

print("Loading data...")
df = pd.read_csv("train_processed.csv")
df = df.dropna(subset=NUM_COLS + ['price'])

print("Filtering for valid images...")
valid_indices = []
for idx, row in df.iterrows():
    img_path = f"{IMG_DIR}/{int(row['id'])}.jpg"
    if os.path.exists(img_path):
        valid_indices.append(idx)

df = df.loc[valid_indices].reset_index(drop=True)
print(f"Dataset size after filtering: {len(df)} samples")

print("Loading images into memory...")
X_img = []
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

# Using the same split parameters as model_training.ipynb so both models
# are evaluated on the exact same validation set.
X_img_train, X_img_val, X_tab_train, X_tab_val, y_train, y_val = train_test_split(
    X_img, X_tab, y, test_size=0.15, random_state=42
)

print("\nEvaluating tabular-only baseline (Random Forest)...")

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_tab_train, y_train)
y_pred_tab = rf.predict(X_tab_val)

rmse_tab = np.sqrt(mean_squared_error(y_val, y_pred_tab))
r2_tab = r2_score(y_val, y_pred_tab)

print(f"Tabular RMSE: {rmse_tab:,.2f}")
print(f"Tabular R2:   {r2_tab:.4f}")

print("\nEvaluating hybrid model (images + tabular)...")

scaler = StandardScaler()
X_tab_train_scaled = scaler.fit_transform(X_tab_train)
X_tab_val_scaled = scaler.transform(X_tab_val)

model = load_model("final_model.h5", compile=False)

y_pred_hybrid = model.predict(
    [X_img_val, X_tab_val_scaled],
    batch_size=BATCH_SIZE
).flatten()

rmse_hybrid = np.sqrt(mean_squared_error(y_val, y_pred_hybrid))
r2_hybrid = r2_score(y_val, y_pred_hybrid)

print(f"Hybrid RMSE: {rmse_hybrid:,.2f}")
print(f"Hybrid R2:   {r2_hybrid:.4f}")

print("\nFinal comparison")
print(f"RMSE improvement: ${rmse_tab - rmse_hybrid:,.2f}")
print(f"R2 improvement:   {r2_hybrid - r2_tab:.4f}")

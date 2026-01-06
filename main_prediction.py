import pandas as pd
import numpy as np
import os
import cv2
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# ================= 1. CONFIGURATION =================
IMG_DIR = "satellite_images"
IMG_SIZE = 224 
BATCH_SIZE = 16
NUM_COLS = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
            'view', 'condition', 'grade', 'yr_built', 'cluster_id']

# ================= 2. PREPARE DATA =================
print("1. Loading Data...")

# A. Load TRAIN data just to learn the Scaling
df_train = pd.read_csv("train_processed.csv")
scaler = StandardScaler()
scaler.fit(df_train[NUM_COLS].values) 

# B. Load TEST data
df_test = pd.read_csv("test_processed.csv")
print(f"   Found {len(df_test)} test samples.")

# ================= 3. LOAD IMAGES & NUMBERS =================
print("2. Processing Test Images...")

X_img_test = []
X_tab_test = []
ids = []

missing_count = 0

for idx, row in df_test.iterrows():
    img_path = f"{IMG_DIR}/{str(int(row['id']))}.jpg"
    
    if os.path.exists(img_path):
        try:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) 
            img = preprocess_input(img.astype('float32'))
            
            X_img_test.append(img)
            X_tab_test.append(row[NUM_COLS].values)
            ids.append(row['id'])
        except:
            missing_count += 1
    else:
        missing_count += 1

X_img_test = np.array(X_img_test)
X_tab_test = np.array(X_tab_test)

# Scale using training logic
X_tab_test = scaler.transform(X_tab_test)

print(f"   Images Loaded: {len(X_img_test)}")

# ================= 4. PREDICT =================
print("3. Loading Your Fine-Tuned Model...")

# === THE FIX IS HERE ===
model = load_model("final_model.h5", compile=False)

print("4. Generating Predictions...")
predictions = model.predict([X_img_test, X_tab_test], batch_size=BATCH_SIZE)

# ================= 5. SAVE SUBMISSION =================
submission = pd.DataFrame({
    'id': ids,
    'predicted_price': predictions.flatten()
})

submission['predicted_price'] = submission['predicted_price'].apply(lambda x: max(x, 0))

submission.to_csv("24114069_final.csv", index=False)
print("✅ SUCCESS! Predictions saved to '24114069_final.csv'")
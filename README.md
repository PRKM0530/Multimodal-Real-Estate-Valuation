# Satellite Imagery-Based Property Valuation

## Project Overview
This project predicts real estate property prices using a **multimodal deep learning approach**. Unlike traditional valuation models that rely only on structured numerical attributes (such as location, bedrooms, square footage, etc), this system integrates **satellite imagery** to capture neighborhood-level visual information such as green cover, road density, and surrounding infrastructure.

By combining tabular housing data with visual features extracted from satellite images, the model achieves **improved prediction accuracy** and **better interpretability**.

---

## Dataset

### Tabular Data
- **Source files:** `train(1).xlsx`, `test2.xlsx`
- **Processed files:** `train_processed.csv`, `test_processed.csv`
- **Key features:**
  - sqft_living, sqft_lot, floors
  - grade, view
  - year built, condition
  - bedrooms, bathrooms
  - geospatial cluster identifiers
- **Target variable:** `price` (available only in training data)

### Satellite Imagery
- Satellite images are downloaded programmatically using latitude and longitude
- **Mapbox Static Images API** is used
- One satellite image per property
- Images are stored in the `satellite_images/` directory

---

## Model Approach

The system uses a **late-fusion multimodal architecture**.

### Visual Branch
- ResNet50 convolutional neural network pretrained on ImageNet
- Fine-tuned to extract environmental and neighborhood-level features from satellite images

### Tabular Branch
- Fully connected neural network processing structured housing attributes using Multi Layer Perceptron (MLP)

### Fusion
- Visual and tabular feature embeddings are concatenated
- Final dense layers output the predicted property price

---

## Model Explainability
Grad-CAM is applied to the CNN to visualize which regions of satellite images influence the model’s predictions. The heatmaps highlight meaningful environmental cues such as green spaces, road proximity, and open areas, improving model transparency and trustworthiness.

---

## Results

### Model Performance Comparison
- **Tabular-only baseline (Random Forest):**
  RMSE = **$180,855**, R² = **0.739**
- **Multimodal hybrid model (Tabular + Satellite Images):**
  RMSE = **$158,574**, R² = **0.799**

Incorporating satellite imagery reduces prediction error by approximately **12%** and improves the model’s ability to capture neighborhood-level effects, demonstrating the value of visual environmental context in real estate valuation.

---

## Repository Structure

```
Multimodal-Real-Estate-Valuation/
├── data_fetcher.py              # Downloads satellite images using Mapbox API
├── preprocessing.ipynb          # Data cleaning and feature engineering
├── model_training.ipynb         # Multimodal model training
├── main_prediction.py           # Generates predictions on test data
├── calculate_metrics.py         # Compares tabular vs multimodal performance
├── generate_gradcam.py          # generates the grad-cam image 
├── train_processed.csv          # created by executing the preprocessing.ipynb
├── test_processed.csv           # created by executing the preprocessing.ipynb
├── final_model.h5               # Trained hybrid model, created by executing the model_training.ipynb
├── 24114069_final.csv           # Final prediction output, created by executing the main_training.py
├── satellite_images/            # Downloaded satellite imagery, created by executing the data_fetcher.py
├── 24114069_report.pdf
├── requirements.txt
└── README.md
```
---

## How to Run

### 1. Install Dependencies

```
pip install -r requirements.txt
```

### 2. Download Satellite Images

```
python data_fetcher.py
```

### 3. Preprocess Data

Open and run:

preprocessing.ipynb

### 4. Train the Model

Open and run:

model_training.ipynb

### 5. Generate Predictions

```
python main_prediction.py
```

The final predictions will be saved as **`24114069_final.csv`**.

---

## Requirements

* TensorFlow
* Pandas
* NumPy
* OpenCV
* Scikit-learn
* Matplotlib
* Seaborn
* Requests
* tqdm

---

## Summary

This project demonstrates how **multimodal learning** combining structured housing attributes with satellite imagery can significantly improve real estate price prediction. By incorporating neighborhood-level visual context and ensuring explainability through Grad-CAM, the system provides an accurate, interpretable, and real-world-ready valuation framework.

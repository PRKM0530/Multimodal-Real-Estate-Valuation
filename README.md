# Satellite Imagery-Based Property Valuation

## Overview

This project predicts real estate property prices using a multimodal deep learning approach. Traditional valuation models rely entirely on structured numerical attributes such as bedroom count, square footage, and location coordinates. This system adds satellite imagery to the mix, capturing neighborhood-level visual context, things like green cover, road density, and surrounding infrastructure, that structured data cannot represent.

Combining tabular housing data with visual features extracted via a fine-tuned convolutional neural network yields both improved accuracy and more interpretable predictions.

---

## Dataset

**Tabular data**

- Source files: `train(1).xlsx`, `test2.xlsx`
- Processed files: `train_processed.csv`, `test_processed.csv`
- Features used: sqft_living, sqft_lot, floors, grade, view, year built, condition, bedrooms, bathrooms, geospatial cluster identifier
- Target variable: `price` (training set only)

**Satellite imagery**

Images are fetched programmatically using the Mapbox Static Images API, based on each property's latitude and longitude. One image per property is stored in the `satellite_images/` directory.

---

## Model Architecture

The system uses a late-fusion multimodal architecture with two parallel branches.

**Visual branch** - A ResNet50 network pretrained on ImageNet, with the top layers fine-tuned on the real estate dataset. It extracts a 2048-dimensional embedding representing neighborhood-level visual features from each 224×224 satellite image.

**Tabular branch** - A fully connected Multi-Layer Perceptron that processes the 10 scaled numerical housing attributes and outputs a 128-dimensional representation.

**Fusion** - The two embeddings are concatenated and passed through additional dense layers to produce the final price prediction.

This design lets each modality learn independently before being combined, so neither branch dominates the other during training.

---

## Model Explainability

Grad-CAM is applied to the CNN's final convolutional layer to produce heatmaps showing which regions of a satellite image most influenced the model's prediction. Warmer colors indicate higher importance. The visualizations consistently highlight features like green spaces, road connectivity, and open surroundings - which aligns with real-world intuition about what makes neighborhoods more or less desirable.

---

## Results

| Model | RMSE | R² |
|---|---|---|
| Tabular only (Random Forest) | $180,855 | 0.739 |
| Hybrid (Tabular + Satellite Images) | $158,574 | 0.799 |

Adding satellite imagery reduces prediction error by roughly 12% and improves R² by 0.06, demonstrating that visual neighborhood context carries meaningful signal beyond what structured features capture.

---

## Repository Structure

```
Multimodal-Property-Valuation/
├── data_fetcher.py          # Downloads satellite images via Mapbox API
├── preprocessing.ipynb      # Data cleaning and feature engineering
├── model_training.ipynb     # Model architecture and training
├── main_prediction.py       # Generates predictions on the test set
├── calculate_metrics.py     # Compares tabular baseline vs hybrid model
├── generate_gradcam.py      # Produces Grad-CAM visualizations
├── 24114069_report.pdf
├── requirements.txt
└── README.md
```

Files generated at runtime (excluded from version control):

```
train_processed.csv          # Output of preprocessing.ipynb
test_processed.csv           # Output of preprocessing.ipynb
final_model.h5               # Output of model_training.ipynb
satellite_images/            # Output of data_fetcher.py
24114069_final.csv           # Output of main_prediction.py
```

---

## How to Run

**1. Install dependencies**

```
pip install -r requirements.txt
```

**2. Download satellite images**

Add your Mapbox access token to `data_fetcher.py`, then run:

```
python data_fetcher.py
```

**3. Preprocess data**

Open and run `preprocessing.ipynb`. This generates `train_processed.csv` and `test_processed.csv`.

**4. Train the model**

Open and run `model_training.ipynb`. This saves `final_model.h5`.

**5. Generate predictions**

```
python main_prediction.py
```

Predictions are saved to `24114069_final.csv`.

---

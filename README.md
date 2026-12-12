# 🌱 खेत Kshetrapal — Soil & Crop Fertilizer Advisor

A bilingual (English & Hindi) AI field advisor that recommends stage-wise fertilizer plans using a Random Forest classifier (`soil_model.pkl`), native Hinglish/Hindi soil description parsing, acreage dosage estimation, and voice guidance.

## Files Included
- **`main.py` & `index.html`**: FastAPI backend and interactive dark-mode farmer dashboard.
- **`soil_model.pkl`**: Trained scikit-learn Random Forest model with dataset nutrient baselines.
- **`dataset.csv` & `cleaned_dataset.csv`**: Raw and cleaned agricultural datasets.
- **`model.ipynb`**: Data preparation and Random Forest model training notebook.
- **`test.py`**: Automated test suite verifying 155 soil-crop combinations, adversarial inputs, TTS audio, and concurrency.

## Run Locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
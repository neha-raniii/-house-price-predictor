# 🏠 California House Price Predictor

A machine learning web app that predicts median house prices in California districts using a Random Forest Regressor, served through a Flask web interface.

## Overview

This project trains a regression model on the California Housing dataset (20,000+ records) and exposes it through a simple, clean web form where a user can enter district features (location, income, room counts, etc.) and get an instant price prediction.

## Model Performance

- **Algorithm:** Random Forest Regressor (200 trees, max depth 15)
- **Dataset size:** 20,433 rows (after cleaning)
- **R² Score:** 0.82
- **Mean Absolute Error:** ~$32,478

## Tech Stack

- **Language:** Python
- **ML/Data:** Pandas, NumPy, Scikit-learn
- **Backend:** Flask
- **Frontend:** HTML, CSS

## Features

- End-to-end ML pipeline: data cleaning → feature engineering (one-hot encoding) → scaling → model training → evaluation
- Interactive web form for real-time predictions
- Clean, responsive UI

## Project Structure

```
house-price-predictor/
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── housing.csv             # Dataset
├── model.pkl               # Trained model (generated)
├── scaler.pkl               # Feature scaler (generated)
├── columns.pkl              # Column order (generated)
├── templates/
│   └── index.html          # Web form
├── static/
│   └── style.css           # Styling
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Clone the repo:
   ```
   git clone https://github.com/neha-raniii/house-price-predictor.git
   cd house-price-predictor
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Train the model (this generates model.pkl, scaler.pkl, columns.pkl):
   ```
   python train_model.py
   ```

4. Run the app:
   ```
   python app.py
   ```

5. Open `http://127.0.0.1:5000` in your browser.

## Dataset

California Housing Prices dataset — contains median house values for California districts along with features like location, housing age, room counts, population, and median income.

## Future Improvements

- Deploy on Render/Railway for a live demo link
- Add model comparison (Linear Regression vs Random Forest vs XGBoost)
- Add input validation and better error handling
- Add data visualization dashboard for EDA insights

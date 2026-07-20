# Credit Card Fraud Detection - ML Project

A complete machine learning pipeline for detecting fraudulent credit card transactions using Python, scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-red)

## Project Structure

```
fraud_detection_project/
├── data/                          # Dataset storage
│   └── transactions.csv            # Generated synthetic dataset
├── models/                         # Saved ML models
│   ├── best_model.pkl             # Best trained model
│   ├── scaler.pkl                 # Feature scaler
│   ├── results.json               # Training results
│   └── features.json              # Feature list
├── notebooks/                      # Jupyter notebooks
│   └── fraud_detection.ipynb      # Complete analysis notebook
├── src/                           # Source code
│   ├── data_generator.py          # Synthetic data generation
│   ├── train_model.py             # Model training pipeline
│   └── predict.py                 # Real-time prediction
├── reports/                        # Evaluation reports & plots
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── app.py                          # Streamlit dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Features

- **Synthetic Data Generation**: Creates realistic credit card transaction data with fraud patterns
- **3 ML Models**: Logistic Regression, Random Forest, Gradient Boosting
- **16 Engineered Features**: Amount ratios, velocity, time-based features, distance, etc.
- **Model Comparison**: Automated training and evaluation of multiple algorithms
- **Real-time Prediction**: Single transaction or batch CSV prediction
- **Interactive Dashboard**: Streamlit web app for visualization and prediction
- **Comprehensive Reports**: ROC curves, confusion matrices, feature importance

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python src/data_generator.py --n_samples 50000 --fraud_rate 0.02 --output data/transactions.csv
```

### 3. Train Models

```bash
python src/train_model.py --data data/transactions.csv --output models/ --reports reports/
```

### 4. Make Predictions

**Single Transaction:**
```bash
python src/predict.py --model models/best_model.pkl --scaler models/scaler.pkl     --amount 500 --time 3 --merchant_risk 0.8 --age 25 --account_age 10     --avg_amount 50 --tx_24h 8 --tx_7d 30 --distance 500 --international 1 --card_present 0
```

**Interactive Mode:**
```bash
python src/predict.py --model models/best_model.pkl --scaler models/scaler.pkl --interactive
```

**Batch Prediction:**
```bash
python src/predict.py --model models/best_model.pkl --scaler models/scaler.pkl     --batch data/new_transactions.csv --output predictions.csv
```

### 5. Launch Dashboard

```bash
streamlit run app.py
```

## Dataset

The project uses **synthetic data** generated with realistic fraud patterns:

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount in dollars |
| `time_of_day` | Hour of transaction (0-24) |
| `merchant_risk_score` | Risk score of merchant (0-1) |
| `customer_age` | Age of customer |
| `account_age_days` | Days since account creation |
| `avg_transaction_amount` | Customer's average transaction |
| `transaction_count_24h` | Transactions in last 24 hours |
| `transaction_count_7d` | Transactions in last 7 days |
| `distance_from_home` | Distance from home (km) |
| `is_international` | International transaction flag |
| `card_present` | Card physically present flag |
| `amount_ratio` | amount / avg_transaction_amount |
| `is_night_transaction` | Transaction between 12am-6am |
| `velocity_ratio` | Transaction velocity indicator |
| `amount_deviation` | Absolute deviation from average |

**Fraud Patterns:**
- Higher transaction amounts
- Night-time transactions (12am-6am)
- High-risk merchants
- New accounts (< 100 days)
- High transaction velocity
- Large distance from home
- International transactions
- Card-not-present (online)

## Model Performance

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | ~90% | ~26% | ~96% |
| Random Forest | ~99% | ~70% | ~99% |
| **Gradient Boosting** | **~99%** | **~99%** | **~100%** |

*Note: Exact values depend on random seed and data generation.*

## API Usage

### Python API

```python
from src.predict import FraudPredictor

# Load model
predictor = FraudPredictor("models/best_model.pkl", "models/scaler.pkl")

# Predict single transaction
transaction = {
    'amount': 1000,
    'time_of_day': 3,
    'merchant_risk_score': 0.9,
    'customer_age': 25,
    'account_age_days': 15,
    'avg_transaction_amount': 50,
    'transaction_count_24h': 10,
    'transaction_count_7d': 40,
    'distance_from_home': 500,
    'is_international': 1,
    'card_present': 0,
    'day_of_week': 5
}

result = predictor.predict_single(transaction)
print(f"Prediction: {result['prediction']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

## Jupyter Notebook

Open `notebooks/fraud_detection.ipynb` for:
- Step-by-step data exploration
- Feature engineering visualization
- Model training and comparison
- Interactive prediction examples
- Custom analysis and experimentation

## Dashboard Features

The Streamlit dashboard includes:
- **Home**: Project overview and statistics
- **Model Performance**: Comparison charts, confusion matrix, feature importance
- **Single Prediction**: Real-time fraud detection with risk levels
- **Batch Prediction**: Upload CSV, get instant results with download option

## Risk Levels

| Probability | Level | Action |
|-------------|-------|--------|
| 0-20% | SAFE | Approve transaction |
| 20-50% | LOW RISK | Monitor |
| 50-80% | MEDIUM RISK | Manual review |
| 80-100% | HIGH RISK | Block transaction |

## Real-World Applications

This project simulates production fraud detection systems used by:
- Banks and financial institutions
- Payment gateways (Stripe, PayPal)
- E-commerce platforms
- Credit card companies

## License

MIT License - Free for educational and commercial use.

## Author

Built with  for learning and demonstration purposes.

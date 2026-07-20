#!/bin/bash
# run.sh - Quick start script for Fraud Detection Project

echo "=========================================="
echo "  Fraud Detection ML Project"
echo "=========================================="
echo ""

# Step 1: Generate data
echo "Step 1: Generating synthetic dataset..."
python src/data_generator.py --n_samples 50000 --fraud_rate 0.02 --output data/transactions.csv

# Step 2: Train models
echo ""
echo "Step 2: Training ML models..."
python src/train_model.py --data data/transactions.csv --output models/ --reports reports/

# Step 3: Test prediction
echo ""
echo "Step 3: Testing prediction..."
python src/predict.py --model models/best_model.pkl --scaler models/scaler.pkl \
    --amount 500 --time 3 --merchant_risk 0.8 --age 25 --account_age 10 \
    --avg_amount 50 --tx_24h 8 --tx_7d 30 --distance 500 --international 1 --card_present 0

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Launch dashboard: streamlit run app.py"
echo "  2. Open notebook: jupyter notebook notebooks/fraud_detection.ipynb"
echo "  3. Interactive prediction: python src/predict.py --model models/best_model.pkl --interactive"

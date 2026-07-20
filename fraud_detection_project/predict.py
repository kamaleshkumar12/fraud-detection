"""
predict.py
==========
Make real-time fraud predictions on new transactions.

Usage:
    # Single transaction
    python predict.py --model models/best_model.pkl --scaler models/scaler.pkl \
        --amount 500 --time 3 --merchant_risk 0.8 --age 25 --account_age 10 \
        --avg_amount 50 --tx_24h 8 --tx_7d 30 --distance 500 --international 1 --card_present 0

    # Batch prediction from CSV
    python predict.py --model models/best_model.pkl --scaler models/scaler.pkl \
        --batch data/new_transactions.csv --output predictions.csv
"""

import numpy as np
import pandas as pd
import argparse
import json
import joblib
import sys


class FraudPredictor:
    """Real-time fraud prediction system."""

    FEATURE_COLS = [
        'amount', 'time_of_day', 'merchant_risk_score', 'customer_age',
        'account_age_days', 'avg_transaction_amount', 'transaction_count_24h',
        'transaction_count_7d', 'distance_from_home', 'is_international',
        'card_present', 'amount_ratio', 'is_night_transaction',
        'is_weekend', 'velocity_ratio', 'amount_deviation'
    ]

    def __init__(self, model_path, scaler_path=None):
        """Load trained model and scaler."""
        print(f"Loading model from {model_path}...")
        self.model = joblib.load(model_path)

        self.scaler = None
        if scaler_path:
            print(f"Loading scaler from {scaler_path}...")
            self.scaler = joblib.load(scaler_path)

        print("Model loaded successfully!")

    def _engineer_features(self, data):
        """Apply feature engineering to raw data."""
        df = data.copy()

        # Derived features
        df['amount_ratio'] = df['amount'] / (df['avg_transaction_amount'] + 0.01)
        df['is_night_transaction'] = (df['time_of_day'] < 6).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['velocity_ratio'] = df['transaction_count_24h'] / (df['transaction_count_7d'] / 7 + 1)
        df['amount_deviation'] = np.abs(df['amount'] - df['avg_transaction_amount'])

        return df[self.FEATURE_COLS]

    def predict_single(self, transaction_dict):
        """Predict fraud for a single transaction."""
        # Create DataFrame
        df = pd.DataFrame([transaction_dict])

        # Engineer features
        features = self._engineer_features(df)

        # Scale if needed (for Logistic Regression)
        if self.scaler is not None and hasattr(self.model, 'coef_'):
            features_scaled = self.scaler.transform(features)
            prediction = self.model.predict(features_scaled)[0]
            probability = self.model.predict_proba(features_scaled)[0, 1]
        else:
            prediction = self.model.predict(features)[0]
            probability = self.model.predict_proba(features)[0, 1]

        result = {
            'prediction': 'FRAUD' if prediction == 1 else 'LEGITIMATE',
            'fraud_probability': float(probability),
            'risk_level': self._get_risk_level(probability),
            'confidence': float(max(probability, 1 - probability))
        }

        return result

    def _get_risk_level(self, prob):
        """Determine risk level from probability."""
        if prob >= 0.8:
            return 'HIGH RISK'
        elif prob >= 0.5:
            return 'MEDIUM RISK'
        elif prob >= 0.2:
            return 'LOW RISK'
        else:
            return 'SAFE'

    def predict_batch(self, csv_path, output_path=None):
        """Predict fraud for multiple transactions from CSV."""
        print(f"Loading transactions from {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} transactions")

        # Engineer features
        features = self._engineer_features(df)

        # Predict
        if self.scaler is not None and hasattr(self.model, 'coef_'):
            features_scaled = self.scaler.transform(features)
            predictions = self.model.predict(features_scaled)
            probabilities = self.model.predict_proba(features_scaled)[:, 1]
        else:
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)[:, 1]

        # Add results to dataframe
        df['prediction'] = ['FRAUD' if p == 1 else 'LEGITIMATE' for p in predictions]
        df['fraud_probability'] = probabilities
        df['risk_level'] = [self._get_risk_level(p) for p in probabilities]

        # Summary
        fraud_count = sum(predictions)
        print(f"\nPrediction Summary:")
        print(f"  Total transactions: {len(df)}")
        print(f"  Predicted fraud: {fraud_count} ({fraud_count/len(df)*100:.2f}%)")
        print(f"  Predicted legitimate: {len(df) - fraud_count}")

        # Risk distribution
        risk_dist = df['risk_level'].value_counts()
        print(f"\nRisk Distribution:")
        for level, count in risk_dist.items():
            print(f"  {level}: {count} ({count/len(df)*100:.1f}%)")

        # Save if output path provided
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"\nResults saved to: {output_path}")

        return df


def interactive_predict(predictor):
    """Interactive prediction mode."""
    print("\n" + "="*60)
    print("INTERACTIVE FRAUD PREDICTION")
    print("="*60)
    print("Enter transaction details (or 'quit' to exit):\n")

    while True:
        try:
            print("-" * 40)
            amount = input("Transaction Amount ($): ")
            if amount.lower() == 'quit':
                break

            transaction = {
                'amount': float(amount),
                'time_of_day': float(input("Time of Day (0-24): ")),
                'merchant_risk_score': float(input("Merchant Risk (0-1): ")),
                'customer_age': float(input("Customer Age: ")),
                'account_age_days': float(input("Account Age (days): ")),
                'avg_transaction_amount': float(input("Avg Transaction Amount ($): ")),
                'transaction_count_24h': int(input("Transactions in 24h: ")),
                'transaction_count_7d': int(input("Transactions in 7d: ")),
                'distance_from_home': float(input("Distance from Home (km): ")),
                'is_international': int(input("International? (0/1): ")),
                'card_present': int(input("Card Present? (0/1): ")),
                'day_of_week': int(input("Day of Week (0=Mon, 6=Sun): "))
            }

            result = predictor.predict_single(transaction)

            print("\n" + "="*40)
            print("PREDICTION RESULT")
            print("="*40)
            print(f"Status:        {result['prediction']}")
            print(f"Fraud Prob:    {result['fraud_probability']:.2%}")
            print(f"Risk Level:    {result['risk_level']}")
            print(f"Confidence:    {result['confidence']:.2%}")
            print("="*40)

            if result['risk_level'] == 'HIGH RISK':
                print("⚠️  ALERT: This transaction shows HIGH fraud risk!")
            elif result['risk_level'] == 'MEDIUM RISK':
                print("⚡ WARNING: Medium risk detected. Review recommended.")

        except ValueError as e:
            print(f"Invalid input: {e}. Please try again.")
        except KeyboardInterrupt:
            print("\nExiting...")
            break


def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Prediction")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model")
    parser.add_argument("--scaler", type=str, help="Path to scaler (for Logistic Regression)")
    parser.add_argument("--batch", type=str, help="Path to CSV file for batch prediction")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Output file for batch prediction")
    parser.add_argument("--interactive", action="store_true", help="Interactive prediction mode")

    # Single transaction arguments
    parser.add_argument("--amount", type=float, help="Transaction amount")
    parser.add_argument("--time", type=float, help="Time of day (0-24)")
    parser.add_argument("--merchant_risk", type=float, help="Merchant risk score (0-1)")
    parser.add_argument("--age", type=float, help="Customer age")
    parser.add_argument("--account_age", type=float, help="Account age in days")
    parser.add_argument("--avg_amount", type=float, help="Average transaction amount")
    parser.add_argument("--tx_24h", type=int, help="Transaction count in 24h")
    parser.add_argument("--tx_7d", type=int, help="Transaction count in 7d")
    parser.add_argument("--distance", type=float, help="Distance from home (km)")
    parser.add_argument("--international", type=int, help="International (0/1)")
    parser.add_argument("--card_present", type=int, help="Card present (0/1)")
    parser.add_argument("--day", type=int, default=0, help="Day of week (0-6)")

    args = parser.parse_args()

    # Initialize predictor
    predictor = FraudPredictor(args.model, args.scaler)

    # Batch prediction
    if args.batch:
        predictor.predict_batch(args.batch, args.output)
        return

    # Interactive mode
    if args.interactive or (args.amount is None):
        interactive_predict(predictor)
        return

    # Single transaction prediction
    transaction = {
        'amount': args.amount,
        'time_of_day': args.time,
        'merchant_risk_score': args.merchant_risk,
        'customer_age': args.age,
        'account_age_days': args.account_age,
        'avg_transaction_amount': args.avg_amount,
        'transaction_count_24h': args.tx_24h,
        'transaction_count_7d': args.tx_7d,
        'distance_from_home': args.distance,
        'is_international': args.international,
        'card_present': args.card_present,
        'day_of_week': args.day
    }

    result = predictor.predict_single(transaction)

    print("\n" + "="*60)
    print("FRAUD PREDICTION RESULT")
    print("="*60)
    print(f"Prediction:      {result['prediction']}")
    print(f"Fraud Probability: {result['fraud_probability']:.2%}")
    print(f"Risk Level:      {result['risk_level']}")
    print(f"Confidence:      {result['confidence']:.2%}")
    print("="*60)


if __name__ == "__main__":
    main()

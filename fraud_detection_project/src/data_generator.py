"""
data_generator.py
=================
Generates realistic synthetic credit card transaction data for fraud detection.
This creates a dataset that mimics real-world fraud patterns.

Usage:
    python data_generator.py --n_samples 50000 --fraud_rate 0.02 --output data/transactions.csv
"""

import numpy as np
import pandas as pd
import argparse
import os


def generate_fraud_dataset(n_samples=50000, fraud_rate=0.02, random_state=42):
    """
    Generate synthetic credit card transaction data with fraud labels.

    Parameters:
    -----------
    n_samples : int
        Total number of transactions to generate
    fraud_rate : float
        Proportion of fraudulent transactions (0.02 = 2%)
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    pd.DataFrame
        DataFrame with transaction features and fraud labels
    """
    np.random.seed(random_state)

    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    print(f"Generating {n_samples:,} transactions ({n_fraud:,} fraud, {n_legit:,} legitimate)...")

    # === LEGITIMATE TRANSACTIONS ===
    legit_data = {
        'transaction_id': [f'TXN_{i:08d}' for i in range(n_legit)],
        'amount': np.random.lognormal(4.0, 1.5, n_legit),
        'time_of_day': np.random.uniform(0, 24, n_legit),
        'day_of_week': np.random.randint(0, 7, n_legit),
        'merchant_risk_score': np.random.beta(2, 5, n_legit),
        'customer_age': np.random.normal(40, 15, n_legit).clip(18, 80),
        'account_age_days': np.random.exponential(365, n_legit).clip(1, 3650),
        'avg_transaction_amount': np.random.lognormal(4.0, 1.0, n_legit),
        'transaction_count_24h': np.random.poisson(2, n_legit),
        'transaction_count_7d': np.random.poisson(10, n_legit),
        'distance_from_home': np.random.exponential(25, n_legit).clip(0, 500),
        'is_international': np.random.choice([0, 1], n_legit, p=[0.88, 0.12]),
        'card_present': np.random.choice([0, 1], n_legit, p=[0.28, 0.72]),
        'is_fraud': 0
    }

    # === FRAUDULENT TRANSACTIONS ===
    fraud_data = {
        'transaction_id': [f'TXN_{i:08d}' for i in range(n_legit, n_samples)],
        'amount': np.random.lognormal(4.4, 1.5, n_fraud),
        'time_of_day': np.random.choice(
            [0,1,2,3,4,5,22,23], n_fraud, 
            p=[0.075,0.075,0.075,0.075,0.075,0.075,0.275,0.275]
        ),
        'day_of_week': np.random.randint(0, 7, n_fraud),
        'merchant_risk_score': np.random.beta(4, 2.5, n_fraud),
        'customer_age': np.random.normal(37, 13, n_fraud).clip(18, 80),
        'account_age_days': np.random.exponential(100, n_fraud).clip(1, 365),
        'avg_transaction_amount': np.random.lognormal(3.8, 1.0, n_fraud),
        'transaction_count_24h': np.random.poisson(5, n_fraud),
        'transaction_count_7d': np.random.poisson(22, n_fraud),
        'distance_from_home': np.random.exponential(90, n_fraud).clip(10, 1000),
        'is_international': np.random.choice([0, 1], n_fraud, p=[0.45, 0.55]),
        'card_present': np.random.choice([0, 1], n_fraud, p=[0.55, 0.45]),
        'is_fraud': 1
    }

    # Combine and shuffle
    legit_df = pd.DataFrame(legit_data)
    fraud_df = pd.DataFrame(fraud_data)
    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # === FEATURE ENGINEERING ===
    df['amount_ratio'] = df['amount'] / (df['avg_transaction_amount'] + 0.01)
    df['is_night_transaction'] = (df['time_of_day'] < 6).astype(int)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['velocity_ratio'] = df['transaction_count_24h'] / (df['transaction_count_7d'] / 7 + 1)
    df['amount_deviation'] = np.abs(df['amount'] - df['avg_transaction_amount'])

    print(f"Dataset generated successfully!")
    print(f"  Total transactions: {len(df):,}")
    print(f"  Fraud cases: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")
    print(f"  Legitimate: {(df['is_fraud']==0).sum():,}")
    print(f"  Features: {len(df.columns) - 2} (excluding ID and target)")

    return df


def save_dataset(df, output_path):
    """Save dataset to CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic fraud detection dataset")
    parser.add_argument("--n_samples", type=int, default=50000, help="Total number of transactions")
    parser.add_argument("--fraud_rate", type=float, default=0.02, help="Fraud rate (0.02 = 2%)")
    parser.add_argument("--output", type=str, default="data/transactions.csv", help="Output file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    df = generate_fraud_dataset(args.n_samples, args.fraud_rate, args.seed)
    save_dataset(df, args.output)

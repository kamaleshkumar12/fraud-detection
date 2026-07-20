"""
train_model.py
==============
Complete ML pipeline for fraud detection:
- Data loading & preprocessing
- Feature engineering
- Model training (3 algorithms)
- Model evaluation & comparison
- Model saving

Usage:
    python train_model.py --data data/transactions.csv --output models/
"""

import numpy as np
import pandas as pd
import argparse
import os
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns


class FraudDetectionPipeline:
    """Complete fraud detection ML pipeline."""

    FEATURE_COLS = [
        'amount', 'time_of_day', 'merchant_risk_score', 'customer_age',
        'account_age_days', 'avg_transaction_amount', 'transaction_count_24h',
        'transaction_count_7d', 'distance_from_home', 'is_international',
        'card_present', 'amount_ratio', 'is_night_transaction',
        'is_weekend', 'velocity_ratio', 'amount_deviation'
    ]

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def load_data(self, data_path):
        """Load and prepare data."""
        print(f"Loading data from {data_path}...")
        self.df = pd.read_csv(data_path)
        print(f"Loaded {len(self.df):,} transactions")

        self.X = self.df[self.FEATURE_COLS]
        self.y = self.df['is_fraud']
        return self.df

    def split_data(self, test_size=0.2):
        """Split data into train and test sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, 
            random_state=self.random_state, stratify=self.y
        )
        print(f"Train set: {len(self.X_train):,} samples")
        print(f"Test set: {len(self.X_test):,} samples")
        print(f"Fraud rate in train: {self.y_train.mean()*100:.2f}%")

        # Scale features for Logistic Regression
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

    def train_models(self):
        """Train multiple ML models."""
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)

        model_configs = {
            'Logistic Regression': {
                'model': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=self.random_state),
                'use_scaled': True
            },
            'Random Forest': {
                'model': RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5, 
                                               class_weight='balanced', random_state=self.random_state, n_jobs=-1),
                'use_scaled': False
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, 
                                                   random_state=self.random_state),
                'use_scaled': False
            }
        }

        for name, config in model_configs.items():
            print(f"\nTraining {name}...")
            model = config['model']

            if config['use_scaled']:
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
                y_prob = model.predict_proba(self.X_test_scaled)[:, 1]
            else:
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)
                y_prob = model.predict_proba(self.X_test)[:, 1]

            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'f1_score': f1_score(self.y_test, y_pred),
                'roc_auc': roc_auc_score(self.y_test, y_prob),
                'avg_precision': average_precision_score(self.y_test, y_prob),
                'y_pred': y_pred,
                'y_prob': y_prob,
                'model': model
            }

            self.models[name] = model
            self.results[name] = metrics

            print(f"  Accuracy:      {metrics['accuracy']:.4f}")
            print(f"  F1-Score:      {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
            print(f"  Avg Precision: {metrics['avg_precision']:.4f}")

        # Select best model
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        self.best_model = self.models[self.best_model_name]
        print(f"\nBest Model: {self.best_model_name}")

    def evaluate_model(self, model_name=None):
        """Generate detailed evaluation report."""
        if model_name is None:
            model_name = self.best_model_name

        result = self.results[model_name]
        y_pred = result['y_pred']
        y_prob = result['y_prob']

        print("\n" + "="*60)
        print(f"EVALUATION: {model_name}")
        print("="*60)

        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred, target_names=['Legitimate', 'Fraud']))

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0,0]:,}")
        print(f"  False Positives: {cm[0,1]:,}")
        print(f"  False Negatives: {cm[1,0]:,}")
        print(f"  True Positives:  {cm[1,1]:,}")

        return result

    def plot_results(self, output_dir):
        """Generate and save evaluation plots."""
        os.makedirs(output_dir, exist_ok=True)

        # 1. Model Comparison Bar Chart
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        names = list(self.results.keys())
        accuracies = [self.results[n]['accuracy'] for n in names]
        f1_scores = [self.results[n]['f1_score'] for n in names]
        roc_aucs = [self.results[n]['roc_auc'] for n in names]

        axes[0,0].bar(names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'])
        axes[0,0].set_title('Model Accuracy Comparison')
        axes[0,0].set_ylim(0, 1)
        for i, v in enumerate(accuracies):
            axes[0,0].text(i, v + 0.01, f'{v:.3f}', ha='center')

        axes[0,1].bar(names, f1_scores, color=['#3498db', '#2ecc71', '#e74c3c'])
        axes[0,1].set_title('Model F1-Score Comparison')
        axes[0,1].set_ylim(0, 1)
        for i, v in enumerate(f1_scores):
            axes[0,1].text(i, v + 0.01, f'{v:.3f}', ha='center')

        # 2. ROC Curves
        for name in names:
            fpr, tpr, _ = roc_curve(self.y_test, self.results[name]['y_prob'])
            axes[1,0].plot(fpr, tpr, label=f"{name} (AUC={self.results[name]['roc_auc']:.3f})")
        axes[1,0].plot([0,1], [0,1], 'k--', label='Random')
        axes[1,0].set_xlabel('False Positive Rate')
        axes[1,0].set_ylabel('True Positive Rate')
        axes[1,0].set_title('ROC Curves')
        axes[1,0].legend()

        # 3. Precision-Recall Curves
        for name in names:
            precision, recall, _ = precision_recall_curve(self.y_test, self.results[name]['y_prob'])
            axes[1,1].plot(recall, precision, label=f"{name} (AP={self.results[name]['avg_precision']:.3f})")
        axes[1,1].set_xlabel('Recall')
        axes[1,1].set_ylabel('Precision')
        axes[1,1].set_title('Precision-Recall Curves')
        axes[1,1].legend()

        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_comparison.png", dpi=150, bbox_inches='tight')
        print(f"Saved: {output_dir}/model_comparison.png")
        plt.close()

        # 4. Confusion Matrix for best model
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, self.results[self.best_model_name]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Legitimate', 'Fraud'],
                   yticklabels=['Legitimate', 'Fraud'])
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"{output_dir}/confusion_matrix.png", dpi=150, bbox_inches='tight')
        print(f"Saved: {output_dir}/confusion_matrix.png")
        plt.close()

        # 5. Feature Importance (for tree-based models)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 8))
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[::-1]

            plt.barh(range(len(self.FEATURE_COLS)), importances[indices], color='#2ecc71')
            plt.yticks(range(len(self.FEATURE_COLS)), [self.FEATURE_COLS[i] for i in indices])
            plt.xlabel('Feature Importance')
            plt.title(f'Feature Importance - {self.best_model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f"{output_dir}/feature_importance.png", dpi=150, bbox_inches='tight')
            print(f"Saved: {output_dir}/feature_importance.png")
            plt.close()

    def save_models(self, output_dir):
        """Save trained models and scaler."""
        os.makedirs(output_dir, exist_ok=True)

        # Save best model
        model_path = f"{output_dir}/best_model.pkl"
        joblib.dump(self.best_model, model_path)
        print(f"Saved best model: {model_path}")

        # Save scaler
        scaler_path = f"{output_dir}/scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        print(f"Saved scaler: {scaler_path}")

        # Save results
        results_summary = {
            name: {
                'accuracy': float(self.results[name]['accuracy']),
                'f1_score': float(self.results[name]['f1_score']),
                'roc_auc': float(self.results[name]['roc_auc']),
                'avg_precision': float(self.results[name]['avg_precision'])
            }
            for name in self.results
        }
        results_summary['best_model'] = self.best_model_name

        with open(f"{output_dir}/results.json", "w") as f:
            json.dump(results_summary, f, indent=2)
        print(f"Saved results: {output_dir}/results.json")

        # Save feature list
        with open(f"{output_dir}/features.json", "w") as f:
            json.dump(self.FEATURE_COLS, f, indent=2)
        print(f"Saved features: {output_dir}/features.json")


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument("--data", type=str, default="data/transactions.csv", help="Path to dataset")
    parser.add_argument("--output", type=str, default="models/", help="Output directory for models")
    parser.add_argument("--reports", type=str, default="reports/", help="Output directory for reports")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test set proportion")

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = FraudDetectionPipeline()

    # Load data
    pipeline.load_data(args.data)

    # Split data
    pipeline.split_data(test_size=args.test_size)

    # Train models
    pipeline.train_models()

    # Evaluate best model
    pipeline.evaluate_model()

    # Generate plots
    pipeline.plot_results(args.reports)

    # Save models
    pipeline.save_models(args.output)

    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best Model: {pipeline.best_model_name}")
    print(f"Model saved to: {args.output}")
    print(f"Reports saved to: {args.reports}")


if __name__ == "__main__":
    main()

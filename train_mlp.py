"""Train MLP (Multi-Layer Perceptron) model on COPD clinical data."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocessor import NonImageDataPreprocessor
from src.traditional_ml_model import TraditionalMLModel
from config import COPD_DATASET_PATH

def main():
    # 1. Load and preprocess clinical data
    preprocessor = NonImageDataPreprocessor()
    X, y = preprocessor.load_and_preprocess(COPD_DATASET_PATH)

    # 2. Split into train / validation / test
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)

    # 3. Train MLP (tries 5 architectures, picks the best)
    model = TraditionalMLModel()
    model.train_model(X_train, y_train, X_val, y_val)

    # 4. Cross-validation on full dataset
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)
    import pandas as pd
    X_full = pd.concat([X_train, X_val, X_test])
    y_full = pd.concat([y_train, y_val, y_test])
    model.perform_cross_validation(X_full, y_full, cv_folds=5)

    # 5. Final evaluation on held-out test set
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    test_results = model.evaluate_on_test(X_test, y_test)
    for name, metrics in test_results.items():
        print(f"\nModel: {name}")
        print(f"  Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
        print(f"\nClassification Report:\n{metrics['classification_report']}")
        print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")

    # 6. Save the trained model
    model.save_model()
    print("\nModel saved to models/ directory.")

if __name__ == "__main__":
    main()

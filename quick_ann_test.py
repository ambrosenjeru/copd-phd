#!/usr/bin/env python3
"""
Quick ANN performance test - streamlined version
"""

import pandas as pd
import numpy as np
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def quick_ann_test():
    """Quick test of ANN performance"""
    print("QUICK ANN PERFORMANCE TEST")
    print("=" * 50)
    
    # Load data
    preprocessor = NonImageDataPreprocessor()
    X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    print(f"Dataset: {len(X)} samples, {len(X.columns)} features")
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    # Train ANN (just best config to save time)
    ml_model = TraditionalMLModel()
    
    # Use only the best configuration from previous test
    from sklearn.neural_network import MLPClassifier
    ml_model.model = MLPClassifier(
        hidden_layer_sizes=(300, 200, 100),
        activation='relu',
        solver='lbfgs',
        alpha=0.0001,
        max_iter=10000,
        tol=1e-8,
        random_state=42
    )
    
    # Scale and train
    X_train_scaled = ml_model.scaler.fit_transform(X_train)
    X_val_scaled = ml_model.scaler.transform(X_val)
    X_test_scaled = ml_model.scaler.transform(X_test)
    
    print("\\nTraining ANN (300, 200, 100)...")
    ml_model.model.fit(X_train_scaled, y_train)
    ml_model.trained_model = ml_model.model
    
    # Evaluate
    val_pred = ml_model.model.predict(X_val_scaled)
    val_proba = ml_model.model.predict_proba(X_val_scaled)[:, 1]
    val_accuracy = np.mean(val_pred == y_val)
    
    test_pred = ml_model.model.predict(X_test_scaled)
    test_proba = ml_model.model.predict_proba(X_test_scaled)[:, 1]
    test_accuracy = np.mean(test_pred == y_test)
    
    from sklearn.metrics import roc_auc_score
    val_auc = roc_auc_score(y_val, val_proba)
    test_auc = roc_auc_score(y_test, test_proba)
    
    print(f"\\n🎯 RESULTS:")
    print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Validation AUC: {val_auc:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    
    if test_accuracy >= 0.90:
        print(f"\\n✅ SUCCESS: ANN meets >90% accuracy target!")
        print(f"Architecture (300, 200, 100) with L-BFGS solver works excellently!")
        
        # Save model
        ml_model.results = {
            'accuracy': test_accuracy,
            'roc_auc': test_auc,
            'model_type': 'ann_mlp',
            'architecture': '(300, 200, 100)',
            'solver': 'lbfgs'
        }
        ml_model.save_model()
        print("Model saved successfully!")
        
        return True
    else:
        print(f"\\n❌ FAILED: {test_accuracy*100:.2f}% < 90% target")
        return False

if __name__ == "__main__":
    success = quick_ann_test()
    print(f"\\n{'✅ PASSED' if success else '❌ FAILED'}")
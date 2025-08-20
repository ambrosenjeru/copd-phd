#!/usr/bin/env python3
"""
Quick test of updated COPD default values.
"""

import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def quick_test():
    """Quick test with updated values."""
    print("Quick test with updated COPD defaults...")
    
    # Initialize and train model
    preprocessor = NonImageDataPreprocessor()
    ml_model = TraditionalMLModel()
    X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    ml_model.train_model(X_train, y_train, X_val, y_val)
    
    # Test with closest to original working case (FEV1PRED as low as possible)
    copd_defaults = [66, 17.5, 1.3, 0.1, 3.2, 23.3, 16, 15, 79, 0, 2]
    
    prediction, probabilities = ml_model.predict_single(copd_defaults)
    
    print(f"Updated COPD defaults prediction: {'COPD' if prediction == 1 else 'Normal'}")
    print(f"Probabilities: Normal={probabilities[0]:.3f}, COPD={probabilities[1]:.3f}")
    print(f"Key change: FEV1PRED reduced from 45% to 35% (very severe COPD range)")
    
    return prediction == 1

if __name__ == "__main__":
    success = quick_test()
    print(f"Test result: {'SUCCESS - Predicts COPD' if success else 'Still predicts Normal'}")
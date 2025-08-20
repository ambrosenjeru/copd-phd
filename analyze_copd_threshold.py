#!/usr/bin/env python3
"""
Analyze what values actually trigger COPD predictions.
"""

import os
import sys
import pandas as pd

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def analyze_threshold():
    """Analyze what triggers COPD predictions."""
    print("Analyzing COPD prediction thresholds...")
    
    # Load the actual dataset
    df = pd.read_csv(config.COPD_DATASET_PATH)
    
    # Look at COPD cases
    copd_cases = df[df['copd'] > 1]  # COPD patients
    normal_cases = df[df['copd'] == 1]  # Normal patients
    
    print(f"COPD cases: {len(copd_cases)}")
    print(f"Normal cases: {len(normal_cases)}")
    
    print("\nFEV1PRED statistics:")
    print(f"COPD patients FEV1PRED - Mean: {copd_cases['FEV1PRED'].mean():.1f}, Min: {copd_cases['FEV1PRED'].min():.1f}, Max: {copd_cases['FEV1PRED'].max():.1f}")
    print(f"Normal patients FEV1PRED - Mean: {normal_cases['FEV1PRED'].mean():.1f}, Min: {normal_cases['FEV1PRED'].min():.1f}, Max: {normal_cases['FEV1PRED'].max():.1f}")
    
    # Find a typical COPD case
    print("\nTypical COPD case from dataset:")
    copd_example = copd_cases.iloc[0]
    for feature in config.ESSENTIAL_FEATURES:
        if feature in copd_example:
            print(f"  {feature}: {copd_example[feature]}")
    
    # Test with this actual COPD case
    preprocessor = NonImageDataPreprocessor()
    ml_model = TraditionalMLModel()
    X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    ml_model.train_model(X_train, y_train, X_val, y_val)
    
    # Extract values for the actual COPD case
    actual_copd_values = []
    for feature in config.ESSENTIAL_FEATURES:
        if feature in copd_example:
            actual_copd_values.append(copd_example[feature])
    
    prediction, probabilities = ml_model.predict_single(actual_copd_values)
    print(f"\nActual COPD case prediction: {'COPD' if prediction == 1 else 'Normal'}")
    print(f"Probabilities: Normal={probabilities[0]:.3f}, COPD={probabilities[1]:.3f}")
    
    return actual_copd_values

if __name__ == "__main__":
    actual_values = analyze_threshold()
    print(f"\nSuggested defaults based on actual COPD case: {actual_values}")
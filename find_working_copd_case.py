#!/usr/bin/env python3
"""
Find actual COPD cases that predict correctly as COPD.
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def find_working_cases():
    """Find COPD cases that actually predict as COPD."""
    print("Finding COPD cases that predict correctly...")
    
    # Load and train model
    preprocessor = NonImageDataPreprocessor()
    ml_model = TraditionalMLModel()
    X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    ml_model.train_model(X_train, y_train, X_val, y_val)
    
    # Load raw dataset to get original values
    df = pd.read_csv(config.COPD_DATASET_PATH)
    copd_cases = df[df['copd'] > 1]  # COPD patients
    
    print(f"Searching through {len(copd_cases)} COPD cases...")
    
    working_cases = []
    
    for idx, row in copd_cases.iterrows():
        # Extract values for prediction
        values = []
        for feature in config.ESSENTIAL_FEATURES:
            values.append(row[feature])
        
        try:
            pred, proba = ml_model.predict_single(values)
            
            if pred == 1:  # Correctly predicted as COPD
                working_cases.append({
                    'values': values,
                    'probability': proba[1],
                    'case_id': idx
                })
                
                if len(working_cases) <= 5:  # Show first 5 working cases
                    print(f"\nWorking COPD Case #{len(working_cases)}:")
                    for i, (feature, value) in enumerate(zip(config.ESSENTIAL_FEATURES, values)):
                        print(f"  {feature}: {value}")
                    print(f"  Prediction: COPD, Probability: {proba[1]:.3f}")
                    
        except Exception as e:
            continue
    
    print(f"\nFound {len(working_cases)} COPD cases that predict correctly out of {len(copd_cases)} total")
    
    if working_cases:
        # Find the case with highest probability
        best_case = max(working_cases, key=lambda x: x['probability'])
        print(f"\nBest performing case (probability: {best_case['probability']:.3f}):")
        for i, (feature, value) in enumerate(zip(config.ESSENTIAL_FEATURES, best_case['values'])):
            print(f"  {feature}: {value}")
        
        print(f"\nSuggested interface defaults (rounded):")
        rounded_values = []
        for i, (feature, value) in enumerate(zip(config.ESSENTIAL_FEATURES, best_case['values'])):
            if feature in ['AGE', 'CAT', 'HAD', 'SGRQ', 'gender', 'smoking']:
                rounded_value = int(round(value))
            else:
                rounded_value = round(value, 1)
            rounded_values.append(rounded_value)
            print(f"  {feature}: {rounded_value}")
        
        # Test the rounded values
        print(f"\nTesting rounded values:")
        pred, proba = ml_model.predict_single(rounded_values)
        print(f"Prediction: {'COPD' if pred == 1 else 'Normal'}, Probability: {proba[1]:.3f}")
        
        return rounded_values
    else:
        print("No COPD cases predict correctly - there may be an issue with the model or data")
        return None

if __name__ == "__main__":
    find_working_cases()
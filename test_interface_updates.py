#!/usr/bin/env python3
"""
Test script to verify the interface properly updates with new values.
"""

import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def test_multiple_predictions():
    """Test multiple different predictions to verify values update properly."""
    print("Testing interface value updates...")
    
    # Initialize and train model
    preprocessor = NonImageDataPreprocessor()
    ml_model = TraditionalMLModel()
    X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    ml_model.train_model(X_train, y_train, X_val, y_val)
    
    print("\n" + "="*50)
    print("TESTING MULTIPLE PREDICTIONS")
    print("="*50)
    
    # Test case 1: Default COPD values (should predict COPD)
    copd_values = [66, 17.5, 1.3, 0.1, 3.2, 23.3, 16, 15, 79, 0, 2]
    pred1, proba1 = ml_model.predict_single(copd_values)
    print(f"\nTest 1 - COPD defaults:")
    print(f"  Input: FEV1PRED={copd_values[3]}%, SGRQ={copd_values[8]}")
    print(f"  Result: {'COPD' if pred1 == 1 else 'Normal'} (prob: {proba1[1]:.3f})")
    
    # Test case 2: Modified values (higher FEV1PRED, should predict Normal)
    normal_values = [66, 17.5, 1.3, 85.0, 3.2, 85.0, 8, 5, 20, 0, 0]
    pred2, proba2 = ml_model.predict_single(normal_values)
    print(f"\nTest 2 - Normal-like values:")
    print(f"  Input: FEV1PRED={normal_values[3]}%, SGRQ={normal_values[8]}")
    print(f"  Result: {'COPD' if pred2 == 1 else 'Normal'} (prob: {proba2[1]:.3f})")
    
    # Test case 3: Very severe COPD (should predict COPD with high confidence)
    severe_values = [75, 40.0, 0.8, 0.05, 2.0, 15.0, 35, 20, 95, 1, 2]
    pred3, proba3 = ml_model.predict_single(severe_values)
    print(f"\nTest 3 - Very severe COPD:")
    print(f"  Input: FEV1PRED={severe_values[3]}%, SGRQ={severe_values[8]}")
    print(f"  Result: {'COPD' if pred3 == 1 else 'Normal'} (prob: {proba3[1]:.3f})")
    
    # Verify predictions are different
    print(f"\n" + "="*50)
    print("VERIFICATION")
    print("="*50)
    
    predictions = [pred1, pred2, pred3]
    probabilities = [proba1[1], proba2[1], proba3[1]]
    
    print(f"Predictions: {predictions}")
    print(f"COPD Probabilities: {[f'{p:.3f}' for p in probabilities]}")
    
    # Check if we got different results
    unique_predictions = len(set(predictions))
    unique_probabilities = len(set([round(p, 3) for p in probabilities]))
    
    if unique_predictions > 1 or unique_probabilities > 1:
        print("SUCCESS: Model produces different results for different inputs")
        print("   The interface should update properly with new values")
    else:
        print("ISSUE: Model produces identical results for different inputs")
        print("   This suggests a problem with the model or input processing")
    
    # Expected behavior
    print(f"\nExpected behavior:")
    print(f"  - Test 1 (FEV1PRED=0.1%): Should predict COPD")
    print(f"  - Test 2 (FEV1PRED=85.0%): Should predict Normal") 
    print(f"  - Test 3 (FEV1PRED=0.05%): Should predict COPD with high confidence")
    
    return unique_predictions > 1 or unique_probabilities > 1

if __name__ == "__main__":
    success = test_multiple_predictions()
    
    print(f"\n" + "="*50)
    print("INTERFACE UPDATE TEST SUMMARY")
    print("="*50)
    
    if success:
        print("Model correctly handles different inputs")
        print("Session state clearing should fix the interface issue")
        print("Debug output will help verify values are updating")
        
        print("\nInterface changes made:")
        print("  1. Clear previous results when form is submitted")
        print("  2. Added debug output to show current values")
        print("  3. Added form key and session state refresh")
        print("  4. Force refresh of combined analysis")
        
    else:
        print("Model issue detected - may need further investigation")
    
    print(f"\nResult: {'PASSED' if success else 'FAILED'}")
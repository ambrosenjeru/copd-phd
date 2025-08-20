#!/usr/bin/env python3
"""
Comprehensive investigation of why COPD inputs predict as Normal.
"""

import os
import sys
import numpy as np
import pandas as pd

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def investigate_prediction_issue():
    """Investigate why COPD inputs predict as Normal."""
    print("=" * 60)
    print("INVESTIGATING COPD PREDICTION ISSUE")
    print("=" * 60)
    
    try:
        # 1. Load and examine the raw dataset
        print("\n1. Examining raw dataset...")
        df = pd.read_csv(config.COPD_DATASET_PATH)
        
        print(f"   Dataset shape: {df.shape}")
        print(f"   Target distribution: {df['copd'].value_counts().sort_index()}")
        
        # 2. Analyze the target encoding
        print("\n2. Analyzing target encoding...")
        copd_cases = df[df['copd'] > 1]  # Original COPD cases
        normal_cases = df[df['copd'] == 1]  # Original normal cases
        
        print(f"   Original COPD cases (copd > 1): {len(copd_cases)}")
        print(f"   Original Normal cases (copd = 1): {len(normal_cases)}")
        
        # 3. Check the preprocessing
        print("\n3. Testing preprocessing...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        print(f"   After preprocessing - X shape: {X.shape}")
        print(f"   After preprocessing - y distribution: {pd.Series(y).value_counts()}")
        print(f"   Binary encoding: 0=Normal, 1=COPD")
        
        # 4. Train the model and examine training data
        print("\n4. Training model and examining predictions on training data...")
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        ml_model = TraditionalMLModel()
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # 5. Test on actual COPD cases from training data
        print("\n5. Testing on actual COPD cases from training data...")
        
        # Find indices where y_train == 1 (COPD cases)
        copd_indices = np.where(y_train == 1)[0]
        print(f"   Found {len(copd_indices)} COPD cases in training data")
        
        if len(copd_indices) > 0:
            # Test first few COPD cases
            for i in range(min(5, len(copd_indices))):
                idx = copd_indices[i]
                sample = X_train.iloc[idx].values
                actual_label = y_train.iloc[idx]
                
                pred, proba = ml_model.predict_single(sample)
                print(f"   COPD case {i+1}: Actual=COPD, Predicted={'COPD' if pred == 1 else 'Normal'}, Prob={proba[1]:.3f}")
        
        # 6. Test our default values
        print("\n6. Testing our default COPD values...")
        default_copd = [70, 21.0, 0.83, 55.0, 1.76, 18.0, 22, 14, 58, 1, 1]
        pred, proba = ml_model.predict_single(default_copd)
        print(f"   Default COPD: Predicted={'COPD' if pred == 1 else 'Normal'}, Prob={proba[1]:.3f}")
        
        # 7. Examine feature scaling effects
        print("\n7. Examining feature scaling effects...")
        print("   Default values before scaling:")
        for i, (feature, value) in enumerate(zip(config.ESSENTIAL_FEATURES, default_copd)):
            print(f"     {feature}: {value}")
        
        # Apply same preprocessing as used in training
        default_df = pd.DataFrame([default_copd], columns=config.ESSENTIAL_FEATURES)
        
        # Apply imputation (should not change anything for complete data)
        default_imputed = preprocessor.imputer.transform(default_df)
        default_df_imputed = pd.DataFrame(default_imputed, columns=config.ESSENTIAL_FEATURES)
        
        # Apply scaling
        default_scaled = preprocessor.scaler.transform(default_df_imputed)
        default_df_scaled = pd.DataFrame(default_scaled, columns=config.ESSENTIAL_FEATURES)
        
        print("   Default values after scaling:")
        for i, (feature, value) in enumerate(zip(config.ESSENTIAL_FEATURES, default_scaled[0])):
            print(f"     {feature}: {value:.3f}")
        
        # 8. Compare with a known COPD case that should predict correctly
        print("\n8. Finding a COPD case that actually predicts as COPD...")
        
        # Test multiple COPD cases to find one that predicts correctly
        correct_predictions = 0
        for i in range(min(20, len(copd_indices))):
            idx = copd_indices[i]
            sample = X_train.iloc[idx].values
            pred, proba = ml_model.predict_single(sample)
            
            if pred == 1:  # Correctly predicted as COPD
                correct_predictions += 1
                if correct_predictions == 1:  # Show first correct prediction
                    print(f"   Found correctly predicted COPD case:")
                    print(f"   Raw values: {sample}")
                    print(f"   Prediction: COPD, Probability: {proba[1]:.3f}")
        
        print(f"   Out of {min(20, len(copd_indices))} COPD cases tested: {correct_predictions} predicted correctly as COPD")
        
        # 9. Check model decision threshold
        print("\n9. Analyzing model decision boundary...")
        
        # Test various COPD cases and their probabilities
        copd_probabilities = []
        for i in range(min(50, len(copd_indices))):
            idx = copd_indices[i]
            sample = X_train.iloc[idx].values
            pred, proba = ml_model.predict_single(sample)
            copd_probabilities.append(proba[1])
        
        if copd_probabilities:
            mean_prob = np.mean(copd_probabilities)
            max_prob = np.max(copd_probabilities)
            min_prob = np.min(copd_probabilities)
            
            print(f"   COPD probability statistics:")
            print(f"     Mean: {mean_prob:.3f}")
            print(f"     Max: {max_prob:.3f}")
            print(f"     Min: {min_prob:.3f}")
            print(f"     Cases with >0.5 probability: {sum(1 for p in copd_probabilities if p > 0.5)}/{len(copd_probabilities)}")
        
        # 10. Check if the model is using a different threshold
        print("\n10. Investigating model threshold...")
        print(f"    Model uses threshold: 0.5 (standard)")
        print(f"    Our default COPD probability: {proba[1]:.3f}")
        print(f"    Decision: {'COPD' if proba[1] > 0.5 else 'Normal'}")
        
        return True
        
    except Exception as e:
        print(f"Error in investigation: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_extreme_copd_values():
    """Test with extremely clear COPD values."""
    print("\n" + "=" * 60)
    print("TESTING WITH EXTREME COPD VALUES")
    print("=" * 60)
    
    try:
        # Load and train model
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        ml_model = TraditionalMLModel()
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Test with very extreme COPD values
        extreme_copd_cases = [
            {
                'name': 'Very Severe COPD',
                'values': [75, 50.0, 0.5, 25.0, 1.0, 10.0, 35, 20, 80, 1, 2]  # Very low lung function
            },
            {
                'name': 'Severe COPD with low FEV1PRED',
                'values': [80, 60.0, 0.4, 15.0, 0.8, 8.0, 40, 25, 90, 1, 2]  # Extremely low FEV1PRED
            },
            {
                'name': 'Moderate COPD',
                'values': [65, 30.0, 1.5, 45.0, 2.0, 30.0, 25, 15, 60, 1, 1]  # More moderate values
            }
        ]
        
        print("\nTesting extreme COPD cases:")
        for case in extreme_copd_cases:
            pred, proba = ml_model.predict_single(case['values'])
            print(f"   {case['name']}: {'COPD' if pred == 1 else 'Normal'} (prob: {proba[1]:.3f})")
        
        return True
        
    except Exception as e:
        print(f"Error in extreme values test: {e}")
        return False

def main():
    """Run comprehensive investigation."""
    print("Starting comprehensive investigation of COPD prediction issue...")
    
    # Main investigation
    test1_success = investigate_prediction_issue()
    
    # Test extreme values
    test2_success = test_extreme_copd_values()
    
    if test1_success and test2_success:
        print("\n" + "=" * 60)
        print("INVESTIGATION COMPLETE")
        print("=" * 60)
        print("\nKey Findings:")
        print("- Check if the model is too conservative in its predictions")
        print("- Examine if feature scaling is affecting the decision boundary")
        print("- Verify if the training data has proper COPD cases")
        print("- Consider if the model needs retraining or threshold adjustment")
        
    else:
        print("\nInvestigation encountered errors. Please check the output above.")
    
    return test1_success and test2_success

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
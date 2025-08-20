#!/usr/bin/env python3
"""
Test the enhanced interface functionality with cross-validation.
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

def test_enhanced_model():
    """Test the enhanced model with cross-validation functionality."""
    print("=" * 60)
    print("TESTING ENHANCED MODEL WITH CROSS-VALIDATION")
    print("=" * 60)
    
    try:
        # Initialize components
        print("\n1. Initializing components...")
        preprocessor = NonImageDataPreprocessor()
        ml_model = TraditionalMLModel()
        
        # Load and preprocess data
        print("2. Loading and preprocessing data...")
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        # Train model
        print("3. Training model...")
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Perform cross-validation
        print("4. Performing cross-validation...")
        cv_results = ml_model.perform_cross_validation(X, y)
        
        # Display results
        print("\n5. Results Summary:")
        print(f"   Validation Accuracy: {ml_model.results['accuracy']:.4f}")
        print(f"   Validation ROC-AUC:  {ml_model.results['roc_auc']:.4f}")
        print(f"   Out-of-Bag Score:    {ml_model.results['oob_score']:.4f}")
        
        print(f"\n   Cross-Validation Results:")
        print(f"   CV Accuracy:  {cv_results['accuracy_mean']:.4f} ± {cv_results['accuracy_std']:.4f}")
        print(f"   CV ROC-AUC:   {cv_results['roc_auc_mean']:.4f} ± {cv_results['roc_auc_std']:.4f}")
        print(f"   CV Precision: {cv_results['precision_mean']:.4f} ± {cv_results['precision_std']:.4f}")
        print(f"   CV Recall:    {cv_results['recall_mean']:.4f} ± {cv_results['recall_std']:.4f}")
        print(f"   CV F1-Score:  {cv_results['f1_mean']:.4f} ± {cv_results['f1_std']:.4f}")
        
        # Test evaluation
        print("\n6. Testing on hold-out test set...")
        test_results = ml_model.evaluate_on_test(X_test, y_test)
        
        for model_name, result in test_results.items():
            print(f"   {model_name} Test Results:")
            print(f"     Test Accuracy: {result['accuracy']:.4f}")
            print(f"     Test ROC-AUC:  {result['roc_auc']:.4f}")
        
        # Feature importance
        print("\n7. Feature importance analysis:")
        if ml_model.feature_names and hasattr(ml_model.trained_model, 'feature_importances_'):
            importance_data = list(zip(ml_model.feature_names, ml_model.trained_model.feature_importances_))
            importance_data.sort(key=lambda x: x[1], reverse=True)
            
            print("   Top 5 most important features:")
            for i, (feature, importance) in enumerate(importance_data[:5]):
                print(f"     {i+1}. {feature}: {importance:.4f}")
        
        print("\n" + "=" * 60)
        print("ENHANCED MODEL TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nInterface Changes:")
        print("- Enhanced metrics display with OOB score")
        print("- Cross-validation results for realistic performance estimates")
        print("- Feature importance visualization")
        print("- Performance interpretation notes")
        print("- Detailed classification reports")
        print("- Model configuration display")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in enhanced model test: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run the enhanced model test."""
    print("Testing Enhanced Interface Functionality...")
    
    success = test_enhanced_model()
    
    if success:
        print("\nThe enhanced interface is ready!")
        print("\nKey Improvements:")
        print("1. More comprehensive performance metrics")
        print("2. Cross-validation for realistic estimates")
        print("3. Better visualization of model behavior")
        print("4. Educational context about high performance")
        print("5. Feature importance analysis")
        
        print("\nNext Steps:")
        print("- Run 'streamlit run streamlit_app.py' to test the interface")
        print("- Train a model to see the enhanced metrics display")
        print("- Check the cross-validation results for more realistic performance")
    else:
        print("\nEnhanced interface test failed. Please check the errors above.")
    
    return success

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
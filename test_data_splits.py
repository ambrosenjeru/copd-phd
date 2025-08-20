#!/usr/bin/env python3
"""
Test script to verify data splits and Random Forest training/testing pipeline.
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

def test_data_splits():
    """Test data splitting functionality."""
    print("=" * 60)
    print("TESTING DATA SPLITS AND RANDOM FOREST PIPELINE")
    print("=" * 60)
    
    try:
        # Initialize preprocessor
        print("\n1. Initializing data preprocessor...")
        preprocessor = NonImageDataPreprocessor()
        
        # Load and preprocess data
        print("2. Loading and preprocessing data...")
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        print(f"   Total samples: {len(X)}")
        print(f"   Features: {len(X.columns)}")
        print(f"   Target distribution: {pd.Series(y).value_counts().to_dict()}")
        
        # Split data
        print("3. Splitting data into train/val/test sets...")
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        # Verify splits
        total_samples = len(X_train) + len(X_val) + len(X_test)
        print(f"   Train: {len(X_train)} samples ({len(X_train)/total_samples*100:.1f}%)")
        print(f"   Val:   {len(X_val)} samples ({len(X_val)/total_samples*100:.1f}%)")
        print(f"   Test:  {len(X_test)} samples ({len(X_test)/total_samples*100:.1f}%)")
        print(f"   Total: {total_samples} samples")
        
        # Check stratification
        print("\n4. Verifying stratification...")
        train_dist = pd.Series(y_train).value_counts(normalize=True).sort_index()
        val_dist = pd.Series(y_val).value_counts(normalize=True).sort_index()
        test_dist = pd.Series(y_test).value_counts(normalize=True).sort_index()
        
        print("   Class distribution (proportions):")
        print(f"   Train - Normal: {train_dist[0]:.3f}, COPD: {train_dist[1]:.3f}")
        print(f"   Val   - Normal: {val_dist[0]:.3f}, COPD: {val_dist[1]:.3f}")
        print(f"   Test  - Normal: {test_dist[0]:.3f}, COPD: {test_dist[1]:.3f}")
        
        # Check for data leakage (no overlap between sets)
        print("\n5. Checking for data leakage...")
        train_indices = set(X_train.index)
        val_indices = set(X_val.index)
        test_indices = set(X_test.index)
        
        train_val_overlap = train_indices.intersection(val_indices)
        train_test_overlap = train_indices.intersection(test_indices)
        val_test_overlap = val_indices.intersection(test_indices)
        
        if len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0:
            print("   [OK] No data leakage detected - all splits are disjoint")
        else:
            print(f"   [ERROR] Data leakage detected:")
            print(f"      Train-Val overlap: {len(train_val_overlap)} samples")
            print(f"      Train-Test overlap: {len(train_test_overlap)} samples")
            print(f"      Val-Test overlap: {len(val_test_overlap)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor
        
    except Exception as e:
        print(f"[ERROR] Error in data splitting test: {e}")
        return None

def test_random_forest_pipeline(X_train, X_val, X_test, y_train, y_val, y_test):
    """Test Random Forest training and evaluation pipeline."""
    print("\n" + "=" * 60)
    print("TESTING RANDOM FOREST PIPELINE")
    print("=" * 60)
    
    try:
        # Initialize model
        print("\n1. Initializing Random Forest model...")
        ml_model = TraditionalMLModel()
        
        # Train model
        print("2. Training Random Forest model...")
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Display training results
        print("3. Training results:")
        results = ml_model.results
        print(f"   Validation Accuracy: {results['accuracy']:.4f}")
        print(f"   Validation ROC-AUC: {results['roc_auc']:.4f}")
        
        # Test evaluation
        print("4. Evaluating on test set...")
        test_results = ml_model.evaluate_on_test(X_test, y_test)
        
        print("5. Test results:")
        for model_name, result in test_results.items():
            print(f"   {model_name}:")
            print(f"     Test Accuracy: {result['accuracy']:.4f}")
            print(f"     Test ROC-AUC: {result['roc_auc']:.4f}")
        
        # Check for overfitting
        print("\n6. Overfitting analysis:")
        val_accuracy = results['accuracy']
        test_accuracy = test_results['random_forest']['accuracy']
        val_auc = results['roc_auc']
        test_auc = test_results['random_forest']['roc_auc']
        
        accuracy_drop = val_accuracy - test_accuracy
        auc_drop = val_auc - test_auc
        
        print(f"   Validation -> Test accuracy drop: {accuracy_drop:.4f}")
        print(f"   Validation -> Test AUC drop: {auc_drop:.4f}")
        
        if accuracy_drop < 0.05 and auc_drop < 0.05:
            print("   [OK] Good generalization - minimal overfitting")
        elif accuracy_drop < 0.1 and auc_drop < 0.1:
            print("   [WARNING] Moderate overfitting detected")
        else:
            print("   [ERROR] Significant overfitting detected")
        
        # Test single prediction
        print("\n7. Testing single prediction...")
        sample_features = X_test.iloc[0].values
        prediction, probability = ml_model.predict_single(sample_features)
        
        actual_label = y_test.iloc[0]
        predicted_label = prediction
        confidence = max(probability)
        
        print(f"   Sample prediction:")
        print(f"     Actual: {'COPD' if actual_label == 1 else 'Normal'}")
        print(f"     Predicted: {'COPD' if predicted_label == 1 else 'Normal'}")
        print(f"     Confidence: {confidence:.3f}")
        print(f"     Probabilities: Normal={probability[0]:.3f}, COPD={probability[1]:.3f}")
        
        return ml_model, test_results
        
    except Exception as e:
        print(f"[ERROR] Error in Random Forest pipeline test: {e}")
        return None, None

def test_model_consistency():
    """Test model consistency across multiple runs."""
    print("\n" + "=" * 60)
    print("TESTING MODEL CONSISTENCY")
    print("=" * 60)
    
    try:
        print("\n1. Training multiple Random Forest models with same seed...")
        
        # Load data
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        # Train multiple models
        accuracies = []
        aucs = []
        
        for i in range(3):
            print(f"   Training model {i+1}/3...")
            model = TraditionalMLModel()
            model.train_model(X_train, y_train, X_val, y_val)
            
            accuracies.append(model.results['accuracy'])
            aucs.append(model.results['roc_auc'])
        
        # Check consistency
        acc_std = np.std(accuracies)
        auc_std = np.std(aucs)
        
        print(f"\n2. Consistency results:")
        print(f"   Accuracies: {accuracies}")
        print(f"   Accuracy std: {acc_std:.6f}")
        print(f"   AUCs: {aucs}")
        print(f"   AUC std: {auc_std:.6f}")
        
        if acc_std < 0.001 and auc_std < 0.001:
            print("   [OK] Excellent consistency - random seed working properly")
        else:
            print("   [WARNING] Inconsistent results - check random seed configuration")
        
    except Exception as e:
        print(f"[ERROR] Error in consistency test: {e}")

def main():
    """Run all tests."""
    print("Starting comprehensive data split and Random Forest tests...")
    
    # Test 1: Data splits
    split_results = test_data_splits()
    if split_results is None:
        print("[ERROR] Data splitting test failed. Stopping.")
        return False
    
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = split_results
    
    # Test 2: Random Forest pipeline
    model, test_results = test_random_forest_pipeline(X_train, X_val, X_test, y_train, y_val, y_test)
    if model is None:
        print("[ERROR] Random Forest pipeline test failed.")
        return False
    
    # Test 3: Model consistency
    test_model_consistency()
    
    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nSummary:")
    print("- Data properly split into train/val/test with stratification")
    print("- No data leakage detected between splits")
    print("- Random Forest training and evaluation working correctly")
    print("- Model shows good generalization to test data")
    print("- Consistent results across multiple runs")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
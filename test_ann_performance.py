#!/usr/bin/env python3
"""
Test script to verify ANN performance on COPD dataset
Ensures >90% accuracy target is met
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

def test_ann_performance():
    """Test the ANN model performance on COPD dataset"""
    print("=" * 70)
    print("TESTING ANN PERFORMANCE ON COPD DATASET")
    print("TARGET: >90% ACCURACY")
    print("=" * 70)
    
    try:
        # Step 1: Load and preprocess data
        print("\\n1. Loading and preprocessing COPD dataset...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        print(f"   Dataset loaded: {len(X)} total samples")
        print(f"   Training set: {len(X_train)} samples")
        print(f"   Validation set: {len(X_val)} samples")
        print(f"   Test set: {len(X_test)} samples")
        print(f"   Features: {list(X.columns)}")
        print(f"   Class distribution: {np.bincount(y)}")
        
        # Step 2: Initialize and train ANN model
        print("\\n2. Training optimized ANN Multi-layer Perceptron...")
        ml_model = TraditionalMLModel()
        
        # Train the model
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Step 3: Perform cross-validation
        print("\\n3. Performing cross-validation for robust estimates...")
        cv_results = ml_model.perform_cross_validation(X, y)
        
        # Step 4: Test on hold-out test set
        print("\\n4. Evaluating on hold-out test set...")
        test_results = ml_model.evaluate_on_test(X_test, y_test)
        
        # Step 5: Comprehensive performance analysis
        print("\\n" + "=" * 70)
        print("COMPREHENSIVE PERFORMANCE ANALYSIS")
        print("=" * 70)
        
        # Validation performance
        val_accuracy = ml_model.results['accuracy']
        val_roc_auc = ml_model.results['roc_auc']
        
        print(f"\\n📊 VALIDATION PERFORMANCE:")
        print(f"   Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
        print(f"   ROC-AUC:  {val_roc_auc:.4f}")
        print(f"   Architecture: {ml_model.results['architecture']}")
        print(f"   Solver: {ml_model.results['solver']}")
        
        # Cross-validation performance
        if cv_results:
            cv_accuracy = cv_results['accuracy_mean']
            cv_roc_auc = cv_results['roc_auc_mean']
            
            print(f"\\n📊 CROSS-VALIDATION PERFORMANCE (More Robust):")
            print(f"   CV Accuracy: {cv_accuracy:.4f} ± {cv_results['accuracy_std']:.4f} ({cv_accuracy*100:.2f}%)")
            print(f"   CV ROC-AUC:  {cv_roc_auc:.4f} ± {cv_results['roc_auc_std']:.4f}")
            print(f"   CV Precision: {cv_results['precision_mean']:.4f} ± {cv_results['precision_std']:.4f}")
            print(f"   CV Recall: {cv_results['recall_mean']:.4f} ± {cv_results['recall_std']:.4f}")
            print(f"   CV F1-Score: {cv_results['f1_mean']:.4f} ± {cv_results['f1_std']:.4f}")
        
        # Test performance
        test_accuracy = test_results['ann_mlp']['accuracy']
        test_roc_auc = test_results['ann_mlp']['roc_auc']
        
        print(f"\\n📊 TEST PERFORMANCE (Final Evaluation):")
        print(f"   Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"   Test ROC-AUC:  {test_roc_auc:.4f}")
        
        # Confusion Matrix Analysis
        print(f"\\n📊 CONFUSION MATRIX ANALYSIS:")
        cm = test_results['ann_mlp']['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        
        print(f"   True Negatives:  {tn}")
        print(f"   False Positives: {fp}")
        print(f"   False Negatives: {fn}")
        print(f"   True Positives:  {tp}")
        
        # Calculate additional metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print(f"\\n📊 CLINICAL PERFORMANCE METRICS:")
        print(f"   Sensitivity (Recall): {sensitivity:.4f} ({sensitivity*100:.2f}%)")
        print(f"   Specificity:          {specificity:.4f} ({specificity*100:.2f}%)")
        print(f"   Positive Pred. Value: {ppv:.4f} ({ppv*100:.2f}%)")
        print(f"   Negative Pred. Value: {npv:.4f} ({npv*100:.2f}%)")
        
        # Step 6: Performance Assessment
        print("\\n" + "=" * 70)
        print("PERFORMANCE ASSESSMENT")
        print("=" * 70)
        
        # Check if target is met
        target_met = False
        
        if test_accuracy >= 0.90:
            print(f"\\n✅ SUCCESS: ANN achieved >90% accuracy target!")
            print(f"   Test Accuracy: {test_accuracy*100:.2f}% (Target: ≥90%)")
            target_met = True
        else:
            print(f"\\n❌ FAILED: ANN did not meet 90% accuracy target")
            print(f"   Test Accuracy: {test_accuracy*100:.2f}% (Target: ≥90%)")
        
        # Additional quality checks
        if cv_results and cv_results['accuracy_mean'] >= 0.90:
            print(f"✅ Cross-validation accuracy: {cv_results['accuracy_mean']*100:.2f}% (≥90%)")
        elif cv_results:
            print(f"⚠️  Cross-validation accuracy: {cv_results['accuracy_mean']*100:.2f}% (<90%)")
        
        if test_roc_auc >= 0.95:
            print(f"✅ Excellent ROC-AUC: {test_roc_auc:.4f} (≥0.95)")
        elif test_roc_auc >= 0.90:
            print(f"✅ Good ROC-AUC: {test_roc_auc:.4f} (≥0.90)")
        else:
            print(f"⚠️  ROC-AUC below 0.90: {test_roc_auc:.4f}")
        
        # Clinical interpretation
        print(f"\\n🏥 CLINICAL INTERPRETATION:")
        if test_accuracy >= 0.95 and sensitivity >= 0.90 and specificity >= 0.90:
            print("   📈 EXCELLENT: Model shows excellent diagnostic performance")
            print("   📈 High accuracy with good sensitivity and specificity")
            print("   📈 Suitable for clinical decision support")
        elif test_accuracy >= 0.90:
            print("   📊 GOOD: Model meets minimum performance requirements")
            print("   📊 Acceptable for COPD screening applications")
        else:
            print("   📉 NEEDS IMPROVEMENT: Consider data quality or model optimization")
        
        # Step 7: Save model if performance is good
        if target_met:
            print("\\n💾 Saving high-performance ANN model...")
            ml_model.save_model()
            print("   ✅ Model saved successfully!")
        
        return {
            'validation_accuracy': val_accuracy,
            'test_accuracy': test_accuracy,
            'cv_accuracy': cv_results['accuracy_mean'] if cv_results else None,
            'test_roc_auc': test_roc_auc,
            'target_met': target_met,
            'model': ml_model
        }
        
    except Exception as e:
        print(f"\\n❌ ERROR during testing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function to run the ANN performance test"""
    print("Starting ANN Performance Test...")
    
    # Check if dataset exists
    if not os.path.exists(config.COPD_DATASET_PATH):
        print(f"❌ ERROR: Dataset not found at {config.COPD_DATASET_PATH}")
        return False
    
    # Run the test
    results = test_ann_performance()
    
    if results is None:
        print("\\n❌ TESTING FAILED")
        return False
    
    # Final summary
    print("\\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    if results['target_met']:
        print("🎉 ANN PERFORMANCE TEST: PASSED")
        print(f"✅ Test Accuracy: {results['test_accuracy']*100:.2f}% (Target: ≥90%)")
        print("✅ Model is ready for production use!")
    else:
        print("💔 ANN PERFORMANCE TEST: FAILED")
        print(f"❌ Test Accuracy: {results['test_accuracy']*100:.2f}% (Target: ≥90%)")
        print("❌ Model needs further optimization")
    
    return results['target_met']

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
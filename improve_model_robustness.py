#!/usr/bin/env python3
"""
Improve model robustness by addressing overfitting issues.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
import config

def create_robust_random_forest():
    """Create a more robust Random Forest with better hyperparameters."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,          # Limit tree depth to prevent overfitting
        min_samples_split=10,  # Require more samples to split
        min_samples_leaf=5,    # Require more samples in leaf nodes
        max_features='sqrt',   # Use sqrt of features for each split
        random_state=config.RANDOM_SEED,
        class_weight='balanced',
        bootstrap=True,
        oob_score=True         # Use out-of-bag score for validation
    )

def test_with_feature_subsets():
    """Test model performance with different feature subsets."""
    print("=" * 60)
    print("TESTING WITH DIFFERENT FEATURE SUBSETS")
    print("=" * 60)
    
    try:
        # Load and preprocess data
        print("\n1. Loading and preprocessing data...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        # Define feature subsets to test
        feature_subsets = {
            'all_features': list(X.columns),
            'without_fev1pred': [col for col in X.columns if col != 'FEV1PRED'],
            'clinical_only': ['AGE', 'PackHistory', 'gender', 'smoking'],
            'pulmonary_function': ['FEV1', 'FVC', 'MWT1Best'],
            'questionnaire_scores': ['CAT', 'HAD', 'SGRQ'],
        }
        
        results = {}
        
        for subset_name, features in feature_subsets.items():
            print(f"\n2. Testing feature subset: {subset_name}")
            print(f"   Features: {features}")
            
            # Select features
            available_features = [f for f in features if f in X.columns]
            if not available_features:
                print(f"   [SKIP] No available features for {subset_name}")
                continue
                
            X_subset = X[available_features]
            
            # Create robust model
            model = create_robust_random_forest()
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            cv_accuracy = cross_val_score(model, X_subset, y, cv=cv, scoring='accuracy')
            cv_roc_auc = cross_val_score(model, X_subset, y, cv=cv, scoring='roc_auc')
            
            results[subset_name] = {
                'features': available_features,
                'n_features': len(available_features),
                'accuracy_mean': cv_accuracy.mean(),
                'accuracy_std': cv_accuracy.std(),
                'roc_auc_mean': cv_roc_auc.mean(),
                'roc_auc_std': cv_roc_auc.std()
            }
            
            print(f"   Results:")
            print(f"     Accuracy: {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std() * 2:.4f})")
            print(f"     ROC-AUC:  {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
        
        # Summary
        print(f"\n3. Summary of feature subset performance:")
        for subset_name, result in results.items():
            print(f"   {subset_name}: Acc={result['accuracy_mean']:.3f}, AUC={result['roc_auc_mean']:.3f} ({result['n_features']} features)")
        
        return results
        
    except Exception as e:
        print(f"[ERROR] Error in feature subset testing: {e}")
        return None

def test_robust_hyperparameters():
    """Test different hyperparameter configurations for robustness."""
    print("\n" + "=" * 60)
    print("TESTING ROBUST HYPERPARAMETERS")
    print("=" * 60)
    
    try:
        # Load and preprocess data
        print("\n1. Loading and preprocessing data...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        # Remove FEV1PRED to reduce overfitting
        X_robust = X[[col for col in X.columns if col != 'FEV1PRED']]
        print(f"   Using {len(X_robust.columns)} features (excluding FEV1PRED)")
        
        # Different hyperparameter configurations
        configs = {
            'conservative': {
                'n_estimators': 50,
                'max_depth': 5,
                'min_samples_split': 20,
                'min_samples_leaf': 10,
                'max_features': 'sqrt'
            },
            'moderate': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 10,
                'min_samples_leaf': 5,
                'max_features': 'sqrt'
            },
            'balanced': {
                'n_estimators': 150,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 3,
                'max_features': 'log2'
            }
        }
        
        results = {}
        
        for config_name, params in configs.items():
            print(f"\n2. Testing configuration: {config_name}")
            print(f"   Parameters: {params}")
            
            # Create model with configuration
            model = RandomForestClassifier(
                random_state=config.RANDOM_SEED,
                class_weight='balanced',
                bootstrap=True,
                oob_score=True,
                **params
            )
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            cv_accuracy = cross_val_score(model, X_robust, y, cv=cv, scoring='accuracy')
            cv_roc_auc = cross_val_score(model, X_robust, y, cv=cv, scoring='roc_auc')
            cv_precision = cross_val_score(model, X_robust, y, cv=cv, scoring='precision')
            cv_recall = cross_val_score(model, X_robust, y, cv=cv, scoring='recall')
            
            results[config_name] = {
                'accuracy': cv_accuracy.mean(),
                'accuracy_std': cv_accuracy.std(),
                'roc_auc': cv_roc_auc.mean(),
                'roc_auc_std': cv_roc_auc.std(),
                'precision': cv_precision.mean(),
                'recall': cv_recall.mean()
            }
            
            print(f"   Results:")
            print(f"     Accuracy:  {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std() * 2:.4f})")
            print(f"     ROC-AUC:   {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
            print(f"     Precision: {cv_precision.mean():.4f}")
            print(f"     Recall:    {cv_recall.mean():.4f}")
        
        # Find best configuration
        best_config = max(results.keys(), key=lambda x: results[x]['roc_auc'])
        print(f"\n3. Best configuration: {best_config}")
        print(f"   Performance: Acc={results[best_config]['accuracy']:.3f}, AUC={results[best_config]['roc_auc']:.3f}")
        
        return results, best_config
        
    except Exception as e:
        print(f"[ERROR] Error in hyperparameter testing: {e}")
        return None, None

def create_improved_model_class():
    """Create an improved version of the TraditionalMLModel class."""
    print("\n" + "=" * 60)
    print("CREATING IMPROVED MODEL CONFIGURATION")
    print("=" * 60)
    
    improved_config = """
class ImprovedTraditionalMLModel:
    def __init__(self):
        # More robust Random Forest configuration
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,              # Prevent overfitting
            min_samples_split=10,      # Require more samples to split
            min_samples_leaf=5,        # Require more samples in leaf nodes
            max_features='sqrt',       # Use sqrt of features for diversity
            random_state=RANDOM_SEED,
            class_weight='balanced',   # Handle class imbalance
            bootstrap=True,
            oob_score=True,           # Out-of-bag validation
            n_jobs=-1                 # Use all CPU cores
        )
        self.trained_model = None
        self.results = {}
        self.feature_names = None
        
    def train_model(self, X_train, y_train, X_val, y_val):
        logger.info("Training Robust Random Forest model...")
        
        # Store feature names
        self.feature_names = X_train.columns.tolist()
        
        # Train model
        self.model.fit(X_train, y_train)
        self.trained_model = self.model
        
        # Evaluate on validation set
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        oob_score = self.model.oob_score_
        
        self.results = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'oob_score': oob_score,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred)
        }
        
        logger.info(f"Robust Random Forest - Accuracy: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}, OOB: {oob_score:.4f}")
        
        # Feature importance analysis
        feature_importance = self.model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        logger.info("Top 5 important features:")
        for idx, row in importance_df.head().iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    """
    
    print("1. Improved model configuration:")
    print("   - Limited max_depth to prevent overfitting")
    print("   - Increased min_samples_split and min_samples_leaf")
    print("   - Uses sqrt of features for better generalization")
    print("   - Includes out-of-bag scoring for better validation")
    print("   - Balanced class weights for imbalanced data")
    
    return improved_config

def main():
    """Run comprehensive robustness analysis."""
    print("Starting comprehensive model robustness analysis...")
    
    # Test with different feature subsets
    subset_results = test_with_feature_subsets()
    if subset_results is None:
        print("[ERROR] Feature subset testing failed.")
        return False
    
    # Test robust hyperparameters
    hyperparameter_results, best_config = test_robust_hyperparameters()
    if hyperparameter_results is None:
        print("[ERROR] Hyperparameter testing failed.")
        return False
    
    # Create improved model configuration
    improved_config = create_improved_model_class()
    
    print("\n" + "=" * 60)
    print("ROBUSTNESS ANALYSIS COMPLETE")
    print("=" * 60)
    print("\nKey Recommendations:")
    print("1. FEV1PRED feature is extremely predictive - consider removing or engineering it")
    print("2. Use more conservative hyperparameters to prevent overfitting")
    print("3. Implement cross-validation for more realistic performance estimates")
    print("4. Monitor out-of-bag scores for additional validation")
    print("5. Consider feature engineering to create more robust predictors")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
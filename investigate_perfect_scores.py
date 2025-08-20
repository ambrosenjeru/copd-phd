#!/usr/bin/env python3
"""
Investigate the perfect scores to determine if there's overfitting or data issues.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessor import NonImageDataPreprocessor
from traditional_ml_model import TraditionalMLModel
import config

def analyze_dataset():
    """Analyze the dataset for potential issues."""
    print("=" * 60)
    print("ANALYZING DATASET FOR POTENTIAL ISSUES")
    print("=" * 60)
    
    try:
        # Load raw data
        print("\n1. Loading raw dataset...")
        df = pd.read_csv(config.COPD_DATASET_PATH)
        print(f"   Raw dataset shape: {df.shape}")
        
        # Check target distribution
        print("\n2. Target distribution analysis...")
        target_counts = df[config.TARGET_COLUMN].value_counts().sort_index()
        print(f"   Raw target distribution: {target_counts.to_dict()}")
        
        # Check for missing values
        print("\n3. Missing values analysis...")
        missing_counts = df.isnull().sum()
        print(f"   Missing values per column:")
        for col, count in missing_counts.items():
            if count > 0:
                print(f"     {col}: {count} ({count/len(df)*100:.1f}%)")
        
        # Check for duplicates
        print("\n4. Duplicate analysis...")
        duplicates = df.duplicated().sum()
        print(f"   Duplicate rows: {duplicates}")
        
        # Feature correlation with target
        print("\n5. Feature correlation with target...")
        available_features = [f for f in config.ESSENTIAL_FEATURES if f in df.columns]
        
        # Convert target to binary for correlation
        y_binary = (df[config.TARGET_COLUMN] > 1).astype(int)
        
        correlations = []
        for feature in available_features:
            if df[feature].dtype in ['int64', 'float64']:
                corr = df[feature].corr(y_binary)
                correlations.append((feature, abs(corr)))
        
        correlations.sort(key=lambda x: x[1], reverse=True)
        print(f"   Top correlated features with target:")
        for feature, corr in correlations[:5]:
            print(f"     {feature}: {corr:.3f}")
        
        # Check for extremely high correlations (potential perfect predictors)
        high_corr_features = [f for f, c in correlations if c > 0.95]
        if high_corr_features:
            print(f"   [WARNING] Features with very high correlation (>0.95): {high_corr_features}")
        
        return df, y_binary
        
    except Exception as e:
        print(f"[ERROR] Error analyzing dataset: {e}")
        return None, None

def cross_validation_analysis():
    """Perform cross-validation to check model performance."""
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION ANALYSIS")
    print("=" * 60)
    
    try:
        # Load and preprocess data
        print("\n1. Loading and preprocessing data...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        # Create Random Forest model
        print("2. Setting up Random Forest model...")
        ml_model = TraditionalMLModel()
        rf_model = ml_model.model
        
        # Perform stratified k-fold cross-validation
        print("3. Performing 5-fold cross-validation...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
        
        # Cross-validation scores
        cv_accuracy = cross_val_score(rf_model, X, y, cv=cv, scoring='accuracy')
        cv_roc_auc = cross_val_score(rf_model, X, y, cv=cv, scoring='roc_auc')
        cv_precision = cross_val_score(rf_model, X, y, cv=cv, scoring='precision')
        cv_recall = cross_val_score(rf_model, X, y, cv=cv, scoring='recall')
        
        print(f"\n4. Cross-validation results:")
        print(f"   Accuracy:  {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std() * 2:.4f})")
        print(f"   ROC-AUC:   {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
        print(f"   Precision: {cv_precision.mean():.4f} (+/- {cv_precision.std() * 2:.4f})")
        print(f"   Recall:    {cv_recall.mean():.4f} (+/- {cv_recall.std() * 2:.4f})")
        
        # Check if scores are suspiciously high
        if cv_accuracy.mean() > 0.99:
            print(f"   [WARNING] Very high accuracy scores - potential overfitting or data leakage")
        if cv_roc_auc.mean() > 0.99:
            print(f"   [WARNING] Very high ROC-AUC scores - potential overfitting or data leakage")
        
        return cv_accuracy, cv_roc_auc, cv_precision, cv_recall
        
    except Exception as e:
        print(f"[ERROR] Error in cross-validation analysis: {e}")
        return None, None, None, None

def feature_importance_analysis():
    """Analyze feature importance to understand model decisions."""
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    try:
        # Load and preprocess data
        print("\n1. Loading and preprocessing data...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        # Train model
        print("2. Training Random Forest model...")
        ml_model = TraditionalMLModel()
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Get feature importance
        print("3. Analyzing feature importance...")
        feature_importance = ml_model.trained_model.feature_importances_
        feature_names = preprocessor.feature_names
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print(f"   Feature importance ranking:")
        for idx, row in importance_df.iterrows():
            print(f"     {row['feature']}: {row['importance']:.4f}")
        
        # Check for extremely dominant features
        max_importance = importance_df['importance'].max()
        if max_importance > 0.8:
            dominant_feature = importance_df.iloc[0]['feature']
            print(f"   [WARNING] Extremely dominant feature: {dominant_feature} ({max_importance:.4f})")
            print(f"   This could indicate a perfect predictor causing overfitting")
        
        return importance_df
        
    except Exception as e:
        print(f"[ERROR] Error in feature importance analysis: {e}")
        return None

def detailed_classification_analysis():
    """Perform detailed classification analysis."""
    print("\n" + "=" * 60)
    print("DETAILED CLASSIFICATION ANALYSIS")
    print("=" * 60)
    
    try:
        # Load and preprocess data
        print("\n1. Loading and preprocessing data...")
        preprocessor = NonImageDataPreprocessor()
        X, y = preprocessor.load_and_preprocess(config.COPD_DATASET_PATH)
        
        # Train model
        print("2. Training and evaluating model...")
        ml_model = TraditionalMLModel()
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        ml_model.train_model(X_train, y_train, X_val, y_val)
        
        # Make predictions on test set
        y_pred = ml_model.trained_model.predict(X_test)
        y_pred_proba = ml_model.trained_model.predict_proba(X_test)
        
        # Detailed classification report
        print("3. Classification report:")
        report = classification_report(y_test, y_pred, target_names=['Normal', 'COPD'])
        print(report)
        
        # Confusion matrix
        print("4. Confusion matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"   True Negatives (Normal correctly classified): {cm[0,0]}")
        print(f"   False Positives (Normal misclassified as COPD): {cm[0,1]}")
        print(f"   False Negatives (COPD misclassified as Normal): {cm[1,0]}")
        print(f"   True Positives (COPD correctly classified): {cm[1,1]}")
        
        # Check prediction probabilities
        print("5. Prediction probability analysis:")
        prob_stats = pd.DataFrame(y_pred_proba, columns=['prob_normal', 'prob_copd'])
        print(f"   Probability statistics:")
        print(f"     Normal class probabilities - Min: {prob_stats['prob_normal'].min():.3f}, Max: {prob_stats['prob_normal'].max():.3f}")
        print(f"     COPD class probabilities - Min: {prob_stats['prob_copd'].min():.3f}, Max: {prob_stats['prob_copd'].max():.3f}")
        
        # Check for extremely confident predictions
        extreme_confident = ((prob_stats['prob_normal'] > 0.99) | (prob_stats['prob_copd'] > 0.99)).sum()
        print(f"   Extremely confident predictions (>99%): {extreme_confident}/{len(prob_stats)} ({extreme_confident/len(prob_stats)*100:.1f}%)")
        
        if extreme_confident > len(prob_stats) * 0.8:
            print(f"   [WARNING] Too many extremely confident predictions - potential overfitting")
        
        return cm, report, prob_stats
        
    except Exception as e:
        print(f"[ERROR] Error in detailed classification analysis: {e}")
        return None, None, None

def main():
    """Run comprehensive analysis."""
    print("Starting comprehensive analysis of Random Forest model performance...")
    
    # Dataset analysis
    df, y_binary = analyze_dataset()
    if df is None:
        print("[ERROR] Dataset analysis failed. Stopping.")
        return False
    
    # Cross-validation analysis
    cv_results = cross_validation_analysis()
    if cv_results[0] is None:
        print("[ERROR] Cross-validation analysis failed.")
        return False
    
    # Feature importance analysis
    importance_df = feature_importance_analysis()
    if importance_df is None:
        print("[ERROR] Feature importance analysis failed.")
        return False
    
    # Detailed classification analysis
    cm, report, prob_stats = detailed_classification_analysis()
    if cm is None:
        print("[ERROR] Detailed classification analysis failed.")
        return False
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print("\nKey Findings:")
    print("- Dataset has been thoroughly analyzed for potential issues")
    print("- Cross-validation provides more realistic performance estimates")
    print("- Feature importance helps identify key predictors")
    print("- Detailed classification metrics reveal model behavior")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
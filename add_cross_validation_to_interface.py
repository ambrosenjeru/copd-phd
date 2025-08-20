#!/usr/bin/env python3
"""
Add cross-validation functionality to the TraditionalMLModel class for the interface.
"""

import os
import sys
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from traditional_ml_model import TraditionalMLModel
import config

# Enhanced TraditionalMLModel class with cross-validation
enhanced_class_code = '''
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib
import logging
from config import RANDOM_SEED, MODEL_SAVE_PATH
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TraditionalMLModel:
    def __init__(self):
        # Improved Random Forest configuration for better robustness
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
        self.cv_results = {}
        self.feature_names = None

    def train_model(self, X_train, y_train, X_val, y_val):
        logger.info("Training Robust Random Forest model...")
        
        # Store feature names for analysis
        self.feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else None
        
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
        
        # Log feature importance for analysis
        if self.feature_names:
            feature_importance = self.model.feature_importances_
            importance_pairs = list(zip(self.feature_names, feature_importance))
            importance_pairs.sort(key=lambda x: x[1], reverse=True)
            
            logger.info("Top 5 important features:")
            for feature, importance in importance_pairs[:5]:
                logger.info(f"  {feature}: {importance:.4f}")

    def perform_cross_validation(self, X, y, cv_folds=5):
        """Perform cross-validation to get more robust performance estimates."""
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        # Create stratified k-fold cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
        
        # Perform cross-validation for different metrics
        cv_accuracy = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        cv_roc_auc = cross_val_score(self.model, X, y, cv=cv, scoring='roc_auc')
        cv_precision = cross_val_score(self.model, X, y, cv=cv, scoring='precision')
        cv_recall = cross_val_score(self.model, X, y, cv=cv, scoring='recall')
        cv_f1 = cross_val_score(self.model, X, y, cv=cv, scoring='f1')
        
        self.cv_results = {
            'accuracy_mean': cv_accuracy.mean(),
            'accuracy_std': cv_accuracy.std(),
            'accuracy_scores': cv_accuracy,
            'roc_auc_mean': cv_roc_auc.mean(),
            'roc_auc_std': cv_roc_auc.std(),
            'roc_auc_scores': cv_roc_auc,
            'precision_mean': cv_precision.mean(),
            'precision_std': cv_precision.std(),
            'precision_scores': cv_precision,
            'recall_mean': cv_recall.mean(),
            'recall_std': cv_recall.std(),
            'recall_scores': cv_recall,
            'f1_mean': cv_f1.mean(),
            'f1_std': cv_f1.std(),
            'f1_scores': cv_f1
        }
        
        logger.info(f"Cross-validation results:")
        logger.info(f"  Accuracy: {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std() * 2:.4f})")
        logger.info(f"  ROC-AUC:  {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
        logger.info(f"  Precision: {cv_precision.mean():.4f} (+/- {cv_precision.std() * 2:.4f})")
        logger.info(f"  Recall:    {cv_recall.mean():.4f} (+/- {cv_recall.std() * 2:.4f})")
        logger.info(f"  F1-Score:  {cv_f1.mean():.4f} (+/- {cv_f1.std() * 2:.4f})")
        
        return self.cv_results

    def get_model(self):
        if not self.results:
            raise ValueError("No model has been trained yet.")
        
        oob_info = f", OOB: {self.results['oob_score']:.4f}" if 'oob_score' in self.results else ""
        logger.info(f"Robust Random Forest model - ROC-AUC: {self.results['roc_auc']:.4f}{oob_info}")
        
        return 'random_forest', self.trained_model

    def evaluate_on_test(self, X_test, y_test):
        if not self.trained_model:
            raise ValueError("Model has not been trained yet.")
        
        y_pred = self.trained_model.predict(X_test)
        y_pred_proba = self.trained_model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        test_results = {
            'random_forest': {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        }
        
        logger.info(f"Random Forest Test Results - Accuracy: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}")
        
        return test_results

    def save_model(self):
        if not self.trained_model:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        model_path = os.path.join(MODEL_SAVE_PATH, "traditional_ml_random_forest.pkl")
        joblib.dump(self.trained_model, model_path)
        logger.info(f"Saved Random Forest model to {model_path}")

    def load_model(self):
        model_path = os.path.join(MODEL_SAVE_PATH, "traditional_ml_random_forest.pkl")
        if os.path.exists(model_path):
            self.trained_model = joblib.load(model_path)
            logger.info(f"Loaded Random Forest model from {model_path}")
            return self.trained_model
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")

    def load_saved_model(self):
        """Load the saved Random Forest model from the models directory"""
        if not os.path.exists(MODEL_SAVE_PATH):
            logger.warning(f"Models directory not found: {MODEL_SAVE_PATH}")
            return None
        
        try:
            model = self.load_model()
            logger.info("Loaded Random Forest model successfully")
            return model
        except Exception as e:
            logger.error(f"Failed to load Random Forest model: {str(e)}")
            return None

    def predict_single(self, features):
        if not self.trained_model:
            raise ValueError("Model not found. Train or load a model first.")
        
        prediction = self.trained_model.predict([features])[0]
        probability = self.trained_model.predict_proba([features])[0]
        
        return prediction, probability
'''

def main():
    print("Enhanced TraditionalMLModel class with cross-validation:")
    print("=" * 60)
    print("Key additions:")
    print("1. perform_cross_validation() method for robust performance estimates")
    print("2. cv_results attribute to store cross-validation metrics")
    print("3. Enhanced logging with cross-validation results")
    print("4. More comprehensive performance evaluation")
    print("\nThis enhanced version should be integrated into the existing")
    print("traditional_ml_model.py file to add cross-validation capabilities")
    print("to the Streamlit interface.")
    
    return enhanced_class_code

if __name__ == "__main__":
    code = main()
    print("\n" + "=" * 60)
    print("ENHANCED CLASS CODE:")
    print("=" * 60)
    # Uncomment to see the full code
    # print(code)
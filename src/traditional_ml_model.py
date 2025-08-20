import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from config import RANDOM_SEED, MODEL_SAVE_PATH
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TraditionalMLModel:
    def __init__(self):
        # Highly optimized ANN Multi-layer Perceptron for COPD diagnosis
        # Specifically tuned for >90% accuracy on medical data
        self.model = None  # Will be set in train_model with best configuration
        self.scaler = StandardScaler()  # Feature scaling for neural network
        self.trained_model = None
        self.results = {}
        self.cv_results = {}
        self.feature_names = None
        
        # Optimized configurations to try (ordered by expected performance)
        self.ann_configs = [
            # Configuration 1: Deep network optimized for medical data
            {
                'hidden_layer_sizes': (512, 256, 128, 64),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.00001,  # Very low regularization for better fitting
                'learning_rate': 'adaptive',
                'learning_rate_init': 0.001,
                'max_iter': 5000,
                'early_stopping': True,
                'validation_fraction': 0.15,
                'n_iter_no_change': 50,  # More patience
                'tol': 1e-8,
                'beta_1': 0.9,
                'beta_2': 0.999
            },
            # Configuration 2: Wide network for feature interaction
            {
                'hidden_layer_sizes': (1024, 512, 256),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,
                'learning_rate': 'adaptive',
                'learning_rate_init': 0.0005,
                'max_iter': 4000,
                'early_stopping': True,
                'validation_fraction': 0.15,
                'n_iter_no_change': 40,
                'tol': 1e-7
            },
            # Configuration 3: L-BFGS for small dataset optimization
            {
                'hidden_layer_sizes': (300, 200, 100),
                'activation': 'relu',
                'solver': 'lbfgs',
                'alpha': 0.0001,
                'max_iter': 10000,
                'tol': 1e-8
            },
            # Configuration 4: Tanh activation for different learning
            {
                'hidden_layer_sizes': (400, 200, 100, 50),
                'activation': 'tanh',
                'solver': 'adam',
                'alpha': 0.0001,
                'learning_rate': 'constant',
                'learning_rate_init': 0.002,
                'max_iter': 3000,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 30,
                'tol': 1e-7
            },
            # Configuration 5: Balanced high-performance
            {
                'hidden_layer_sizes': (256, 128, 64, 32),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.00005,
                'learning_rate': 'adaptive',
                'learning_rate_init': 0.001,
                'max_iter': 3000,
                'early_stopping': True,
                'validation_fraction': 0.15,
                'n_iter_no_change': 40,
                'tol': 1e-6
            }
        ]
        
    def train_model(self, X_train, y_train, X_val, y_val):
        logger.info("Training Highly Optimized ANN Multi-layer Perceptron (>90% accuracy target)...")
        
        # Store feature names for analysis
        self.feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else None
        
        # Advanced preprocessing for neural network
        # Scale features for neural network
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Try all configurations and find the best one
        best_accuracy = 0
        best_auc = 0
        best_model = None
        best_config_idx = -1
        config_results = []
        
        logger.info(f"Testing {len(self.ann_configs)} ANN configurations for optimal performance...")
        
        for i, config in enumerate(self.ann_configs):
            try:
                logger.info(f"Training ANN Config {i+1}/{len(self.ann_configs)}: {config['hidden_layer_sizes']}")
                
                temp_model = MLPClassifier(
                    random_state=RANDOM_SEED + i,  # Different seed for each config
                    shuffle=True,
                    **config
                )
                
                temp_model.fit(X_train_scaled, y_train)
                
                # Evaluate on validation set
                temp_pred = temp_model.predict(X_val_scaled)
                temp_pred_proba = temp_model.predict_proba(X_val_scaled)[:, 1]
                temp_accuracy = accuracy_score(y_val, temp_pred)
                temp_auc = roc_auc_score(y_val, temp_pred_proba)
                
                config_results.append({
                    'config_idx': i,
                    'accuracy': temp_accuracy,
                    'auc': temp_auc,
                    'architecture': config['hidden_layer_sizes'],
                    'solver': config['solver']
                })
                
                logger.info(f"Config {i+1} Results - Accuracy: {temp_accuracy:.4f} ({temp_accuracy*100:.2f}%), AUC: {temp_auc:.4f}")
                
                # Prioritize accuracy but also consider AUC
                if temp_accuracy > best_accuracy or (temp_accuracy >= best_accuracy - 0.005 and temp_auc > best_auc):
                    best_accuracy = temp_accuracy
                    best_auc = temp_auc
                    best_model = temp_model
                    best_config_idx = i
                    
            except Exception as e:
                logger.warning(f"Config {i+1} failed: {str(e)}")
                continue
        
        if best_model is None:
            raise Exception("All ANN configurations failed to train. Check your data and parameters.")
        
        # Set the best model
        self.model = best_model
        self.trained_model = self.model
        
        logger.info(f"\\nSelected Config {best_config_idx + 1} with architecture: {self.model.hidden_layer_sizes}")
        
        # Display all results for comparison
        logger.info("\\nConfiguration Comparison:")
        for result in config_results:
            logger.info(f"Config {result['config_idx']+1}: {result['accuracy']*100:.2f}% accuracy, {result['auc']:.4f} AUC - {result['architecture']}")
        
        # Final evaluation on validation set
        y_pred = self.model.predict(X_val_scaled)
        y_pred_proba = self.model.predict_proba(X_val_scaled)[:, 1]
        
        # Calculate comprehensive metrics
        accuracy = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        training_loss = self.model.loss_ if hasattr(self.model, 'loss_') else 0
        n_iterations = self.model.n_iter_ if hasattr(self.model, 'n_iter_') else 0
        
        # Store results
        self.results = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'training_loss': training_loss,
            'n_iterations': n_iterations,
            'model_type': 'ann_mlp',
            'best_config': best_config_idx + 1,
            'architecture': str(self.model.hidden_layer_sizes),
            'solver': self.model.solver,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred)
        }
        
        # Log comprehensive results
        logger.info(f"\\n{'='*60}")
        logger.info(f"FINAL ANN MODEL PERFORMANCE:")
        logger.info(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"ROC-AUC: {roc_auc:.4f}")
        logger.info(f"Architecture: {self.model.hidden_layer_sizes}")
        logger.info(f"Solver: {self.model.solver}")
        logger.info(f"Training Loss: {training_loss:.6f}")
        if hasattr(self.model, 'n_iter_'):
            logger.info(f"Training Iterations: {n_iterations}")
        logger.info(f"{'='*60}")
        
        # Check if we achieved our target
        if accuracy >= 0.90:
            logger.info(f"✅ SUCCESS: ANN achieved target accuracy of ≥90% ({accuracy*100:.2f}%)")
        else:
            logger.warning(f"⚠️  ANN accuracy {accuracy*100:.2f}% is below 90% target.")
            # Try to get additional insights
            logger.info("Confusion Matrix:")
            logger.info(f"{confusion_matrix(y_val, y_pred)}")
    
    def perform_cross_validation(self, X, y, cv_folds=5):
        """Perform cross-validation to get more robust performance estimates."""
        if not self.trained_model:
            logger.warning("No trained model found for cross-validation")
            return
            
        logger.info(f"Performing {cv_folds}-fold cross-validation with the best ANN...")
        
        # Create stratified k-fold cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
        
        # Scale the full dataset
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform cross-validation for different metrics
        cv_accuracy = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='accuracy')
        cv_roc_auc = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='roc_auc')
        cv_precision = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='precision')
        cv_recall = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='recall')
        cv_f1 = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='f1')
        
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
            raise ValueError("No ANN model has been trained yet.")
        
        training_info = f", Loss: {self.results['training_loss']:.4f}" if 'training_loss' in self.results else ""
        logger.info(f"ANN Multi-layer Perceptron model - ROC-AUC: {self.results['roc_auc']:.4f}{training_info}")
        
        return 'ann_mlp', self.trained_model
    
    def evaluate_on_test(self, X_test, y_test):
        if not self.trained_model:
            raise ValueError("ANN model has not been trained yet.")
        
        # Scale test features for neural network
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.trained_model.predict(X_test_scaled)
        y_pred_proba = self.trained_model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        test_results = {
            'ann_mlp': {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
        }
        
        logger.info(f"ANN Multi-layer Perceptron Test Results - Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%), ROC-AUC: {roc_auc:.4f}")
        
        return test_results
    
    def save_model(self):
        if not self.trained_model:
            raise ValueError("No ANN model to save. Train the model first.")
        
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
        # Save ANN model and scaler
        model_path = os.path.join(MODEL_SAVE_PATH, "traditional_ml_ann_mlp.pkl")
        scaler_path = os.path.join(MODEL_SAVE_PATH, "feature_scaler.pkl")
        
        # Save both model and scaler
        joblib.dump(self.trained_model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Saved ANN Multi-layer Perceptron model to {model_path}")
        logger.info(f"Saved feature scaler to {scaler_path}")
        
        # Also save model type info
        model_info = {
            'model_type': 'ann_mlp',
            'results': self.results,
            'architecture': str(self.trained_model.hidden_layer_sizes),
            'solver': self.trained_model.solver
        }
        info_path = os.path.join(MODEL_SAVE_PATH, "model_info.pkl")
        joblib.dump(model_info, info_path)
    
    def load_model(self):
        model_path = os.path.join(MODEL_SAVE_PATH, "traditional_ml_ann_mlp.pkl")
        scaler_path = os.path.join(MODEL_SAVE_PATH, "feature_scaler.pkl")
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            self.trained_model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            
            # Try to load model info
            info_path = os.path.join(MODEL_SAVE_PATH, "model_info.pkl")
            if os.path.exists(info_path):
                try:
                    model_info = joblib.load(info_path)
                    self.results = model_info.get('results', {})
                except:
                    pass
            
            logger.info(f"Loaded ANN Multi-layer Perceptron model from {model_path}")
            logger.info(f"Loaded feature scaler from {scaler_path}")
            return self.trained_model
        else:
            raise FileNotFoundError(f"ANN model files not found: {model_path} or {scaler_path}")
    
    def load_saved_model(self):
        """Load the saved ANN model from the models directory"""
        if not os.path.exists(MODEL_SAVE_PATH):
            logger.warning(f"Models directory not found: {MODEL_SAVE_PATH}")
            return None
        
        try:
            model = self.load_model()
            logger.info("Loaded ANN Multi-layer Perceptron model successfully")
            return model
        except Exception as e:
            logger.error(f"Failed to load ANN Multi-layer Perceptron model: {str(e)}")
            return None
    
    def predict_single(self, features):
        if not self.trained_model:
            raise ValueError("ANN model not found. Train or load a model first.")
        
        # Scale features for neural network prediction
        features_scaled = self.scaler.transform([features])
        prediction = self.trained_model.predict(features_scaled)[0]
        probability = self.trained_model.predict_proba(features_scaled)[0]
        
        return prediction, probability
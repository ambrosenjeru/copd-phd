import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging
from config import ESSENTIAL_FEATURES, TARGET_COLUMN, RANDOM_SEED

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NonImageDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        
    def load_and_preprocess(self, csv_path):
        logger.info(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Select essential features plus target
        available_features = [f for f in ESSENTIAL_FEATURES if f in df.columns]
        logger.info(f"Available features: {available_features}")
        
        # Extract features and target
        X = df[available_features].copy()
        y = df[TARGET_COLUMN].copy()
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Handle missing values
        X_imputed = self.imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=self.feature_names)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=self.feature_names)
        
        # Encode target if necessary (convert to binary: COPD vs Normal)
        # Assuming 1 = Normal, 2+ = COPD stages
        y_binary = (y > 1).astype(int)
        
        logger.info(f"Data shape: {X.shape}")
        logger.info(f"Target distribution: {pd.Series(y_binary).value_counts()}")
        
        return X, y_binary
    
    def split_data(self, X, y, test_size=0.2, val_size=0.2):
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=RANDOM_SEED, stratify=y_temp
        )
        
        logger.info(f"Train set: {X_train.shape[0]} samples")
        logger.info(f"Validation set: {X_val.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import cv2
from sklearn.model_selection import train_test_split
import logging
from config import IMAGE_SIZE, BATCH_SIZE, RANDOM_SEED, IMAGE_DATASET_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageDataPreprocessor:
    def __init__(self):
        self.image_size = IMAGE_SIZE
        self.batch_size = BATCH_SIZE
        
    def create_image_dataframe(self):
        """Create a dataframe with image paths and labels"""
        logger.info("Creating image dataframe...")
        
        copd_path = os.path.join(IMAGE_DATASET_PATH, 'copd')
        normal_path = os.path.join(IMAGE_DATASET_PATH, 'normal')
        
        # Get all image files
        copd_images = []
        normal_images = []
        
        # COPD images
        for ext in ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG','*.png','*.PNG']:
            copd_images.extend([os.path.join(copd_path, f) for f in os.listdir(copd_path) 
                               if f.lower().endswith(ext.replace('*', '').lower())])
        
        # Normal images  
        for ext in ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG','*.png','*.PNG']:
            normal_images.extend([os.path.join(normal_path, f) for f in os.listdir(normal_path) 
                                 if f.lower().endswith(ext.replace('*', '').lower())])
        
        # Create dataframe
        all_images = copd_images + normal_images
        labels = ['Positive'] * len(copd_images) + ['Normal'] * len(normal_images)
        
        df = pd.DataFrame({
            'image_path': all_images,
            'label': labels
        })
        
        logger.info(f"Total images: {len(df)}")
        logger.info(f"COPD images: {len(copd_images)}")
        logger.info(f"Normal images: {len(normal_images)}")
        
        return df
    
    def split_image_data(self, df, test_size=0.2, val_size=0.2):
        """Split image data into train/val/test sets"""
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, random_state=RANDOM_SEED, 
            stratify=df['label']
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size_adjusted, random_state=RANDOM_SEED,
            stratify=train_val_df['label']
        )
        
        logger.info(f"Train images: {len(train_df)}")
        logger.info(f"Validation images: {len(val_df)}")
        logger.info(f"Test images: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def create_data_generators(self, train_df, val_df, test_df):
        """Create data generators with augmentation for training"""
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_dataframe(
            train_df,
            x_col='image_path',
            y_col='label',
            target_size=(self.image_size, self.image_size),
            batch_size=self.batch_size,
            class_mode='binary',
            seed=RANDOM_SEED
        )
        
        val_generator = val_test_datagen.flow_from_dataframe(
            val_df,
            x_col='image_path',
            y_col='label',
            target_size=(self.image_size, self.image_size),
            batch_size=self.batch_size,
            class_mode='binary',
            seed=RANDOM_SEED
        )
        
        test_generator = val_test_datagen.flow_from_dataframe(
            test_df,
            x_col='image_path',
            y_col='label',
            target_size=(self.image_size, self.image_size),
            batch_size=1,
            class_mode='binary',
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def preprocess_single_image(self, image_path):
        """Preprocess a single image for prediction"""
        try:
            img = load_img(image_path, target_size=(self.image_size, self.image_size))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0
            return img_array
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def get_class_weights(self, train_df):
        """Calculate class weights for imbalanced dataset"""
        from sklearn.utils.class_weight import compute_class_weight
        
        label_counts = train_df['label'].value_counts()
        logger.info(f"Label distribution: {label_counts}")
        
        # Convert labels to numeric for class weight calculation
        labels_numeric = (train_df['label'] == 'Positive').astype(int)
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(labels_numeric),
            y=labels_numeric
        )
        
        class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
        logger.info(f"Class weights: {class_weight_dict}")
        
        return class_weight_dict
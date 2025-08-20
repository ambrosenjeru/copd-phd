import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.applications import ResNet50, VGG16, InceptionV3
from tensorflow.keras.metrics import Precision, Recall, AUC
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import logging
import os
from config import IMAGE_SIZE, MODEL_SAVE_PATH, RANDOM_SEED

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
tf.random.set_seed(RANDOM_SEED)

class CNNModel:
    def __init__(self):
        self.models = {}
        self.histories = {}
        self.trained_models = {}
        
    def create_custom_cnn(self, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)):
        """Create a custom CNN based on the reference architecture"""
        model = models.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # Block 1
            layers.Conv2D(16, (3, 3), activation='relu', padding='valid'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            # layers.Dropout(0.2),
            
            # Block 2
            layers.Conv2D(32, (3, 3), activation='relu', padding='valid'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            # layers.Dropout(0.2),
            
            # Block 3
            layers.Conv2D(64, (3, 3), activation='relu', padding='valid'),
            layers.Conv2D(64, (3, 3), activation='relu', padding='valid'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            # layers.Dropout(0.4),
            
            # Head
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation='relu'),
            # layers.Dropout(0.5),
            
            # Output
            layers.Dense(1, activation='sigmoid')
        ])
        
        return model
    
    def create_transfer_learning_model(self, base_model_name='resnet50', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)):
        """Create transfer learning model"""
        if base_model_name.lower() == 'resnet50':
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=input_shape
            )
        elif base_model_name.lower() == 'vgg16':
            base_model = VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=input_shape
            )
        elif base_model_name.lower() == 'inceptionv3':
            base_model = InceptionV3(
                weights='imagenet',
                include_top=False,
                input_shape=input_shape
            )
        else:
            raise ValueError(f"Unsupported base model: {base_model_name}")
        
        # Freeze base model
        base_model.trainable = False
        
        # Add custom head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        
        return model
    
    def create_fine_tuned_model(self, base_model_name='resnet50', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)):
        """Create fine-tuned model (unfreeze last layers)"""
        model = self.create_transfer_learning_model(base_model_name, input_shape)
        
        # Unfreeze the last few layers of the base model
        base_model = model.layers[0]
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = len(base_model.layers) - 20
        
        # Freeze all layers before fine_tune_at
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        return model
    
    def compile_model(self, model, model_type='custom'):
        """Compile model with appropriate settings"""
        if model_type == 'fine_tuned':
            learning_rate = 1e-5
        elif model_type == 'transfer_learning':
            learning_rate = 1e-4
        else:
            learning_rate = 1e-3
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', Precision(), Recall(), AUC()]
        )
        
        return model
    
    def get_callbacks(self, model_name):
        """Get training callbacks"""
        return [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath=os.path.join(MODEL_SAVE_PATH, f'best_{model_name}.h5'),
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]
    
    def train_model(self, model_name, model, train_generator, val_generator, epochs=50, class_weight=None):
        """Train a model"""
        logger.info(f"Training {model_name} model...")
        
        # Calculate steps
        steps_per_epoch = len(train_generator)
        validation_steps = len(val_generator)
        
        # Train model
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=self.get_callbacks(model_name),
            class_weight=class_weight,
            verbose=1
        )
        
        # Store results
        self.trained_models[model_name] = model
        self.histories[model_name] = history
        
        logger.info(f"Finished training {model_name}")
        return history
    
    def evaluate_model(self, model_name, test_generator):
        """Evaluate model on test data"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.trained_models[model_name]
        
        # Reset generator
        test_generator.reset()
        
        # Get predictions
        predictions = model.predict(test_generator, verbose=1)
        y_pred = (predictions > 0.5).astype(int)
        
        # Get true labels
        y_true = test_generator.classes
        
        # Calculate metrics
        test_loss, test_accuracy, test_precision, test_recall, test_auc = model.evaluate(
            test_generator, verbose=0
        )
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_auc': test_auc,
            'predictions': predictions,
            'y_pred': y_pred,
            'y_true': y_true,
            'classification_report': classification_report(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }
        
        logger.info(f"{model_name} Test Results:")
        logger.info(f"Accuracy: {test_accuracy:.4f}")
        logger.info(f"Precision: {test_precision:.4f}")
        logger.info(f"Recall: {test_recall:.4f}")
        logger.info(f"AUC: {test_auc:.4f}")
        
        return results
    
    def train_all_models(self, train_generator, val_generator, class_weight=None):
        """Train all model architectures"""
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
        # 1. Custom CNN
        custom_model = self.create_custom_cnn()
        custom_model = self.compile_model(custom_model, 'custom')
        self.train_model('custom_cnn', custom_model, train_generator, val_generator, class_weight=class_weight)
        
        # 2. Transfer Learning - ResNet50
        resnet_model = self.create_transfer_learning_model('resnet50')
        resnet_model = self.compile_model(resnet_model, 'transfer_learning')
        self.train_model('resnet50_transfer', resnet_model, train_generator, val_generator, class_weight=class_weight)
        
        # 3. Fine-tuned ResNet50
        resnet_ft_model = self.create_fine_tuned_model('resnet50')
        resnet_ft_model = self.compile_model(resnet_ft_model, 'fine_tuned')
        self.train_model('resnet50_fine_tuned', resnet_ft_model, train_generator, val_generator, 
                        epochs=30, class_weight=class_weight)
    
    def plot_training_history(self, model_name):
        """Plot training history"""
        if model_name not in self.histories:
            raise ValueError(f"No training history found for {model_name}")
        
        history = self.histories[model_name]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training History - {model_name}')
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training')
        axes[0, 1].plot(history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # AUC
        axes[1, 0].plot(history.history['auc'], label='Training')
        axes[1, 0].plot(history.history['val_auc'], label='Validation')
        axes[1, 0].set_title('AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        
        # Precision
        axes[1, 1].plot(history.history['precision'], label='Training')
        axes[1, 1].plot(history.history['val_precision'], label='Validation')
        axes[1, 1].set_title('Precision')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Precision')
        axes[1, 1].legend()
        
        plt.tight_layout()
        return fig
    
    def get_best_model(self):
        """Get the best performing model based on validation AUC"""
        if not self.trained_models:
            raise ValueError("No models have been trained yet")
        
        best_auc = 0
        best_model_name = None
        
        for name, history in self.histories.items():
            val_auc = max(history.history['val_auc'])
            if val_auc > best_auc:
                best_auc = val_auc
                best_model_name = name
        
        logger.info(f"Best model: {best_model_name} with validation AUC: {best_auc:.4f}")
        return best_model_name, self.trained_models[best_model_name]
    
    def load_model(self, model_name, model_path=None):
        """Load a saved model from disk"""
        if model_path is None:
            model_path = os.path.join(MODEL_SAVE_PATH, f'best_{model_name}.h5')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            loaded_model = tf.keras.models.load_model(model_path)
            self.trained_models[model_name] = loaded_model
            logger.info(f"Successfully loaded model: {model_name} from {model_path}")
            return loaded_model
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            raise
    
    def load_all_saved_models(self):
        """Load all available saved models from the models directory"""
        if not os.path.exists(MODEL_SAVE_PATH):
            logger.warning(f"Models directory not found: {MODEL_SAVE_PATH}")
            return {}
        
        loaded_models = {}
        model_files = [f for f in os.listdir(MODEL_SAVE_PATH) if f.endswith('.h5')]
        
        for model_file in model_files:
            model_name = model_file.replace('best_', '').replace('.h5', '')
            try:
                self.load_model(model_name, os.path.join(MODEL_SAVE_PATH, model_file))
                loaded_models[model_name] = self.trained_models[model_name]
            except Exception as e:
                logger.error(f"Failed to load {model_file}: {str(e)}")
        
        logger.info(f"Loaded {len(loaded_models)} models: {list(loaded_models.keys())}")
        return loaded_models
    
    def predict_single_image(self, model_name, image_array):
        """Predict on a single image with proper error handling"""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.trained_models[model_name]
        
        # Validate input shape
        expected_shape = (None, 224, 224, 3)  # None for batch dimension
        if len(image_array.shape) != 4 or image_array.shape[1:] != (224, 224, 3):
            raise ValueError(f"Invalid input shape for {model_name}. Expected (batch, 224, 224, 3), got {image_array.shape}")
        
        try:
            prediction = model.predict(image_array, verbose=0)
            return prediction[0][0]
        except Exception as e:
            raise ValueError(f"Prediction failed for {model_name}: {str(e)}. Input shape: {image_array.shape}")
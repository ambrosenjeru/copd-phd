"""Train CNN models on COPD chest X-ray image dataset and evaluate on test set."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import config
from src.image_preprocessor import ImageDataPreprocessor
from src.cnn_model import CNNModel

def main():
    print(f"Image dataset path: {config.IMAGE_DATASET_PATH}")
    print(f"Dataset exists: {os.path.isdir(config.IMAGE_DATASET_PATH)}")

    # 1. Prepare image data
    preprocessor = ImageDataPreprocessor()
    df = preprocessor.create_image_dataframe()
    train_df, val_df, test_df = preprocessor.split_image_data(df)

    # 2. Compute class weights (handles 4831:148 imbalance)
    class_weights = preprocessor.get_class_weights(train_df)
    print(f"\nClass weights: {class_weights}")

    # 3. Create data generators
    train_gen, val_gen, test_gen = preprocessor.create_data_generators(train_df, val_df, test_df)

    # 4. Train all CNN models (Custom CNN, ResNet50 Transfer, ResNet50 Fine-tuned)
    cnn = CNNModel()
    cnn.train_all_models(train_gen, val_gen, class_weight=class_weights)

    # 5. Evaluate each model on the test set
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    for model_name in cnn.trained_models:
        # Recreate test generator (needs reset for each model)
        _, _, test_gen = preprocessor.create_data_generators(train_df, val_df, test_df)
        results = cnn.evaluate_model(model_name, test_gen)
        print(f"\n--- {model_name} ---")
        print(f"  Accuracy  : {results['test_accuracy']:.4f}")
        print(f"  Precision : {results['test_precision']:.4f}")
        print(f"  Recall    : {results['test_recall']:.4f}")
        print(f"  AUC       : {results['test_auc']:.4f}")
        print(f"\nClassification Report:\n{results['classification_report']}")
        print(f"Confusion Matrix:\n{results['confusion_matrix']}")

    # 6. Identify best model
    best_name, best_model = cnn.get_best_model()
    print(f"\nBest model: {best_name}")
    print(f"Models saved to: {config.MODEL_SAVE_PATH}/")

if __name__ == "__main__":
    main()

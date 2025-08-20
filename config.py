import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

IMAGE_SIZE = 224
BATCH_SIZE = 32
RANDOM_SEED = 42

COPD_DATASET_PATH = "copd_dataset.csv"
IMAGE_DATASET_PATH = "copd_image_dataset"

MODEL_SAVE_PATH = "models"
RESULTS_PATH = "results"

ESSENTIAL_FEATURES = [
    'AGE', 'PackHistory', 'FEV1', 'FEV1PRED', 
    'FVC', 'FVCPRED', 'CAT', 'HAD', 'SGRQ', 'gender', 'smoking'
]

TARGET_COLUMN = 'copd'
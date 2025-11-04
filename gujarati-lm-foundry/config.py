import torch

# Data paths
RAW_DATA_PATH = "data/raw_data.txt"
PROCESSED_DATA_PATH = "data/cleaned_corpus.txt"
TOKENIZER_PATH = "models/tokenizer/"
CHECKPOINT_PATH = "models/checkpoints/"
TOKENIZER_FILE = f"{TOKENIZER_PATH}/tokenizer.model"


# Dataset settings
DATASET_NAME = "Jayveersinh-Raj/Gujarati-correct-incorrect-sent"
DATASET_COLUMN = "original" # The column with the correct sentences
MIN_SENTENCE_LENGTH = 5
MAX_SENTENCE_LENGTH = 100

# Tokenizer settings
VOCAB_SIZE = 10000
TOKENIZER_MODEL_TYPE = "bpe"

# Model architecture
MAX_SEQ_LEN = 256
D_MODEL = 512
NUM_HEADS = 8
NUM_LAYERS = 6
D_FF = 2048
DROPOUT = 0.1

# Training parameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 5
GRADIENT_ACCUMULATION_STEPS = 4
LOG_INTERVAL = 50
SAVE_INTERVAL = 500

# Inference
MAX_TOKENS_TO_GENERATE = 50
TEMPERATURE = 1.0
TOP_K = 40

import os
import sentencepiece as spm
import config

def train_tokenizer():
    """
    Trains a SentencePiece tokenizer on the cleaned corpus.
    """
    print("Training tokenizer...")

    if not os.path.exists(config.TOKENIZER_PATH):
        os.makedirs(config.TOKENIZER_PATH)

    spm.SentencePieceTrainer.train(
        f'--input={config.PROCESSED_DATA_PATH} '
        f'--model_prefix={os.path.join(config.TOKENIZER_PATH, "tokenizer")} '
        f'--vocab_size={config.VOCAB_SIZE} '
        f'--model_type={config.TOKENIZER_MODEL_TYPE} '
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 '
        '--pad_piece=[PAD] --unk_piece=[UNK] --bos_piece=[BOS] --eos_piece=[EOS]'
    )

    print(f"Tokenizer trained and saved to {config.TOKENIZER_PATH}")

def main():
    """Main function to run tokenizer training."""
    train_tokenizer()

if __name__ == "__main__":
    main()

import os
import re
from datasets import load_dataset
from tqdm import tqdm
import config

def download_data():
    """Downloads the dataset from Hugging Face."""
    print(f"Downloading dataset: {config.DATASET_NAME}")
    dataset = load_dataset(config.DATASET_NAME, split='train')
    return dataset

def clean_text(text):
    """
    Cleans a single string of text by removing non-Gujarati characters,
    normalizing whitespace, and stripping leading/trailing spaces.
    """
    # Keep Gujarati characters, numbers, and basic punctuation
    text = re.sub(r'[^\u0A80-\u0AFF\s\d.,?!]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_and_save_data(dataset):
    """
    Processes the raw dataset and saves a cleaned corpus to a text file.
    """
    if not os.path.exists(os.path.dirname(config.PROCESSED_DATA_PATH)):
        os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH))

    print(f"Processing data and saving to {config.PROCESSED_DATA_PATH}")

    cleaned_sentences = []

    for example in tqdm(dataset, desc="Cleaning and filtering data"):
        sentence = example[config.DATASET_COLUMN]
        if sentence:
            cleaned_sentence = clean_text(sentence)
            # Check length after cleaning
            if config.MIN_SENTENCE_LENGTH <= len(cleaned_sentence.split()) <= config.MAX_SENTENCE_LENGTH:
                cleaned_sentences.append(cleaned_sentence)

    with open(config.PROCESSED_DATA_PATH, 'w', encoding='utf-8') as f:
        for sentence in tqdm(cleaned_sentences, desc="Writing to file"):
            f.write(sentence + '\\n')

    print(f"Successfully saved {len(cleaned_sentences)} cleaned sentences.")

def main():
    """Main function to run the full data preprocessing pipeline."""
    dataset = download_data()
    process_and_save_data(dataset)

if __name__ == "__main__":
    main()

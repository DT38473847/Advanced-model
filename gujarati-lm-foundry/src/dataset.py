import torch
from torch.utils.data import Dataset
import sentencepiece as spm
import config

class GujaratiDataset(Dataset):
    def __init__(self, corpus_path, tokenizer_path, max_seq_len):
        self.max_seq_len = max_seq_len

        # Load tokenizer
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(tokenizer_path)

        # Load and tokenize corpus
        with open(corpus_path, 'r', encoding='utf-8') as f:
            text = f.read()

        token_ids = self.tokenizer.encode_as_ids(text)

        # Chunk the token_ids into sequences of max_seq_len
        self.data = []
        for i in range(0, len(token_ids), max_seq_len):
            chunk = token_ids[i:i + max_seq_len]
            if len(chunk) == max_seq_len:
                self.data.append(torch.tensor(chunk))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def get_dataloader():
    """Initializes and returns the dataloader."""
    dataset = GujaratiDataset(
        corpus_path=config.PROCESSED_DATA_PATH,
        tokenizer_path=config.TOKENIZER_FILE,
        max_seq_len=config.MAX_SEQ_LEN
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )
    return dataloader

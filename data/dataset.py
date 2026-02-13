import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from collections import Counter

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]

def tokenize(text):
    return text.strip().split()

# ----------------------------
# Vocabulary Class
# ----------------------------
class Vocabulary:
    def __init__(self):
        self.stoi = {}
        self.itos = {}
        self.build_special_tokens()

    def build_special_tokens(self):
        for token in SPECIAL_TOKENS:
            self.add_token(token)

    def add_token(self, token):
        if token not in self.stoi:
            idx = len(self.stoi)
            self.stoi[token] = idx
            self.itos[idx] = token

    def build_vocab(self, texts, min_freq=2):
        counter = Counter()
        for text in texts:
            counter.update(tokenize(text))

        for token, freq in counter.items():
            if freq >= min_freq:
                self.add_token(token)

    def encode(self, text, max_len):
        tokens = tokenize(text)[: max_len - 2]
        tokens = ["<sos>"] + tokens + ["<eos>"]

        ids = [self.stoi.get(t, self.stoi["<unk>"]) for t in tokens]

        # padding
        while len(ids) < max_len:
            ids.append(self.stoi["<pad>"])

        return ids

# ----------------------------
# Dataset Class
# ----------------------------
class CodeDataset(Dataset):
    def __init__(self, split, config, src_vocab=None, tgt_vocab=None):

        print("Loading CodeSearchNet dataset from HuggingFace...")
        dataset = load_dataset("Nan-Do/code-search-net-python")
        dataset = dataset["train"]

        train_size = config["train_size"]
        val_size = config["val_size"]
        test_size = config["test_size"]

        total_required = train_size + val_size + test_size
        dataset = dataset.select(range(total_required))

        # Manual splits
        if split == "train":
            self.data = dataset.select(range(train_size))
        elif split == "val":
            self.data = dataset.select(range(train_size, train_size + val_size))
        elif split == "test":
            self.data = dataset.select(range(train_size + val_size, total_required))
        else:
            raise ValueError("split must be train / val / test")

        self.max_src_len = config["max_src_len"]
        self.max_tgt_len = config["max_tgt_len"]

        # Build vocab only from train split
        if split == "train":
            self.src_vocab = Vocabulary()
            self.tgt_vocab = Vocabulary()

            src_texts = [ex["docstring"] for ex in self.data]
            tgt_texts = [ex["code"] for ex in self.data]

            print("Building source vocabulary...")
            self.src_vocab.build_vocab(src_texts)

            print("Building target vocabulary...")
            self.tgt_vocab.build_vocab(tgt_texts)

        else:
            # Use vocab from training set
            self.src_vocab = src_vocab
            self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]

        src_text = example["docstring"]
        tgt_text = example["code"]

        src_ids = self.src_vocab.encode(src_text, self.max_src_len)
        tgt_ids = self.tgt_vocab.encode(tgt_text, self.max_tgt_len)

        return torch.tensor(src_ids), torch.tensor(tgt_ids)
























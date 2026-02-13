# utils.py
import torch
from nltk.translate.bleu_score import sentence_bleu

# -----------------------------
# Decode token IDs to code string
# -----------------------------
def decode_tokens(ids, vocab):
    tokens = [vocab.itos[i] for i in ids if i not in [vocab.stoi["<pad>"], vocab.stoi["<sos>"], vocab.stoi["<eos>"]]]
    return " ".join(tokens)

# -----------------------------
# Exact match
# -----------------------------
def exact_match(pred, ref):
    return pred.strip() == ref.strip()

# -----------------------------
# BLEU score
# -----------------------------
def compute_bleu(pred_tokens, ref_tokens):
    return sentence_bleu([ref_tokens], pred_tokens)

# -----------------------------
# Token-level accuracy
# -----------------------------
def token_accuracy(pred_ids, ref_ids):
    correct = sum(p == r for p, r in zip(pred_ids, ref_ids))
    return correct / len(ref_ids)

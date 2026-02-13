


# import torch
# import torch.nn as nn
# import torch.optim as optim
# import argparse
# import yaml
# from torch.utils.data import DataLoader
# from tqdm import tqdm

# from data.dataset import CodeDataset

# # -----------------------------
# # Model Imports
# # -----------------------------
# # RNN and LSTM
# from models.rnn_seq2seq import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
# from models.lstm_seq2seq import Encoder as LSTMEncoder, Decoder as LSTMDecoder

# # Attention
# from models.attention_seq2seq import AttentionEncoder as AttEncoder, \
#                                       AttentionDecoder as AttDecoder, \
#                                       AttentionSeq2Seq as AttSeq2Seq

# # -----------------------------
# # Argument Parser
# # -----------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--model", type=str, required=True,
#                     choices=["rnn", "lstm", "attention"],
#                     help="Model type: rnn | lstm | attention")
# args = parser.parse_args()

# # -----------------------------
# # Load Config
# # -----------------------------
# with open("configs.yaml") as f:
#     config = yaml.safe_load(f)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # -----------------------------
# # Load Dataset
# # -----------------------------
# train_dataset = CodeDataset("train", config["dataset"])
# val_dataset = CodeDataset("val", config["dataset"],
#                           src_vocab=train_dataset.src_vocab,
#                           tgt_vocab=train_dataset.tgt_vocab)

# train_loader = DataLoader(train_dataset,
#                           batch_size=config["training"]["batch_size"],
#                           shuffle=True)
# val_loader = DataLoader(val_dataset,
#                         batch_size=config["training"]["batch_size"])

# # -----------------------------
# # Initialize Model
# # -----------------------------
# src_vocab_size = len(train_dataset.src_vocab.stoi)
# tgt_vocab_size = len(train_dataset.tgt_vocab.stoi)
# emb_dim = config["model"]["embedding_dim"]
# hid_dim = config["model"]["hidden_dim"]

# if args.model == "rnn":
#     encoder = RNNEncoder(src_vocab_size, emb_dim, hid_dim)
#     decoder = RNNDecoder(tgt_vocab_size, emb_dim, hid_dim)
#     model = RNNSeq2Seq(encoder, decoder, device)

# elif args.model == "lstm":
#     encoder = LSTMEncoder(src_vocab_size, emb_dim, hid_dim)
#     decoder = LSTMDecoder(tgt_vocab_size, emb_dim, hid_dim)

#     class LSTMSeq2Seq(nn.Module):
#         def __init__(self, encoder, decoder):
#             super().__init__()
#             self.encoder = encoder
#             self.decoder = decoder

#         def forward(self, src, tgt, teacher_forcing_ratio=0.5):
#             batch_size = tgt.shape[0]
#             tgt_len = tgt.shape[1]
#             vocab_size = tgt_vocab_size
#             outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(device)

#             hidden, cell = self.encoder(src)
#             input = tgt[:, 0]

#             for t in range(1, tgt_len):
#                 output, hidden, cell = self.decoder(input, hidden, cell)
#                 outputs[:, t] = output
#                 top1 = output.argmax(1)
#                 input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1

#             return outputs

#     model = LSTMSeq2Seq(encoder, decoder)

# elif args.model == "attention":
#     model = AttSeq2Seq(src_vocab_size, tgt_vocab_size, emb_dim, hid_dim, device)

# model = model.to(device)

# # -----------------------------
# # Optimizer & Loss
# # -----------------------------
# optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"])
# criterion = nn.CrossEntropyLoss(ignore_index=train_dataset.src_vocab.stoi["<pad>"])

# # -----------------------------
# # Lists to record losses
# # -----------------------------
# train_losses = []
# val_losses = []

# # -----------------------------
# # Training Loop Functions
# # -----------------------------
# def train_epoch():
#     model.train()
#     total_loss = 0

#     for src, tgt in tqdm(train_loader, desc="Training"):
#         src, tgt = src.to(device), tgt.to(device)
#         optimizer.zero_grad()
#         output = model(src, tgt, config["training"]["teacher_forcing_ratio"])

#         output = output[:, 1:].reshape(-1, output.shape[-1])
#         tgt = tgt[:, 1:].reshape(-1)

#         loss = criterion(output, tgt)
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     return total_loss / len(train_loader)


# def evaluate_epoch():
#     model.eval()
#     total_loss = 0

#     with torch.no_grad():
#         for src, tgt in tqdm(val_loader, desc="Validation"):
#             src, tgt = src.to(device), tgt.to(device)
#             output = model(src, tgt, teacher_forcing_ratio=0)

#             output = output[:, 1:].reshape(-1, output.shape[-1])
#             tgt = tgt[:, 1:].reshape(-1)

#             loss = criterion(output, tgt)
#             total_loss += loss.item()

#     return total_loss / len(val_loader)

# # -----------------------------
# # Run Training
# # -----------------------------
# best_val_loss = float("inf")

# for epoch in range(config["training"]["epochs"]):
#     train_loss = train_epoch()
#     val_loss = evaluate_epoch()

#     train_losses.append(train_loss)
#     val_losses.append(val_loss)

#     print(f"Epoch {epoch+1}")
#     print(f"Train Loss: {train_loss:.4f}")
#     print(f"Val Loss:   {val_loss:.4f}")
#     print("-" * 30)

#     if val_loss < best_val_loss:
#         best_val_loss = val_loss
#         torch.save(model.state_dict(), f"{args.model}_best.pt")
#         print("Model saved!")

# # -----------------------------
# # Save losses for plotting
# # -----------------------------
# torch.save({
#     f"train_{args.model}": train_losses,
#     f"val_{args.model}": val_losses
# }, f"{args.model}_losses.pt")

# print(f"Training complete. Losses saved to {args.model}_losses.pt")


























import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import CodeDataset

# -----------------------------
# Model Imports
# -----------------------------
# RNN and LSTM
from models.rnn_seq2seq import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
from models.lstm_seq2seq import Encoder as LSTMEncoder, Decoder as LSTMDecoder

# Attention
from models.attention_seq2seq import AttentionEncoder as AttEncoder, \
                                      AttentionDecoder as AttDecoder, \
                                      AttentionSeq2Seq as AttSeq2Seq

# -----------------------------
# Argument Parser
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True,
                    choices=["rnn", "lstm", "attention"],
                    help="Model type: rnn | lstm | attention")
args = parser.parse_args()

# -----------------------------
# Load Config
# -----------------------------
with open("configs.yaml") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load Dataset
# -----------------------------
train_dataset = CodeDataset("train", config["dataset"])
val_dataset = CodeDataset("val", config["dataset"],
                          src_vocab=train_dataset.src_vocab,
                          tgt_vocab=train_dataset.tgt_vocab)

train_loader = DataLoader(train_dataset,
                          batch_size=config["training"]["batch_size"],
                          shuffle=True)
val_loader = DataLoader(val_dataset,
                        batch_size=config["training"]["batch_size"])

# -----------------------------
# Initialize Model
# -----------------------------
src_vocab_size = len(train_dataset.src_vocab.stoi)
tgt_vocab_size = len(train_dataset.tgt_vocab.stoi)
emb_dim = config["model"]["embedding_dim"]
hid_dim = config["model"]["hidden_dim"]
dropout = config["model"].get("dropout", 0.3)  # default dropout if not in config

if args.model == "rnn":
    encoder = RNNEncoder(src_vocab_size, emb_dim, hid_dim, dropout=dropout)
    decoder = RNNDecoder(tgt_vocab_size, emb_dim, hid_dim, dropout=dropout)
    model = RNNSeq2Seq(encoder, decoder, device)

elif args.model == "lstm":
    encoder = LSTMEncoder(src_vocab_size, emb_dim, hid_dim, dropout=dropout)
    decoder = LSTMDecoder(tgt_vocab_size, emb_dim, hid_dim, dropout=dropout)

    class LSTMSeq2Seq(nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

        def forward(self, src, tgt, teacher_forcing_ratio=0.5):
            batch_size = tgt.shape[0]
            tgt_len = tgt.shape[1]
            vocab_size = tgt_vocab_size
            outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(device)

            hidden, cell = self.encoder(src)
            input = tgt[:, 0]

            for t in range(1, tgt_len):
                output, hidden, cell = self.decoder(input, hidden, cell)
                outputs[:, t] = output
                top1 = output.argmax(1)
                input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1

            return outputs

    model = LSTMSeq2Seq(encoder, decoder)

elif args.model == "attention":
    model = AttSeq2Seq(src_vocab_size, tgt_vocab_size, emb_dim, hid_dim, device, dropout=dropout)

model = model.to(device)

# -----------------------------
# Optimizer & Loss
# -----------------------------
optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"])
criterion = nn.CrossEntropyLoss(
    ignore_index=train_dataset.src_vocab.stoi["<pad>"],
    label_smoothing=0.1
)

# -----------------------------
# Lists to record losses
# -----------------------------
train_losses = []
val_losses = []

# -----------------------------
# Training Loop Functions
# -----------------------------
def train_epoch(epoch):
    model.train()
    total_loss = 0
    teacher_forcing_ratio = config["training"]["teacher_forcing_ratio"] * (0.95 ** epoch)  # decay

    for src, tgt in tqdm(train_loader, desc="Training"):
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()
        output = model(src, tgt, teacher_forcing_ratio)

        output = output[:, 1:].reshape(-1, output.shape[-1])
        tgt = tgt[:, 1:].reshape(-1)

        loss = criterion(output, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clipping
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def evaluate_epoch():
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for src, tgt in tqdm(val_loader, desc="Validation"):
            src, tgt = src.to(device), tgt.to(device)
            output = model(src, tgt, teacher_forcing_ratio=0)

            output = output[:, 1:].reshape(-1, output.shape[-1])
            tgt = tgt[:, 1:].reshape(-1)

            loss = criterion(output, tgt)
            total_loss += loss.item()

    return total_loss / len(val_loader)

# -----------------------------
# Run Training
# -----------------------------
best_val_loss = float("inf")
patience_counter = 0
patience = config["training"].get("early_stopping_patience", 5)

for epoch in range(config["training"]["epochs"]):
    train_loss = train_epoch(epoch)
    val_loss = evaluate_epoch()

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss:   {val_loss:.4f}")
    print("-" * 30)

    # Early stopping & saving best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), f"{args.model}_best.pt")
        print("Model saved!")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"No improvement in {patience} epochs, stopping early.")
            break

# -----------------------------
# Save losses for plotting
# -----------------------------
torch.save({
    f"train_{args.model}": train_losses,
    f"val_{args.model}": val_losses
}, f"{args.model}_losses.pt")

print(f"Training complete. Losses saved to {args.model}_losses.pt")

# import torch
# import torch.nn as nn
# import random

# class Encoder(nn.Module):
#     def __init__(self, vocab_size, emb_dim, hid_dim):
#         super().__init__()
#         self.embedding = nn.Embedding(vocab_size, emb_dim)
#         self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)

#     def forward(self, src):
#         embedded = self.embedding(src)
#         outputs, (hidden, cell) = self.lstm(embedded)
#         return hidden, cell

# class Decoder(nn.Module):
#     def __init__(self, vocab_size, emb_dim, hid_dim):
#         super().__init__()
#         self.embedding = nn.Embedding(vocab_size, emb_dim)
#         self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)
#         self.fc = nn.Linear(hid_dim, vocab_size)

#     def forward(self, input, hidden, cell):
#         input = input.unsqueeze(1)
#         embedded = self.embedding(input)
#         output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
#         prediction = self.fc(output.squeeze(1))
#         return prediction, hidden, cell










import torch
import torch.nn as nn
import random

# -----------------------------
# LSTM Encoder
# -----------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, dropout=dropout if dropout > 0 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.lstm(embedded)
        return hidden, cell

# -----------------------------
# LSTM Decoder
# -----------------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, dropout=dropout if dropout > 0 else 0)
        self.fc = nn.Linear(hid_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc(output.squeeze(1))
        return prediction, hidden, cell

# -----------------------------
# LSTM Seq2Seq
# -----------------------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        vocab_size = self.decoder.fc.out_features

        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(src.device)
        hidden, cell = self.encoder(src)
        input = tgt[:, 0]

        for t in range(1, tgt_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t] = output
            top1 = output.argmax(1)
            input = tgt[:, t] if random.random() < teacher_forcing_ratio else top1

        return outputs




# # models/attention_seq2seq.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # -----------------------------
# # Attention Module
# # -----------------------------
# class Attention(nn.Module):
#     def __init__(self, hid_dim):
#         super().__init__()
#         self.attn = nn.Linear(hid_dim * 2, hid_dim)
#         self.v = nn.Linear(hid_dim, 1, bias=False)

#     def forward(self, hidden, encoder_outputs):
#         # hidden: [batch, hid_dim]
#         # encoder_outputs: [batch, src_len, hid_dim]
#         src_len = encoder_outputs.shape[1]
#         hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)  # [batch, src_len, hid_dim]
#         energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))  # [batch, src_len, hid_dim]
#         attention = self.v(energy).squeeze(2)  # [batch, src_len]
#         return F.softmax(attention, dim=1)  # [batch, src_len]

# # -----------------------------
# # Encoder
# # -----------------------------
# class AttentionEncoder(nn.Module):
#     def __init__(self, input_dim, emb_dim, hid_dim):
#         super().__init__()
#         self.embedding = nn.Embedding(input_dim, emb_dim)
#         self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)

#     def forward(self, src):
#         # src: [batch, src_len]
#         embedded = self.embedding(src)  # [batch, src_len, emb_dim]
#         outputs, hidden = self.rnn(embedded)  # outputs: [batch, src_len, hid_dim], hidden: [1, batch, hid_dim]
#         return outputs, hidden.squeeze(0)  # return outputs for attention, hidden for decoder

# # -----------------------------
# # Decoder
# # -----------------------------
# class AttentionDecoder(nn.Module):
#     def __init__(self, output_dim, emb_dim, hid_dim):
#         super().__init__()
#         self.output_dim = output_dim
#         self.embedding = nn.Embedding(output_dim, emb_dim)
#         self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, batch_first=True)
#         self.attention = Attention(hid_dim)
#         self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)

#     def forward(self, input, hidden, encoder_outputs):
#         # input: [batch] -> [batch, 1]
#         input = input.unsqueeze(1)
#         embedded = self.embedding(input)  # [batch, 1, emb_dim]

#         # Attention
#         a = self.attention(hidden, encoder_outputs)  # [batch, src_len]
#         a = a.unsqueeze(1)  # [batch, 1, src_len]

#         weighted = torch.bmm(a, encoder_outputs)  # [batch, 1, hid_dim]

#         rnn_input = torch.cat((embedded, weighted), dim=2)  # [batch, 1, emb_dim + hid_dim]
#         output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))  # hidden: [1, batch, hid_dim]
#         hidden = hidden.squeeze(0)

#         output = output.squeeze(1)  # [batch, hid_dim]
#         output = torch.cat((output, weighted.squeeze(1), embedded.squeeze(1)), dim=1)  # [batch, hid_dim*2 + emb_dim]
#         prediction = self.fc_out(output)  # [batch, output_dim]

#         return prediction, hidden

# # -----------------------------
# # Seq2Seq
# # -----------------------------
# class AttentionSeq2Seq(nn.Module):
#     def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim, hid_dim, device):
#         super().__init__()
#         self.encoder = AttentionEncoder(src_vocab_size, emb_dim, hid_dim)
#         self.decoder = AttentionDecoder(tgt_vocab_size, emb_dim, hid_dim)
#         self.device = device

#     def forward(self, src, tgt, teacher_forcing_ratio=0.5):
#         batch_size = src.shape[0]
#         tgt_len = tgt.shape[1]
#         tgt_vocab_size = self.decoder.output_dim

#         outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)

#         encoder_outputs, hidden = self.encoder(src)
#         input = tgt[:, 0]  # start token

#         for t in range(1, tgt_len):
#             output, hidden = self.decoder(input, hidden, encoder_outputs)
#             outputs[:, t] = output
#             top1 = output.argmax(1)
#             input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1

#         return outputs




















import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Attention Module
# -----------------------------
class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear(hid_dim * 2, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        src_len = encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        return F.softmax(attention, dim=1)

# -----------------------------
# Encoder
# -----------------------------
class AttentionEncoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden.squeeze(0)

# -----------------------------
# Decoder
# -----------------------------
class AttentionDecoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout=0.0):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, batch_first=True)
        self.attention = Attention(hid_dim)
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        a = self.attention(hidden, encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))
        hidden = hidden.squeeze(0)
        output = output.squeeze(1)
        output = torch.cat((output, weighted.squeeze(1), embedded.squeeze(1)), dim=1)
        prediction = self.fc_out(output)
        return prediction, hidden

# -----------------------------
# Seq2Seq
# -----------------------------
class AttentionSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim, hid_dim, device, dropout=0.0):
        super().__init__()
        self.encoder = AttentionEncoder(src_vocab_size, emb_dim, hid_dim, dropout)
        self.decoder = AttentionDecoder(tgt_vocab_size, emb_dim, hid_dim, dropout)
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
        tgt_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src)
        input = tgt[:, 0]

        for t in range(1, tgt_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t] = output
            top1 = output.argmax(1)
            input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1

        return outputs





























































































































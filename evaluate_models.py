# # evaluate_models.py
# import torch
# from torch.utils.data import DataLoader
# import yaml
# from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# from data.dataset import CodeDataset
# from models.rnn_seq2seq import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
# from models.lstm_seq2seq import Encoder as LSTMEncoder, Decoder as LSTMDecoder
# from models.attention_seq2seq import AttentionSeq2Seq

# from utils import decode_tokens, exact_match, token_accuracy
# from attention_visualization import plot_attention

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # -----------------------------
# # Load config and dataset
# # -----------------------------
# with open("configs.yaml") as f:
#     config = yaml.safe_load(f)

# # Build vocab from training dataset
# train_dataset = CodeDataset("train", config["dataset"])
# val_dataset = CodeDataset("val", config["dataset"],
#                           src_vocab=train_dataset.src_vocab,
#                           tgt_vocab=train_dataset.tgt_vocab)
# test_dataset = CodeDataset("test", config["dataset"],
#                            src_vocab=train_dataset.src_vocab,
#                            tgt_vocab=train_dataset.tgt_vocab)
# test_loader = DataLoader(test_dataset, batch_size=1)

# # BLEU smoothing
# smooth_fn = SmoothingFunction().method1

# # -----------------------------
# # Evaluate a model
# # -----------------------------
# def evaluate_model(model, model_name, dataset, vocab_src, vocab_tgt, visualize_attention=False):
#     model.eval()
#     preds, refs, preds_ids, refs_ids = [], [], [], []

#     with torch.no_grad():
#         for src, tgt in dataset:
#             src, tgt = src.unsqueeze(0).to(device), tgt.unsqueeze(0).to(device)

#             # Forward pass
#             output = model(src, tgt, teacher_forcing_ratio=0)

#             # If attention model, fetch last attention weights (optional)
#             att_weights = getattr(model, "last_attention", None)

#             pred_ids = output.argmax(-1)[0].cpu().tolist()
#             ref_ids = tgt[0].cpu().tolist()

#             pred_code = decode_tokens(pred_ids, vocab_tgt)
#             ref_code = decode_tokens(ref_ids, vocab_tgt)

#             preds.append(pred_code)
#             refs.append(ref_code)
#             preds_ids.append(pred_ids)
#             refs_ids.append(ref_ids)

#             # Visualize attention for first example
#             if visualize_attention and att_weights is not None:
#                 src_tokens = [vocab_src.itos[i] for i in src[0].cpu().tolist()]
#                 tgt_tokens = pred_code.split()
#                 plot_attention(att_weights[0].cpu().numpy(), src_tokens, tgt_tokens, title="Attention Example")
#                 visualize_attention = False  # only first example

#     # Compute metrics
#     bleu_scores = [sentence_bleu([r.split()], p.split(), smoothing_function=smooth_fn)
#                    for p, r in zip(preds, refs)]
#     exact_matches = [exact_match(p, r) for p, r in zip(preds, refs)]
#     token_accs = [token_accuracy(p_ids, r_ids) for p_ids, r_ids in zip(preds_ids, refs_ids)]

#     print(f"\n=== {model_name.upper()} Evaluation ===")
#     print(f"Average BLEU: {sum(bleu_scores)/len(bleu_scores):.4f}")
#     print(f"Exact Match: {sum(exact_matches)/len(exact_matches):.4f}")
#     print(f"Token Accuracy: {sum(token_accs)/len(token_accs):.4f}")

# # -----------------------------
# # Main: Load models and evaluate
# # -----------------------------
# def main():
#     # -----------------------------
#     # RNN
#     # -----------------------------
#     rnn_model = RNNSeq2Seq(
#         RNNEncoder(len(train_dataset.src_vocab.stoi), 256, 256),
#         RNNDecoder(len(train_dataset.tgt_vocab.stoi), 256, 256),
#         device
#     ).to(device)
#     rnn_model.load_state_dict(torch.load("rnn_best.pt", map_location=device))
#     evaluate_model(rnn_model, "rnn", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab)

#     # -----------------------------
#     # LSTM
#     # -----------------------------
#     lstm_encoder = LSTMEncoder(len(train_dataset.src_vocab.stoi), 256, 256)
#     lstm_decoder = LSTMDecoder(len(train_dataset.tgt_vocab.stoi), 256, 256)

#     class LSTMSeq2Seq(torch.nn.Module):
#         def __init__(self, enc, dec):
#             super().__init__()
#             self.encoder = enc
#             self.decoder = dec

#         def forward(self, src, tgt, teacher_forcing_ratio=0.5):
#             batch_size, tgt_len = tgt.shape
#             vocab_size = len(train_dataset.tgt_vocab.stoi)
#             outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(device)

#             hidden, cell = self.encoder(src)
#             input = tgt[:, 0]
#             for t in range(1, tgt_len):
#                 output, hidden, cell = self.decoder(input, hidden, cell)
#                 outputs[:, t] = output
#                 top1 = output.argmax(1)
#                 input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1
#             return outputs

#     lstm_seq2seq = LSTMSeq2Seq(lstm_encoder, lstm_decoder).to(device)
#     lstm_seq2seq.load_state_dict(torch.load("lstm_best.pt", map_location=device))
#     evaluate_model(lstm_seq2seq, "lstm", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab)

#     # -----------------------------
#     # Attention
#     # -----------------------------
#     att_model = AttentionSeq2Seq(
#         len(train_dataset.src_vocab.stoi),
#         len(train_dataset.tgt_vocab.stoi),
#         256, 256, device
#     ).to(device)
#     att_model.load_state_dict(torch.load("attention_best.pt", map_location=device))
#     evaluate_model(att_model, "attention", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab,
#                    visualize_attention=True)

# if __name__ == "__main__":
#     main()












# evaluate_models_extended.py
import torch
from torch.utils.data import DataLoader
import yaml
import ast
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from data.dataset import CodeDataset
from models.rnn_seq2seq import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
from models.lstm_seq2seq import Encoder as LSTMEncoder, Decoder as LSTMDecoder
from models.attention_seq2seq import AttentionSeq2Seq

from utils import decode_tokens, exact_match, token_accuracy
from attention_visualization import plot_attention

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smooth_fn = SmoothingFunction().method1

# -----------------------------
# Load config and dataset
# -----------------------------
with open("configs.yaml") as f:
    config = yaml.safe_load(f)

train_dataset = CodeDataset("train", config["dataset"])
val_dataset = CodeDataset("val", config["dataset"],
                          src_vocab=train_dataset.src_vocab,
                          tgt_vocab=train_dataset.tgt_vocab)
test_dataset = CodeDataset("test", config["dataset"],
                           src_vocab=train_dataset.src_vocab,
                           tgt_vocab=train_dataset.tgt_vocab)

# -----------------------------
# Utility functions for error analysis
# -----------------------------
def check_syntax(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

def check_indentation(code):
    lines = code.split("\n")
    for line in lines:
        stripped = line.lstrip()
        if stripped and len(line) - len(stripped) % 4 != 0:
            return False
    return True

def check_operator_variable_mismatch(pred_tokens, ref_tokens):
    # simple heuristic: check if operators or variable names are missing/mismatch
    operators = set(["+", "-", "*", "/", "=", ">", "<", "==", ">=", "<="])
    mismatches = 0
    for pt, rt in zip(pred_tokens, ref_tokens):
        if (pt in operators or rt in operators or pt.isidentifier() or rt.isidentifier()) and pt != rt:
            mismatches += 1
    return mismatches

# -----------------------------
# Evaluate model
# -----------------------------
def evaluate_model_extended(model, model_name, dataset, vocab_src, vocab_tgt, visualize_attention=False):
    model.eval()
    preds, refs, preds_ids, refs_ids = [], [], [], []
    syntax_errors = 0
    indent_errors = 0
    operator_var_errors = 0
    docstring_lengths = []
    metrics_by_length = {}

    attention_examples = 3
    att_count = 0

    with torch.no_grad():
        for src, tgt in dataset:
            src, tgt = src.unsqueeze(0).to(device), tgt.unsqueeze(0).to(device)

            # Forward pass
            output = model(src, tgt, teacher_forcing_ratio=0)

            att_weights = getattr(model, "last_attention", None)

            pred_ids = output.argmax(-1)[0].cpu().tolist()
            ref_ids = tgt[0].cpu().tolist()

            pred_code = decode_tokens(pred_ids, vocab_tgt)
            ref_code = decode_tokens(ref_ids, vocab_tgt)

            preds.append(pred_code)
            refs.append(ref_code)
            preds_ids.append(pred_ids)
            refs_ids.append(ref_ids)

            # Error analysis
            if not check_syntax(pred_code):
                syntax_errors += 1
            if not check_indentation(pred_code):
                indent_errors += 1
            operator_var_errors += check_operator_variable_mismatch(pred_code.split(), ref_code.split())

            # Docstring length
            src_tokens = [vocab_src.itos[i] for i in src[0].cpu().tolist()]
            doc_len = len(src_tokens)
            docstring_lengths.append(doc_len)

            # Metrics by length bucket
            length_bucket = doc_len // 5  # bucket size of 5 tokens
            if length_bucket not in metrics_by_length:
                metrics_by_length[length_bucket] = {"bleu": [], "exact": [], "token_acc": []}

            bleu = sentence_bleu([ref_code.split()], pred_code.split(), smoothing_function=smooth_fn)
            exact = exact_match(pred_code, ref_code)
            token_acc = token_accuracy(pred_ids, ref_ids)
            metrics_by_length[length_bucket]["bleu"].append(bleu)
            metrics_by_length[length_bucket]["exact"].append(exact)
            metrics_by_length[length_bucket]["token_acc"].append(token_acc)

            # Attention visualization (up to 3 examples)
            if visualize_attention and att_weights is not None and att_count < attention_examples:
                tgt_tokens = pred_code.split()
                plot_attention(att_weights[0].cpu().numpy(), src_tokens, tgt_tokens,
                               title=f"{model_name.upper()} Attention Example {att_count+1}")
                att_count += 1

    # Aggregate metrics
    avg_bleu = sum([sentence_bleu([r.split()], p.split(), smoothing_function=smooth_fn) 
                    for p, r in zip(preds, refs)]) / len(preds)
    avg_exact = sum([exact_match(p, r) for p, r in zip(preds, refs)]) / len(preds)
    avg_token_acc = sum([token_accuracy(p_ids, r_ids) for p_ids, r_ids in zip(preds_ids, refs_ids)]) / len(preds)

    print(f"\n=== {model_name.upper()} Evaluation ===")
    print(f"Average BLEU: {avg_bleu:.4f}")
    print(f"Exact Match: {avg_exact:.4f}")
    print(f"Token Accuracy: {avg_token_acc:.4f}")
    print(f"Syntax Errors: {syntax_errors} / {len(dataset)}")
    print(f"Indentation Errors: {indent_errors} / {len(dataset)}")
    print(f"Operator/Variable Errors: {operator_var_errors}")

    # Print metrics per docstring length bucket
    print("\nMetrics by Docstring Length (bucket size=5 tokens):")
    for bucket in sorted(metrics_by_length.keys()):
        bleu_vals = metrics_by_length[bucket]["bleu"]
        exact_vals = metrics_by_length[bucket]["exact"]
        token_vals = metrics_by_length[bucket]["token_acc"]
        print(f"Length {bucket*5}-{(bucket+1)*5-1}: BLEU={sum(bleu_vals)/len(bleu_vals):.4f}, "
              f"Exact={sum(exact_vals)/len(exact_vals):.4f}, TokenAcc={sum(token_vals)/len(token_vals):.4f}")

# -----------------------------
# Main function to load all models and evaluate
# -----------------------------
def main():
    # -----------------------------
    # RNN
    # -----------------------------
    rnn_model = RNNSeq2Seq(
        RNNEncoder(len(train_dataset.src_vocab.stoi), 256, 256),
        RNNDecoder(len(train_dataset.tgt_vocab.stoi), 256, 256),
        device
    ).to(device)
    rnn_model.load_state_dict(torch.load("rnn_best.pt", map_location=device))
    evaluate_model_extended(rnn_model, "rnn", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab)

    # -----------------------------
    # LSTM
    # -----------------------------
    lstm_encoder = LSTMEncoder(len(train_dataset.src_vocab.stoi), 256, 256)
    lstm_decoder = LSTMDecoder(len(train_dataset.tgt_vocab.stoi), 256, 256)

    class LSTMSeq2Seq(torch.nn.Module):
        def __init__(self, enc, dec):
            super().__init__()
            self.encoder = enc
            self.decoder = dec

        def forward(self, src, tgt, teacher_forcing_ratio=0.5):
            batch_size, tgt_len = tgt.shape
            vocab_size = len(train_dataset.tgt_vocab.stoi)
            outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(device)

            hidden, cell = self.encoder(src)
            input = tgt[:, 0]
            for t in range(1, tgt_len):
                output, hidden, cell = self.decoder(input, hidden, cell)
                outputs[:, t] = output
                top1 = output.argmax(1)
                input = tgt[:, t] if torch.rand(1).item() < teacher_forcing_ratio else top1
            return outputs

    lstm_seq2seq = LSTMSeq2Seq(lstm_encoder, lstm_decoder).to(device)
    lstm_seq2seq.load_state_dict(torch.load("lstm_best.pt", map_location=device))
    evaluate_model_extended(lstm_seq2seq, "lstm", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab)

    # -----------------------------
    # Attention
    # -----------------------------
    att_model = AttentionSeq2Seq(
        len(train_dataset.src_vocab.stoi),
        len(train_dataset.tgt_vocab.stoi),
        256, 256, device
    ).to(device)
    att_model.load_state_dict(torch.load("attention_best.pt", map_location=device))
    evaluate_model_extended(att_model, "attention", test_dataset, train_dataset.src_vocab, train_dataset.tgt_vocab,
                           visualize_attention=True)

if __name__ == "__main__":
    main()

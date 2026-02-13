This project implements three Seq2Seq models for generating source code from natural language descriptions:
i.RNN-based Seq2Seq
ii.LSTM-based Seq2Seq
iii.Attention-based Seq2Seq

Install dependencies:
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

Train models : python test_all_models.py (python train.py --model rnn, python train.py --model lstm, python train.py --model attention)
Best models saved as : rnn_best.pt, lstm_best.pt, attention_best.pt
Loss values are saved as : rnn_losses.pt, lstm_losses.pt, attention_losses.pt

Visualize attention heatmaps : python attention_visualization.py
This generates a heatmap showing alignment between : Docstring tokens (input), Generated code tokens (output)

All hyperparameters are defined in: configs.yaml







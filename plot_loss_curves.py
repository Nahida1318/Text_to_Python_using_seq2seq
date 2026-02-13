import torch
import matplotlib.pyplot as plt

# Load losses (example for separate files)
rnn_losses = torch.load("rnn_losses.pt")
lstm_losses = torch.load("lstm_losses.pt")
att_losses = torch.load("attention_losses.pt")

train_rnn, val_rnn = rnn_losses['train_rnn'], rnn_losses['val_rnn']
train_lstm, val_lstm = lstm_losses['train_lstm'], lstm_losses['val_lstm']
train_att, val_att = att_losses['train_attention'], att_losses['val_attention']

epochs = range(1, len(train_rnn)+1)

plt.figure(figsize=(10,6))
plt.plot(epochs, train_rnn, 'r-', label='RNN Train')
plt.plot(epochs, val_rnn, 'r--', label='RNN Val')
plt.plot(epochs, train_lstm, 'g-', label='LSTM Train')
plt.plot(epochs, val_lstm, 'g--', label='LSTM Val')
plt.plot(epochs, train_att, 'b-', label='Attention Train')
plt.plot(epochs, val_att, 'b--', label='Attention Val')

plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training & Validation Loss Curves')
plt.legend()
plt.grid(True)

# Save plot instead of showing
plt.savefig("loss_curves.png")
print("Loss curves saved as loss_curves.png")

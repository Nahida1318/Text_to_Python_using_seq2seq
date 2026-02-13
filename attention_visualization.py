import matplotlib.pyplot as plt
import seaborn as sns

def plot_attention(attention, src_tokens, tgt_tokens):
    plt.figure(figsize=(10,8))
    sns.heatmap(attention, xticklabels=src_tokens,
                yticklabels=tgt_tokens, cmap="viridis")
    plt.xlabel("Docstring")
    plt.ylabel("Generated Code")
    plt.show()





# attention_visualization.py
import matplotlib.pyplot as plt
import seaborn as sns

def plot_attention(attention, src_tokens, tgt_tokens, title="Attention Heatmap"):
    """
    attention: [tgt_len, src_len]
    src_tokens: list of docstring tokens
    tgt_tokens: list of generated code tokens
    """
    plt.figure(figsize=(10,8))
    sns.heatmap(attention, xticklabels=src_tokens, yticklabels=tgt_tokens, cmap="viridis")
    plt.xlabel("Docstring Tokens")
    plt.ylabel("Generated Code Tokens")
    plt.title(title)
    plt.show()

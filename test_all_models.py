# test_all_models.py
import subprocess

models = ["rnn", "lstm", "attention"]

for model in models:
    print("=" * 50)
    print(f"Training model: {model.upper()}")
    print("=" * 50)
    
    # Run train.py for each model
    subprocess.run(["python", "train.py", "--model", model])

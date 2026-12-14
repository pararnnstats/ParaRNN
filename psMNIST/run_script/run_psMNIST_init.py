import sys
import subprocess
import argparse
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--epochs", type=int, default=400)
parser.add_argument("--lr", type=float, default=0.0002)
args = parser.parse_args()


models = [
    "pytorch_rnn",
    "pytorch_rnn_identity_init",
    "pytorch_rnn_r4",

    "pytorch_lstm",
    "pytorch_lstm_identity_init",
    "pytorch_lstm_r4",

    "pytorch_gru",
    "pytorch_gru_identity_init",
    "pytorch_gru_r4"
]


for model in models:

    print(f"\nRunning {model}", flush=True)

    cmd = [
        sys.executable,
        str(ROOT_DIR / "exp" / "psMNIST_task_init.py"),
        "--model", model,
        "--num_layers", "2",
        "--hidden_size", "128",
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--clip", "1",
        "--dropout", "0.1",
        "--dropout_rnn", "0.1",
        "--batch_train", "32",
        "--batch_test", "512",
        "--log_interval", "500",
        "--gpu", str(args.gpu),
        "--pth", str(ROOT_DIR / "result" / "figure3")
    ]

    subprocess.run(cmd, check=True, cwd=ROOT_DIR)
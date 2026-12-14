import numpy as np
import pandas as pd
from timesfm3 import TimesFM3Evaluator, ModelConfig
import argparse

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from data.data_reader_xl import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="ETTh1")
parser.add_argument("--seq_len", type=int, default=48)
parser.add_argument("--pred_len", type=int, default=24)
args = parser.parse_args()

data_parser = {
    'ETTh1':{'data':'ETTh1.csv','T':'OT','M':[7,7,7],'S':[1,1,1],'MS':[7,7,1]},
    'ETTh2':{'data':'ETTh2.csv','T':'OT','M':[7,7,7],'S':[1,1,1],'MS':[7,7,1]},
    'ETTm1':{'data':'ETTm1.csv','T':'OT','M':[7,7,7],'S':[1,1,1],'MS':[7,7,1]},
    'ETTm2':{'data':'ETTm2.csv','T':'OT','M':[7,7,7],'S':[1,1,1],'MS':[7,7,1]},
    'WTH':{'data':'WTH.csv','T':'WetBulbCelsius','M':[12,12,12],'S':[1,1,1],'MS':[12,12,1]},
    'ECL':{'data':'ECL.csv','T':'MT_320','M':[321,321,321],'S':[1,1,1],'MS':[321,321,1]},
    'Solar':{'data':'solar_AL.csv','T':'POWER_136','M':[137,137,137],'S':[1,1,1],'MS':[137,137,1]},
}

data_dict = {
    'ETTh1':Dataset_ETT_hour,
    'ETTh2':Dataset_ETT_hour,
    'ETTm1':Dataset_ETT_minute,
    'ETTm2':Dataset_ETT_minute,
    'WTH':Dataset_Custom,
    'ECL':Dataset_Custom,
    'Solar':Dataset_Custom,
    'custom':Dataset_Custom,
}

ROOT_PATH = f"{ROOT_DIR}/data/raw_data"
DATA_PATH = data_parser[args.dataset]['data']

SEQ_LEN = args.seq_len
PRED_LEN = args.pred_len
FEATURES = "M"  # "S" for OT only; "M" for all variables

# Load the existing data reader.
test_ds = data_dict[args.dataset](
    root_path=ROOT_PATH,
    flag="test",
    size=[SEQ_LEN, 0, PRED_LEN],
    features=FEATURES,
    data_path=DATA_PATH,
    target=data_parser[args.dataset]['T'],
    scale=True,
    inverse=False,
    timeenc=0,
    freq="h",
)

test_data = test_ds.get_dataset()[0]
test_data = np.asarray(test_data, dtype=np.float32)

# Load the pretrained TimesFM 3.0 model.
config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        device="cuda"
    )
forecaster = TimesFM3Evaluator(config)

# Rolling-window evaluation.
# Process chunks to avoid storing too many contexts at once.
all_pred = []
all_true = []

num_windows = len(test_data) - SEQ_LEN - PRED_LEN + 1
chunk_size = 32

for start in range(0, num_windows, chunk_size):
    end = min(start + chunk_size, num_windows)

    contexts = []
    targets = []

    for i in range(start, end):
        context = test_data[i:i + SEQ_LEN]  # (L, C)
        future = test_data[
            i + SEQ_LEN:i + SEQ_LEN + PRED_LEN
        ]  # (H, C)

        if FEATURES == "S":
            # Univariate: (L,)
            contexts.append(context[:, 0])
        else:
            # Multivariate: (C, L)
            contexts.append(context.T)

        targets.append(future.T)  # (C, H)

    outputs = list(
        forecaster.predict_batch(
            contexts=contexts,
            horizon=PRED_LEN,
            use_symmetric_averaging=False,
        )
    )

    for output, target in zip(outputs, targets):
        pred = np.asarray(output.forecast)

        if FEATURES == "S":
            pred = pred.reshape(1, -1)

        # Both prediction and target now have shape (C, H).
        all_pred.append(pred)
        all_true.append(target)

pred = np.stack(all_pred)  # (N, C, H)
true = np.stack(all_true)  # (N, C, H)

mse = np.mean((pred - true) ** 2)
mae = np.mean(np.abs(pred - true))

print(f'Prediction shape: {pred.shape}')
print(f"Dataset: {args.dataset}")
print(f"Features: {FEATURES}")
print(f"Context length: {SEQ_LEN}")
print(f"Prediction length: {PRED_LEN}")
print(f"Number of windows: {num_windows}")
print(f"MSE (standardized scale): {mse:.6f}")
print(f"MAE (standardized scale): {mae:.6f}")
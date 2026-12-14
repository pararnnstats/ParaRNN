# TimesFM-3

This folder reproduces the zero-shot TimesFM-3 forecasting results reported in the Supplementary Material. The pretrained model is evaluated directly without fine-tuning. Each of the 16 dataset and prediction horizon settings is evaluated once.

## Requirements and installation

Python 3.10 or later, a CUDA-enabled PyTorch installation, and an NVIDIA GPU are required for the supplied evaluation script. Internet access is required for the initial package and pretrained checkpoint downloads.

Install the official TimesFM package from the official GitHub repository (in a separate directory outside this reproducibility package):

```bash
git clone https://github.com/google-research/timesfm.git
cd timesfm
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[torch]" pandas
git rev-parse HEAD
```

Use a CUDA-enabled PyTorch build compatible with the GPU and driver; consult https://pytorch.org/get-started/locally/ if necessary. Verify the installation:

```bash
python -c "import torch; from timesfm3 import TimesFM3Evaluator, ModelConfig; print(torch.__version__, torch.cuda.is_available())"
```

The distribution is named `timesfm`, while the TimesFM-3 API is imported from `timesfm3`. The evaluation script loads the pretrained checkpoint `google/timesfm-3.0-pytorch` from Hugging Face automatically on first use. Review its model license before use.

- Official repository: https://github.com/google-research/timesfm
- Pretrained model: https://huggingface.co/google/timesfm-3.0-pytorch

For exact reproducibility, use the package version or Git commit and checkpoint revision used in the original experiments. Record these together with the Python, PyTorch and CUDA versions; the original versions are not specified in the current code.

## Data

The script uses the existing data readers in `../data/data_reader_xl.py`. Place the following CSV files in `../data/raw_data/`:

- ETTh1.csv
- ETTh2.csv
- ETTm1.csv
- WTH.csv

Use the same datasets as the other forecasting experiments. See the parent forecasting README for data acquisition. The data readers use the chronological ETT split of 12/4/4 30-day months and the WTH split of 70%/10%/20%. Standardization is fitted on the training data.

## Run experiments

From this folder, with the TimesFM environment activated, run:

```bash
python run.py
```

The runner evaluates all of the following (input length, prediction length) combinations:

| Dataset | Settings                                   |
| ------- | ------------------------------------------ |
| ETTh1   | (48, 24), (96, 48), (168, 168), (336, 336) |
| ETTh2   | (48, 24), (96, 48), (168, 168), (336, 336) |
| ETTm1   | (48, 24), (96, 48), (288, 96), (672, 288)  |
| WTH     | (48, 24), (96, 48), (168, 168), (336, 336) |

To evaluate a single setting, for example:

```bash
python exp.py --dataset ETTh1 --seq_len 48 --pred_len 24
```

The runner defaults to GPU 0. To select another GPU, use, for example:

```bash
CUDA_VISIBLE_DEVICES=1 python run.py
```

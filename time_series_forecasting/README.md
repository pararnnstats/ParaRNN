# Time Series Forecasting

This folder contains the code for the multivariate time series forecasting experiments in Section 6.2 of the manuscript, reproducing the Vanilla/Para model results in Table 1(a), the detailed forecasting results in the Supplementary Material, and the recurrence feature analysis in Figure 1(b).

## Data and code

The four datasets (ETTh1, ETTh2, ETTm1, and WTH) are available from the [Informer repository](https://github.com/zhouhaoyi/Informer2020). Place the corresponding CSV files in `data/raw_data/`. The data loaders perform chronological splitting and normalization using the training data.

- `config/`: experiment configurations.
- `model/`: model implementations.
- `data/`, `exp/`, and `utils/`: data processing, training, evaluation, and supporting functions.
- `run_script/`: scripts for running all forecasting settings.
- `eigenval_analysis/`: eigenvalue analysis of trained vanilla models.
- `TimesFM/`: zero-shot TimesFM-3 forecasting experiments; see the corresponding [README](TimesFM/README.md).

## Run the forecasting experiments

After installing the dependencies specified in the main repository, run the following commands from this folder:

```bash
python run_script/run_rnn.py
python run_script/run_lstm.py
python run_script/run_gru.py
python run_script/run_brt.py
```

Each script runs the corresponding Vanilla and Para models on all four datasets and prediction horizons, with three replicates per setting. The experiments were conducted on an NVIDIA V100 or 3090 GPU.

## Recurrence feature analysis (Figure 1(b))

The eigenvalue analysis is implemented in `eigenval_analysis/eigen.py`. Run the corresponding forecasting experiments first to obtain the trained checkpoints.

The script accepts the full absolute checkpoint paths as input arguments and automatically identifies the model and dataset from the experiment directory structure.

To analyze a single checkpoint, run:

```bash
python eigenval_analysis/eigen.py --checkpoint /absolute/path/to/ckp_best.pt
```

Replace the example paths with the actual generated checkpoint paths, retaining the original experiment directory structure. The checkpoint directory layouts are:

- RNN, LSTM and GRU: `checkpoints/<model>/<dataset>/<setting>/ckp_best.pt`.
- BRT: `checkpoints/<dataset>/<setting>/checkpoint.pt`.

For the complete analysis, provide the corresponding checkpoints for vanilla RNN, LSTM, GRU, and BRT on all four datasets.

The script computes the eigenvalues of the recurrent weight matrices (the recurrent query, key and value matrices for BRT) and records the numbers of real and complex eigenvalues, together with the numbers of approximately matching eigenvalue pairs. The results are saved in `eigenval_analysis/ETT_eigen.txt` by default.

# Permuted sequential MNIST (psMNIST)

This folder contains the code for the psMNIST classification experiments (classification results, panel (b)) and the recurrent weight initialization experiment (Figure 3) in the main manuscript.

## Requirements and data

Python and the packages PyTorch, torchvision, NumPy and configargparse are required. The experiments use a single NVIDIA 3090 GPU.

The MNIST data are included in `data/MNIST/`. The training data are split into 57,000 training and 3,000 validation samples; the test set contains 10,000 samples.

## Classification experiments

From the `psMNIST/` directory, run:

```bash
python run_script/run_psMNIST_rnn.py
python run_script/run_psMNIST_lstm.py
python run_script/run_psMNIST_gru.py
python run_script/run_psMNIST_brt.py
```

Each script runs the corresponding vanilla and parallel models for 10 replications. The settings are specified in the run scripts and, for BRT/ParaBRT, in `model/modify_xl/config_xl.yaml`.

## Recurrent weight initialization experiment (Figure 3)

This experiment compares three initialization schemes for the recurrent weight matrices of two-layer vanilla RNN, LSTM and GRU models with hidden size 128:

- Random: default PyTorch initialization.
- Identity: identity matrix initialization.
- R4: block-diagonal initialization with 16 real Jordan blocks of size 4 and 16 real representations of complex Jordan blocks of size 4.

The initialization-specific model classes are included in `model/rnn_model.py`, `model/lstm_model.py` and `model/gru_model.py`. For LSTM and GRU, the recurrent matrices of each gate are initialized separately. The initialized matrices remain unrestricted during training.

To run all nine combinations of models and initialization schemes, execute from the `psMNIST/` directory:

```bash
python run_script/run_psMNIST_init.py --gpu 0
```

The model and training settings are specified in `run_script/run_psMNIST_init.py`. The experiment uses the shared data loader in `utils.py` and the separate training task `exp/psMNIST_task_init.py`, which retains a constant learning rate and saves the input and recurrent weight matrices at initialization and after each training epoch.

The saved training history and weight matrices are used for the recurrence feature analysis in Figure 3.

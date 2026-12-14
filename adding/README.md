# Adding-problem simulation

This folder contains the adding-problem experiments in the Supplementary Material.

## Requirements and data

Python with PyTorch and NumPy is required. Full experiments use one NVIDIA GPU. The software environment is specified in `../environment.yml`.

Inputs are generated during training. Each sequence contains random values and two markers; the target is the sum of the marked values. No data files are needed.

## Run experiments

From the `adding/` directory, run:

```bash
python run_script/run_lstm.py
python run_script/run_gru.py
```

Each script compares the vanilla and parallel models for sequence lengths 100 and 500, with 10 replications. Models have one recurrent layer and hidden size 128. Parallel models use block size 2 and no additional feedforward aggregation. ParaLSTM uses blockwise normal initialization (`--model paralstm`). Training uses 60,000 updates with Adam; the initial learning rate is 0.002 and decreases tenfold every 20,000 updates.

Settings are written directly in the two run scripts. Use `--gpu 0` to select a GPU and `--dry-run` to print commands. Optional `--seed` and `--length` select individual runs.

For the other recorded learning-rate and optimizer studies, use `run_script/run_adding.py`; run it with `--help` to list the options.

Logs and checkpoints are saved under `result/<study>/` and `checkpoints/<study>/`, respectively.

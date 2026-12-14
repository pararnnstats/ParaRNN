# Simulation experiments

This folder contains the general simulation in Section 6.1 and the small-sample, single-series and noise-variance experiments in the Supplementary Material.

## Requirements and data

Python with PyTorch, NumPy and statsmodels is required. Full experiments use one NVIDIA GPU. Package versions are specified in `../environment.yml`.

Inputs are generated from an ARMA(1,1) process with coefficients 0.7 and 0.3. A recurrent teacher generates ten outputs with Gaussian observation noise. No data files are needed.

## Run experiments

From the `simulation/` directory, run:

```bash
python run_script/run_replicate.py
python run_script/run_replicate_var5.py
python run_script/run_single_series.py
```

The first script uses noise variance 1, spectral radii 1/1.2/1.5, and training sizes 5,000/10,000/20,000/40,000. The second uses variance 5, radius 1 and 40,000 training samples. The third uses one continuous series, radius 1 and the four training sizes. Each setting has 25 replications and eight block sizes, with at most 500 epochs.

Settings are written in the run scripts. Use `--gpu 0` to select a GPU and `--dry-run` to print commands. For the main 40,000-sample experiment, use `run_replicate.py --rho 1 --ntrain 40000`.

Logs are saved under `result/`. Single-series checkpoints and generated data are saved under `checkpoints/single/` and `data/cache/single/`. Run `python run_script/summarize_results.py` to calculate mean test MSEs and sample standard deviations in `result/summary.csv`.

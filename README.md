# ParaRNN: An Interpretable and Parallelizable Recurrent Neural Network for Time-Dependent Data

This repository contains code for the computational experiments associated with the manuscript and its Supplementary Material. Experiment-specific instructions are provided in the README files linked below.

## Repository structure

| Directory                            | Experiment and corresponding results                                                                                             | Documentation                                      |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `simulation/` | General simulation (Section 6.1), with small-sample, single-series, and noise-variance experiments in the Supplementary Material | [README](simulation/README.md) |
| `adding/` | Adding-problem experiments in the Supplementary Material | [README](adding/README.md) |
| `simulation_time/`                 | Computational efficiency simulation (timing curves in Figure 2(c))                                                               | [README](simulation_time/README.md)                 |
| `time_series_forecasting/`         | Multivariate time series forecasting (Section 6.2, Table 1(a), and the detailed forecasting table in the Supplementary Material) | [README](time_series_forecasting/README.md)         |
| `time_series_forecasting/TimesFM/` | Zero-shot TimesFM-3 forecasting results in the Supplementary Material                                                            | [README](time_series_forecasting/TimesFM/README.md) |
| `psMNIST/`                         | Permuted sequential MNIST classification (Table 1(b)), and the evolution of recurrence feature types (Figure 3)                  | [README](psMNIST/README.md)                         |
| `CIFAR10+EigenWorms/`              | Pixel-by-pixel CIFAR-10, noise-padded CIFAR-10, and EigenWorms classification (Table 1(c)–(e))                                  | [README](CIFAR10%2BEigenWorms/README.md)            |

## Software and computational requirements

The experiments are implemented in Python using PyTorch and CUDA. The timing experiments additionally use custom CUDA implementations. GPU requirements and experiment-specific instructions are provided in the corresponding README files.

The software dependencies and package versions are specified in the following Conda environment files:

- `environment.yml`: environment for the main experiments.
- `environment_timesfm.yml`: separate environment for the TimesFM-3 evaluation.

## Data availability and documentation

All real datasets used in this study are publicly available. Refer to the following original or authoritative dataset documentation for variable definitions, data formats, class labels, and measurement units, where applicable.

| Dataset             | Data source and documentation                                                                                                                                                                                                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ETTh1, ETTh2, ETTm1 | [Official ETDataset documentation](https://github.com/zhouhaoyi/ETDataset#ett-small)                                                                                                                                                                     |
| WTH                 | [Informer repository](https://github.com/zhouhaoyi/Informer2020) and [NOAA Local Climatological Data documentation](https://www.ncei.noaa.gov/pub/data/cdo/documentation/LCD_documentation.pdf) for general meteorological variable definitions and units |
| MNIST               | [MNIST dataset documentation](https://www.tensorflow.org/datasets/catalog/mnist) and [original file-format documentation and download mirror](https://github.com/cvdfoundation/mnist)                                                                     |
| CIFAR-10            | [Official CIFAR-10 documentation](https://www.cs.toronto.edu/~kriz/cifar.html)                                                                                                                                                                           |
| EigenWorms          | [UEA Time Series Classification Archive](https://www.timeseriesclassification.com/description.php?Dataset=EigenWorms)                                                                                                                                    |

For the exact benchmark files, data acquisition, experiment-specific data splits and preprocessing, refer to the experiment README files linked above and their data-loading scripts. The NOAA document is general reference material; the Informer benchmark file is the input used for WTH. The timing simulation generates its own inputs and requires no external dataset.

## Running the experiments

Each experiment can be run independently from its corresponding directory. Follow the installation, data preparation, and execution instructions in the linked README files. The forecasting experiments and TimesFM-3 evaluation use the same source datasets.

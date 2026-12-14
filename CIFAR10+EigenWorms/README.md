# Sequential CIFAR-10, noise-padded CIFAR-10 and EigenWorms

This folder contains the code for panels (c)–(e) of the classification results in the main manuscript.

## Requirements and data

Python with CUDA-enabled PyTorch, torchvision, NumPy, configargparse and einops is required. The supplied run scripts use up to four GPUs (NVIDIA V100 or 3090 in the experiments).

CIFAR-10 is downloaded automatically into `data/` if needed. The training set is split into 47,000 training and 3,000 validation samples; the test set contains 10,000 samples.

For EigenWorms, place the original processed arrays `trainx.npy`, `trainy.npy`, `validx.npy`, `validy.npy`, `testx.npy` and `testy.npy` under `data/EigenWorms/`. The intended split is 181/39/39.

## Run experiments

From the experiment folder, run:

```bash
python run_script/run_seqCIFAR10.py
python run_script/run_noiseCIFAR10.py
python run_script/run_eigenworm.py
```

The model settings are specified in the run scripts and the BRT YAML files under `model/modify_xl/`. Logs and checkpoints will be saved under `result/<task>/` and `checkpoints/<task>/`.

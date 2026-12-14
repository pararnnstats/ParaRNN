# Computational efficiency simulation

This folder contains the timing experiments for Figure 2(c) of the main manuscript. Two versions of implementation are provided.

## Requirements

Python, CUDA-enabled PyTorch, NumPy and CuPy are required. The original implementation also requires pynvrtc. Experiments use an NVIDIA V100 or RTX 3090 GPU. No external data are required.

## Run experiments

Run the following commands from the `simulation_time/` directory.

### Original implementation (Figure 2(c), timing curves)

```bash
python C_impl/run_c_impl.py
```

Results are appended to `C_impl/result/sl128_d128_bsz8_st100.txt`. The first block-size-1 entry is a warm-up and should be excluded. The remaining entries report the mean and standard deviation of forward, backward and combined execution times over 100 runs.

### CUDA implementation

```bash
python cuda_impl/time_cuda_impl.py --backend custom_cuda --steps 100 --repeats 3 --cuda-graph --out cuda_impl/result/timing_graph_custom_cuda.csv
```

It uses sequence length 128, hidden size 128, batch size 8, and block sizes 1, 2, 4, 8, 16, 32, 64 and 128. The CSV file reports timing statistics in milliseconds for each repetition.

To see the performance without using CUDA graph, run the following:

```Shell
python cuda_impl/time_cuda_impl.py --backend custom_cuda --steps 100 --repeats 3 --out cuda_impl/result/timing_custom_cuda.csv
```

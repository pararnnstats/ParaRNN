import argparse
import csv
import gc
import random
from pathlib import Path

import numpy as np
import torch

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cuda-graph', action='store_true',
                   help='CUDA Graph replay timing of forward and forward+backward; backward is estimated by subtraction')
    p.add_argument('--graph-replays', type=int, default=20,
                   help='Replays per event interval in CUDA Graph mode')
    p.add_argument('--mode', choices=['layer'], default='layer')
    p.add_argument('--hidden-size', type=int, default=128)
    p.add_argument('--seq-len', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--block-sizes', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--gpu', type=int, default=0, help='CUDA index after CUDA_VISIBLE_DEVICES filtering')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--activation', choices=['relu', 'tanh', 'sigmoid'], default='relu')
    p.add_argument('--backend', choices=['cublaslt_fixed', 'cublas', 'custom_cuda'], default='custom_cuda')
    p.add_argument('--num-layers', type=int, default=2)
    p.add_argument('--input-size', type=int, default=1)
    p.add_argument('--mlp-size', type=int, default=128)
    p.add_argument('--ffn', action=argparse.BooleanOptionalAction, default=True,
                   help='FFN aggregation in psmnist mode; ignored in layer mode')
    p.add_argument('--dropout-rnn', type=float, default=0.0)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--nclasses', type=int, default=10)
    p.add_argument('--out', type=Path, default=ROOT_DIR/'pararnn_timing.csv')
    return p.parse_args()


def build_model(args, bs, device):
    # These are the exact classes used by the uploaded current implementation.
    if args.mode == 'layer':
        from model.pararnn_new import ParaRNNLayer
        return ParaRNNLayer(hidden_size=args.hidden_size, bs=bs,
                            activation=args.activation, input_size=args.hidden_size,
                            input_projection=False, device=device, dtype=torch.float32)
    else:
        raise NotImplementedError('psmnist mode is not implemented in this benchmark')


def run_trial(model, inputs, args, device):
    """Return separate forward/backward GPU event times in milliseconds."""
    model.train()

    def iteration(measure):
        # Outside the timed regions, but keeps the same gradient accumulation policy.
        model.zero_grad(set_to_none=True)
        if measure:
            f0, f1, b0, b1 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            f0.record()
        outputs = model(inputs)
        if measure:
            f1.record()

        # Scalar loss outside the two timed regions, so measured operations
        # represent the *model* rather than a particular loss function.
        loss = outputs.float().square().mean()
        if measure:
            b0.record()
        loss.backward()
        if measure:
            b1.record()
            b1.synchronize()  # ensures both event intervals have completed
            return f0.elapsed_time(f1), b0.elapsed_time(b1)
        return None

    for _ in range(args.warmup):
        iteration(False)
    torch.cuda.synchronize(device)

    rows = []
    for _ in range(args.steps):
        rows.append(iteration(True))
    return np.asarray(rows, dtype=np.float64)



def run_graph_trial(model, inputs, args, device):
    """CUDA Graph timing: forward and forward+backward captured separately.

    The backward estimate is (full-step time - forward-only time).
    Graph capture may be unsupported for a particular GEMM backend/version.
    """
    model.train()
    # Avoid nondeterministic dropout consuming RNG differently between the two
    # captures when interpreting backward = total - forward. In psmnist mode,
    # graph replay includes the requested dropout; timings are approximate.

    def forward_only():
        return model(inputs)

    def forward_backward():
        # In-place zeroing is graph-safe and ensures gradients do not grow
        # across graph replays. Use populated grad buffers, not set_to_none.
        model.zero_grad(set_to_none=False)
        y = model(inputs)
        y.float().square().mean().backward()

    # Warm on a side stream, as recommended for PyTorch CUDA graph capture.
    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(max(3, args.warmup)):
            forward_backward()
        for _ in range(max(3, args.warmup)):
            forward_only()
    torch.cuda.current_stream(device).wait_stream(side_stream)
    torch.cuda.synchronize(device)

    # Keep graph and model/input allocations alive throughout replay.
    graph_fwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_fwd):
        output_fwd = forward_only()
    graph_step = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_step):
        forward_backward()
    torch.cuda.synchronize(device)

    def bench(graph):
        # A single replay can be too short for reliable event resolution.
        # Replay multiple times between events, dividing by the replay count.
        samples = []
        for _ in range(args.steps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.graph_replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / args.graph_replays)
        return np.asarray(samples, dtype=np.float64)

    # Alternate run order on repetitions at the outer level if comparing many
    # trials. Both captures execute on the same stream/device.
    fwd = bench(graph_fwd)
    total = bench(graph_step)
    # These are separately timed graph replays: subtraction is an estimate,
    # not a directly timed backward interval.
    backward_est = total - fwd
    return np.column_stack((fwd, backward_est)), total


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for GPU event timing')
    if args.steps < 1 or args.repeats < 1 or args.warmup < 0 or args.graph_replays < 1:
        raise ValueError('steps/repeats must be positive and warmup nonnegative')
    if any(bs <= 0 or args.hidden_size % bs for bs in args.block_sizes):
        raise ValueError('Each block size must be a positive divisor of hidden-size')

    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    from model.pararnn_new import set_gemm_backend
    set_gemm_backend(args.backend)
    print(f'GPU: {torch.cuda.get_device_name(device)}')
    print(f'Mode={args.mode}, backend={args.backend}, cuda_graph={args.cuda_graph}, T={args.seq_len}, '
          f'B={args.batch_size}, hidden={args.hidden_size}, '
          f'FFN={args.ffn if args.mode == "psmnist" else "N/A"}')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = ['mode', 'backend', 'cuda_graph', 'block_size', 'num_blocks', 'repeat',
              'forward_mean_ms', 'forward_std_ms', 'backward_mean_ms',
              'backward_std_ms', 'sum_mean_ms', 'sum_std_ms']
    all_records = []

    for bs in args.block_sizes:
        for rep in range(args.repeats):
            # Same input across block sizes and repetitions; no data loading.
            torch.manual_seed(args.seed)
            inputs = torch.randn(args.seq_len, args.batch_size,
                                 args.hidden_size if args.mode == 'layer' else args.input_size,
                                 device=device, dtype=torch.float32)
            torch.manual_seed(args.seed + rep)
            model = build_model(args, bs, device)
            if args.cuda_graph:
                arr, sums = run_graph_trial(model, inputs, args, device)
            else:
                arr = run_trial(model, inputs, args, device)
                sums = arr[:, 0] + arr[:, 1]
            record = dict(mode=args.mode, backend=args.backend, cuda_graph=args.cuda_graph,
                          block_size=bs, num_blocks=args.hidden_size // bs,
                          repeat=rep + 1,
                          forward_mean_ms=arr[:, 0].mean(),
                          forward_std_ms=arr[:, 0].std(ddof=0),
                          backward_mean_ms=arr[:, 1].mean(),
                          backward_std_ms=arr[:, 1].std(ddof=0),
                          sum_mean_ms=sums.mean(), sum_std_ms=sums.std(ddof=0))
            all_records.append(record)
            print(f'bs={bs:>3}, repeat={rep+1}: forward={record["forward_mean_ms"]:.3f} ms, '
                  f'backward={record["backward_mean_ms"]:.3f} ms, '
                  f'sum={record["sum_mean_ms"]:.3f} ms', flush=True)
            del arr, model, inputs
            gc.collect()
            torch.cuda.synchronize(device)

    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(all_records)
    print(f'\nSaved {args.out}')
    if args.cuda_graph:
        print('CAUTION: backward_ms = graph(forward+backward) - graph(forward); it is an estimate.')
    print('\nSummary (mean over repetition means):')
    for bs in args.block_sizes:
        subset = [r for r in all_records if r['block_size'] == bs]
        print(f'bs={bs:>3}: forward={np.mean([r["forward_mean_ms"] for r in subset]):.3f} ms, '
              f'backward={np.mean([r["backward_mean_ms"] for r in subset]):.3f} ms, '
              f'sum={np.mean([r["sum_mean_ms"] for r in subset]):.3f} ms')


if __name__ == '__main__':
    main()

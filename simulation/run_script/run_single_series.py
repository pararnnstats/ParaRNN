import argparse
import os
from pathlib import Path
import shlex
import subprocess
from subprocess import STDOUT
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Continuous single-series simulation')
parser.add_argument('--gpu', default='0')
parser.add_argument('--dry-run', action='store_true')
parser.add_argument('--seed', nargs='+', type=int, default=list(range(1, 2402, 100)))
parser.add_argument('--block-size', nargs='+', type=int, choices=[1, 2, 4, 8, 16, 32, 64, 128],
                    default=[1, 2, 4, 8, 16, 32, 64, 128])
parser.add_argument('--ntrain', nargs='+', type=int, choices=[5000, 10000, 20000, 40000],
                    default=[5000, 10000, 20000, 40000])
args = parser.parse_args()
if ',' in args.gpu:
    parser.error('Select one GPU')
for values in [args.seed, args.block_size, args.ntrain]:
    if len(values) != len(set(values)):
        parser.error('Repeated values would duplicate experiment outputs')
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

for seed in args.seed:
    for rho in [1.0]:
        for ntrain in args.ntrain:
            for ds in args.block_size:
                command = [sys.executable, f'{ROOT_DIR}/exp/train_single_series.py',
                           '--model', 'pararnn_torch',
                           '--num_layers', '1',
                           '--d_s', str(ds),
                           '--input_size', '1',
                           '--hidden_size', '128',
                           '--total_len', '128',
                           '--epochs', '500',
                           '--clip', '1',
                           '--lr', '0.001',
                           '--dropout', '0.1',
                           '--dropout_rnn', '0.1',
                           '--batch_train', '1',
                           '--batch_test', '1',
                           '--log_interval', '100',
                           '--nclasses', '10',
                           '--nsamples', '50000',
                           '--ntrain', str(ntrain),
                           '--optim', 'Adam',
                           '--update_nonlinearity', 'tanh',
                           '--seed', str(seed),
                           '--gpu', '0',
                           '--pth', str(ROOT_DIR),
                           '--max_train', '40000',
                           '--nval', '5000',
                           '--ntest', '5000',
                           '--burnin', '500',
                           '--cuda-memory-limit-mib', '512',
                           '--arima', '--rnn_layernorm']
                if args.dry_run:
                    print('DGP_RHO=' + str(rho), shlex.join(command))
                else:
                    subprocess.run(command, stderr=STDOUT, check=True,
                                   env=dict(os.environ, DGP_RHO=str(rho)))

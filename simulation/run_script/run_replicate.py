import argparse
import os
from pathlib import Path
import shlex
import subprocess
from subprocess import STDOUT
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Independent-sequence simulations')
parser.add_argument('--gpu', default='0')
parser.add_argument('--dry-run', action='store_true')
parser.add_argument('--seed', nargs='+', type=int, default=list(range(1, 2402, 100)))
parser.add_argument('--block-size', nargs='+', type=int, choices=[1, 2, 4, 8, 16, 32, 64, 128],
                    default=[1, 2, 4, 8, 16, 32, 64, 128])
parser.add_argument('--ntrain', nargs='+', type=int, choices=[5000, 10000, 20000, 40000],
                    default=[5000, 10000, 20000, 40000])
parser.add_argument('--rho', nargs='+', type=float, choices=[1.0, 1.2, 1.5], default=[1.0, 1.2, 1.5])
args = parser.parse_args()
if ',' in args.gpu:
    parser.error('Select one GPU')
for values in [args.seed, args.block_size, args.ntrain, args.rho]:
    if len(values) != len(set(values)):
        parser.error('Repeated values would duplicate experiment outputs')
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

for seed in args.seed:
    for rho in args.rho:
        for ntrain in args.ntrain:
            for ds in args.block_size:
                command = [sys.executable, f'{ROOT_DIR}/exp/train_replicate.py',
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
                           '--batch_train', '256',
                           '--batch_test', '512',
                           '--log_interval', '100',
                           '--nclasses', '10',
                           '--nsamples', '50000',
                           '--ntrain', str(ntrain),
                           '--optim', 'Adam',
                           '--update_nonlinearity', 'tanh',
                           '--seed', str(seed),
                           '--gpu', '0',
                           '--pth', str(ROOT_DIR),
                           '--arima', '--rnn_layernorm']
                if args.dry_run:
                    print('DGP_RHO=' + str(rho), shlex.join(command))
                else:
                    subprocess.run(command, stderr=STDOUT, check=True,
                                   env=dict(os.environ, DGP_RHO=str(rho)))

import argparse
import os
from pathlib import Path
import shlex
import subprocess
from subprocess import STDOUT
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description='Run the GRU adding experiments')
parser.add_argument('--gpu', default='0')
parser.add_argument('--dry-run', action='store_true')
parser.add_argument('--seed', type=int, choices=range(10))
parser.add_argument('--length', type=int, choices=[100, 500])
args = parser.parse_args()
if ',' in args.gpu:
    parser.error('Select one GPU')

os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1')

for i in range(10) if args.seed is None else [args.seed]:
    for ts in [100, 500] if args.length is None else [args.length]:
        command = [sys.executable, f'{ROOT_DIR}/exp/adding.py',
                   '--model', 'pytorch_gru',
                   '--num_layers', '1',
                   '--hidden_size', '128',
                   '--d_s', '2',
                   '--time_steps', str(ts),
                   '--total_steps', '60000',
                   '--reduce_point', '20000',
                   '--optimizer', 'adam',
                   '--lr', '0.002',
                   '--adam-beta2', '0.999',
                   '--dropout', '0.1',
                   '--dropout_rnn', '0.0',
                   '--batch_size', '50',
                   '--batch_size_test', '100',
                   '--log_interval', '20',
                   '--seed', str(i),
                   '--rng-mode', 'global',
                   '--study', 'adding',
                   '--run-id', f'pytorch_gru_T{ts}_seed{i}',
                   '--gpu', '0']
        if args.dry_run:
            print(shlex.join(command))
        else:
            subprocess.run(command, stderr=STDOUT, check=True)

        command = [sys.executable, f'{ROOT_DIR}/exp/adding.py',
                   '--model', 'paragru_no_ffn_torch',
                   '--num_layers', '1',
                   '--hidden_size', '128',
                   '--d_s', '2',
                   '--time_steps', str(ts),
                   '--total_steps', '60000',
                   '--reduce_point', '20000',
                   '--optimizer', 'adam',
                   '--lr', '0.002',
                   '--adam-beta2', '0.999',
                   '--dropout', '0.1',
                   '--dropout_rnn', '0.0',
                   '--batch_size', '50',
                   '--batch_size_test', '100',
                   '--log_interval', '20',
                   '--seed', str(i),
                   '--rng-mode', 'global',
                   '--study', 'adding',
                   '--run-id', f'paragru_no_ffn_torch_T{ts}_seed{i}',
                   '--gpu', '0']
        if args.dry_run:
            print(shlex.join(command))
        else:
            subprocess.run(command, stderr=STDOUT, check=True)


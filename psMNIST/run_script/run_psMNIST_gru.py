import subprocess
from subprocess import STDOUT
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

for i in range(10):
    subprocess.run(['python', f'{ROOT_DIR}/exp/psMNIST_task.py',
                    '--model', 'pytorch_gru',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--hidden_size', '128',
                    '--batch_train', '32',
                    '--batch_test', '512',
                    '--log_interval', '500'
                ], stderr=STDOUT)
    
    subprocess.run(['python', f'{ROOT_DIR}/exp/psMNIST_task.py',
                        '--model', 'paragru_torch',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '128',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--hidden_size', '128',
                        '--batch_train', '32',
                        '--batch_test', '512',
                        '--log_interval', '500',
                        '--ffn_flag',
                        '--init_flag'
                    ], stderr=STDOUT)

import subprocess
from subprocess import STDOUT
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

########################## RNN #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_rnn',
                    '--num_layers', '3',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '3',
                    '--hidden_size', '128',
                    '--batch_train', '256',
                    '--batch_test', '512',
                    '--log_interval', '100',
                    '--gpu', '0',
                    '--task', 'seqCIFAR10',
                    '--batch_first'
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'pararnn_torch',
                        '--num_layers', '3',
                        '--d_s', '2',
                        '--mlp_size', '64',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '3',
                        '--hidden_size', '128',
                        '--batch_train', '256',
                        '--batch_test', '512',
                        '--log_interval', '100',
                        '--ffn_flag',
                        '--init_flag',
                        '--batch_first',
                        '--task', 'seqCIFAR10',
                    ], stderr=STDOUT)

# ######################### LSTM #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_lstm',
                    '--num_layers', '3',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '3',
                    '--hidden_size', '128',
                    '--batch_train', '256', 
                    '--batch_test', '512',
                    '--log_interval', '100',
                    '--batch_first',
                    '--task', 'seqCIFAR10',
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'paralstm_torch',
                        '--num_layers', '3',
                        '--d_s', '2',
                        '--mlp_size', '256',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.25',
                        '--dropout_rnn', '0.1',
                        '--input_size', '3',
                        '--hidden_size', '128',
                        '--batch_train', '64',
                        '--batch_test', '512',
                        '--log_interval', '100',
                        '--batch_first',
                        '--task', 'seqCIFAR10',
                    ], stderr=STDOUT)

######################### GRU #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_gru',
                    '--num_layers', '3',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '3',
                    '--hidden_size', '128',
                    '--batch_train', '512', #
                    '--batch_test', '512',
                    '--log_interval', '100',
                    '--task', 'seqCIFAR10',
                    '--gpu', '3',
                    '--batch_first'
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'paragru_torch',
                        '--num_layers', '3',
                        '--d_s', '2',
                        '--mlp_size', '32',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '3',
                        '--hidden_size', '128',
                        '--batch_train', '32',#
                        '--batch_test', '512',
                        '--log_interval', '100',
                        '--ffn_flag',
                        '--batch_first',
                        '--task', 'seqCIFAR10',
                    ], stderr=STDOUT)

########################## BRT #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_seqCIFAR10.yaml'),
                        '--model', 'brt',
                        '--task', 'seqCIFAR10',
                        '--use_multi_gpu',
                        '--devices', '0,1',
                        ],stderr=STDOUT)

    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_seqCIFAR10.yaml'),
                        '--model', 'parabrt',
                        '--init_flag',
                        '--task', 'seqCIFAR10',
                        '--use_multi_gpu',
                        '--devices', '0, 1, 2',
                        '--num_gpus', '3'
                        ],stderr=STDOUT)
import subprocess
from subprocess import STDOUT
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

######################### LSTM #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_noise.py'),
                    '--model', 'chrono_lstm',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '96',
                    '--hidden_size', '128',
                    '--batch_train', '512', 
                    '--batch_test', '512',
                    '--log_interval', '100',
                    '--tmax', '50', 
                    '--batch_first',
                    '--task', 'noiseCIFAR10',
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_noise.py'),
                        '--model', 'chrono_paralstm',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '256',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '96',
                        '--hidden_size', '128',
                        '--batch_train', '32', 
                        '--batch_test', '512',
                        '--log_interval', '100',
                        '--tmax', '50', 
                        '--batch_first',
                        '--task', 'noiseCIFAR10',
                    ], stderr=STDOUT)

########################## GRU #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_noise.py'),
                    '--model', 'chrono_gru',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '96',
                    '--hidden_size', '128',
                    '--batch_train', '128', 
                    '--batch_test', '512',
                    '--log_interval', '100',
                    '--task', 'noiseCIFAR10',
                    '--tmax', '1000', 
                    '--batch_first',
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_noise.py'),
                        '--model', 'chrono_paragru',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '256',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '96',
                        '--hidden_size', '128',
                        '--batch_train', '64', 
                        '--batch_test', '512',
                        '--log_interval', '100',
                        '--tmax', '1000', 
                        '--batch_first',
                        '--task', 'noiseCIFAR10',
                    ], stderr=STDOUT)

######################### BRT #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_noiseCIFAR10.yaml'),
                        '--model', 'brt',
                        '--task', 'noiseCIFAR10',
                        '--use_multi_gpu',
                        '--devices', '0,1',
                        ],stderr=STDOUT)

    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_noiseCIFAR10.yaml'),
                        '--model', 'parabrt',
                        '--init_flag',
                        '--task', 'noiseCIFAR10',
                        '--use_multi_gpu',
                        '--devices', '0,1',
                        ],stderr=STDOUT)
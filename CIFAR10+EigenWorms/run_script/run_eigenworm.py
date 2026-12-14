import subprocess
from subprocess import STDOUT
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

######################### RNN #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_rnn',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '6',
                    '--hidden_size', '32',
                    '--batch_train', '8',
                    '--batch_test', '39',
                    '--log_interval', '5',
                    '--gpu', '3',
                    '--task', 'EigenWorms',
                    '--batch_first'
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'pararnn_torch',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '256',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '6',
                        '--hidden_size', '32',
                        '--batch_train', '8',
                        '--batch_test', '39',
                        '--log_interval', '5',
                        '--ffn_flag',
                        '--batch_first',
                        '--task', 'EigenWorms',
                    ], stderr=STDOUT)
######################### LSTM #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_lstm',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '6',
                    '--hidden_size', '32',
                    '--batch_train', '8',
                    '--batch_test', '39',
                    '--log_interval', '5',
                    '--gpu', '1',
                    '--batch_first',
                    '--task', 'EigenWorms',
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'paralstm_torch',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '64',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '6',
                        '--hidden_size', '32',
                        '--batch_train', '8',
                        '--batch_test', '39',
                        '--log_interval', '5',
                        '--ffn_flag',
                        '--batch_first',
                        '--task', 'EigenWorms',
                    ], stderr=STDOUT)

######################### GRU #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                    '--model', 'pytorch_gru',
                    '--num_layers', '2',
                    '--epochs', '800',
                    '--clip', '1',
                    '--lr', '0.002',
                    '--dropout', '0.1',
                    '--dropout_rnn', '0.1',
                    '--input_size', '6',
                    '--hidden_size', '32',
                    '--batch_train', '8',
                    '--batch_test', '39',
                    '--log_interval', '5',
                    '--task', 'EigenWorms',
                    '--gpu', '1',
                    '--batch_first',
                    '--nclasses', '5'
                ], stderr=STDOUT)

for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train.py'),
                        '--model', 'paragru_torch',
                        '--num_layers', '2',
                        '--d_s', '2',
                        '--mlp_size', '64',
                        '--epochs', '800',
                        '--clip', '1',
                        '--lr', '0.002',
                        '--dropout', '0.1',
                        '--dropout_rnn', '0.1',
                        '--input_size', '6',
                        '--hidden_size', '32',
                        '--batch_train', '8',
                        '--batch_test', '39',
                        '--log_interval', '5',
                        '--ffn_flag',
                        '--batch_first',
                        '--task', 'EigenWorms',
                        '--nclasses', '5'
                    ], stderr=STDOUT)

######################### BRT #####################################
for _ in range(10):
    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_EigenWorms.yaml'),
                        '--model', 'brt',
                        '--task', 'EigenWorms',
                        '--use_multi_gpu',
                        '--devices', '0,1,2,3',
                        '--num_gpus', '4',
                        ],stderr=STDOUT)

    subprocess.run(['python', os.path.join(str(ROOT_DIR), 'exp/train_xl.py'), 
                        '--config', os.path.join(str(ROOT_DIR), 'model/modify_xl/config_xl_EigenWorms.yaml'),
                        '--model', 'parabrt',
                        '--init_flag',
                        '--task', 'EigenWorms',
                        '--use_multi_gpu',
                        '--devices', '0, 1, 2',
                        '--num_gpus', '3'
                        ],stderr=STDOUT)
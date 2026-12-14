import subprocess
from subprocess import STDOUT
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

for i in range(10):
    subprocess.run(['python', f'{ROOT_DIR}/exp/psMNIST_task_xl.py',
                        '--config', f'{ROOT_DIR}/model/modify_xl/config_xl.yaml',
                        '--model', 'brt',
                        ],stderr=STDOUT)

    subprocess.run(['python', f'{ROOT_DIR}/exp/psMNIST_task_xl.py',
                        '--config', f'{ROOT_DIR}/model/modify_xl/config_xl.yaml',
                        '--model', 'parabrt',
                        '--init_flag'
                        ],stderr=STDOUT)
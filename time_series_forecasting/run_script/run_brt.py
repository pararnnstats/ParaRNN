import subprocess
from subprocess import STDOUT
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

for model in ['brt', 'parabrt']:
    for l in [24, 48, 168, 336]:
        subprocess.run(['python', f'{ROOT_DIR}/main.py', 
                                '--config', f'{ROOT_DIR}/config/BRT/etth1_{l}.yaml',
                                '--model', f'{model}',
                                '--init_flag',
                                '--itr', '3'],stderr=STDOUT)

        subprocess.run(['python', f'{ROOT_DIR}/main.py', 
                                '--config', f'{ROOT_DIR}/config/BRT/etth2_{l}.yaml',
                                '--model', f'{model}',
                                '--init_flag',
                                '--itr', '3'],stderr=STDOUT)
        
        subprocess.run(['python', f'{ROOT_DIR}/main.py', 
                        '--config', f'{ROOT_DIR}/config/BRT/wth_{l}.yaml',
                        '--model', f'{model}',
                        '--init_flag',
                        '--itr', '3'],stderr=STDOUT)
    
    for l in [24, 48, 96, 288]:
            subprocess.run(['python', f'{ROOT_DIR}/main.py', 
                                    '--config', f'{ROOT_DIR}/config/BRT/ettm1_{l}.yaml',
                                    '--model', f'{model}',
                                    '--init_flag',
                                    '--itr', '3'],stderr=STDOUT)

    


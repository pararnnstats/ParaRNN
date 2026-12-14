"""Run the adding experiments."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
from utils import output_path

STUDIES = ['adding', 'legacy_presets', 'learning_rate', 'optimizer_comparison', 'adaptive_optimizers', 'matched_seeds']


MODELS = ['pytorch_lstm', 'paralstm', 'pytorch_gru', 'paragru_no_ffn_torch']
FIXED = dict(initial_lr=0.002, total_steps=60000, reduce_point=20000,
             batch_size=50, batch_size_test=100, log_interval=20,
             hidden_size=128, num_layers=1, d_s=2, dropout=0.1,
             dropout_rnn=0.0, clip_flag=False)
SETTINGS = {
    'adam_original': dict(optimizer='adam', betas=[0.9, 0.999]),
    'adam_beta2_099': dict(optimizer='adam', betas=[0.9, 0.99]),
    'rmsprop': dict(optimizer='rmsprop'),
    'sgd_momentum': dict(optimizer='sgd'),
    'adagrad': dict(optimizer='adagrad'),
    'adadelta': dict(optimizer='adadelta'),
}


def study_config(study):
    fixed = FIXED.copy()
    if study == 'adding':
        runs = [dict(run_id=f'{model}_T{length}_seed{seed}', model=model,
                     time_steps=length, seed=seed, setting='adam_original')
                for seed in range(10) for length in (100, 500) for model in MODELS]
    elif study == 'legacy_presets':
        runs = [dict(run_id=f'pytorch_lstm_T100_seed{seed}', model='pytorch_lstm',
                     time_steps=100, seed=seed, setting='adam_original', dropout=0.3)
                for seed in range(25, 40)]
        runs += [dict(run_id=f'paralstm_T500_seed{seed}',
                      model='paralstm', time_steps=500,
                      seed=seed, setting='adam_original') for seed in range(10, 40)]
    elif study == 'learning_rate':
        rates = (0.002, 0.0001, 0.0003, 0.001, 0.003, 0.005, 0.01)
        runs = [dict(run_id=f'{model}_T{length}_lr{rate}_seed{seed}', model=model,
                     time_steps=length, seed=seed, setting='adam_original', initial_lr=rate)
                for rate in rates for seed in range(100, 103)
                for model in MODELS for length in (100, 500)]
    else:
        settings = {
            'optimizer_comparison': ['adam_original', 'adam_beta2_099', 'rmsprop', 'sgd_momentum'],
            'adaptive_optimizers': ['adagrad', 'adadelta'],
            'matched_seeds': ['adam_original', 'adam_beta2_099', 'rmsprop'],
        }[study]
        seeds = range(2000, 2010) if study == 'optimizer_comparison' else range(100, 110)
        runs = [dict(run_id=f'{setting}_{model}_T{length}_seed{seed}', setting=setting,
                     model=model, time_steps=length, seed=seed)
                for seed in seeds for length in (100, 500)
                for model in MODELS for setting in settings]
        fixed.update(validation_interval=200, validation_examples=2000, final_test_examples=10000)
    global_rng = study in ('adding', 'legacy_presets', 'learning_rate')
    return dict(fixed=fixed, settings=SETTINGS, runs=runs,
                rng_mode='global' if global_rng else 'paired')

def commands(study, family=None, setting=None, length=None, seed=None, cpu=False):
    """Translate recorded configurations into explicit single-fit commands."""
    config = study_config(study)
    fixed = config['fixed']
    for run in config['runs']:
        if family and family not in run['model']:
            continue
        if setting and run['setting'] != setting:
            continue
        if length is not None and run['time_steps'] != length:
            continue
        if seed is not None and run['seed'] != seed:
            continue
        options = config['settings'][run['setting']]
        optimizer = options['optimizer']
        if optimizer == 'sgd':
            optimizer = 'sgd_momentum'
        command = [sys.executable, str(ROOT_DIR / 'exp/adding.py'),
                   '--study', study, '--run-id', run['run_id'], '--model', run['model'],
                   '--time_steps', str(run['time_steps']), '--seed', str(run['seed']),
                   '--lr', str(run.get('initial_lr', fixed.get('initial_lr', 0.002))),
                   '--optimizer', optimizer,
                   '--rng-mode', config['rng_mode'], '--gpu', '0',
                   '--adam-beta2', str(options.get('betas', [0.9, 0.999])[1])]
        for key in ['total_steps', 'reduce_point', 'batch_size', 'batch_size_test', 'log_interval',
                    'hidden_size', 'num_layers', 'd_s', 'dropout', 'dropout_rnn']:
            value = run.get(key, fixed.get(key))
            if value is not None:
                command += ['--' + key, str(value)]
        for key in ['validation_interval', 'validation_examples', 'final_test_examples']:
            if key in fixed:
                command += ['--' + key.replace('_', '-'), str(fixed[key])]
        if fixed.get('clip_flag'):
            command.append('--clip_flag')
        if cpu:
            command.append('--cpu')
        yield run, command


def main(default_family=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=STUDIES, default='adding')
    parser.add_argument('--family', choices=['lstm', 'gru'], default=default_family)
    parser.add_argument('--setting')
    parser.add_argument('--length', type=int, choices=[100, 500])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--gpu', default='0', help='One CUDA device index or UUID exposed to each worker')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--skip-completed', action='store_true')
    args = parser.parse_args()
    if ',' in args.gpu or (args.limit is not None and args.limit <= 0):
        parser.error('Use one GPU per process and a positive limit')
    selected = list(commands(args.study, args.family, args.setting, args.length, args.seed, args.cpu))
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        parser.error('No configurations match the filters')
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='' if args.cpu else args.gpu,
                       CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONDONTWRITEBYTECODE='1',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    failures = []
    for run, command in selected:
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        existing = output_path('result') / args.study / run['run_id'] / 'status.json'
        if args.skip_completed and existing.exists() and json.loads(existing.read_text()).get('state') == 'completed':
            print('Already completed: ' + run['run_id'])
            continue
        result = subprocess.run(command, cwd=str(ROOT_DIR), env=environment)
        if result.returncode:
            if existing.exists() and json.loads(existing.read_text()).get('error_kind') == 'numerical':
                failures.append(run['run_id'])
                print('Recorded numerical failure; continuing: ' + run['run_id'], flush=True)
            else:
                raise subprocess.CalledProcessError(result.returncode, command)
    if failures:
        print('Numerical failures retained: ' + ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()

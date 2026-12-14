"""Train one adding-problem model with the selected original study protocol."""
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import hashlib
import math
import os
import time
import traceback
import uuid
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data.adding_data import get_batch
from data.streams import DataStreams, heldout_mse
from get_parser import build_parser
from model.factory import build_model
from utils import output_path, write_json

for module_name in ['data.adding_data', 'data.streams', 'model.lstm_model', 'model.gru_model']:
    module_path = Path(sys.modules[module_name].__file__).resolve()
    if ROOT_DIR not in module_path.parents:
        raise ImportError('Experiment import escaped this folder: ' + module_name)


def build_optimizer(model, config):
    """Use the parameters recorded in the source experiments."""
    if config.optimizer == 'adam':
        return torch.optim.Adam(model.parameters(), lr=config.lr,
                                betas=(0.9, config.adam_beta2), eps=1e-8,
                                weight_decay=0, amsgrad=False)
    if config.optimizer == 'rmsprop':
        return torch.optim.RMSprop(model.parameters(), lr=config.lr, alpha=0.99,
                                   eps=1e-8, momentum=0, centered=False, weight_decay=0)
    if config.optimizer == 'sgd_momentum':
        return torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9,
                               dampening=0, nesterov=False, weight_decay=0)
    if config.optimizer == 'adagrad':
        return torch.optim.Adagrad(model.parameters(), lr=config.lr, lr_decay=0,
                                   initial_accumulator_value=0, eps=1e-10, weight_decay=0)
    return torch.optim.Adadelta(model.parameters(), lr=config.lr, rho=0.95,
                                eps=1e-6, weight_decay=0)


def evaluate(model, config, batch_generator, device):
    """Original fresh testing batch after each logging interval."""
    model.eval()
    with torch.no_grad():
        data, target = batch_generator(config, 'test')
        out = model(data.to(device)).squeeze(1)
        return F.mse_loss(out, target.to(device)).item()


def observe_structure(model, config):
    """Verify that the parallel models retain block diagonal recurrent weights."""
    if config.model not in ['paralstm', 'paragru_no_ffn_torch']:
        return {}
    recurrent = model.lstm if 'lstm' in config.model else model.gru
    gates = 4 if 'lstm' in config.model else 3
    observations = {}
    for name, parameter in recurrent.named_parameters():
        if 'weight_hh' in name:
            mask = model.block_diag_mask(config.d_s, parameter, gates).bool()
            count = int(torch.count_nonzero(parameter.detach()[~mask]).item())
            observations[name] = count
            if count:
                raise RuntimeError('Recurrent block structure violated')
    return observations


def train(config):
    """Run the original update, fresh-batch evaluation, and decay order."""
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.autograd.set_detect_anomaly(True)
    if config.cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --cpu for a CPU run')
    device = torch.device('cuda:{}'.format(config.gpu) if config.cuda else 'cpu')
    streams = DataStreams(config.seed) if config.rng_mode == 'paired' else None
    batch_generator = streams.get_batch if streams else get_batch
    run_id = config.run_id or '{}_T{}_seed{}_{}'.format(
        config.model, config.time_steps, config.seed, uuid.uuid4().hex)
    for name in [config.study, run_id]:
        if not name or Path(name).name != name or name in ['.', '..']:
            raise ValueError('Study and run names must be single directory names')
    result_dir = output_path(config.result_pth) / config.study / run_id
    checkpoint_dir = output_path(config.checkpoint_pth) / config.study / run_id
    if result_dir == checkpoint_dir:
        raise ValueError('Result and checkpoint directories must differ')
    if result_dir.exists() or checkpoint_dir.exists():
        raise FileExistsError('Run already exists; choose a new --run-id or --study')
    result_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    stem = ('adding_{m}_ts{t}_nl{l}_nh{h}_nd{d}_K{K}_ln{ln}_in{init}_{rep}_new').format(
        m=config.model, t=config.time_steps, l=config.num_layers, h=config.hidden_size,
        d=config.d_s, K=config.K, ln=config.rnn_layernorm, init=config.init_flag, rep=config.seed)
    log_path = result_dir / (stem + '_log.txt')
    checkpoint_path = checkpoint_dir / (stem + '.pt')
    metadata = dict(arguments=vars(config).copy(), run_id=run_id, state='running',
                    torch_version=str(torch.__version__), numpy_version=np.__version__,
                    cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    cudnn_benchmark=torch.backends.cudnn.benchmark,
                    device=str(device), visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    log_path=str(log_path.relative_to(ROOT_DIR)),
                    checkpoint_path=str(checkpoint_path.relative_to(ROOT_DIR)))
    write_json(result_dir / 'config.json', metadata)
    metrics, validation, structures = [], [], {}
    try:
        model = build_model(config, device).to(device)
        optimizer = build_optimizer(model, config)
        metadata['optimizer_parameters'] = optimizer.defaults
        metadata['initial_parameter_sha256'] = {
            name: hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, p in model.named_parameters()}
        write_json(result_dir / 'config.json', metadata)
        structures['0'] = observe_structure(model, config)

        def validate(step):
            if config.validation_interval and (step % config.validation_interval == 0 or step == config.total_steps):
                validation.append(dict(iteration=step, validation_mse=heldout_mse(
                    model, config.time_steps, config.validation_examples, 3000000 + config.time_steps)))
                write_json(result_dir / 'validation.json', validation)

        validate(0)
        step = 0
        learning_rate = config.lr
        with log_path.open('x') as handle:
            handle.write('Initial learning rate: {}\nTime steps: {}\nOptimizer: {}\n'.format(
                config.lr, config.time_steps, config.optimizer))
            while step < config.total_steps:
                model.train()
                losses = []
                started = time.time()
                for _ in range(config.log_interval):
                    data, target = batch_generator(config, 'train')
                    model.zero_grad()
                    out = model(data.to(device)).squeeze(1)
                    loss = F.mse_loss(out, target.to(device))
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError('Nonfinite training MSE at update {}'.format(step + 1))
                    loss.backward()
                    if config.clip_flag:
                        nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optimizer.step()
                    losses.append(loss.item())
                    step += 1
                    if step in {1, 20000, 40000, config.total_steps}:
                        structures[str(step)] = observe_structure(model, config)
                elapsed = time.time() - started
                eval_loss = evaluate(model, config, batch_generator, device)
                if not math.isfinite(eval_loss):
                    raise FloatingPointError('Nonfinite testing MSE at update {}'.format(step))
                validate(step)
                line = 'MSE after {} iterations: Training {} | Testing {} ({} sec.)'.format(
                    step, np.mean(losses), eval_loss, elapsed)
                print(line, flush=True)
                handle.write(line + '\n')
                handle.flush()
                metrics.append(dict(iteration=step, training_mse=float(np.mean(losses)),
                                    testing_mse=eval_loss, training_seconds=elapsed))
                if step % config.reduce_point == 0:
                    learning_rate /= 10.
                    for group in optimizer.param_groups:
                        group['lr'] = learning_rate
                    handle.write('Learning rate reduced to {}\n'.format(learning_rate))
        torch.save(model, checkpoint_path)
        if config.final_test_examples:
            metadata['final_heldout_mse'] = heldout_mse(
                model, config.time_steps, config.final_test_examples, 4000000 + config.time_steps)
        metadata.update(state='completed', logged_rows=len(metrics),
                        final_training_mse=metrics[-1]['training_mse'],
                        final_testing_mse=metrics[-1]['testing_mse'])
    except BaseException as error:
        metadata.update(state='failed', error_kind='numerical' if isinstance(error, FloatingPointError)
                        or 'returned nan values' in str(error).lower() else 'execution',
                        error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if streams:
            metadata['first_batch_sha256'] = streams.fingerprints
        write_json(result_dir / 'metrics.json', metrics)
        write_json(result_dir / 'structural_observation.json', structures)
        write_json(result_dir / 'status.json', metadata)
    return result_dir


def main():
    parser = build_parser()
    args = parser.parse_args()
    for name in ['total_steps', 'log_interval', 'reduce_point', 'batch_size', 'batch_size_test',
                 'hidden_size', 'num_layers', 'd_s', 'threads', 'validation_examples']:
        if getattr(args, name) <= 0:
            parser.error(name + ' must be positive')
    if args.time_steps < 2 or args.total_steps % args.log_interval:
        parser.error('time_steps must be >= 2 and total_steps must be a multiple of log_interval')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('lr must be positive and finite')
    if args.study in ['optimizer_comparison', 'adaptive_optimizers', 'matched_seeds'] and args.lr != 0.002:
        parser.error('Optimizer studies require an initial learning rate of 0.002')
    if args.study == 'learning_rate' and args.optimizer != 'adam':
        parser.error('The learning-rate study uses Adam')
    if args.validation_interval < 0 or args.final_test_examples < 0:
        parser.error('Evaluation counts/intervals cannot be negative')
    train(args)


if __name__ == '__main__':
    main()

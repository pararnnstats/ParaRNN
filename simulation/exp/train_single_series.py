"""Train the replicate ParaRNN on one continuous ARMA-driven target series."""
from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
import argparse
import copy
import json
import math
import os
import time
import torch
import torch.nn as nn
from torch import optim
from data.data_single_series import PROTOCOL, dgp_fingerprint, load_single_series
from get_parser import train_opts
from utils import resolve_output_path
from model.rnn_model import SingleSeriesParaRNN

def sequence_chunks(start, end, length):
    for left in range(start, end, length):
        yield (left, min(left + length, end))

@torch.no_grad()
def evaluate(model, inputs, targets, train_start, val_start, test_start, chunk_length):
    model.eval()
    state = None
    for (left, right) in sequence_chunks(train_start, val_start, chunk_length):
        (_, state) = model(inputs[left:right].unsqueeze(1), state)
    losses = []
    for (start, end) in [(val_start, test_start), (test_start, len(targets))]:
        squared_sum = 0.0
        for (left, right) in sequence_chunks(start, end, chunk_length):
            (output, state) = model(inputs[left:right].unsqueeze(1), state)
            squared_sum += (output[:, 0] - targets[left:right]).square().sum().item()
        losses.append(squared_sum / ((end - start) * targets.shape[1]))
    return losses

def train_epoch(model, optimizer, objective, inputs, targets, start, end, length, clip):
    model.train()
    state = None
    total_loss = 0.0
    for (left, right) in sequence_chunks(start, end, length):
        optimizer.zero_grad()
        (output, state) = model(inputs[left:right].unsqueeze(1), state)
        loss = objective(output[:, 0], targets[left:right])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        state = state.detach()
        total_loss += loss.item() * (right - left)
    return total_loss / (end - start)

def adjust_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    train_opts(parser)
    parser.set_defaults(model='pararnn_torch', epochs=500, lr=0.001, batch_train=1, batch_test=1, arima=True, rnn_layernorm=True)
    parser.add_argument('--ntrain', type=int, default=40000)
    parser.add_argument('--nval', type=int, default=5000)
    parser.add_argument('--ntest', type=int, default=5000)
    parser.add_argument('--max_train', type=int, default=40000)
    parser.add_argument('--burnin', type=int, default=500)
    parser.add_argument('--cuda-memory-limit-mib', type=float, default=512)
    args = parser.parse_args(argv)
    if args.model != 'pararnn_torch' or args.num_layers != 1 or args.update_nonlinearity != 'tanh' or (not args.arima):
        parser.error('This protocol uses one-layer tanh pararnn_torch and ARMA inputs')
    if (args.input_size, args.hidden_size, args.nclasses) != (1, 128, 10):
        parser.error('This protocol requires input/hidden/output dimensions 1/128/10')
    if args.d_s not in (1, 2, 4, 8, 16, 32, 64, 128):
        parser.error('Invalid recurrent block size')
    if args.batch_train != 1 or args.batch_test != 1:
        parser.error('The continuous series requires sequence batch size one')
    if args.nsamples != args.max_train + args.nval + args.ntest:
        parser.error('nsamples must equal max_train+nval+ntest')
    if args.total_len < 1 or args.epochs < 1 or args.cuda_memory_limit_mib <= 0:
        parser.error('TBPTT length, epoch cap, and memory limit must be positive')
    if float(os.environ.get('DGP_RHO', '1.0')) != 1.0:
        parser.error('This protocol fixes DGP_RHO=1.0')
    return args

def main(argv=None):
    args = parse_args(argv)
    args.pth = str(resolve_output_path(args.pth))
    if args.cuda:
        if 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ['CUDA_VISIBLE_DEVICES'] = args.devices if args.use_multi_gpu else str(args.gpu)
            gpu_index = args.gpu if args.use_multi_gpu else 0
        else:
            gpu_index = args.gpu
        device = torch.device(f'cuda:{gpu_index}')
        total_memory = torch.cuda.get_device_properties(device).total_memory
        fraction = args.cuda_memory_limit_mib * 2 ** 20 / total_memory
        if fraction > 1:
            raise ValueError('Memory cap exceeds GPU capacity')
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        print(f"Use GPU: {device}; physical mask={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    else:
        device = torch.device('cpu')
        print('Use CPU', flush=True)
    torch.autograd.set_detect_anomaly(True)
    torch.manual_seed(args.seed)
    (inputs, targets, train_start, val_start, test_start) = load_single_series(args.ntrain, n_val=args.nval, n_test=args.ntest, max_train=args.max_train, seed=args.seed, burnin=args.burnin, cache_dir=Path(args.pth) / 'data/cache/single')
    (inputs, targets) = (inputs.to(device), targets.to(device))
    model = SingleSeriesParaRNN(args.input_size, args.hidden_size, d_s=args.d_s, num_layers=args.num_layers, nclasses=args.nclasses, seed=args.seed, rnn_layernorm=args.rnn_layernorm, init_flag=getattr(args, 'init_flag', False), device=device).to(device)
    objective = nn.MSELoss().to(device)
    optimizer = getattr(optim, args.optim)(model.parameters(), lr=args.lr)
    total_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    result_dir = Path(args.pth) / 'result/single'
    checkpoint_dir = Path(args.pth) / 'checkpoints/single'
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    label = f'single_pararnn_torch_ds{args.d_s}_ntrain{args.ntrain}_seed{args.seed}_rho1p0'
    result_file = result_dir / (label + '.txt')
    json_file = result_dir / (label + '.json')
    checkpoint_file = checkpoint_dir / (label + '_best.pt')
    metadata = dict(protocol=PROTOCOL, dgp_source_sha256=dgp_fingerprint(), completed=False, seed=args.seed, dgp_rho=1.0, ntrain=args.ntrain, d_s=args.d_s, epochs_max=args.epochs, run_id=os.environ.get('SINGLE_RUN_ID', 'standalone'), args=vars(args), train_interval=[train_start, val_start], val_interval=[val_start, test_start], test_interval=[test_start, len(targets)], total_params=total_params, effective_params=total_params - 128 ** 2 + 128 * args.d_s)
    if result_file.exists() or json_file.exists() or checkpoint_file.exists():
        raise FileExistsError(f'Result already exists: {label}')
    temporary_json = json_file.with_suffix('.json.tmp')
    temporary_json.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary_json.replace(json_file)
    print('Args:', args, flush=True)
    print('Split:', metadata['train_interval'], metadata['val_interval'], metadata['test_interval'], flush=True)
    best_eval = float('inf')
    best_epoch = None
    patience = 0
    learning_rate = args.lr
    stop_reason = 'epoch_limit'
    with result_file.open('w') as log:
        for key in ('protocol', 'seed', 'dgp_rho', 'ntrain', 'epochs_max', 'run_id'):
            log.write(f'{key}: {metadata[key]}\n')
        log.write('args_json: ' + json.dumps(vars(args), sort_keys=True) + '\n')
        runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), device=str(device), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, cpu_threads=torch.get_num_threads())
        metadata['runtime'] = runtime
        log.write('runtime_json: ' + json.dumps(runtime, sort_keys=True) + '\n')
        (initial_val, initial_test) = evaluate(model, inputs, targets, train_start, val_start, test_start, args.total_len)
        log.write(f'initial_loss: {initial_test:.6f}\n')
        print(f'initial valid loss {initial_val:.6f} | test loss {initial_test:.6f}', flush=True)
        for epoch in range(args.epochs):
            start_time = time.time()
            train_loss = train_epoch(model, optimizer, objective, inputs, targets, train_start, val_start, args.total_len, args.clip)
            elapsed = time.time() - start_time
            (valid_loss, test_loss) = evaluate(model, inputs, targets, train_start, val_start, test_start, args.total_len)
            if not all((math.isfinite(v) for v in (valid_loss, test_loss))):
                raise FloatingPointError('Nonfinite evaluation loss')
            line = f"| epoch {epoch:3d} | time: {elapsed:5.2f}s | lr {optimizer.param_groups[0]['lr']:.6g} | train loss {train_loss:.6f} | valid loss {valid_loss:.6f} | test loss {test_loss:.6f}"
            print(line, flush=True)
            log.write(line + '\n')
            log.flush()
            if valid_loss < best_eval:
                best_eval = valid_loss
                best_epoch = epoch
                model_clone = copy.deepcopy(model.state_dict())
                opti_clone = copy.deepcopy(optimizer.state_dict())
                patience = 0
            elif patience > 3:
                model.load_state_dict(model_clone)
                optimizer.load_state_dict(opti_clone)
                patience = 0
                learning_rate *= 0.5
                adjust_learning_rate(optimizer, learning_rate)
                if learning_rate < 1e-06:
                    stop_reason = 'learning_rate_floor'
                    break
                print(f'| Reducing learning rate to {learning_rate:.6g}', flush=True)
            else:
                patience += 1
        model.load_state_dict(model_clone)
        (final_valid, final_test) = evaluate(model, inputs, targets, train_start, val_start, test_start, args.total_len)
        saved_state = {name: value.detach().cpu() for (name, value) in model_clone.items()}
        temporary_checkpoint = checkpoint_file.with_suffix('.pt.tmp')
        torch.save(dict(model_state=saved_state, args=vars(args), best_epoch=best_epoch, protocol=PROTOCOL), temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint_file)
        metadata.update(completed=True, epochs_run=epoch + 1, stop_reason=stop_reason, best_epoch=best_epoch, best_valid_mse=final_valid, test_mse=final_test, checkpoint=str(checkpoint_file))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            metadata['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2 ** 20
            metadata['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device) / 2 ** 20
        log.write(f'epochs_run: {epoch + 1}\nstop_reason: {stop_reason}\nbest_epoch: {best_epoch}\n')
        summary = f'| End of training | test loss {final_test:.6f}'
        log.write(summary + '\n')
        print(summary, flush=True)
    temporary_json.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary_json.replace(json_file)
    print('Result:', json_file, flush=True)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())

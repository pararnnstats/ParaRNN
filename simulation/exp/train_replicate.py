from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
from model.rnn_model import ParaRNN_torch
from utils import resolve_output_path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch import optim
import argparse
import time
import copy
import os
import json
from get_parser import train_opts
from data.data_replicate import load_dataset
parser = argparse.ArgumentParser(description='Simulation')
train_opts(parser)
parser.add_argument('--ntrain', type=int, default=40000)
parser.add_argument('--noise-var', type=float, default=1.0, help='Observation-noise variance; standard deviation is its square root')
parser.add_argument('--max_train', type=int, default=40000)
parser.add_argument('--nval', type=int, default=5000)
parser.add_argument('--ntest', type=int, default=5000)
args = parser.parse_args()
args.pth = str(resolve_output_path(args.pth))
if args.epochs < 1 or args.ntrain < 1:
    parser.error('epochs and ntrain must be positive')
dgp_rho = float(os.environ.get('DGP_RHO', '1.0'))
if args.cuda:
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.devices if args.use_multi_gpu else str(args.gpu)
        gpu_index = args.gpu if args.use_multi_gpu else 0
    else:
        gpu_index = args.gpu
    device = torch.device(f'cuda:{gpu_index}')
    print(f"Use GPU: {device}; physical mask={os.environ['CUDA_VISIBLE_DEVICES']}")
else:
    device = torch.device('cpu')
    print('Use CPU')
torch.autograd.set_detect_anomaly(True)
torch.manual_seed(args.seed)
dat = load_dataset(total_len=args.total_len, input_size=args.input_size, nsamples=args.nsamples, hidden_size=args.hidden_size, nclasses=args.nclasses, device=device, nonlinearity=args.update_nonlinearity, seed=args.seed, arima=args.arima, rho=dgp_rho, noise_var=args.noise_var)
(max_train, val_size, test_size) = (args.max_train, args.nval, args.ntest)
assert args.nsamples == max_train + val_size + test_size
assert args.ntrain <= max_train
generator = torch.Generator().manual_seed(args.seed)
perm = torch.randperm(len(dat), generator=generator)
train_pool_idx = perm[:max_train]
val_idx = perm[max_train:max_train + val_size]
test_idx = perm[max_train + val_size:max_train + val_size + test_size]
train_idx = train_pool_idx[:args.ntrain]
train_dataset = torch.utils.data.Subset(dat, train_idx.tolist())
val_dataset = torch.utils.data.Subset(dat, val_idx.tolist())
test_dataset = torch.utils.data.Subset(dat, test_idx.tolist())
print(f'ntrain={len(train_dataset)}, nval={len(val_dataset)}, ntest={len(test_dataset)}')
train_dataloader = DataLoader(train_dataset, batch_size=args.batch_train, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=args.batch_test, shuffle=False)
val_dataloader = DataLoader(val_dataset, batch_size=args.batch_test, shuffle=False)
model = ParaRNN_torch(args.input_size, args.hidden_size, d_s=args.d_s, num_layers=args.num_layers, nclasses=args.nclasses, seed=args.seed, rnn_layernorm=args.rnn_layernorm, init_flag=getattr(args, 'init_flag', False), device=device)
model = model.to(device)
objective = nn.MSELoss().to(device)
optimizer = getattr(optim, args.optim)(model.parameters(), lr=args.lr)
params = list(model.parameters()) + list(objective.parameters())
total_params = sum((torch.numel(x) for x in params if x.size()))
print('Args:', args)
print('Model total parameters:', total_params)

def test(data_loader):
    model.eval()
    total_loss = 0.0
    n_samples = 0.0
    with torch.no_grad():
        for (data, target) in data_loader:
            data = data.permute((1, 0, 2))
            outputs = model(data.to(device), [])
            loss = objective(outputs, target.to(device))
            total_loss += loss.item() * data.shape[1]
            n_samples += data.shape[1]
    test_loss = total_loss / n_samples
    return test_loss

def train(epoch, train_loader, result_file):
    model.train()
    total_loss = 0
    n_samples = 0
    for (i, (data, labels)) in enumerate(train_loader):
        optimizer.zero_grad()
        data = data.permute((1, 0, 2)).to(device)
        output = model(data, [])
        loss = objective(output, labels.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        total_loss += loss.item() * data.shape[1]
        n_samples += data.shape[1]
    return total_loss / n_samples

def adjust_learning_rate(optimizer, lr):
    """Set the optimizer learning rate."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
best_eval = float('inf')
time_log = 0.0
best_epoch = 0
patience = 0
learning_rate = args.lr
stop_reason = 'epoch_limit'
case = Path('replicate') / f'var{args.noise_var:g}' / f'rho{dgp_rho:g}' / f'seed{args.seed}'
result_pth = str(Path(args.pth) / 'result' / case)
if not os.path.exists(result_pth):
    Path(result_pth).mkdir(parents=True, exist_ok=True)
    print('Create folder for results!')
result_file = result_pth + '/{m}_{act}_ar{dt}_nl{l}_nh{h}_nm{nm}_ds{d}_nt{nt}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_ln{ln}_log.txt'.format(m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, nt=args.ntrain, k=args.K, dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn, nm=args.mlp_size, ln=args.rnn_layernorm, dt=args.arima, act=args.update_nonlinearity)
if Path(result_file).exists():
    raise FileExistsError(f'Result already exists: {result_file}')
initial_loss = test(test_dataloader)
print('initial_loss: {:5.4f}'.format(initial_loss))
f = open(result_file, 'a')
f.write('-' * 89)
f.write('\n')
f.write('seed: {}\n'.format(args.seed))
f.write('dgp_rho: {}\n'.format(dgp_rho))
f.write('noise_var: {}\n'.format(args.noise_var))
f.write('ntrain: {}\n'.format(args.ntrain))
f.write('epochs_max: {}\n'.format(args.epochs))
f.write('run_id: {}\n'.format(os.environ.get('REPLICATE_RUN_ID', 'standalone')))
f.write('args_json: {}\n'.format(json.dumps(vars(args), sort_keys=True)))
f.write('runtime_json: {}\n'.format(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'device': str(device), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic, 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'cpu_threads': torch.get_num_threads()}, sort_keys=True)))
f.write('learning rate = ' + str(args.lr) + ', nlayers = ' + str(args.num_layers) + ', hidden_size = ' + str(args.hidden_size) + ', K =' + str(args.K) + ', d_s = ' + str(args.d_s) + ', total params = ' + str(total_params) + '\n')
f.write('initial_loss: {:5.4f} \n'.format(initial_loss))
f.close()
for epoch in range(args.epochs):
    start_time = time.time()
    train_loss = train(epoch, train_dataloader, result_file)
    elapsed = time.time() - start_time
    valid_loss = test(val_dataloader)
    test_loss = test(test_dataloader)
    print('-' * 89)
    print('| epoch {:3d} | time: {:5.2f}s | lr {:05.5f} | train loss {:5.4f} | valid loss {:5.4f} | test loss {:5.4f}'.format(epoch, elapsed, optimizer.param_groups[0]['lr'], train_loss, valid_loss, test_loss))
    print('-' * 89)
    f = open(result_file, 'a')
    f.write('| epoch {:3d} | time: {:5.2f}s | lr {:05.5f} | train loss {:5.4f} | valid loss {:5.4f} | test loss {:5.4f} \n'.format(epoch, elapsed, optimizer.param_groups[0]['lr'], train_loss, valid_loss, test_loss))
    f.close()
    if valid_loss < best_eval:
        best_eval = valid_loss
        final_test_loss = test_loss
        best_epoch = epoch
        model_clone = copy.deepcopy(model.state_dict())
        opti_clone = copy.deepcopy(optimizer.state_dict())
        patience = 0
    elif patience > 3:
        model.load_state_dict(model_clone)
        optimizer.load_state_dict(opti_clone)
        patience = 0
        learning_rate = learning_rate * 0.5
        adjust_learning_rate(optimizer, learning_rate)
        if learning_rate < 1e-06:
            stop_reason = 'learning_rate_floor'
            break
        test_loss = test(test_dataloader)
        print('=' * 89)
        print('| Reducing learning rate | test loss {}'.format(str(round(test_loss, 4))))
        print('=' * 89)
    else:
        patience += 1
test_loss = test(test_dataloader)
print('=' * 89)
print('| End of training | test loss {:5.4f}'.format(final_test_loss))
print('=' * 89)
f = open(result_file, 'a')
f.write(f'epochs_run: {epoch + 1}\nstop_reason: {stop_reason}\nbest_epoch: {best_epoch}\n')
f.write('| End of training | test loss {:5.4f} \n'.format(final_test_loss))
f.close()

import torch
import torch.nn as nn
import torch.optim as optim
import configargparse
import os
import sys
import time
import copy
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from get_parser import train_opts
from utils import get_CIFAR10, get_EigenWorms, log_start, log_stop
from model.lstm import *
from model.gru import *
from model.rnn import *
import numpy as np
############################### get the hyperparameters ################################
parser = configargparse.ArgumentParser(description='pytorch sequential CIFAR10 classification')
train_opts(parser)
args = parser.parse_args()
if args.task == 'EigenWorms':
    args.nclasses = 5
elif 'CIFAR10' in args.task:
    args.nclasses = 10

############################### set up the GPU environment #############################
torch.autograd.set_detect_anomaly(True)
if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")

if args.cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        str(args.gpu) if not args.use_multi_gpu
        else args.devices
    )
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')

############################### load data ###############################################
if args.task == 'seqCIFAR10':
    train_loader, valid_loader, test_loader = get_CIFAR10(args.batch_train, args.batch_test)
elif args.task == 'noiseCIFAR10':
    train_loader, valid_loader, test_loader = get_CIFAR10(args.batch_train, args.batch_test)
elif args.task == 'EigenWorms':
    train_loader, valid_loader, test_loader = get_EigenWorms(args.batch_train)
else:
    raise NotImplementedError

############################### build model  ############################################
## LSTM
if args.model == 'pytorch_lstm':
    model = PytorchLSTM(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout)
elif args.model == 'paralstm_torch':
    model = ParaLSTM_torch(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                           device, args.bidirectional, d_s=args.d_s, K=args.K, batch_first=args.batch_first,
                           dropout=args.dropout, dropout_lstm=args.dropout_rnn,
                           mlp_size=args.mlp_size, ffn_flag=args.ffn_flag, init_flag=args.init_flag)
elif args.model == 'chrono_lstm':
    model = chrono_LSTM(args.input_size, args.hidden_size, args.nclasses, args.num_layers, args.update_nonlinearity, 
                        device, batch_first=args.batch_first, bidirectional=args.bidirectional, 
                        is_shared_bidirectional=args.is_shared_bidirectional, bias=args.bias, 
                        proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout, Tmax=args.tmax)
elif args.model == 'chrono_paralstm':
    model = chrono_ParaLSTM(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                            device, args.bidirectional, d_s=args.d_s, K=args.K, batch_first=args.batch_first,
                            dropout=args.dropout, dropout_lstm=args.dropout_rnn, mlp_size=args.mlp_size, 
                            ffn_flag=args.ffn_flag, init_flag=args.init_flag, Tmax=args.tmax)
## GRU
elif args.model == 'pytorch_gru':
    model = PytorchGRU(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                       args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn)
elif args.model == 'paragru_torch':
    model = ParaGRU_torch(args.input_size, args.hidden_size, args.nclasses, args.num_layers, batch_first=args.batch_first,
                          d_s=args.d_s, K=args.K, dropout=args.dropout, dropout_gru=args.dropout_rnn,
                          mlp_size=args.mlp_size, ffn_flag=args.ffn_flag, init_flag=args.init_flag,
                          activation=args.activation, ffn_setting=args.ffn_setting)
elif args.model == 'chrono_gru':
    model = chrono_GRU(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                       args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn, Tmax=args.tmax)
elif args.model == 'chrono_paragru':
    model = chrono_ParaGRU(args.input_size, args.hidden_size, args.nclasses, args.num_layers, batch_first=args.batch_first,
                           d_s=args.d_s, K=args.K, dropout=args.dropout, dropout_gru=args.dropout_rnn,
                           mlp_size=args.mlp_size, ffn_flag=args.ffn_flag, init_flag=args.init_flag,
                           activation=args.activation, ffn_setting=args.ffn_setting, Tmax=args.tmax)
else:
    raise NotImplementedError

if args.cuda and not args.use_multi_gpu:
    model = model.to(device)
if args.cuda and args.use_multi_gpu:
    model = nn.DataParallel(model, device_ids=args.devices)

################################ prepare noisy data ########################################
noise = torch.randn(1, 1000 - 32, 96)
noise_train = noise.repeat(args.batch_train, 1, 1).cuda()
noise_test = noise.repeat(args.batch_test, 1, 1).cuda()


################################ set up training ########################################
## Define the loss
objective = nn.CrossEntropyLoss().to(device)
optimizer = getattr(optim, args.optim)(model.parameters(), lr=args.lr)

def test(data_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i, (data, target) in enumerate(data_loader):
            ## Reshape images for sequence learning:
            ## original size: batch_size x 3 x 32 x 32 (batch_size x channels x height x width)
            ### first change to batch_size x height x channels x width
            ### then change to batch_size x 32 x 96
            try:
                data = torch.cat((data.cuda().permute(0, 2, 1, 3).\
                                reshape(data.size(0), data.size(2), -1), noise_test), dim=1) # batch_size x 1000 x 96
            except:
                data = torch.cat((data.cuda().permute(0, 2, 1, 3).\
                                reshape(data.size(0), data.size(2), -1), noise.repeat(data.size(0), 1, 1).cuda()), dim=1) # batch_size x 1000 x 96
            output = model(data.to(device))
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred).to(device)).sum()
    accuracy = 100. * correct / len(data_loader.dataset)
    return accuracy.item()

def train(epoch, train_loader):
    model.train()
    total_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        try:
            images = torch.cat((images.cuda().permute(0, 2, 1, 3).\
                                reshape(images.size(0), images.size(2), -1), noise_train), dim=1)
        except:
            images = torch.cat((images.cuda().permute(0, 2, 1, 3).\
                                reshape(images.size(0), images.size(2), -1), noise.repeat(images.size(0), 1, 1).cuda()), dim=1)
        optimizer.zero_grad()
        output = model(images.to(device))
        loss = objective(output, labels.to(device))
        loss.backward()
        ############## end ##############
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        
        total_loss += loss
        if i % args.log_interval == 0 and i > 0:
            cur_loss = total_loss.item() / args.log_interval
            print('| epoch {:3d} | {:5d}/{:5d} batches | lr {:05.5f} | train loss {:5.2f}'.format(
                epoch, i, len(train_loader), optimizer.param_groups[0]['lr'], cur_loss))
            total_loss = 0

def adjust_learning_rate(optimizer, lr):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

######################################  main ####################################
best_eval = 0.
time_log = 0.
best_epoch = 0
patience = 0
learning_rate = args.lr

## result path
result_pth = os.path.join(ROOT_DIR, 'result/{}'.format(args.task))
ckp_pth = os.path.join(ROOT_DIR, 'checkpoints/{}'.format(args.task))
if not os.path.exists(result_pth):
    os.makedirs(result_pth)
    print('Create folder for results!')
if not os.path.exists(ckp_pth):
    os.makedirs(ckp_pth)
    print('Create folder for checkpoints!')

result_file = result_pth + '/{task}_{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_Tmax{tmax}_in{int}_ffn{ffn}_{file_name}_log.txt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag, task=args.task,
    tmax=args.tmax, file_name=args.file_name)
pt_file = ckp_pth + '/{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_Tmax{tmax}_in{int}_ffn{ffn}_{file_name}_best_.pt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag,
    tmax=args.tmax, file_name=args.file_name)

## start to log
log_start(result_file)

## calculate model total parameters
params = list(model.parameters()) + list(objective.parameters())
total_params = sum(torch.numel(x) for x in params if x.size())
print('The following arguments are used: ')
for arg in vars(args):
    print('  {} {}'.format(arg, getattr(args, arg) or ''))
print('Model total parameters:', total_params)

for epoch in range(args.epochs):
    start_time = time.time()
    train(epoch, train_loader)
    elapsed = time.time() - start_time
    
    valid_acc = test(valid_loader)
    test_acc = test(test_loader)
    ## record the result
    print('-' * 89)
    print('| end of epoch {:3d} | time: {:5.2f}s | valid acc {:5.2f} | test acc {:5.2f}'.format(
        epoch, elapsed, valid_acc, test_acc))
    print('-' * 89)

    if (valid_acc > best_eval):
        best_eval = valid_acc
        final_test_acc = test_acc
        best_epoch = epoch
        torch.save(model, pt_file)
        
        # save model for return later
        model_clone = copy.deepcopy(model.state_dict())
        opti_clone = copy.deepcopy(optimizer.state_dict())
        patience = 0
    else: 
        patience += 1

        if patience >= 3:
            # if the validation loss does not drop for 3 epochs then reduce the learning rate by half
            model.load_state_dict(model_clone)
            optimizer.load_state_dict(opti_clone)
            patience = 0
            learning_rate = learning_rate * 0.5
            adjust_learning_rate(optimizer, learning_rate)
            # break the training if the learning rate is too small
            if learning_rate < 1e-6:
                break
            test_acc = test(test_loader)
            print('=' * 89)
            print('| Reducing learning rate to {:.2e} | test acc {}'.format(learning_rate ,str(round(test_acc, 2))))
            print('=' * 89)
   

## final result
model.load_state_dict(model_clone)
test_acc = test(test_loader)
print('=' * 89)
print('| End of training | test acc {:5.2f}'.format(test_acc))
print('=' * 89)
log_stop()

from torch import nn, optim
import torch
import torch.nn.utils
from pathlib import Path
import numpy as np
import configargparse
import os
import time
import copy
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import utils
from model.rnn_model import PytorchRNN_psMNIST, ParaRNN_torch
from model.lstm_model import PytorchLSTM_psMNIST, ParaLSTM_torch
from model.gru_model import PytorchGRU_psMNIST, ParaGRU_torch_psMNIST
from get_parser import train_opts

############################### get the hyperparameters ################################
parser = configargparse.ArgumentParser(description='pytorch permuted MNIST classification')
train_opts(parser)
args = parser.parse_args()

############################### set up the GPU environment #############################
torch.autograd.set_detect_anomaly(True)
if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")

if args.cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if not args.use_multi_gpu else args.devices
    device = torch.device('cuda:0')
    print('Use GPU: cuda:{}'.format(args.gpu))
else:
    device = torch.device('cpu')
    print('Use CPU')

############################### load data ###############################################
# for data permutation 
perm_generator = torch.Generator()
perm_generator.manual_seed(100)

perm = torch.randperm(
    784,
    generator=perm_generator
)

train_loader, valid_loader, test_loader = utils.get_data(args.batch_train,args.batch_test)

############################### build model  ###############################################
## rnn
if args.model == 'pytorch_rnn':
    model = PytorchRNN_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, dropout_rnn=args.dropout_rnn)
elif args.model == 'pararnn_torch':
    model = ParaRNN_torch(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                          args.update_nonlinearity, d_s=args.d_s, K=args.K,
                          dropout=args.dropout, dropout_rnn=args.dropout_rnn, mlp_size=args.mlp_size,
                          ffn_flag=args.ffn_flag, init_flag=args.init_flag, device=device)
## lstm
elif args.model == 'pytorch_lstm':
    model = PytorchLSTM_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout)
elif args.model == 'paralstm_torch':
    model = ParaLSTM_torch(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                           device, args.bidirectional, d_s=args.d_s, K=args.K, dropout=args.dropout, dropout_lstm=args.dropout_rnn,
                           mlp_size=args.mlp_size, ffn_flag=args.ffn_flag, init_flag=args.init_flag)
### gru
elif args.model == 'pytorch_gru':
    model = PytorchGRU_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                               args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn) 
elif args.model == 'paragru_torch':
    model = ParaGRU_torch_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers, 
                                  d_s=args.d_s, K=args.K, dropout=args.dropout, dropout_gru=args.dropout_rnn,
                                  mlp_size=args.mlp_size, ffn_flag=args.ffn_flag, init_flag=args.init_flag)
else:
    raise ValueError("No implementation for {} model".format(args.model))

if args.cuda and not args.use_multi_gpu:
    model = model.to(device)
if args.cuda and args.use_multi_gpu:
    model = nn.DataParallel(model, device_ids=args.devices)


################################## set up training ###########################################
## Define the loss
objective = nn.CrossEntropyLoss().to(device)
optimizer = getattr(optim, args.optim)(model.parameters(), lr=args.lr)

## calculate model total parameters
params = list(model.parameters()) + list(objective.parameters())
total_params = sum(torch.numel(x) for x in params if x.size())
print('Args:', args)
print('Model total parameters:', total_params)

def test(data_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in data_loader:
            ## Reshape images for sequence learning:
            data = data.reshape(data.size(0), 1, 784)
            data = data.permute(2, 0, 1)
            data = data[perm, :, :]
            output = model(data.to(device))
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred).to(device)).sum()
    accuracy = 100. * correct / len(data_loader.dataset)
    return accuracy.item()

def train(epoch, train_loader, result_file):
    model.train()
    total_loss = 0
    for i, (images, labels) in enumerate(train_loader):
        images = images.reshape(images.size(0), 1, 784)
        images = images.permute(2, 0, 1)
        images = images[perm, :, :]
        
        optimizer.zero_grad()
        output = model(images.to(device))
        loss = objective(output, labels.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        
        total_loss += loss
        if i % args.log_interval == 0 and i > 0:
            cur_loss = total_loss.item() / args.log_interval
            log = ('| epoch {:3d} | {:5d}/{:5d} batches | lr {:05.5f} | train loss {:5.2f}'.format(
                epoch, i, len(train_loader), optimizer.param_groups[0]['lr'], cur_loss))
            print(log)
            f = open(result_file, 'a')
            f.write(log+'\n')
            f.close()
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
result_pth = args.pth + "/result"
ckp_pth = args.pth + "/checkpoints"
if not os.path.exists(result_pth):
    Path(result_pth).mkdir(parents=True, exist_ok=True)
    print('Create folder for results!')
if not os.path.exists(ckp_pth):
    Path(ckp_pth).mkdir(parents=True, exist_ok=True)
    print('Create folder for checkpoints!')
    

result_file = result_pth + '/psMNIST_{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_log.txt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag)
pt_file = ckp_pth + '/{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_best.pt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag)

for epoch in range(args.epochs):
    start_time = time.time()
    train(epoch, train_loader, result_file)
    elapsed = time.time() - start_time
    
    valid_acc = test(valid_loader)
    test_acc = test(test_loader)
    ## record the result
    print('-' * 89)
    print('| end of epoch {:3d} | time: {:5.2f}s | valid acc {:5.2f} | test acc {:5.2f}'.format(
        epoch, elapsed, valid_acc, test_acc))
    print('-' * 89)
    
    f = open(result_file, 'a')
    if epoch == 0:
        f.write('## learning rate = ' + str(args.lr) + ', nlayers = ' + str(args.num_layers) + ', hidden_size = ' + str(
                args.hidden_size) + ', K =' + str(args.K) + ', d_s = ' + str(args.d_s) + ', total params = ' + str(total_params)+ '\n')
    f.write('| end of epoch {:3d} | time: {:5.2f}s | valid acc {:5.2f} | test acc {:5.2f} \n'.format(
        epoch, elapsed, valid_acc, test_acc))
    f.close()
    
    if (valid_acc > best_eval):
        best_eval = valid_acc
        final_test_acc = test_acc
        best_epoch = epoch
        torch.save(model, pt_file)
        print('Saved as %s' % pt_file)
        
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
            print('| Reducing learning rate | test acc {}'.format(str(round(test_acc, 2))))
            print('=' * 89)
    

## final result
model.load_state_dict(model_clone)
test_acc = test(test_loader)
print('=' * 89)
print('| End of training | test acc {:5.2f}'.format(test_acc))
print('=' * 89)
f = open(result_file, 'a')
f.write('| End of training | test acc {:5.2f} \n'.format(test_acc))
f.close()      
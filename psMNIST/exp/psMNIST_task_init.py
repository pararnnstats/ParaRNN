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

from model.rnn_model import PytorchRNN_psMNIST, PytorchRNN_psMNIST_identity_init, PytorchRNN_psMNIST_R4
from model.lstm_model import PytorchLSTM_psMNIST, PytorchLSTM_psMNIST_identity_init, PytorchLSTM_psMNIST_R4
from model.gru_model import PytorchGRU_psMNIST, PytorchGRU_psMNIST_identity_init, PytorchGRU_psMNIST_R4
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
elif args.model == 'pytorch_rnn_identity_init':
    model = PytorchRNN_psMNIST_identity_init(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, dropout_rnn=args.dropout_rnn)
elif args.model == 'pytorch_rnn_r4':
    model = PytorchRNN_psMNIST_R4(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, dropout_rnn=args.dropout_rnn)                
## lstm
elif args.model == 'pytorch_lstm':
    model = PytorchLSTM_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout)
elif args.model == 'pytorch_lstm_identity_init':
    model = PytorchLSTM_psMNIST_identity_init(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout)
elif args.model == 'pytorch_lstm_r4':
    model = PytorchLSTM_psMNIST_R4(args.input_size, args.hidden_size, args.nclasses, args.num_layers,
                        args.update_nonlinearity, device, batch_first=args.batch_first,
                        bidirectional=args.bidirectional, is_shared_bidirectional=args.is_shared_bidirectional,
                        bias=args.bias, proj_size=args.proj_size, dropout_rnn=args.dropout_rnn, dropout=args.dropout)
### gru
elif args.model == 'pytorch_gru':
    model = PytorchGRU_psMNIST(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                               args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn)
elif args.model == 'pytorch_gru_identity_init':
    model = PytorchGRU_psMNIST_identity_init(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                               args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn)
elif args.model == 'pytorch_gru_r4':
    model = PytorchGRU_psMNIST_R4(args.input_size, args.hidden_size, args.nclasses, args.num_layers, device, args.batch_first,
                               args.bidirectional, args.is_shared_bidirectional, args.bias, args.dropout, args.dropout_rnn)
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
    total_loss = 0
    n_samples = 0
    with torch.no_grad():
        for data, target in data_loader:
            ## Reshape images for sequence learning:
            data = data.reshape(data.size(0), 1, 784)
            data = data.permute(2, 0, 1)
            data = data[perm, :, :]
            output = model(data.to(device))
            pred = output.data.max(1, keepdim=True)[1]
            loss = objective(output, target.to(device))
            total_loss += loss * data.shape[1]
            n_samples += data.shape[1]
            correct += pred.eq(target.data.view_as(pred).to(device)).sum()
    accuracy = 100. * correct / len(data_loader.dataset)
    test_loss = total_loss.item() / n_samples
    return accuracy.item(), test_loss

def train(epoch, train_loader, result_file):
    model.train()
    total_loss = 0
    n_samples = 0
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
        
        total_loss += loss * images.shape[1]
        n_samples += images.shape[1]
        
    return total_loss / n_samples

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
result_pth = args.pth + "/result/{m}_lr{lr}".format(m=args.model, lr=args.lr)
ckp_pth = args.pth + "/checkpoints"
weight_hh_pth0 = result_pth + '/weight_hh_layer0_lr{lr}'.format(lr=args.lr)
weight_hh_pth1 = result_pth + '/weight_hh_layer1_lr{lr}'.format(lr=args.lr)
weight_ih_pth0 = result_pth + '/weight_ih_layer0_lr{lr}'.format(lr=args.lr)
weight_ih_pth1 = result_pth + '/weight_ih_layer1_lr{lr}'.format(lr=args.lr)
if not os.path.exists(result_pth):
    Path(result_pth).mkdir(parents=True, exist_ok=True)
    print('Create folder for results!')
if not os.path.exists(ckp_pth):
    Path(ckp_pth).mkdir(parents=True, exist_ok=True)
    print('Create folder for checkpoints!')
if not os.path.exists(weight_hh_pth0):
    Path(weight_hh_pth0).mkdir(parents=True, exist_ok=True)
    print('Create folder for weight_hh in layer0!')
if not os.path.exists(weight_hh_pth1):
    Path(weight_hh_pth1).mkdir(parents=True, exist_ok=True)
    print('Create folder for weight_hh in layer1!')
if not os.path.exists(weight_ih_pth0):
    Path(weight_ih_pth0).mkdir(parents=True, exist_ok=True)
    print('Create folder for weight_ih in layer0!')
if not os.path.exists(weight_ih_pth1):
    Path(weight_ih_pth1).mkdir(parents=True, exist_ok=True)
    print('Create folder for weight_ih in layer1!')
    

result_file = result_pth + '/psMNIST_{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_log.txt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag)
pt_file = ckp_pth + '/{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_best.pt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag)

if 'rnn' in args.model:
    torch.save(model.rnn.weight_hh_l0.data, weight_hh_pth0 + '/epoch_0.pt')
    torch.save(model.rnn.weight_hh_l1.data, weight_hh_pth1 + '/epoch_0.pt')
    torch.save(model.rnn.weight_ih_l0.data, weight_ih_pth0 + '/epoch_0.pt')
    torch.save(model.rnn.weight_ih_l1.data, weight_ih_pth1 + '/epoch_0.pt')
elif 'lstm' in args.model:
    torch.save(model.lstm.weight_hh_l0.data, weight_hh_pth0 + '/epoch_0.pt')
    torch.save(model.lstm.weight_hh_l1.data, weight_hh_pth1 + '/epoch_0.pt')
    torch.save(model.lstm.weight_ih_l0.data, weight_ih_pth0 + '/epoch_0.pt')
    torch.save(model.lstm.weight_ih_l1.data, weight_ih_pth1 + '/epoch_0.pt')
elif 'gru' in args.model:
    torch.save(model.gru.weight_hh_l0.data, weight_hh_pth0 + '/epoch_0.pt')
    torch.save(model.gru.weight_hh_l1.data, weight_hh_pth1 + '/epoch_0.pt')
    torch.save(model.gru.weight_ih_l0.data, weight_ih_pth0 + '/epoch_0.pt')
    torch.save(model.gru.weight_ih_l1.data, weight_ih_pth1 + '/epoch_0.pt')

# # the following two variables are used to control the process to break after 200 epochs after lr < 1e-6
# continue_fixed_lr = False
# fixed_lr_epochs = 0
for epoch in range(args.epochs):
    start_time = time.time()
    train_loss = train(epoch, train_loader, result_file)
    elapsed = time.time() - start_time
    
    valid_acc, valid_loss = test(valid_loader)
    test_acc, test_loss = test(test_loader)
    ## record the result
    print('-' * 89)
    print('| end of epoch {:3d} | time: {:5.2f}s | valid acc {:5.2f} | test acc {:5.2f}'.format(
        epoch, elapsed, valid_acc, test_acc))
    print('-' * 89)
    
    f = open(result_file, 'a')
    if epoch == 0:
        f.write('## learning rate = ' + str(args.lr) + ', nlayers = ' + str(args.num_layers) + ', hidden_size = ' + str(
                args.hidden_size) + ', K =' + str(args.K) + ', d_s = ' + str(args.d_s) + ', total params = ' + str(total_params)+ '\n')
    f.write('| end of epoch {:3d} | time: {:5.2f}s | valid acc {:5.2f} | test acc {:5.2f} | train loss {:5.4f} | valid loss {:5.4f} | test loss {:5.4f}\n'.format(
        epoch, elapsed, valid_acc, test_acc, train_loss, valid_loss, test_loss))
    f.close()
    
    # if epoch % 10 == 9:
    if 'rnn' in args.model:
        torch.save(model.rnn.weight_hh_l0.data, weight_hh_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.rnn.weight_hh_l1.data, weight_hh_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.rnn.weight_ih_l0.data, weight_ih_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.rnn.weight_ih_l1.data, weight_ih_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
    elif 'lstm' in args.model:
        torch.save(model.lstm.weight_hh_l0.data, weight_hh_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.lstm.weight_hh_l1.data, weight_hh_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.lstm.weight_ih_l0.data, weight_ih_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.lstm.weight_ih_l1.data, weight_ih_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
    elif 'gru' in args.model:
        torch.save(model.gru.weight_hh_l0.data, weight_hh_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.gru.weight_hh_l1.data, weight_hh_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.gru.weight_ih_l0.data, weight_ih_pth0 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
        torch.save(model.gru.weight_ih_l1.data, weight_ih_pth1 + '/epoch_{epoch}.pt'.format(epoch=epoch+1))
    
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
            print('=' * 89)
            print('Validation accuracy does not increase!')
            print('=' * 89)
    

## final result
test_acc, _ = test(test_loader)
print('=' * 89)
print('| End of training | test acc {:5.2f}'.format(test_acc))
print('=' * 89)
f = open(result_file, 'a')
f.write('| End of training | test acc {:5.2f} \n'.format(test_acc))
f.close()      
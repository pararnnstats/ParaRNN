from torch import nn, optim
import torch
import torch.nn.utils
from pathlib import Path
import numpy as np
import argparse
import configargparse
import os
import time
import copy
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from model.modify_xl.xl import TransformerXL
from get_parser import train_opts
import utils

############################### get the hyperparameters ################################
parser = parser = configargparse.ArgumentParser(description='pytorch permuted MNIST classification')
train_opts(parser)
args = parser.parse_args()

############################### set up the GPU environment #############################
torch.autograd.set_detect_anomaly(True)
if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")

if args.cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if not args.use_multi_gpu else args.devices
    device = torch.device('cuda:{}'.format(args.gpu))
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
class Exp_TransformerXL(object):
    def __init__(self, args):
        super(Exp_TransformerXL, self).__init__()
        self.args = args
    
    def init_weight(self, weight):
        args = self.args
        if args.init == 'uniform':
            nn.init.uniform_(weight, -args.init_range, args.init_range)
        elif args.init == 'normal':
            nn.init.normal_(weight, 0.0, args.init_std)

    def init_bias(self, bias):
        nn.init.constant_(bias, 0.0)

    def weights_init(self, m):
        args = self.args
        classname = m.__class__.__name__
        if classname.find('Linear') != -1:
            if hasattr(m, 'weight') and m.weight is not None:
                self.init_weight(m.weight)
            if hasattr(m, 'bias') and m.bias is not None:
                self.init_bias(m.bias)
        elif classname.find('LayerNorm') != -1:
            if hasattr(m, 'weight'):
                nn.init.normal_(m.weight, 1.0, args.init_std)
            if hasattr(m, 'bias') and m.bias is not None:
                self.init_bias(m.bias)
        elif classname.find('TransformerXL') != -1:
            if hasattr(m, 'r_emb'):
                self.init_weight(m.r_emb)
            if hasattr(m, 'r_w_bias'):
                self.init_weight(m.r_w_bias)
            if hasattr(m, 'r_r_bias'):
                self.init_weight(m.r_r_bias)
            if hasattr(m, 'r_bias'):
                self.init_bias(m.r_bias)
            
    def _build_model(self):
        model_dict = {
            'brt': TransformerXL,
            'parabrt': TransformerXL
        }
        if self.args.model=='brt':
            model = model_dict[self.args.model](
                self.args.num_layers,
                self.args.n_heads, 
                self.args.d_model, 
                self.args.d_head,
                self.args.d_ff,
                self.args.dec_in, 
                self.args.c_out, 
                self.args.dropout,
                self.args.attn_dropout,
                self.args.pre_lnorm,
                self.args.seq_len, 
                self.args.ext_len,
                self.args.mem_len,
                self.args.pred_len, 
                self.args.same_length,
                device,
                self.args.pos_enc,
                self.args.temp_enc,
                self.args.embed, 
                self.args.freq,
                self.args.recurrent_layer,
                self.args.d_state, 
                self.args.n_state,
                self.args.n_chunk,
                False,
                self.args.d_s,
                self.args.init_flag
            ).float()
        elif self.args.model=='parabrt':
            model = model_dict[self.args.model](
                self.args.num_layers,
                self.args.n_heads, 
                self.args.d_model, 
                self.args.d_head,
                self.args.d_ff,
                self.args.dec_in, 
                self.args.c_out, 
                self.args.dropout,
                self.args.attn_dropout,
                self.args.pre_lnorm,
                self.args.seq_len, 
                self.args.ext_len,
                self.args.mem_len,
                self.args.pred_len, 
                self.args.same_length,
                device,
                self.args.pos_enc,
                self.args.temp_enc,
                self.args.embed, 
                self.args.freq,
                self.args.recurrent_layer,
                self.args.d_state, 
                self.args.n_state,
                self.args.n_chunk,
                True,
                self.args.d_s,
                self.args.init_flag
            ).float()
        else:
            raise NotImplementedError

        model.apply(self.weights_init)
        if self.args.model == 'parabrt':
            for name, module in model.named_modules():
                if name == 'layers.{}.dec_attn.state_self_attn'.format(self.args.recurrent_layer):
                    module.add_mask()
                    # print(module.q_net.weight)

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        elif self.args.use_gpu:
            model = model.to(device)
        return model

exp = Exp_TransformerXL(args)
model = exp._build_model()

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
            mems = tuple()
            ## Reshape images for sequence learning:
            data = data.reshape(data.size(0), 1, 784)
            data = data.permute(2, 0, 1)
            data = data[perm, :, :]
            output, mems = model(data.to(device), *mems)
            pred = output.data.max(1, keepdim=True)[1]
            # print('output', output.shape)
            # print('pred', pred.shape)
            # print('target', target.shape)
            correct += pred.eq(target.data.view_as(pred).to(device)).sum()
    accuracy = 100. * correct / len(data_loader.dataset)
    return accuracy.item()

def train(epoch, train_loader, result_file):
    model.train()
    total_loss = 0
    for i, (images, labels) in enumerate(train_loader):
        mems = tuple()
        images = images.reshape(images.size(0), 1, 784)
        images = images.permute(2, 0, 1)
        images = images[perm, :, :]

        optimizer.zero_grad()
        
        output, mems = model(images.to(device), *mems)
        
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
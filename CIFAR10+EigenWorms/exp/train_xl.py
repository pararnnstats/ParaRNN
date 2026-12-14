import configargparse
import os
import time
import copy
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from get_parser import train_opts

############################### get the hyperparameters ################################
parser = configargparse.ArgumentParser(description='pytorch sequential CIFAR10 classification')
train_opts(parser)
args = parser.parse_args()
if args.task == 'EigenWorms':
    args.nclasses = 5
elif 'CIFAR10' in args.task:
    args.nclasses = 10

############################### set up the GPU environment #############################
# Set GPU visibility before importing PyTorch or model modules.
if args.cuda:
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        args.devices.replace(' ', '') if args.use_multi_gpu else str(args.gpu)
    )

import torch
import torch.nn as nn
import torch.optim as optim

from model.modify_xl.xl import TransformerXL
from model.modify_xl.para_attn import ParaAttn
from utils import get_CIFAR10, get_noisy_CIFAR10, get_EigenWorms, log_start, log_stop

torch.autograd.set_detect_anomaly(True)
if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")

if args.cuda:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is requested but unavailable.")
    device = torch.device('cuda:0')
    num_available_gpus = torch.cuda.device_count()
    if args.use_multi_gpu and not 1 <= args.num_gpus <= num_available_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs, but only "
            f"{num_available_gpus} are visible."
        )
    print('CUDA_VISIBLE_DEVICES:', os.environ["CUDA_VISIBLE_DEVICES"])
    print('Number of visible GPUs:', num_available_gpus)
else:
    device = torch.device('cpu')
    print('Use CPU')

############################### load data ###############################################
if args.task == 'seqCIFAR10':
    train_loader, valid_loader, test_loader = get_CIFAR10(args.batch_train, args.batch_test)
elif args.task == 'noiseCIFAR10':
    train_loader, valid_loader, test_loader = get_noisy_CIFAR10(args.batch_train, args.batch_test)
elif args.task == 'EigenWorms':
    train_loader, valid_loader, test_loader = get_EigenWorms(args.batch_train)
else:
    raise NotImplementedError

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
                self.args.init_flag,
                all_recurrent=True if self.args.task == 'EigenWorms' else False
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
                self.args.init_flag,
                all_recurrent=True if self.args.task == 'EigenWorms' else False
            ).float()
        else:
            raise NotImplementedError

        model.apply(self.weights_init)

        if self.args.model == 'parabrt':
            for name, module in model.named_modules():
                if isinstance(module, ParaAttn) or name == 'layers.{}.dec_attn.state_self_attn'.format(self.args.recurrent_layer):
                    module.add_mask()
            print('Para mask is added!')

        model = model.to(device)
        if self.args.cuda and self.args.use_multi_gpu:
            model = nn.DataParallel(model, device_ids=list(range(self.args.num_gpus)))
        return model

exp = Exp_TransformerXL(args)
model = exp._build_model()


################################## set up training ###########################################
## Define the loss
objective = nn.CrossEntropyLoss().to(device)
optimizer = getattr(optim, args.optim)(model.parameters(), lr=args.lr)

def test(data_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in data_loader:
            mems = tuple()
            ## Reshape images for sequence learning:
            data = data.reshape(data.size(0), data.size(1), -1)
            output, mems = model(data.to(device), *mems)
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred).to(device)).sum()
    accuracy = 100. * correct / len(data_loader.dataset)
    return accuracy.item()

def train(epoch, train_loader):
    model.train()
    total_loss = 0
    for i, (images, labels) in enumerate(train_loader):
        mems = tuple()
        images = images.reshape(images.size(0), images.size(1), -1)

        optimizer.zero_grad()
        output, mems = model(images.to(device), *mems)
        loss = objective(output, labels.to(device))
        loss.backward()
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

result_file = result_pth + '/{task}_{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_log.txt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag, task=args.task)
pt_file = ckp_pth + '/{m}_nl{l}_nh{h}_nm{nm}_ds{d}_K{k}_dp{dp}_dr{dr}_bsz{b}_lr{lr}_in{int}_ffn{ffn}_best.pt'.format(
    m=args.model, l=args.num_layers, h=args.hidden_size, d=args.d_s, k=args.K,
    dp=args.dropout, b=args.batch_train, lr=args.lr, dr=args.dropout_rnn,
    nm=args.mlp_size, int=args.init_flag, ffn=args.ffn_flag)

## START TO LOG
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
        # print('Saved as %s' % pt_file)
        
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
log_stop() 
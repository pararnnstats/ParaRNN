from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric

import numpy as np

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

import math
import os
import time

import warnings
warnings.filterwarnings('ignore')
torch.autograd.set_detect_anomaly(True)

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from data.data_reader_xl import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from data.data_loader_xl import get_iter
from exp.exp_basic import Exp_Basic
from model.modify_xl.xl import TransformerXL

class Exp_TransformerXL(Exp_Basic):
    def __init__(self, args):
        super(Exp_TransformerXL, self).__init__(args)
    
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
                self._acquire_device(),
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
                self._acquire_device(),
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
        return model

    def _get_data(self, flag):
        args = self.args

        data_dict = {
            'ETTh1':Dataset_ETT_hour,
            'ETTh2':Dataset_ETT_hour,
            'ETTm1':Dataset_ETT_minute,
            'ETTm2':Dataset_ETT_minute,
            'WTH':Dataset_Custom,
            'ECL':Dataset_Custom,
            'Solar':Dataset_Custom,
            'custom':Dataset_Custom,
        }
        Data = data_dict[self.args.data]
        timeenc = 0 if args.embed!='timeF' else 1

        if flag == 'test':
            shuffle_flag = False; drop_last = True; batch_size = args.batch_test; freq=args.freq
        else:
            shuffle_flag = False; drop_last = True; batch_size = args.batch_train; freq=args.freq
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.ext_len, args.pred_len],
            features=args.features,
            target=args.target,
            inverse=args.inverse,
            timeenc=timeenc,
            freq=freq,
            cols=args.cols,
            sep=args.sep
        )
        # We add the following module for sequentially producing batches
        print(flag, data_set.get_len())
        
        data_loader = get_iter(dataset=data_set, batch_size=batch_size, 
                               size=[args.seq_len, args.ext_len, args.pred_len], 
                               device=self._acquire_device())

        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.lr)
        return model_optim
    
    def _select_criterion(self):
        criterion =  nn.MSELoss()
        return criterion
    
    def _select_scheduler(self):
        if self.args.scheduler == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(self._select_optimizer(),
                         self.args.max_step, eta_min=self.args.eta_min)
            return scheduler
        elif self.args.scheduler == 'steplr':
            scheduler = optim.lr_scheduler.StepLR(self._select_optimizer(), step_size=2, gamma=0.1)
        elif self.args.scheduler == 'default':
            return None


    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()

        total_loss = []
        mems = tuple()
        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark) in enumerate(vali_loader):
            pred, true, mems = self._process_one_batch(
                vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mems)
            loss = criterion(pred.detach().cpu(), true.detach().cpu())
            total_loss.append(loss)
        total_loss = np.average(total_loss)
      
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag = 'train')
        vali_data, vali_loader = self._get_data(flag = 'val')
        test_data, test_loader = self._get_data(flag = 'test')

        path = os.path.join(self.args.checkpoints, self.args.data)
        path = os.path.join(path, setting)
        
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        model_optim = self._select_optimizer()
        criterion =  self._select_criterion()
        scheduler = self._select_scheduler()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.epochs):
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            mems = tuple()
            for i, (batch_x,batch_y,batch_x_mark,batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                
                model_optim.zero_grad()
                pred, true, mems = self._process_one_batch(
                    train_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mems)
                loss = criterion(pred, true) + 1e-7
                train_loss.append(loss.item())
                
                if (i+1) % 100==0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time()-time_now)/iter_count
                    left_time = speed*((self.args.epochs - epoch)*train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward(retain_graph=True)
                    if self.args.to_clip:
                        nn.utils.clip_grad_norm(self.model.parameters(), self.args.clip)
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch+1, time.time()-epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            
            if self.args.scheduler == 'default':
                    adjust_learning_rate(model_optim, epoch+1, self.args)
            else:
                if epoch+1 < self.args.warmup_step:
                    curr_lr = self.args.lr * (epoch + 1) / self.args.warmup_step
                    model_optim.param_groups[0]['lr'] = curr_lr
                else:
                    scheduler.step()
            
            # result save
            folder_path = self.args.pth + '/results/'+self.args.model+'/'+self.args.data+'/' + setting +'/'
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            
            with open(folder_path+'log.txt', 'a+') as f:
                f.write("| Epoch: {0} | Steps: {1} |  Train Loss: {2:.4f} | Vali Loss: {3:.4f} | Test Loss: {4:.4f} \n".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            
            
        best_model_path = path+'/'+'checkpoint.pt'
        self.model.load_state_dict(torch.load(best_model_path))
        
        return self.model

    def test(self, setting):
        test_data, test_loader = self._get_data(flag='test')
        
        self.model.eval()
        
        preds = []
        trues = []

        mems = tuple()
        
        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark) in enumerate(test_loader):
            pred, true, mems = self._process_one_batch(
                test_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mems)
            preds.append(pred.detach().cpu().numpy())
            trues.append(true.detach().cpu().numpy())

        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))

        return np.array([mae, mse, rmse, mape, mspe])

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')
        
        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path+'/'+'checkpoint.pt'
            self.model.load_state_dict(torch.load(best_model_path))

        self.model.eval()
        
        preds = []
        mems = tuple()
        
        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark) in enumerate(pred_loader):
            pred, true, mems = self._process_one_batch(
                pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mems)
            preds.append(pred.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        
        # result save
        folder_path = './results/'+self.args.model+'/' + setting +'/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        np.save(folder_path+'real_prediction.npy', preds)
        
        return

    def _process_one_batch(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mems):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float()
        
        if batch_x_mark is not None:
            batch_x_mark = batch_x_mark.float().to(self.device)
    
        if batch_y_mark is not None:
            batch_y_mark = batch_y_mark.float().to(self.device)

        outputs, mems = self.model(batch_x, batch_x_mark,*mems)
        
        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)
        f_dim = -1 if self.args.features=='MS' else 0
        batch_y = batch_y[:,:,f_dim:].to(self.device)

        return outputs, batch_y, mems
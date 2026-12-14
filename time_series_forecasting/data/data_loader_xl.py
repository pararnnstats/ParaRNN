import numpy as np
from sklearn import datasets
import torch
import torch.nn as nn
import pandas as pd
import os


# def transform(x, bsz):
#     data_len, dim = x.shape
#     split_size = int(data_len // bsz)
#     y = x.split(split_size, dim=0)
#     x = torch.cat(y, dim=1)
#     x = x.reshape(split_size, bsz, dim)
#     return x

class OrderedIterator(object):
    def __init__(self, xdata, ydata, data_stamp, bsz, seq_len, pred_len, batch_step=1, ext_len = None, device='cpu'):
  
        self.bsz = bsz
        self.ext_len = ext_len if ext_len is not None else 0
        # seq_len = dec_inp_len
        self.seq_len = seq_len
        self.pred_len = pred_len

        assert seq_len >= pred_len, 'seq_len < pred_len'

        self.overlap = self.seq_len - self.bsz        

        self.device = device  

        self.xdata = xdata.unfold(dimension=0, size=bsz, step=batch_step).permute(0, 2, 1).to(device)
        self.ydata = ydata.unfold(dimension=0, size=bsz, step=batch_step).permute(0, 2, 1).to(device)
        self.data_stamp = data_stamp.unfold(dimension=0, size=bsz, step=batch_step).permute(0, 2, 1).to(device)

        # # Work out how cleanly we can divide the dataset into bsz parts.
        # self.total_len = xdata.size(0) // bsz

        # assert self.total_len >= seq_len, 'not enough data for one batch'

        # # Trim off any extra elements that wouldn't cleanly fit (remainders).
        # xdata = xdata.narrow(0, 0, self.total_len*bsz)
        # ydata = ydata[self.pred_len: self.total_len*bsz+self.pred_len]

        # # Evenly divide the data across the bsz batches.
        # # data: len x bsz x dim
        # self.xdata = transform(xdata, bsz).contiguous().to(device)
        # self.ydata = transform(ydata, bsz).contiguous().to(device)


        self.length=None

    def get_batch(self, i):
        beg_idx = i * (self.seq_len - self.ext_len - self.overlap)
        end_idx = beg_idx + self.seq_len

        data = self.xdata[beg_idx:end_idx]
        # target = self.ydata[end_idx-self.pred_len: end_idx]
        target = self.ydata[end_idx: end_idx+self.pred_len]
        
        data_stamp = self.data_stamp[beg_idx:end_idx]
        target_stamp = self.data_stamp[end_idx: end_idx+self.pred_len]

        # data.shape = [n_batch, seq_len, bsz, dim]
        return data, target, data_stamp, target_stamp

    def get_fixlen_iter(self, start=0):
        # stop = (self.xdata.size(0) - self.seq_len) // (self.seq_len - self.ext_len) + 1

        # for i in range(start, stop, 1):
        #     yield self.get_batch(i)   
        
        i = start
        while (i * (self.seq_len - self.ext_len - self.overlap) + self.seq_len + self.pred_len <= self.xdata.size(0)):
            yield self.get_batch(i)
            i += 1


    def __iter__(self):
        return self.get_fixlen_iter()
    
    def __len__(self):
        # stop = (self.xdata.size(0) - self.seq_len) // (self.seq_len - self.ext_len) + 1
        self.length = (self.xdata.size(0) - (self.seq_len + self.pred_len)) // (self.seq_len - self.ext_len- self.overlap) + 1
        return self.length

  
def get_iter(dataset, batch_size, batch_step=1, size=None, device='cpu'):
    
    seq_len = size[0]
    ext_len = size[1]
    pred_len = size[2]
    xdata, ydata, data_stamp = dataset.get_dataset()
    xdata = torch.tensor(xdata).float()
    ydata = torch.tensor(ydata).float()
    data_stamp = torch.tensor(data_stamp).float()
    iterator = OrderedIterator(xdata=xdata, ydata=ydata, data_stamp=data_stamp, 
                               bsz=batch_size, batch_step=batch_step,                              
                               seq_len=seq_len, pred_len=pred_len, ext_len=ext_len,
                               device=device)
    return iterator






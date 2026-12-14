from typing import Any
import torch
import torch.nn as nn
from torch.autograd import Function
from torch import optim
from torch.nn import Parameter
import math
import numpy as np
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from pararnn_layer import mat_vec_mul_para_grad

os.environ['CUDA_VISIBLE_DEVICES'] ='1'


d = 128
seq_len = 128
bsz = 8
steps = 100

os.makedirs(f'{ROOT_DIR}/result', exist_ok=True)
result_pth = f'{ROOT_DIR}/result/sl{seq_len}_d{d}_bsz{bsz}_st{steps}.txt'

for pow in range(-1, int(math.log(d, 2))+1):
    # duplicate bs=1 is for warm-up 
    if pow == -1:
        pow += 1
    bs = 2 ** pow
    print('bs = ', bs)

    blocks = [torch.randn(size=(bs, bs), dtype=torch.float).contiguous()
                        for _ in range(d//bs)]
    weight_hh = torch.block_diag(*blocks).contiguous().cuda()
    h0 = torch.randn(size=(bsz, d), dtype=torch.float).contiguous().cuda()
    all_x = torch.randn(size=(seq_len, bsz, d), dtype=torch.float).contiguous().cuda()
    bias = torch.randn(size=(d,), dtype=torch.float).contiguous().cuda()

    ######################### Forward ##############################################
    pararnn = mat_vec_mul_para_grad(weight_hh, h0, all_x, bias, bs).cuda()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    for i in range(steps):
        start[i].record()
        pararnn_output = pararnn()
        end[i].record()
    torch.cuda.synchronize()
    time_elapse = sum([s.elapsed_time(e) for s, e in zip(start, end)]) / (steps*1.0)
    time_std = np.std([s.elapsed_time(e) for s, e in zip(start, end)])
    total_time_forward = np.array([s.elapsed_time(e) for s, e in zip(start, end)])
    print('pararnn time (forward): ', time_elapse, time_std)

    ######################## Backward ##############################################
    optim_pararnn = optim.SGD(pararnn.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    ytrue = torch.randn(size=(seq_len, bsz), dtype=torch.float).cuda()

    start = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    for i in range(steps):
        pararnn_output = pararnn()
        optim_pararnn.zero_grad()
        loss_pararnn = criterion(ytrue.reshape(-1), pararnn_output.sum(dim=-1).reshape(-1))
        start[i].record()
        loss_pararnn.backward()
        end[i].record()
    torch.cuda.synchronize()
    time_elapse_pararnn = sum([s.elapsed_time(e) for s, e in zip(start, end)]) / (steps*1.0)
    time_std_pararnn = np.std([s.elapsed_time(e) for s, e in zip(start, end)])
    total_time_backward= np.array([s.elapsed_time(e) for s, e in zip(start, end)])
    print('pararnn time (backward): ', time_elapse_pararnn, time_std_pararnn)
    
    f = open(result_pth, 'a')
    f.write('bs={bs}; Forward: {f}, std {fstd}; Backward: {b}, std {bstd}; Sum: {s}, std{sstd}\n'.format(
        bs=bs, f=time_elapse, b=time_elapse_pararnn, s=time_elapse+time_elapse_pararnn,
        fstd=time_std, bstd=time_std_pararnn, sstd=np.std(total_time_forward+total_time_backward)))
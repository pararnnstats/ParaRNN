from typing import Any
import torch
import torch.nn as nn
from torch.autograd import Function
from torch import optim

from cupy.cuda import function
from pynvrtc.compiler import Program
from collections import namedtuple
import os
os.environ['CUDA_VISIBLE_DEVICES'] ='0'

Mul_CODE = """
extern "C" {
    __forceinline__ __device__ float reluf(float x)
    {
        return (x > 0.f) ? x : 0.f;
    }

    __global__ void mat_vec_mul_fwd(const float * weight_hh,
                                float * h0,
                                const float * all_x,
                                const float * bias,
                                float * all_h, 
                                const int bs,
                                const int hidden_size,
                                const int batch_size,
                                const int seq_len)
    {
    // ncols: total num of parallelizations
    int ncols = hidden_size * batch_size;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncols) return;

    int cur_pos = i%hidden_size;
    int nblock = cur_pos / bs;
    int nbatch = i / hidden_size;

    // all_x: seq_len x bsz x hidden_size
    // xt: current x (at time point t; elementwise)
    const float *xt = all_x + i;

    // all_h: seq_len x bsz x hidden_size
    // ht: current h (at time point t; elementwise)
    float *ht = all_h + i;

    float *prev_h = h0;

    float sum = 0.0f;

    for (int t = 0; t < seq_len; ++t){
        for (int j = 0; j < bs; ++j){
            sum += weight_hh[cur_pos*hidden_size+nblock*bs+j] * prev_h[nbatch*hidden_size+nblock*bs+j];
        }
        *ht = reluf(sum + (*xt) + bias[cur_pos]);

        if (bs > 32) {
            __syncthreads();
        }
        else if (bs > 1) {
            __syncwarp();
        }
    
        ht += ncols;
        xt += ncols;
        prev_h = ht - ncols - i;

        sum = 0.0f;
    }
    }

    __global__ void mat_vec_mul_bwd(const float * x,
                                    const float * weight_hh,
                                    const float * h0,
                                    const float * h,
                                    const float * bias,
                                    const float * grad_h,
                                    const int seq_len, const int batch_size, const int hidden_size,
                                    const int bs,
                                    float * u,
                                    float * act,
                                    float * cur,
                                    float * gh_beforeact,
                                    float * gweight_hh_cur,
                                    float * grad_x,
                                    float * grad_h0,
                                    float * grad_bias,
                                    float * grad_weight_hh)
    {
    // x, grad_x, h, grad_h: seq_len x bsz x hidden_size
    // weight_hh: hidden_size x hidden_size
    // h0, grad_h0: bsz x hidden_size
    // u, act: bsz x hidden_size
    // cur: bsz x hidden_size initialize to be zeros
    // gweight_hh_cur: bsz x hidden_size x hidden_size (initialize to be zeros, 
    //    is it necessary to have this variables?)
    // gh_beforeact: bsz x hidden_size
    // grad_bias: hidden_size

    int ncols = batch_size * hidden_size;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols) return;

    const float *xp = x+(seq_len-1)*ncols;
    const float *hp = h+(seq_len-1)*ncols;
    float *gxp = grad_x+(seq_len-1)*ncols;
    const float *ghp = grad_h+(seq_len-1)*ncols;

    int cur_pos = col%hidden_size;
    int nblock = cur_pos/bs;
    int nbatch = col/hidden_size;
    int cur_pos_in_block = cur_pos%bs;

    float sum = 0.0f;

    for (int t=seq_len-1; t >= 0; --t)
    {
        const float *prev_h = (t>0) ? (hp-ncols) : (h0);
        // get hidden state before activation (u: bsz x hidden_size)
        sum = 0.0f;
        for (int j = 0; j < bs; ++j){
            sum += weight_hh[cur_pos*hidden_size+nblock*bs+j] * prev_h[nbatch*hidden_size+nblock*bs+j];
        }
        u[col] = sum + xp[col] + bias[cur_pos];
        act[col] = (u[col] > 0.f) ? 1.f : 0.f;
        gh_beforeact[col] = (ghp[col] + cur[col]) * act[col];

        // cur = gh_beforeact(bsz x hidden_sz)@W_h(hidden_sz x hidden_sz)
        sum = 0.0f;
        for (int j = 0; j < bs; ++j){
            sum += gh_beforeact[nbatch*hidden_size+nblock*bs+j] * weight_hh[nblock*bs*hidden_size+nblock*bs+cur_pos_in_block+j*hidden_size];
        }
        cur[col] = sum;

        // gweight_hh_cur(hidden_sz x hidden_sz)
        for (int j = 0; j < bs; ++j){
            gweight_hh_cur[nbatch*hidden_size*hidden_size+cur_pos*hidden_size+nblock*bs+j] += gh_beforeact[col] * prev_h[nbatch*hidden_size+nblock*bs+j];
        }

        gxp[col] = gh_beforeact[col];
        atomicAdd(grad_bias+cur_pos, gxp[col]);
        
        xp -= ncols; 
        hp -= ncols;
        gxp -= ncols;
        ghp -= ncols;

        if (bs > 32) {
            __syncthreads();
        }
        else if (bs > 1) {
            __syncwarp();
        }
    }
    grad_h0[col] = cur[col];
    for (int j = 0; j < hidden_size; ++j){
        atomicAdd(grad_weight_hh+j*hidden_size+cur_pos, gweight_hh_cur[nbatch*hidden_size*hidden_size+cur_pos+j*hidden_size]);
    }
    }
}
"""

def compile_functions(ctx):
        device = torch.cuda.current_device()
        # print ('IndRNN loaded for gpu {}'.format(device))
        mod = function.Module()
        mod.load(bytes(ctx._PTX.encode()))
        fwd_func = mod.get_function('mat_vec_mul_fwd')
        bwd_func = mod.get_function('mat_vec_mul_bwd')

        Stream = namedtuple('Stream', ['ptr'])
        current_stream = Stream(ptr=torch.cuda.current_stream().cuda_stream)

        ctx._DEVICE2FUNC[device] = (current_stream, fwd_func, bwd_func)
        return current_stream, fwd_func, bwd_func

def get_functions(ctx):
        res = ctx._DEVICE2FUNC.get(torch.cuda.current_device(), None)
        return res if res else compile_functions(ctx)

class mat_vec_mul_GPU(Function):
    @staticmethod
    def forward(ctx, weight_hh, h0, all_x, bias, bs, bsz, stream, fwd_func, bwd_func):

        seq_len = all_x.size(0)
        hidden_size = weight_hh.size(0)
        ncols = hidden_size * bsz
        thread_per_block = min(512, ncols)
        num_block = (ncols-1) // thread_per_block+1

        all_h = torch.zeros_like(all_x).contiguous()

        FUNC = fwd_func
        FUNC(args=[
              weight_hh.data_ptr(),
              h0.data_ptr(),
              all_x.data_ptr(),
              bias.data_ptr(),
              all_h.data_ptr(),
              bs,
              hidden_size,
              bsz,
              seq_len
             ],
             block = (thread_per_block, 1, 1),
             grid = (num_block, 1, 1),
             stream=stream
        )
        ctx.save_for_backward(all_x, all_h, weight_hh, h0, bias)
        ctx.bs = bs
        ctx.stream = stream
        ctx.bwd_func = bwd_func

        return all_h
    @staticmethod
    def backward(ctx, grad_h):
        all_x, all_h, weight_hh, h0, bias = ctx.saved_tensors
        seq_len, bsz, hidden_size = all_x.size()
        u = torch.zeros_like(h0).contiguous()
        act = torch.zeros_like(h0).contiguous()
        cur = torch.zeros_like(h0).contiguous()
        gh_beforeact = torch.zeros_like(h0).contiguous()
        gweight_hh_cur = torch.zeros(size=(bsz,hidden_size,hidden_size),
                                     dtype=weight_hh.dtype, device=weight_hh.device).contiguous()
        grad_x = torch.zeros_like(all_x).contiguous()
        grad_h0 = torch.zeros_like(h0).contiguous()
        grad_bias = torch.zeros_like(bias).contiguous()
        grad_weight_hh = torch.zeros_like(weight_hh).contiguous()

        ncols = bsz*hidden_size
        thread_per_block = min(512, ncols)
        num_block = (ncols-1) // thread_per_block + 1

        FUNC = ctx.bwd_func
        FUNC(args=[
             all_x.data_ptr(),
             weight_hh.data_ptr(),
             h0.data_ptr(),
             all_h.data_ptr(),
             bias.data_ptr(),
             grad_h.contiguous().data_ptr(),
             seq_len,
             bsz,
             hidden_size,
             ctx.bs,
             u.data_ptr(),
             act.data_ptr(),
             cur.data_ptr(),
             gh_beforeact.data_ptr(),
             gweight_hh_cur.data_ptr(),
             grad_x.data_ptr(),
             grad_h0.data_ptr(),
             grad_bias.data_ptr(),
             grad_weight_hh.data_ptr()],
             block = (thread_per_block, 1, 1),
             grid = (num_block, 1, 1),
             stream=ctx.stream
             )

        #  weight_hh, h0, all_x, bias, bs, bsz
        # grad_weight_hh = torch.sum(gweight_hh_cur, dim=0)
        # grad_bias = torch.sum(grad_x, dim=(0,1))

        return grad_weight_hh, grad_h0, grad_x, grad_bias, None, None, None, None, None


class mat_vec_mul_para_grad(nn.Module):
    def __init__(self, weight_hh, h0, all_x, bias, bs):
        super(mat_vec_mul_para_grad, self).__init__()
        self.weight_hh = nn.Parameter(weight_hh)
        self.h0 = nn.Parameter(h0)
        self.all_x = nn.Parameter(all_x)
        self.bias = nn.Parameter(bias)
        self.bs = bs
        self.compile_cuda()
    
    def compile_cuda(self):
        self._PROG = Program(Mul_CODE, 'mul.cu')
        self._PTX = self._PROG.compile()
        self._DEVICE2FUNC = {}
        
        self.stream, self.fwd_func, self.bwd_func = get_functions(self)
    
    def forward(self):
        bsz = self.all_x.shape[1]
        h = mat_vec_mul_GPU.apply(self.weight_hh, self.h0, self.all_x, self.bias, self.bs, bsz, self.stream, self.fwd_func, self.bwd_func)
        return h
         


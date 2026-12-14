from contextlib import contextmanager, nullcontext
from threading import local
from ctypes import c_float, addressof
import ctypes as ct
import ctypes.util
from pathlib import Path
import os
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function
import math

_dll_handles = []
if os.name == 'nt':
    _dll_handles.append(os.add_dll_directory(str(Path(torch.__file__).parent / 'lib')))
os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).resolve().parent / '.cupy_cache'))
import cupy as cp
from cupy.cuda import cublas, device

import sys
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

Mul_CODE = r'''
extern "C" {
__global__ void add_x(const float* a,const float* x,float* y,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int k=i/(B*S), b=(i/S)%B, s=i%S; y[i]=a[i]+x[(b*K+k)*S+s]; }
}
__global__ void add_bias(const float* a,const float* bias,float* y,int B,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=a[i]+bias[(i/(B*S))*S+i%S];
}
__global__ void add_x_bias_relu(const float* a,const float* x,const float* bias,float* y,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int k=i/(B*S),b=(i/S)%B,s=i%S;
        float v=(a[i]+x[(b*K+k)*S+s])+bias[k*S+s]; y[i]=(v>0.f) ? v : 0.f; }
}
__global__ void bias_relu(const float* a,const float* bias,float* y,int B,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { float v=a[i]+bias[(i/(B*S))*S+i%S]; y[i]=(v>0.f) ? v : 0.f; }
}
__global__ void relu(const float* a,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=(a[i]>0.f) ? a[i] : 0.f;
}
__global__ void relu_grad(const float* h,const float* g,float* v,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) v[i]=(h[i]>0.f) ? g[i] : 0.f;
}
__global__ void bias_grad(const float* g,float* db,int B,int S,int d) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<d) { int k=i/S,s=i%S; float v=0.f;
        for(int b=0;b<B;++b) v+=g[(k*B+b)*S+s]; db[i]=v; }
}
__global__ void add_x_bias_tanh(const float* a,const float* x,const float* bias,float* y,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int k=i/(B*S),b=(i/S)%B,s=i%S;
        float v=(a[i]+x[(b*K+k)*S+s])+bias[k*S+s]; y[i]=tanhf(v); }
}
__global__ void tanh_grad(const float* h,const float* g,float* v,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) v[i]=g[i]*(1.f-h[i]*h[i]);
}
__global__ void add_x_bias_sigmoid(const float* a,const float* x,const float* bias,float* y,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int k=i/(B*S),b=(i/S)%B,s=i%S;
        float v=(a[i]+x[(b*K+k)*S+s])+bias[k*S+s]; y[i]=1.f/(1.f+expf(-v)); }
}
__global__ void sigmoid_grad(const float* h,const float* g,float* v,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) v[i]=g[i]*h[i]*(1.f-h[i]);
}
// Always copy, including K=1. Both directions use the same launch geometry
// for fixed T, B and d; only the index mapping depends on the block size.
__global__ void layout_batch_to_blocks(const float* src,float* dst,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int s=i%S, row=i/S, b=row%B, k=(row/B)%K, t=row/(B*K);
        dst[i]=src[((t*B+b)*K+k)*S+s]; }
}
__global__ void layout_blocks_to_batch(const float* src,float* dst,int B,int K,int S,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { int s=i%S, row=i/S, k=row%K, b=(row/K)%B, t=row/(K*B);
        dst[i]=src[((t*K+k)*B+b)*S+s]; }
}
}
'''

_kernels = {}

# The same activation selection controls CUDA forward/backward and PyTorch.
_ACTIVATIONS = {
    'relu': ('add_x_bias_relu', 'relu_grad', torch.relu),
    'tanh': ('add_x_bias_tanh', 'tanh_grad', torch.tanh),
    'sigmoid': ('add_x_bias_sigmoid', 'sigmoid_grad', torch.sigmoid),
}


def _activation_spec(activation):
    if not isinstance(activation, str) or activation not in _ACTIVATIONS:
        raise ValueError('activation must be relu, tanh, or sigmoid')
    return _ACTIVATIONS[activation]


def get_functions():
    index = torch.cuda.current_device()
    if index not in _kernels:
        with cp.cuda.Device(index):
            module = cp.RawModule(code=Mul_CODE, options=('--std=c++11',))
            names = ('add_x','add_bias','relu','relu_grad','bias_grad','bias_relu','add_x_bias_relu',
                     'add_x_bias_tanh','tanh_grad','add_x_bias_sigmoid','sigmoid_grad',
                     'layout_batch_to_blocks','layout_blocks_to_batch')
            _kernels[index] = (module, {n:module.get_function(n) for n in names})
    return _kernels[index][1]


class _PrivateBlasHandle:
    # A thread/device-local handle is never borrowed from another framework.
    # Its pointer and math modes therefore need no per-step save/restore.
    def __init__(self, index):
        self.index=index
        self.handle=cublas.create()
        cublas.setPointerMode(self.handle,cublas.CUBLAS_POINTER_MODE_HOST)
        cublas.setMathMode(self.handle,cublas.CUBLAS_DEFAULT_MATH)

    def __del__(self):
        try:
            with cp.cuda.Device(self.index):
                cublas.destroy(self.handle)
        except Exception:
            # CUDA/Python may already be shutting down.
            pass


_blas_handles=local()

# Fixed cuBLASLt is the controlled-experiment default. The original heuristic
# backend remains explicit so old and new benchmark results cannot be confused.
_gemm_backend = 'cublaslt_fixed'


def set_gemm_backend(backend):
    global _gemm_backend
    if backend not in ('cublaslt_fixed', 'cublas', 'custom_cuda'):
        raise ValueError('gemm backend must be cublaslt_fixed, cublas, or custom_cuda')
    _gemm_backend = backend


def get_gemm_backend():
    return _gemm_backend


def sgemm_strided_batched(*args, backend=None):
    backend = get_gemm_backend() if backend is None else backend
    if backend == 'custom_cuda':
        from model.custom_cuda_gemm import sgemm_strided_batched as custom_gemm
        return custom_gemm(*args)
    if backend == 'cublas':
        return cublas.sgemmStridedBatched(*args)
    if backend != 'cublaslt_fixed':
        raise ValueError(f'Unknown GEMM backend: {backend}')
    index = torch.cuda.current_device()
    if not hasattr(_blas_handles, 'fixed_by_device'):
        _blas_handles.fixed_by_device = {}
    if index not in _blas_handles.fixed_by_device:
        _blas_handles.fixed_by_device[index] = FixedGemm()
    return _blas_handles.fixed_by_device[index](*args)


@contextmanager
def cublas_scope(tensor):
    index=tensor.device.index
    guard=torch.cuda.device(index) if torch.cuda.current_device()!=index else nullcontext()
    with guard:
        if not hasattr(_blas_handles,'by_device'):
            _blas_handles.by_device={}
        handles=_blas_handles.by_device
        if index not in handles:
            handles[index]=_PrivateBlasHandle(index)
        torch_stream=torch.cuda.current_stream(index)
        cupy_stream=cp.cuda.get_current_stream()
        if cupy_stream.ptr==torch_stream.cuda_stream:
            scope=nullcontext(cupy_stream)
        else:
            scope=cp.cuda.ExternalStream(torch_stream.cuda_stream)
        with scope as stream:
            # CuPy's cuBLAS wrapper binds this current stream on each GEMM call.
            yield handles[index].handle,stream


@contextmanager
def _bind_backward_resources(tensor):
    # Resolve device, private handle and stream once per thread/stream binding.
    with cublas_scope(tensor) as resources:
        _blas_handles.backward_binding=(tensor.device.index,resources[1].ptr,resources)
        yield resources


@contextmanager
def _backward_stream_scope(resources):
    # The cuBLAS wrapper follows CuPy's current stream. Restore it even on error.
    with resources[1]:
        yield resources


def backward_cublas_scope(tensor):
    index=tensor.device.index
    if torch.cuda.current_device()!=index:
        # Keep device switching scoped; never reuse another device's binding.
        return _bind_backward_resources(tensor)
    stream_ptr=torch.cuda.current_stream(index).cuda_stream
    binding=getattr(_blas_handles,'backward_binding',None)
    if binding is None or binding[0]!=index or binding[1]!=stream_ptr:
        return _bind_backward_resources(tensor)
    resources=binding[2]
    if cp.cuda.get_current_stream().ptr==stream_ptr:
        return nullcontext(resources)
    return _backward_stream_scope(resources)


def launch(fn, tensors, ints, n, stream):
    args = tuple(np.uint64(t.data_ptr()) for t in tensors)+tuple(np.int32(i) for i in ints)
    fn(((n+255)//256,), (256,), args, stream=stream)


class _InitialHiddenLayout(Function):
    """Explicit [B,d] -> contiguous [K,B,bs], with no K=1 shortcut."""
    @staticmethod
    def forward(ctx, h0, K, S, resources, kernels):
        B = h0.shape[0]
        out = h0.new_empty((K, B, S))
        ctx.dimensions = B, K, S
        ctx.kernels = kernels
        launch(kernels['layout_batch_to_blocks'], (h0, out),
               (B, K, S, h0.numel()), h0.numel(), resources[1])
        return out

    @staticmethod
    def backward(ctx, g):
        B, K, S = ctx.dimensions
        g = g.contiguous()
        out = g.new_empty((B, K*S))
        with cublas_scope(g) as (_, stream):
            launch(ctx.kernels['layout_blocks_to_batch'], (g, out),
                   (B, K, S, g.numel()), g.numel(), stream)
        return out, None, None, None, None


class _SequenceOutputLayout(Function):
    """Pack contiguous [T,B*d] block-major rows into contiguous [T,B,d]."""
    @staticmethod
    def forward(ctx, stacked, B, K, S, resources, kernels):
        out = stacked.new_empty((stacked.shape[0], B, K*S))
        ctx.dimensions = B, K, S
        ctx.kernels = kernels
        launch(kernels['layout_blocks_to_batch'], (stacked, out),
               (B, K, S, stacked.numel()), stacked.numel(), resources[1])
        return out

    @staticmethod
    def backward(ctx, g):
        B, K, S = ctx.dimensions
        g = g.contiguous()
        out = g.new_empty((g.shape[0], B*K*S))
        with cublas_scope(g) as (_, stream):
            launch(ctx.kernels['layout_batch_to_blocks'], (g, out),
                   (B, K, S, g.numel()), g.numel(), stream)
        return out, None, None, None, None, None


class _BlockStep(Function):
    @staticmethod
    def forward(ctx, w, prev, x, bias, resources, kernels, activation):
        K,B,S = prev.shape
        n=prev.numel()
        handle,stream=resources
        one,zero=c_float(1.),c_float(0.)
        tmp=prev.new_empty(prev.shape)
        ctx.gemm_backend=get_gemm_backend()
        sgemm_strided_batched(handle,1,0,S,B,S,addressof(one),
            w.data_ptr(),S,S*S,prev.data_ptr(),S,B*S,addressof(zero),tmp.data_ptr(),S,B*S,K,
            backend=ctx.gemm_backend)
        current=prev.new_empty(prev.shape)
        forward_kernel, backward_kernel, _ = _activation_spec(activation)
        launch(kernels[forward_kernel], (tmp,x,bias,current), (B,K,S,n), n, stream)
        ctx.save_for_backward(w,prev,current)
        ctx.kernels=kernels
        ctx.backward_kernel=backward_kernel
        return current

    @staticmethod
    def backward(ctx, g):
        w,prev,current=ctx.saved_tensors
        K,B,S=prev.shape
        n=prev.numel()
        with backward_cublas_scope(current) as (handle,stream):
            g=g.contiguous()
            delta=prev.new_empty(prev.shape)
            db=prev.new_empty(K*S)
            dw=torch.empty_like(w)
            dh=torch.empty_like(prev)
            launch(ctx.kernels[ctx.backward_kernel], (current,g,delta), (n,), n, stream)
            launch(ctx.kernels['bias_grad'], (delta,db), (B,S,K*S), K*S, stream)
            one,zero=c_float(1.),c_float(0.)
            sgemm_strided_batched(handle,0,1,S,S,B,addressof(one),
                prev.data_ptr(),S,B*S,delta.data_ptr(),S,B*S,addressof(zero),dw.data_ptr(),S,S*S,K,
                backend=ctx.gemm_backend)
            sgemm_strided_batched(handle,0,0,S,B,S,addressof(one),
                w.data_ptr(),S,S*S,delta.data_ptr(),S,B*S,addressof(zero),dh.data_ptr(),S,B*S,K,
                backend=ctx.gemm_backend)
        return dw,dh,delta.transpose(0,1),db,None,None,None


def _cuda_sequence(weight_hh, h0, all_x, bias, bs, activation):
    """Preserve caller-owned tensors and their autograd edges."""
    _activation_spec(activation)
    if all_x.ndim != 3:
        raise ValueError('Expected input [T, B, d]')
    T,B,d=all_x.shape
    S=bs
    if min(T,B,d,S)<=0 or d%S:
        raise ValueError('Invalid sequence or block dimensions')
    K=d//S
    if weight_hh.shape!=(K,S,S) or h0.shape!=(B,d) or bias.shape!=(d,):
        raise ValueError('Expected weight [K, bs, bs], h0 [B, d], bias [d], with d=K*bs')
    if any(t.dtype!=torch.float32 or not t.is_cuda or not t.is_contiguous() or
           t.device!=all_x.device for t in (weight_hh,h0,all_x,bias)):
        raise ValueError('CUDA RNN requires contiguous float32 inputs on one GPU')
    with cublas_scope(all_x) as resources:
        kernels=get_functions()
        w=weight_hh
        cur=_InitialHiddenLayout.apply(h0,K,S,resources,kernels)
        x=all_x.reshape(T,B,K,S)
        states=[]
        for t in range(T):
            cur=_BlockStep.apply(w,cur,x[t],bias,resources,kernels,activation)
            # Identical stack operand shape/stride for every bs at fixed B,d:
            # [B*d], stride 1. Do not stack transposed [B,K,S] views.
            states.append(cur.view(-1))
        stacked=torch.stack(states,dim=0)
        return _SequenceOutputLayout.apply(stacked,B,K,S,resources,kernels)

def _pytorch_sequence(weight_hh, h0, all_x, bias, bs, activation):
    activate = _activation_spec(activation)[2]
    T,B,d = all_x.shape
    K = d // bs
    cur = h0.reshape(B,K,bs)
    x = all_x.reshape(T,B,K,bs)
    bias = bias.reshape(K,bs)
    weight_t = weight_hh.transpose(1,2)
    states = []
    for t in range(T):
        cur = torch.bmm(cur.transpose(0,1),weight_t).transpose(0,1)
        cur = activate(cur + x[t] + bias)
        states.append(cur)
    return torch.stack(states,dim=0).reshape(T,B,d)


class ParaRNNLayer(nn.Module):
    """h[t] = activation(W_h h[t-1] + W_x x[t] + bias).

    W_h is block diagonal. Enable input_projection for a dense W_x using
    PyTorch autograd; otherwise inputs must already have hidden_size features.
    Inputs remain attached to their caller's graph.
    CUDA execution requires float32; move the module to the input's GPU first.
    """
    def __init__(self, hidden_size, bs, activation='relu', *, input_size=None,
                 input_projection=True, device=None, dtype=None):
        super().__init__()
        _activation_spec(activation)
        if (not isinstance(hidden_size, int) or not isinstance(bs, int) or
                min(hidden_size, bs) <= 0 or hidden_size % bs):
            raise ValueError('hidden_size and bs must be positive integers with hidden_size divisible by bs')
        self.hidden_size = hidden_size
        self.input_size = hidden_size if input_size is None else input_size
        if not isinstance(self.input_size, int) or self.input_size <= 0:
            raise ValueError('input_size must be a positive integer')
        if not input_projection and self.input_size != hidden_size:
            raise ValueError('Preprojected inputs must have input_size == hidden_size')
        self.input_projection = input_projection
        self.bs = bs
        self.activation = activation
        self.weight_hh = nn.Parameter(torch.empty(hidden_size // bs, bs, bs, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))

        bound_hh = 1.0 / math.sqrt(bs)
        bound_ih = 1.0 / math.sqrt(hidden_size)

        nn.init.uniform_(self.weight_hh, -bound_hh, bound_hh)
        nn.init.uniform_(self.bias, -bound_ih, bound_ih)

        if input_projection:
            self.weight_ih = nn.Parameter(torch.empty(hidden_size, self.input_size, device=device, dtype=dtype))
            nn.init.uniform_(self.weight_ih, -bound_ih, bound_ih)
        else:
            self.register_parameter('weight_ih', None)

        # bound = 1.0 / math.sqrt(bs)
        # nn.init.uniform_(self.weight_hh, -bound, bound)
        # nn.init.uniform_(self.bias, -bound, bound)
        # if input_projection:
        #     self.weight_ih = nn.Parameter(torch.empty(hidden_size, self.input_size, device=device, dtype=dtype))
        #     nn.init.uniform_(self.weight_ih, -bound, bound)
        # else:
        #     self.register_parameter('weight_ih', None)

    def _prepare_inputs(self, all_x, h0):
        if all_x.ndim != 3 or all_x.shape[2] != self.input_size or min(all_x.shape) <= 0:
            raise ValueError('Expected nonempty input [T, B, input_size]')
        if h0 is None:
            h0 = all_x.new_zeros(all_x.shape[1], self.hidden_size)
        if h0.shape != (all_x.shape[1], self.hidden_size):
            raise ValueError('Expected h0 [B, hidden_size]')
        if any(t.device != all_x.device or t.dtype != all_x.dtype
               for t in (h0, *self.parameters())):
            raise ValueError('Inputs, h0, and parameters must have the same device and dtype')
        if self.weight_ih is not None:
            # One dense transformation for all time steps; autograd accumulates
            # dW_x and dx across the whole sequence without detaching anything.
            all_x = torch.nn.functional.linear(all_x, self.weight_ih)
        return all_x.contiguous(), h0.contiguous()

    def forward(self, all_x, h0=None):
        all_x, h0 = self._prepare_inputs(all_x, h0)
        return _cuda_sequence(self.weight_hh,h0,all_x,self.bias,self.bs,self.activation)


class PyTorchRNNLayer(ParaRNNLayer):
    """Autograd reference with the same parameters and call signature."""
    def forward(self, all_x, h0=None):
        all_x, h0 = self._prepare_inputs(all_x, h0)
        return _pytorch_sequence(self.weight_hh,h0,all_x,self.bias,self.bs,self.activation)


class MultiLayerParaRNN(nn.Module):
    """Compose equal-width layers; optional h0 is [num_layers, B, d].

    Returns the last layer's full [T, B, d] sequence. When enabled, each layer
    has its own dense input projection. No dropout is added. activation can be one name
    for all layers or a sequence of names, one per layer.
    """
    layer_type = ParaRNNLayer

    def __init__(self, hidden_size, bs, num_layers=2, activation='relu', *, input_size=None,
                 input_projection=True, device=None, dtype=None, dropout_rnn=0.0):
        super().__init__()
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError('num_layers must be a positive integer')
        activations = [activation] * num_layers if isinstance(activation, str) else list(activation)
        if len(activations) != num_layers:
            raise ValueError('Provide exactly one activation per layer')
        self.hidden_size = hidden_size
        self.input_size = hidden_size if input_size is None else input_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            self.layer_type(hidden_size,bs,name,
                            input_size=self.input_size if index == 0 else hidden_size,
                            input_projection=input_projection,device=device,dtype=dtype)
            for index, name in enumerate(activations)
        ])
        self.dropout = nn.Dropout(dropout_rnn)

    def forward(self, all_x, h0=None):
        if all_x.ndim != 3:
            raise ValueError('Expected input [T, B, hidden_size]')
        if h0 is not None and h0.shape != (self.num_layers, all_x.shape[1], self.hidden_size):
            raise ValueError('Expected h0 [num_layers, B, hidden_size]')
        for index, layer in enumerate(self.layers):
            all_x = layer(all_x, None if h0 is None else h0[index])
            if index < self.num_layers - 1:
                all_x = self.dropout(all_x)
        return all_x


class MultiLayerPyTorchRNN(MultiLayerParaRNN):
    """PyTorch recurrence for the same layer composition."""
    layer_type = PyTorchRNNLayer







# CUDA 12.x cuBLASLt implementation, bundled to avoid local helper files.
class Algo(ct.Structure):
    _fields_ = [('data', ct.c_uint64 * 8)]


class Heuristic(ct.Structure):
    _fields_ = [('algo', Algo), ('workspaceSize', ct.c_size_t),
                ('state', ct.c_int), ('wavesCount', ct.c_float), ('reserved', ct.c_int * 4)]


def check(status):
    if status:
        raise RuntimeError(f'cuBLASLt status {status}; fixed algorithm cannot fall back')


class Lt:
    def __init__(self):
        path = (str(Path(torch.__file__).parent/'lib'/'cublasLt64_12.dll') if os.name=='nt'
                else ctypes.util.find_library('cublasLt') or 'libcublasLt.so.12')
        self.lib = ct.CDLL(path)
        p, i, z = ct.c_void_p, ct.c_int, ct.c_size_t
        specs = {
            'Create': [p], 'Destroy': [p],
            'MatmulDescCreate': [p, i, i], 'MatmulDescDestroy': [p],
            'MatmulDescSetAttribute': [p, i, p, z],
            'MatrixLayoutCreate': [p, i, ct.c_uint64, ct.c_uint64, ct.c_int64],
            'MatrixLayoutDestroy': [p], 'MatrixLayoutSetAttribute': [p, i, p, z],
            'MatmulAlgoInit': [p, i, i, i, i, i, i, i, p],
            'MatmulAlgoConfigGetAttribute': [p, i, p, z, p],
            'MatmulAlgoConfigSetAttribute': [p, i, p, z],
            'MatmulAlgoCheck': [p, p, p, p, p, p, p, p],
            'Matmul': [p, p, p, p, p, p, p, p, p, p, p, p, p, p, z, p],
        }
        for name, types in specs.items():
            fn = getattr(self.lib, 'cublasLt'+name)
            fn.argtypes, fn.restype = types, i
            setattr(self, name, fn)
        self.handle = p()
        check(self.Create(ct.byref(self.handle)))

    def __del__(self):
        try:
            if self.handle:
                self.Destroy(self.handle)
                self.handle = None
        except Exception:
            pass

    def config(self, algo):
        names = ['id', 'tile', 'split_k', 'reduction', 'swizzle', 'custom', 'stages']
        values = {}
        for attr, name in enumerate(names):
            value, written = ct.c_int(), ct.c_size_t()
            check(self.MatmulAlgoConfigGetAttribute(ct.byref(algo), attr,
                                                   ct.byref(value), ct.sizeof(value), ct.byref(written)))
            values[name] = value.value
        return values

    def init_algo(self, config):
        algo = Algo()
        check(self.MatmulAlgoInit(self.handle, 68, 0, 0, 0, 0, 0, config['id'], ct.byref(algo)))
        for attr, key in enumerate(['id', 'tile', 'split_k', 'reduction', 'swizzle', 'custom', 'stages']):
            if attr:
                value = ct.c_uint32(config[key])
                check(self.MatmulAlgoConfigSetAttribute(ct.byref(algo), attr, ct.byref(value), ct.sizeof(value)))
        return algo


class Plan:
    def __init__(self, lt, ta, tb, m, n, k, lda, sa, ldb, sb, ldc, sc, count):
        self.lt = lt
        self.desc = ct.c_void_p()
        self.layouts = []
        check(lt.MatmulDescCreate(ct.byref(self.desc), 68, 0))  # CUBLAS_COMPUTE_32F / CUDA_R_32F
        for attr, value in [(3, ta), (4, tb)]:
            v = ct.c_int(value)
            check(lt.MatmulDescSetAttribute(self.desc, attr, ct.byref(v), ct.sizeof(v)))
        dims = [(m if ta==0 else k, k if ta==0 else m, lda, sa),
                (k if tb==0 else n, n if tb==0 else k, ldb, sb), (m, n, ldc, sc)]
        for rows, cols, ld, stride in dims:
            layout = ct.c_void_p()
            check(lt.MatrixLayoutCreate(ct.byref(layout), 0, rows, cols, ld))
            self.layouts.append(layout)
            for attr, v in [(5, ct.c_int(count)), (6, ct.c_int64(stride))]:
                check(lt.MatrixLayoutSetAttribute(layout, attr, ct.byref(v), ct.sizeof(v)))


    def supported(self, algo):
        a, b, c = self.layouts
        result = Heuristic()
        status = self.lt.MatmulAlgoCheck(self.lt.handle, self.desc, a, b, c, c,
                                       ct.byref(algo), ct.byref(result))
        return status==0 and result.state==0 and result.workspaceSize==0

    def run(self, algo, alpha, a_ptr, b_ptr, beta, c_ptr, stream):
        a, b, c = self.layouts
        check(self.lt.Matmul(self.lt.handle, self.desc, alpha, a_ptr, a, b_ptr, b,
                             beta, c_ptr, c, c_ptr, c, ct.byref(algo), None, 0, stream))

    def close(self):
        for layout in self.layouts:
            check(self.lt.MatrixLayoutDestroy(layout))
        self.layouts = []
        if self.desc:
            check(self.lt.MatmulDescDestroy(self.desc))
            self.desc = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


FIXED_CONFIG = dict(id=0, tile=20, split_k=1, reduction=0, swizzle=0, custom=0, stages=0)


class FixedGemm:
    def __init__(self):
        self.lt = Lt()
        self.algo = self.lt.init_algo(FIXED_CONFIG)
        if self.lt.config(self.algo) != FIXED_CONFIG:
            raise RuntimeError('cuBLASLt did not retain the exact requested algorithm configuration')
        self.plans = {}

    def __call__(self, handle, ta, tb, m, n, k, alpha, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, count):
        key = (ta, tb, m, n, k, lda, sa, ldb, sb, ldc, sc, count)
        if key not in self.plans:
            plan = Plan(self.lt, *key)
            if not plan.supported(self.algo):
                raise RuntimeError(f'Fixed cuBLASLt configuration unsupported for {key}; no automatic fallback')
            self.plans[key] = plan
        self.plans[key].run(self.algo, alpha, a, b, beta, c, torch.cuda.current_stream().cuda_stream)



def main():
    hidden_size = 128
    bs = 2
    num_layers = 2
    activation = 'relu'
    input_size  = 7
    device = torch.device('cuda:0')
    dtype = torch.float32
    T = 100
    bsz = 32

    model = MultiLayerParaRNN(hidden_size=hidden_size, bs=bs, num_layers=num_layers, 
                              activation=activation, input_size=input_size,
                              input_projection=True, device=device, dtype=dtype)

    x = torch.randn(T, bsz, input_size, device=device, dtype=dtype)

    out = model(x)

    print('true')


if __name__ == '__main__':
    main()
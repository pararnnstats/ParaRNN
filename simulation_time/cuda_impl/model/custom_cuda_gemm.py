"""Plain FP32 strided-batched GEMM, matching ParaRNN's column-major BLAS ABI.

Forward/dH: one valid thread computes one output element using k FP32 FMAs.
dW: one valid thread computes one row, sequentially computing n outputs with
k FP32 FMAs each (for ParaRNN, n=bs and k=B).
No library GEMM, shared-memory tile, matrix padding, atomics or synchronization.
Compile lazily, once per device. This module never changes the default backend.
"""
import ctypes as ct
import numpy as np
import cupy as cp
import torch

THREADS = 256
SOURCE = r'''
// Pointer strides are in float elements, not bytes. BLAS matrices are column-major.
extern "C" __global__ void custom_gemm_forward_fp32(
    const float* A, const float* B, float* C,
    int m, int n, int k, int lda, long long sa,
    int ldb, long long sb, int ldc, long long sc, float alpha, float beta) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)m*n) return;
    const int row = e % m, col = e / m;
    A += (long long)blockIdx.z * sa;
    B += (long long)blockIdx.z * sb;
    C += (long long)blockIdx.z * sc;
    float acc = 0.f;
    #pragma unroll 1
    for (int p = 0; p < k; ++p)
        acc = __fmaf_rn(A[p + (long long)row*lda], B[p + (long long)col*ldb], acc);
    const long long out = row + (long long)col*ldc;
    // RNN uses alpha=1, beta=0; avoid reading uninitialized output for beta=0.
    const float scaled = alpha == 1.f ? acc : alpha * acc;
    C[out] = beta == 0.f ? scaled : __fmaf_rn(beta, C[out], scaled);
}

extern "C" __global__ void custom_gemm_dw_fp32(
    const float* A, const float* B, float* C,
    int m, int n, int k, int lda, long long sa,
    int ldb, long long sb, int ldc, long long sc, float alpha, float beta) {
    const long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    A += (long long)blockIdx.z * sa;
    B += (long long)blockIdx.z * sb;
    C += (long long)blockIdx.z * sc;
    #pragma unroll 1
    for (int col = 0; col < n; ++col) {
        float acc = 0.f;
        #pragma unroll 1
        for (int p = 0; p < k; ++p)
            acc = __fmaf_rn(A[row + (long long)p*lda], B[col + (long long)p*ldb], acc);
        const long long out = row + (long long)col*ldc;
        const float scaled = alpha == 1.f ? acc : alpha * acc;
        C[out] = beta == 0.f ? scaled : __fmaf_rn(beta, C[out], scaled);
    }
}

extern "C" __global__ void custom_gemm_dh_fp32(
    const float* A, const float* B, float* C,
    int m, int n, int k, int lda, long long sa,
    int ldb, long long sb, int ldc, long long sc, float alpha, float beta) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)m*n) return;
    const int row = e % m, col = e / m;
    A += (long long)blockIdx.z * sa;
    B += (long long)blockIdx.z * sb;
    C += (long long)blockIdx.z * sc;
    float acc = 0.f;
    #pragma unroll 1
    for (int p = 0; p < k; ++p)
        acc = __fmaf_rn(A[row + (long long)p*lda], B[p + (long long)col*ldb], acc);
    const long long out = row + (long long)col*ldc;
    const float scaled = alpha == 1.f ? acc : alpha * acc;
    C[out] = beta == 0.f ? scaled : __fmaf_rn(beta, C[out], scaled);
}
'''

_modules = {}


def get_kernels():
    index = cp.cuda.runtime.getDevice()
    if index not in _modules:
        module = cp.RawModule(code=SOURCE, options=('--std=c++11',))
        names = ('custom_gemm_forward_fp32', 'custom_gemm_dw_fp32', 'custom_gemm_dh_fp32')
        _modules[index] = module, {name: module.get_function(name) for name in names}
    return _modules[index][1]


def sgemm_strided_batched(handle, ta, tb, m, n, k, alpha, a, lda, sa,
                         b, ldb, sb, beta, c, ldc, sc, count):
    """Host-pointer alpha/beta; PyTorch current stream, matching FixedGemm.

    Explicit binding also permits isolated GEMM calls outside cublas_scope.
    """
    names = {(1, 0): 'custom_gemm_forward_fp32',
             (0, 1): 'custom_gemm_dw_fp32', (0, 0): 'custom_gemm_dh_fp32'}
    if (ta, tb) not in names:
        raise NotImplementedError('custom_cuda supports the RNN transpose pairs TN, NT, NN')
    if min(m, n, count) < 0 or k < 0:
        raise ValueError('GEMM dimensions must be nonnegative')
    if m == 0 or n == 0 or count == 0:
        return
    if count > 65535:
        raise ValueError('custom_cuda currently supports at most 65535 matrices (grid.z)')
    if lda < max(1, k if ta else m) or ldb < max(1, n if tb else k) or ldc < max(1, m):
        raise ValueError('Invalid column-major leading dimension')
    av = ct.cast(alpha, ct.POINTER(ct.c_float)).contents.value
    bv = ct.cast(beta, ct.POINTER(ct.c_float)).contents.value
    args = (np.uint64(a), np.uint64(b), np.uint64(c), np.int32(m), np.int32(n), np.int32(k),
            np.int32(lda), np.int64(sa), np.int32(ldb), np.int64(sb), np.int32(ldc),
            np.int64(sc), np.float32(av), np.float32(bv))
    index = torch.cuda.current_device()
    with cp.cuda.Device(index):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream)
        # dW assigns one row per thread; Forward/dH assign one element.
        work_items = m if (ta, tb) == (0, 1) else m*n
        get_kernels()[names[ta, tb]](
            ((work_items + THREADS-1)//THREADS, 1, count), (THREADS, 1, 1), args, stream=stream)

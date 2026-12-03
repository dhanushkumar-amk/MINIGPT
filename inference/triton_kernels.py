"""Optional inference-only fused kernels; importing requires Triton and CUDA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + row*N + offsets, offsets < N, other=0).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(values*values, axis=0)/N + EPS)
    weights = tl.load(W + offsets, offsets < N, other=0).to(tl.float32)
    tl.store(Y + row*N + offsets, values*inverse*weights, offsets < N)


@triton.jit
def _swiglu(G, V, Y, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(G + offsets, offsets < SIZE, other=0).to(tl.float32)
    value = tl.load(V + offsets, offsets < SIZE, other=0).to(tl.float32)
    tl.store(Y + offsets, gate/(1 + tl.exp(-gate))*value, offsets < SIZE)


@triton.jit
def _residual_rms(X, R, W, SUM, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    a = tl.load(X + row*N + offsets, offsets < N, other=0).to(tl.float32)
    b = tl.load(R + row*N + offsets, offsets < N, other=0).to(tl.float32)
    values = (a+b).to(X.dtype.element_ty).to(tl.float32)
    weights = tl.load(W+offsets, offsets < N, other=0).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(values*values, axis=0)/N + EPS)
    tl.store(SUM + row*N+offsets, values, offsets < N)
    tl.store(Y + row*N+offsets, values*inverse*weights, offsets < N)


def validate(*tensors):
    for tensor in tensors:
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError('Triton inputs must be contiguous CUDA tensors')
        if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError('supported dtypes are FP32, FP16 and BF16')
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError('Triton kernels are inference-only; use torch.inference_mode()')
        if tensor.device != tensors[0].device:
            raise ValueError('all inputs must be on the same device')


def rmsnorm(x, weight, eps=1e-6):
    validate(x, weight)
    if x.ndim < 1 or x.numel() == 0 or weight.shape != (x.shape[-1],) or x.shape[-1] > 65536 or eps <= 0:
        raise ValueError('invalid RMSNorm dimensions or epsilon')
    out = torch.empty_like(x)
    width = x.shape[-1]
    with torch.cuda.device(x.device):
        _rms[(x.numel()//width,)](x, weight, out, width, eps, triton.next_power_of_2(width))
    return out


def swiglu(gate, value):
    validate(gate, value)
    if gate.shape != value.shape or gate.dtype != value.dtype or gate.numel() == 0:
        raise ValueError('SwiGLU inputs must have matching nonempty shapes and dtypes')
    out = torch.empty_like(gate)
    with torch.cuda.device(gate.device):
        _swiglu[(triton.cdiv(gate.numel(), 1024),)](gate, value, out, gate.numel(), 1024)
    return out


def residual_rmsnorm(x, residual, weight, eps=1e-6):
    validate(x, residual, weight)
    if x.shape != residual.shape or x.dtype != residual.dtype or x.numel() == 0 or x.ndim < 1 or weight.shape != (x.shape[-1],) or x.shape[-1] > 65536 or eps <= 0:
        raise ValueError('invalid residual RMSNorm inputs')
    summed = torch.empty_like(x)
    out = torch.empty_like(x)
    width = x.shape[-1]
    with torch.cuda.device(x.device):
        _residual_rms[(x.numel()//width,)](x, residual, weight, summed, out, width, eps, triton.next_power_of_2(width))
    return summed, out


def enable_triton_inference(model):
    """Opt in on compatible layers; training/autograd paths retain PyTorch."""
    from model.normalization import RMSNorm
    from model.feedforward import FeedForward
    if next(model.parameters()).device.type != 'cuda':
        raise ValueError('Triton inference requires a CUDA model')
    for layer in model.modules():
        if isinstance(layer, RMSNorm) or isinstance(layer, FeedForward):
            layer.kernel_backend = 'triton'
    return model

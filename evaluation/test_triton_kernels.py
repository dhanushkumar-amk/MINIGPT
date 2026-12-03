"""Optional hardware checks for fused inference kernels and model integration."""
import copy
import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('triton') is None,
                                reason='requires CUDA and optional Triton installation')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('width', [31, 384, 1536])
def test_fused_operations(dtype, width):
    from inference.triton_kernels import rmsnorm, swiglu, residual_rmsnorm
    torch.manual_seed(42)
    x = torch.randn(2, 3, width, device='cuda', dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(width, device='cuda', dtype=dtype)
    def reference(a):
        return (a.float()*torch.rsqrt(a.float().square().mean(-1, keepdim=True)+1e-6)*weight.float()).to(dtype)
    tolerance = 2e-5 if dtype==torch.float32 else .04 if dtype==torch.bfloat16 else .005
    with torch.inference_mode():
        torch.testing.assert_close(rmsnorm(x,weight), reference(x), atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(swiglu(x,residual), (torch.nn.functional.silu(x.float())*residual.float()).to(dtype), atol=tolerance, rtol=tolerance)
        summed, normalized = residual_rmsnorm(x,residual,weight)
        torch.testing.assert_close(summed,x+residual,atol=0,rtol=0)
        torch.testing.assert_close(normalized,reference(x+residual),atol=tolerance,rtol=tolerance)


def test_model_integration_and_autograd_guard():
    from inference.triton_kernels import enable_triton_inference, rmsnorm
    from model import GPTConfig, GPTModel
    model = GPTModel(GPTConfig.from_yaml('configs/experimental.yaml')).cuda().eval()
    baseline = copy.deepcopy(model)
    enable_triton_inference(model)
    ids = torch.tensor([[1,2,3]],device='cuda')
    with torch.inference_mode():
        torch.testing.assert_close(model(ids),baseline(ids),atol=2e-5,rtol=2e-4)
    model.train()
    model(ids).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(RuntimeError):
        rmsnorm(torch.randn(2,32,device='cuda',requires_grad=True),torch.ones(32,device='cuda'))

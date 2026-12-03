"""Check modern blocks, GQA cache correctness and parameter accounting."""
from dataclasses import replace

import pytest
import torch

from model import GPTConfig, GPTModel
from model.cache import allocate_cache


@pytest.mark.parametrize('backend', ['manual', 'sdpa'])
@pytest.mark.parametrize('kv_heads', [1, 2, 4])
def test_modern_cached_forward_and_backward(backend, kv_heads):
    config = GPTConfig(name='modern-test', vocab_size=32, context_length=16,
        hidden_size=32, num_layers=2, num_heads=4, intermediate_size=48,
        dropout=0, positional_encoding='rope', normalization='rmsnorm',
        feedforward_type='swiglu', attention_backend=backend, num_kv_heads=kv_heads)
    model = GPTModel(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    assert model.count_parameters() == config.parameter_count
    cache = allocate_cache(model)
    with torch.inference_mode():
        expected = model(ids)
        model(ids[:, :3], past_key_values=cache, use_cache=True)
        actual, _ = model(ids[:, 3:], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(actual, expected[:, 3:], atol=1e-5, rtol=1e-4)
        assert cache[0].key.shape[1] == kv_heads
        _, dynamic = model(ids[:, :3], use_cache=True)
        actual, _ = model(ids[:, 3:], past_key_values=dynamic, use_cache=True)
        torch.testing.assert_close(actual, expected[:, 3:], atol=1e-5, rtol=1e-4)
    model(ids).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_old_config_defaults_and_invalid_groups():
    baseline = GPTConfig.from_yaml('configs/debug.yaml')
    assert baseline.num_kv_heads is None
    with pytest.raises(ValueError):
        replace(baseline, num_kv_heads=3)

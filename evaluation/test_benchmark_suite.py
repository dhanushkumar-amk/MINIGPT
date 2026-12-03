"""Verify metric arithmetic and cached timing output equivalence."""
import pytest
import torch

from evaluation.benchmark_suite import percentiles, timed_decode
from model import GPTConfig, GPTModel


def test_percentiles():
    values = percentiles([1., 2., 3., 4., 5.])
    assert values['p50'] == 3.
    assert values['p95'] == pytest.approx(4.8)
    assert values['p99'] == pytest.approx(4.96)


def test_timing_arithmetic_and_cache_outputs():
    model = GPTModel(GPTConfig(name='metrics', vocab_size=32, context_length=16,
        hidden_size=16, num_layers=1, num_heads=2, intermediate_size=32, dropout=0)).eval()
    ids = torch.tensor([[1, 2]])
    cached = timed_decode(model, ids, 4, True)
    plain = timed_decode(model, ids, 4, False)
    assert cached['output_ids'] == plain['output_ids']
    for sample in (cached, plain):
        assert sample['ttft_seconds'] > 0
        assert sample['tpot_seconds'] == pytest.approx((sample['latency_seconds']-sample['ttft_seconds'])/3)
        assert sample['tokens_per_second'] == pytest.approx(4/sample['latency_seconds'])

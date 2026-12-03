"""Behavioral checks for cache allocation and continuous scheduling."""
import asyncio

import pytest
import torch

from model import GPTConfig, GPTModel
from model.cache import allocate_cache
from inference.scheduler import Scheduler, QueueFull
from inference.runtime import configure_inference


def model():
    return GPTModel(GPTConfig(name='test', vocab_size=32, context_length=16,
        hidden_size=16, num_layers=1, num_heads=2, intermediate_size=32, dropout=0)).eval()


def options():
    return dict(max_new_tokens=3, eos_token_id=None, temperature=0., top_k=None,
                top_p=1., repetition_penalty=1., generator=None)


def test_cache_equivalence_and_stable_storage():
    m = model()
    ids = torch.tensor([[1, 2, 3, 4]])
    for block in m.blocks:
        block.attention.sublayer.attention_backend = 'sdpa'
    cache = allocate_cache(m)
    with torch.inference_mode():
        m(ids[:, :2], past_key_values=cache, use_cache=True)
        pointer = cache[0].key.data_ptr()
        actual, _ = m(ids[:, 2:], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(actual, m(ids)[:, 2:], atol=1e-5, rtol=1e-4)
        assert pointer == cache[0].key.data_ptr()


def test_scheduler_batch_overflow_cancel_and_reuse():
    async def run():
        m = model()
        scheduler = Scheduler(m, capacity=2, batch_size=2)
        ids = torch.tensor([[1, 2]])
        first = scheduler.submit(ids, options())
        second = scheduler.submit(ids, options())
        with pytest.raises(QueueFull):
            scheduler.submit(ids, options())
        await scheduler.start()
        class Request:
            async def is_disconnected(self):
                return False
        async def consume(job):
            return [event async for event in scheduler.results(job, Request())]
        a, b = await asyncio.wait_for(asyncio.gather(consume(first), consume(second)), 10)
        assert a == b and a[-1][1]
        cancelled = scheduler.submit(ids, options())
        cancelled.cancelled = True
        third = scheduler.submit(ids, options())
        assert (await asyncio.wait_for(consume(third), 10))[-1][1]
        await scheduler.close()
        assert not scheduler.pending and not scheduler.cohorts
    asyncio.run(run())


def test_int8_cpu_kernel_forward():
    m = configure_inference(model(), quantization=8)
    with torch.inference_mode():
        assert torch.isfinite(m(torch.tensor([[1, 2]]))).all()
    assert 'quantized' in type(m.blocks[0].attention.sublayer.qkv).__module__


def test_int4_cpu_packed_kernel():
    from inference.runtime import Int4CPULinear
    linear = torch.nn.Linear(128, 32).eval()
    quantized = Int4CPULinear(linear)
    inputs = torch.randn(3, 128)
    torch.testing.assert_close(quantized(inputs), linear(inputs), atol=0.2, rtol=0.2)


def test_api_concurrent_generation_stream_and_overflow(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    from api.server import create_app
    config = GPTConfig.from_yaml('configs/debug.yaml')
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'model_state_dict': GPTModel(config).state_dict()}, checkpoint)
    app = create_app(checkpoint_path=checkpoint, tokenizer_path='tokenizer/tokenizer.json',
                     model_config_path='configs/debug.yaml', device_name='cpu',
                     queue_capacity=1, max_concurrent_requests=2)
    with TestClient(app) as client:
        body = dict(prompt='Hello', max_new_tokens=4, temperature=0.)
        with ThreadPoolExecutor(4) as pool:
            responses = list(pool.map(lambda _: client.post('/generate', json=body), range(6)))
        assert all(r.status_code in (200, 429) for r in responses)
        successes = [r.json()['text'] for r in responses if r.status_code == 200]
        assert successes and len(set(successes)) == 1
        with client.stream('POST', '/generate/stream', json=body) as response:
            assert response.status_code == 200
            events = [line for line in response.iter_lines() if line.startswith('data:')]
            assert events and '"done": true' in events[-1]
        assert client.get('/health').status_code == 200


def test_disconnect_releases_active_slot():
    async def run():
        scheduler = Scheduler(model(), capacity=2, batch_size=1)
        await scheduler.start()
        job = scheduler.submit(torch.tensor([[1, 2]]), options())
        class Disconnected:
            async def is_disconnected(self):
                return True
        assert [event async for event in scheduler.results(job, Disconnected())] == []
        assert job.cancelled
        await asyncio.sleep(.02)
        assert not scheduler.pending and not scheduler.cohorts
        await scheduler.close()
    asyncio.run(run())

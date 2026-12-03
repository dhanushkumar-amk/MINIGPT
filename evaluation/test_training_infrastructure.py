"""Behavioral verification of schedules, accumulation, resume and early stopping."""
import copy
import random

import numpy as np
import pytest
import torch

from model import GPTConfig, GPTModel
from training.checkpoint import save_checkpoint, load_checkpoint
from training.optimization import create_warmup_cosine_scheduler
from training.trainer import Trainer, MetricsLogger


def make_model(dropout=0.):
    return GPTModel(GPTConfig(name='training-test', vocab_size=32, context_length=8,
        hidden_size=16, num_layers=1, num_heads=2, intermediate_size=32, dropout=dropout))


def batches():
    return [(torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])),
            (torch.tensor([[4, 5, 6]]), torch.tensor([[5, -100, -100]])),
            (torch.tensor([[7, 8, 9]]), torch.tensor([[8, 9, 10]]))]


def test_warmup_cosine_boundaries():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    scheduler = create_warmup_cosine_scheduler(optimizer, warmup_steps=2, total_steps=6, min_learning_rate=.1)
    rates = [optimizer.param_groups[0]['lr']]
    for _ in range(8):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]['lr'])
    assert rates[:3] == [.5, 1., 1.]
    assert rates[3:7] == sorted(rates[3:7], reverse=True)
    assert rates[6:] == pytest.approx([.1, .1, .1])


def test_accumulation_matches_token_weighted_large_batch_and_partial_group():
    a = make_model()
    b = copy.deepcopy(a)
    ta = Trainer(a, torch.optim.SGD(a.parameters(), lr=.01), device='cpu',
                 gradient_accumulation_steps=2, max_grad_norm=None)
    tb = Trainer(b, torch.optim.SGD(b.parameters(), lr=.01), device='cpu', max_grad_norm=None)
    data = batches()
    ta.train_epoch(data)
    merged = [(torch.cat([data[0][0], data[1][0]]), torch.cat([data[0][1], data[1][1]])), data[2]]
    tb.train_epoch(merged)
    assert ta.global_step == tb.global_step == 2
    for x, y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x, y, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize('device,precision', [('cpu', 'fp32'), ('cuda', 'fp16'), ('cuda', 'bf16')])
def test_resume_restores_optimizer_schedule_scaler_rng_and_dropout(tmp_path, device, precision):
    if device == 'cuda' and (not torch.cuda.is_available() or (precision == 'bf16' and not torch.cuda.is_bf16_supported())):
        pytest.skip('requested CUDA precision unavailable')
    torch.manual_seed(42)
    initial = make_model(dropout=.2).state_dict()
    def setup():
        m = make_model(dropout=.2)
        m.load_state_dict(initial)
        opt = torch.optim.AdamW(m.parameters(), lr=.001)
        sch = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=3)
        trainer = Trainer(m, opt, scheduler=sch, device=device, precision=precision)
        if precision == 'fp16':
            trainer.scaler = torch.amp.GradScaler('cuda', init_scale=128.)
        return trainer
    full = setup()
    # Match the production fixed-order DataLoader while isolating worker seeds
    # from the model RNG restored by load_checkpoint.
    def loader():
        return torch.utils.data.DataLoader(batches(), batch_size=None,
            generator=torch.Generator().manual_seed(42))
    torch.manual_seed(55)
    full.train_epoch(loader())
    partial = setup()
    torch.manual_seed(55)
    path = tmp_path/'resume.pt'
    def checkpoint(step, micro):
        if micro == 1:
            save_checkpoint(path, model=partial.model, optimizer=partial.optimizer,
                scheduler=partial.scheduler, scaler=partial.scaler, epoch=1,
                global_step=step, micro_batches=micro, in_epoch=True)
    partial.train_epoch(loader(), checkpoint_callback=checkpoint)
    resumed = setup()
    progress = load_checkpoint(path, model=resumed.model, optimizer=resumed.optimizer,
        scheduler=resumed.scheduler, scaler=resumed.scaler)
    resumed.global_step = progress['global_step']
    resumed.train_epoch(loader(), resume_micro_batches=progress['micro_batches'])
    assert full.global_step == resumed.global_step
    assert full.scheduler.state_dict() == resumed.scheduler.state_dict()
    assert full.scaler.state_dict() == resumed.scaler.state_dict()
    for first, second in zip(full.optimizer.state.values(), resumed.optimizer.state.values()):
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    for a, b in zip(full.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    # Loading restores all three host RNGs as well.
    save_checkpoint(path, model=resumed.model, optimizer=resumed.optimizer,
        epoch=1, global_step=3, micro_batches=0, in_epoch=False)
    expected = (random.random(), float(np.random.rand()), torch.rand(1))
    load_checkpoint(path, model=resumed.model, optimizer=resumed.optimizer)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(1), expected[2], rtol=0, atol=0)


def test_early_stopping_and_automatic_epoch_logging(tmp_path):
    m = make_model()
    trainer = Trainer(m, torch.optim.SGD(m.parameters(), lr=.001), device='cpu')
    losses = iter([3., 2., 2.01, 2.02, 1.])
    trainer.evaluate = lambda _: next(losses)
    best = []
    history = trainer.fit(batches(), batches(), epochs=5, early_stopping_patience=2,
        best_checkpoint_callback=lambda epoch, loss: best.append((epoch, loss)),
        logger=MetricsLogger(tmp_path/'metrics.jsonl', tmp_path/'metrics.csv'))
    assert len(history) == 4 and trainer.stopped_early and trainer.best_epoch == 2
    assert best == [(1, 3.), (2, 2.)]
    assert len((tmp_path/'metrics.jsonl').read_text().splitlines()) == 4


@pytest.mark.parametrize('precision', ['fp16', 'bf16'])
def test_cuda_mixed_precision(precision):
    if not torch.cuda.is_available() or (precision == 'bf16' and not torch.cuda.is_bf16_supported()):
        pytest.skip('requested CUDA precision unavailable')
    m = make_model()
    trainer = Trainer(m, torch.optim.AdamW(m.parameters(), lr=.001), device='cuda',
                      precision=precision, gradient_accumulation_steps=2)
    if precision == 'fp16':
        trainer.scaler = torch.amp.GradScaler('cuda', init_scale=128.)
    loss = trainer.train_epoch(batches())
    assert np.isfinite(loss) and trainer.global_step == 2
    assert trainer.scaler.is_enabled() == (precision == 'fp16')
    assert trainer._last_train_stats['peak_gpu_memory_mb'] > 0


def test_fp16_overflow_does_not_advance_schedule():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=.001)
    schedule = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=4)
    trainer = Trainer(m, opt, scheduler=schedule, device='cuda', precision='fp16')
    with trainer._autocast():
        loss = trainer._batch_loss(*[x.cuda() for x in batches()[0]])
    trainer.scaler.scale(loss).backward()
    next(m.parameters()).grad.fill_(float('inf'))
    previous = schedule.last_epoch
    trainer._optimizer_update(1)
    assert trainer.global_step == 0 and schedule.last_epoch == previous

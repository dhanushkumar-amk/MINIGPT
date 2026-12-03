"""Bounded continuous scheduler with prompt-length cohorts and token stepping."""
import asyncio
from collections import deque
from dataclasses import dataclass, field

import torch

from inference.generation import _sample_next
from model.cache import allocate_cache


class QueueFull(Exception):
    pass


@dataclass(eq=False)
class Job:
    ids: torch.Tensor
    options: dict
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=2))
    cancelled: bool = False
    tokens: list = field(default_factory=list)


class Scheduler:
    def __init__(self, model, capacity=32, batch_size=4):
        if min(capacity, batch_size) < 1:
            raise ValueError("queue capacity and batch size must be positive")
        self.model = model
        self.capacity = capacity
        self.batch_size = batch_size
        self.pending = deque()
        self.cohorts = []
        self.task = None
        self.closed = False
        self.token_counter = None

    def submit(self, ids, options):
        if self.closed or len(self.pending) >= self.capacity:
            raise QueueFull()
        job = Job(ids, options)
        self.pending.append(job)
        return job

    async def start(self):
        self.task = asyncio.create_task(self.run())

    async def close(self):
        self.closed = True
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    @torch.inference_mode()
    def step(self, cohort):
        jobs, cache, ids, prefilled = cohort
        logits, cache = self.model(ids if not prefilled else ids[:, -1:], past_key_values=cache, use_cache=True)
        next_ids = []
        for index, job in enumerate(jobs):
            options = job.options
            token = _sample_next(logits[index:index+1, -1], ids[index:index+1], **{
                key: options[key] for key in ('temperature', 'top_k', 'top_p', 'repetition_penalty', 'generator')
            })
            next_ids.append(token)
        return (jobs, cache, torch.cat((ids, torch.stack(next_ids).reshape(-1, 1)), 1), True)

    async def run(self):
        try:
            while True:
                self.pending = deque(job for job in self.pending if not job.cancelled)
                active_count = sum(len(c[0]) for c in self.cohorts)
                if self.pending and active_count < self.batch_size:
                    first = self.pending.popleft()
                    jobs = [first]
                    for candidate in list(self.pending):
                        if len(jobs) + active_count >= self.batch_size:
                            break
                        if candidate.ids.shape[1] == first.ids.shape[1]:
                            jobs.append(candidate)
                            self.pending.remove(candidate)
                    self.cohorts.append((jobs, allocate_cache(self.model), torch.cat([j.ids for j in jobs]), False))
                updated = []
                for cohort in self.cohorts:
                    jobs, cache, ids, prefilled = cohort
                    # Slow/disconnected consumers are dropped without blocking peers.
                    live = [i for i,j in enumerate(jobs) if not j.cancelled and not j.events.full()]
                    for i,j in enumerate(jobs):
                        if i not in live:
                            j.cancelled = True
                    if not live:
                        continue
                    if len(live) != len(jobs):
                        jobs = [jobs[i] for i in live]
                        ids = ids[live]
                        for layer in cache:
                            if layer.key is not None:
                                layer.key = layer.key[live]
                                layer.value = layer.value[live]
                    cohort = (jobs, cache, ids, prefilled)
                    try:
                        cohort = await asyncio.to_thread(self.step, cohort)
                    except Exception as exc:
                        for job in jobs:
                            job.events.put_nowait(exc)
                            job.cancelled = True
                        continue
                    jobs, cache, ids, _ = cohort
                    for index, job in enumerate(jobs):
                        token = int(ids[index, -1])
                        job.tokens.append(token)
                        if self.token_counter is not None:
                            self.token_counter.inc()
                        done = token == job.options['eos_token_id'] or len(job.tokens) >= job.options['max_new_tokens'] or ids.shape[1] >= self.model.config.context_length
                        job.events.put_nowait((list(job.tokens), done))
                        if done:
                            job.cancelled = True
                    updated.append(cohort)
                self.cohorts = updated
                await asyncio.sleep(0.001)
        finally:
            for job in list(self.pending) + [j for c in self.cohorts for j in c[0]]:
                job.cancelled = True
                if not job.events.full():
                    job.events.put_nowait(RuntimeError('inference scheduler stopped'))
            self.pending.clear()
            self.cohorts.clear()

    async def results(self, job, request):
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(job.events.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    if job.cancelled and job.events.empty():
                        raise RuntimeError('inference consumer too slow')
                    continue
                if isinstance(event, Exception):
                    raise event
                yield event
                if event[1]:
                    return
        finally:
            job.cancelled = True

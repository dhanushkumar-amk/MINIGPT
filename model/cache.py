"""Bounded KV storage that appends without copying the existing prefix."""
import torch


class LayerCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.length = 0
        self.key = self.value = None

    def __getitem__(self, index):
        tensor = self.key if index == 0 else self.value
        return tensor[:, :, :self.length]

    def append(self, key, value):
        end = self.length + key.shape[2]
        if end > self.capacity:
            raise ValueError("cache capacity exceeded")
        if self.key is None:
            shape = (*key.shape[:2], self.capacity, key.shape[-1])
            self.key = torch.empty(shape, device=key.device, dtype=key.dtype)
            self.value = torch.empty_like(self.key)
        self.key[:, :, self.length:end].copy_(key)
        self.value[:, :, self.length:end].copy_(value)
        self.length = end
        return self[0], self[1]


def allocate_cache(model):
    return tuple(LayerCache(model.config.context_length) for _ in model.blocks)

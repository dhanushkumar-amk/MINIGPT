"""Explicit request-local prefill/decode state and inference weight formats."""
from dataclasses import dataclass

import torch
from model.cache import allocate_cache
from torch import nn
from torch.nn import functional as F


class Int4CPULinear(nn.Module):
    """Groupwise INT4 weights consumed directly by PyTorch's CPU packed kernel."""
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.padded_input = ((linear.in_features + 127) // 128) * 128
        padded_output = ((linear.out_features + 15) // 16) * 16
        weight = F.pad(linear.weight.detach().float(),
                       (0, self.padded_input - linear.in_features, 0, padded_output - linear.out_features))
        groups = weight.reshape(-1, 32)
        minimum = groups.amin(1, keepdim=True)
        scale = (groups.amax(1, keepdim=True) - minimum).clamp_min(1e-6) / 15
        zero = minimum + 8 * scale
        integer = ((groups - minimum) / scale).round().clamp(0, 15).to(torch.int32).reshape(weight.shape)
        packed = torch._convert_weight_to_int4pack_for_cpu(integer, 8)
        scales_zeros = torch.stack((scale.reshape(padded_output, -1), zero.reshape(padded_output, -1)), -1).transpose(0, 1).contiguous()
        self.register_buffer('packed', packed)
        self.register_buffer('scales_zeros', scales_zeros)
        self.register_buffer('bias', None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, inputs):
        shape = inputs.shape
        flat = F.pad(inputs.reshape(-1, self.in_features).float(), (0, self.padded_input - self.in_features))
        result = torch._weight_int4pack_mm_for_cpu(flat, self.packed, 32, self.scales_zeros)
        result = result[:, :self.out_features].reshape(*shape[:-1], self.out_features)
        if self.bias is not None:
            result = result + self.bias
        return result.to(inputs.dtype)


class QuantizedLinear(nn.Module):
    """Per-output-channel symmetric INT8 or packed INT4 weight storage.

    Weights are reconstructed for F.linear; this saves persistent storage,
    but does not provide accelerated integer matrix multiplication.
    """

    def __init__(self, linear: nn.Linear, bits: int):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits = bits
        self.shape = linear.weight.shape
        maximum = 2 ** (bits - 1) - 1
        scale = linear.weight.detach().float().abs().amax(1, keepdim=True).clamp_min(1e-8) / maximum
        quantized = (linear.weight.detach().float() / scale).round().clamp(-maximum, maximum).to(torch.int8)
        if bits == 4:
            values = (quantized.flatten().to(torch.int16) + 8).to(torch.uint8)
            if values.numel() % 2:
                values = F.pad(values, (0, 1))
            quantized = values[::2] | (values[1::2] << 4)
        self.register_buffer("packed_weight", quantized)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, inputs):
        weights = self.packed_weight
        if self.bits == 4:
            weights = torch.stack((weights & 15, weights >> 4), dim=-1).flatten()
            weights = weights[:self.shape.numel()].to(torch.int16) - 8
            weights = weights.reshape(self.shape)
        weights = (weights.float() * self.scale).to(inputs.dtype)
        return F.linear(inputs, weights, None if self.bias is None else self.bias.to(inputs.dtype))


def configure_inference(model, precision="fp32", quantization=None):
    """Configure a freshly loaded model before serving requests."""
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise ValueError("precision must be fp32, fp16, or bf16")
    if precision != "fp32" and next(model.parameters()).device.type != "cuda":
        raise ValueError("FP16/BF16 serving requires CUDA")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device does not support BF16")
    model.to(dtype=dtypes[precision]).eval()
    if quantization is not None:
        if quantization not in (4, 8):
            raise ValueError("quantization must be 4 or 8")
        if quantization == 8 and next(model.parameters()).device.type == "cpu":
            return torch.ao.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8, inplace=True
            )
        def replace(parent):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    if quantization == 4 and child.weight.device.type == 'cpu':
                        setattr(parent, name, Int4CPULinear(child))
                    else:
                        setattr(parent, name, QuantizedLinear(child, quantization))
                else:
                    replace(child)
        replace(model)
    return model


@dataclass
class DecodeState:
    """Own a single request's cache; release it explicitly on completion."""
    cache: tuple | None = None

    @torch.inference_mode()
    def prefill(self, model, prompt):
        if self.cache is not None:
            raise ValueError("release existing state before prefill")
        self.cache = allocate_cache(model)
        logits, self.cache = model(prompt, past_key_values=self.cache, use_cache=True)
        return logits[:, -1]

    @torch.inference_mode()
    def decode(self, model, token):
        if self.cache is None or token.shape[1] != 1:
            raise ValueError("decode requires prefill and one token per row")
        logits, self.cache = model(token, past_key_values=self.cache, use_cache=True)
        return logits[:, -1]

    def release(self):
        self.cache = None

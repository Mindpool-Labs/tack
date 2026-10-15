"""Small, deterministic LoRA wrappers for Qwen3 attention projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _validate_parameters(rank, alpha, seed):
    if type(rank) is not int or not 1 <= rank <= 32:
        raise ValueError('LoRA rank must be an integer in 1..32')
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or \
            not math.isfinite(alpha) or not 0 < alpha <= 64:
        raise ValueError('LoRA alpha must be finite and within 0..64')
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError('LoRA seed must be an integer in 0..2^32-1')


def _validate_linear(base, rank):
    if not isinstance(base, nn.Linear):
        raise ValueError('LoRA target must be a linear module')
    if base.bias is not None:
        raise ValueError('LoRA target must be bias-free')
    if base.weight.dtype is not torch.float32:
        raise ValueError('LoRA base weights must use f32')
    if rank > min(base.in_features, base.out_features):
        raise ValueError('LoRA rank exceeds target dimensions')


class LoRALinear(nn.Module):
    """Apply a frozen linear layer plus a low-rank A/B update."""

    def __init__(self, base, rank, alpha, seed, *, _freeze_base=True):
        super().__init__()
        _validate_parameters(rank, alpha, seed)
        _validate_linear(base, rank)
        self.rank = rank
        self.alpha = float(alpha)
        self.base = base
        if _freeze_base:
            self.base.requires_grad_(False)

        generator = torch.Generator(device='cpu')
        generator.manual_seed(seed)
        factor_a = torch.empty((rank, base.in_features), dtype=torch.float32, device='cpu')
        nn.init.kaiming_uniform_(factor_a, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(factor_a.to(device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank),
                                               dtype=torch.float32,
                                               device=base.weight.device))

    @property
    def scale(self):
        return self.alpha / self.rank

    def forward(self, values):
        update = F.linear(F.linear(values, self.lora_A), self.lora_B)
        return self.base(values) + update * self.scale

    def merged_weight(self):
        """Return the equivalent dense weight without changing the base."""
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


def attach_lora(model, rank, alpha, seed):
    """Attach adapters to q_proj and v_proj in each Qwen3 transformer layer."""
    _validate_parameters(rank, alpha, seed)
    config = getattr(model, 'config', None)
    if getattr(config, 'model_type', None) != 'qwen3':
        raise ValueError('LoRA supports model.config.model_type == qwen3 only')
    layer_count = getattr(config, 'num_hidden_layers', None)
    backbone = getattr(model, 'model', None)
    layers = getattr(backbone, 'layers', None)
    if type(layer_count) is not int or layer_count < 1 or layers is None or \
            len(layers) != layer_count:
        raise ValueError('Qwen3 causal LM model.layers must match config.num_hidden_layers')

    targets = []
    for index, layer in enumerate(layers):
        attention = getattr(layer, 'self_attn', None)
        if attention is None:
            raise ValueError(f'Qwen3 layer {index} is missing self_attn')
        for name in ('q_proj', 'v_proj'):
            target = getattr(attention, name, None)
            if isinstance(target, LoRALinear):
                raise ValueError('LoRA adapters are already injected')
            try:
                _validate_linear(target, rank)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Qwen3 layer {index} {name}: {exc}') from exc
            targets.append((f'model.layers.{index}.self_attn.{name}', attention, name, target))

    # Build every wrapper before changing the model's module tree or trainable flags.
    wrappers = [(path, attention, name,
                 LoRALinear(target, rank, alpha, (seed + index) & 0xFFFFFFFF,
                            _freeze_base=False))
                for index, (path, attention, name, target) in enumerate(targets)]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _, attention, name, wrapper in wrappers:
        setattr(attention, name, wrapper)
    return {path: wrapper for path, _, _, wrapper in wrappers}

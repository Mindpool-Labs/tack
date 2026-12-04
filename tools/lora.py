"""Small, deterministic LoRA wrappers for Qwen3, Llama, and Gemma 4 attention projections."""

import math
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

import gemma4_layout
import model_assets


ADAPTER_FORMAT = 'tack-qwen3-lora-v1'
ADAPTER_FILE_NAME = 'adapter.safetensors'
MAX_ADAPTER_FILE_BYTES = 128_000_000
MAX_ADAPTER_HEADER_BYTES = 16_000_000
TARGETS = ('q_proj', 'v_proj')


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


def _gemma4_plan(config, model):
    """Gemma 4 text decoder targets as (layer index, projection, output rows, path).

    q_proj is wrapped in every layer and v_proj only in a layer that owns its values: a
    shared layer reads the cache of an earlier layer. The sliding and global layers have
    different head sizes. The decoder layers are model.model.language_model.layers of a
    Gemma 4 conditional-generation model; the vision and audio towers are never wrapped.
    """
    text = getattr(config, 'text_config', None)
    if text is None:
        text_values = {}
    elif hasattr(text, 'to_dict'):
        text_values = text.to_dict()
    else:
        text_values = vars(text)
    shape = {}
    for key, name, maximum in (
            ('layers', 'num_hidden_layers', 128), ('hidden', 'hidden_size', 16_384),
            ('heads', 'num_attention_heads', 256), ('kv_heads', 'num_key_value_heads', 256),
            ('head_dim', 'head_dim', 512)):
        value = text_values.get(name)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'invalid Gemma4 config {name}')
        shape[key] = value
    if shape['kv_heads'] > shape['heads'] or shape['heads'] % shape['kv_heads']:
        raise ValueError('invalid Gemma4 query/key-value head counts')
    shared = text_values.get('num_kv_shared_layers')
    if type(shared) is not int or not 0 <= shared <= shape['layers'] - 2:
        raise ValueError('invalid Gemma4 config num_kv_shared_layers')
    shape['kv_shared'] = shared
    types = text_values.get('layer_types')
    if not isinstance(types, (list, tuple)) or len(types) != shape['layers'] or \
            any(kind not in (gemma4_layout.SLIDING, gemma4_layout.FULL) for kind in types):
        raise ValueError('invalid Gemma4 config layer_types')
    shape['sliding'] = [kind == gemma4_layout.SLIDING for kind in types]
    global_head_dim = text_values.get('global_head_dim')
    if global_head_dim is None:
        # transformers >=5.19 folds global_head_dim into text_config.per_layer_config[i].head_dim.
        per_layer = getattr(text, 'per_layer_config', None)
        if per_layer is not None and len(per_layer) == shape['layers']:
            full_dims = {
                getattr(per_layer[i], 'head_dim', None)
                for i, is_sliding in enumerate(shape['sliding'])
                if not is_sliding
            }
            if len(full_dims) == 1:
                global_head_dim = next(iter(full_dims))
    if type(global_head_dim) is not int or not 1 <= global_head_dim <= 512:
        raise ValueError('invalid Gemma4 config global_head_dim')
    shape['global_head_dim'] = global_head_dim
    first = shape['layers'] - shared
    if shared and (shape['sliding'][first - 1] or not shape['sliding'][first - 2]):
        raise ValueError('invalid Gemma4 config layer_types')
    language = getattr(getattr(model, 'model', None), 'language_model', None)
    layers = getattr(language, 'layers', None)
    if layers is None or len(layers) != shape['layers']:
        raise ValueError('Gemma4 model.model.language_model.layers must match '
                         'text_config.num_hidden_layers')
    plan = []
    for path, output in gemma4_layout.adapter_targets(shape).items():
        index, name = int(path.split('.')[3]), path.rsplit('.', 1)[1]
        plan.append((index, name, output, path))
    return shape['hidden'], layers, plan


def _decoder_plan(config, model, model_type, family):
    """Qwen3 and Llama targets: q_proj and v_proj in every model.layers entry."""
    layer_count = getattr(config, 'num_hidden_layers', None)
    hidden_size = getattr(config, 'hidden_size', None)
    query_heads = getattr(config, 'num_attention_heads', None)
    key_value_heads = getattr(config, 'num_key_value_heads', None)
    head_dim = getattr(config, 'head_dim', None)
    if model_type == 'llama' and type(hidden_size) is int and type(query_heads) is int \
            and query_heads > 0:
        # Llama derives head_dim; a stated value must agree.
        derived, remainder = divmod(hidden_size, query_heads)
        if remainder or head_dim not in (None, derived):
            raise ValueError('invalid Llama config head_dim')
        head_dim = derived
    for name, value, maximum in (
            ('num_hidden_layers', layer_count, 128), ('hidden_size', hidden_size, 16_384),
            ('num_attention_heads', query_heads, 256),
            ('num_key_value_heads', key_value_heads, 256), ('head_dim', head_dim, 512)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'invalid {family} config {name}')
    if key_value_heads > query_heads or query_heads % key_value_heads:
        raise ValueError(f'invalid {family} query/key-value head counts')
    layers = getattr(getattr(model, 'model', None), 'layers', None)
    if layers is None or len(layers) != layer_count:
        raise ValueError(f'{family} causal LM model.layers must match config.num_hidden_layers')
    plan = [(index, name, (query_heads if name == 'q_proj' else key_value_heads) * head_dim,
             f'model.layers.{index}.self_attn.{name}')
            for index in range(layer_count) for name in TARGETS]
    return hidden_size, layers, plan


def _projection_targets(model, rank, *, require_adapters=False, alpha=None):
    config = getattr(model, 'config', None)
    model_type = getattr(config, 'model_type', None)
    if model_type not in model_assets.MODEL_TYPES:
        raise ValueError('LoRA supports model.config.model_type qwen3, llama, or gemma4 only')
    family = {'qwen3': 'Qwen3', 'llama': 'Llama', 'gemma4': 'Gemma4'}[model_type]
    if model_type == gemma4_layout.MODEL_TYPE:
        hidden_size, layers, plan = _gemma4_plan(config, model)
    else:
        hidden_size, layers, plan = _decoder_plan(config, model, model_type, family)

    targets = []
    expected_wrappers = set()
    for index, name, expected_output, path in plan:
        attention = getattr(layers[index], 'self_attn', None)
        if attention is None:
            raise ValueError(f'{family} layer {index} is missing self_attn')
        module = getattr(attention, name, None)
        if require_adapters:
            if not isinstance(module, LoRALinear):
                raise ValueError(f'{path} is missing a LoRA adapter')
            if module.rank != rank or module.alpha != alpha:
                raise ValueError(f'{path} adapter rank/alpha mismatch')
            base = module.base
            expected_wrappers.add(path)
        else:
            if isinstance(module, LoRALinear):
                raise ValueError('LoRA adapters are already injected')
            base = module
        try:
            _validate_linear(base, rank)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
        if base.in_features != hidden_size or base.out_features != expected_output:
            raise ValueError(f'{path} dimensions differ from {family} config')
        if require_adapters:
            if module.lora_A.shape != (rank, hidden_size) or \
                    module.lora_B.shape != (expected_output, rank):
                raise ValueError(f'{path} adapter tensor shape mismatch')
            if module.lora_A.dtype is not torch.float32 or module.lora_B.dtype is not torch.float32:
                raise ValueError(f'{path} adapter tensors must use f32')
            if module.lora_A.device != base.weight.device or module.lora_B.device != base.weight.device:
                raise ValueError(f'{path} adapter device differs from base weights')
            if module.base.weight.requires_grad:
                raise ValueError(f'{path} base weight must be frozen')
        targets.append((path, attention, name, module if require_adapters else base))

    if require_adapters:
        actual_wrappers = {name for name, module in model.named_modules()
                           if isinstance(module, LoRALinear)}
        if actual_wrappers != expected_wrappers:
            raise ValueError('model has missing or unexpected LoRA modules')
        adapter_parameter_ids = {id(parameter) for _, _, _, module in targets
                                 for parameter in (module.lora_A, module.lora_B)}
        for parameter in model.parameters():
            if parameter.requires_grad != (id(parameter) in adapter_parameter_ids):
                raise ValueError('model trainable parameters are not adapter-only')

    total_tensor_bytes = sum((rank * hidden_size + rank *
                              (module[3].base.out_features if isinstance(module[3], LoRALinear)
                               else module[3].out_features)) * 4 for module in targets)
    if total_tensor_bytes > MAX_ADAPTER_FILE_BYTES:
        raise ValueError('adapter tensor payload exceeds 128 MB')
    return config, targets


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
    """Attach adapters to q_proj and v_proj in each Qwen3 or Llama transformer layer, and to
    the Gemma 4 targets of _gemma4_plan."""
    _validate_parameters(rank, alpha, seed)
    _, targets = _projection_targets(model, rank)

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


def validate_adapter_config(config):
    if not isinstance(config, dict) or set(config) != {'format', 'rank', 'alpha', 'targets'}:
        raise ValueError('adapter config has invalid keys')
    if config['format'] != ADAPTER_FORMAT:
        raise ValueError('unsupported adapter config format')
    if type(config['rank']) is not int or not 1 <= config['rank'] <= 32:
        raise ValueError('adapter rank must be an integer in 1..32')
    alpha = config['alpha']
    if type(alpha) is not float or not math.isfinite(alpha) or not 0 < alpha <= 64:
        raise ValueError('adapter alpha must be a finite float in 0..64')
    if config['targets'] != list(TARGETS) or any(type(name) is not str for name in config['targets']):
        raise ValueError('adapter targets must be exactly q_proj,v_proj')
    return {'format': ADAPTER_FORMAT, 'rank': config['rank'], 'alpha': alpha,
            'targets': list(TARGETS)}


def _adapter_config_from_model(model):
    modules = [module for module in model.modules() if isinstance(module, LoRALinear)]
    if not modules:
        raise ValueError('model has no LoRA adapters')
    rank, alpha = modules[0].rank, modules[0].alpha
    return validate_adapter_config({'format': ADAPTER_FORMAT, 'rank': rank,
                                    'alpha': alpha, 'targets': list(TARGETS)})


def adapter_state_dict(model):
    config = _adapter_config_from_model(model)
    _, targets = _projection_targets(model, config['rank'], require_adapters=True,
                                alpha=config['alpha'])
    state = {}
    for path, _, _, module in targets:
        for suffix, parameter in (('lora_A', module.lora_A), ('lora_B', module.lora_B)):
            if not torch.isfinite(parameter).all().detach().cpu().item():
                raise ValueError(f'{path}.{suffix} contains nonfinite values')
            state[f'{path}.{suffix}'] = parameter.detach().to(device='cpu').contiguous().clone()
    return state


def _tensor_shapes(config, model):
    _, targets = _projection_targets(model, config['rank'])
    shapes = {}
    for path, _, _, base in targets:
        shapes[f'{path}.lora_A'] = (config['rank'], base.in_features)
        shapes[f'{path}.lora_B'] = (base.out_features, config['rank'])
    return shapes


def save_adapter(model, path):
    """Publish adapter-only safetensors without replacing an existing file."""
    from safetensors.torch import save

    path = Path(path)
    if path.name != ADAPTER_FILE_NAME:
        raise ValueError(f'adapter file must be named {ADAPTER_FILE_NAME}')
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    config = _adapter_config_from_model(model)
    state = adapter_state_dict(model)
    payload = save(state)
    if len(payload) > MAX_ADAPTER_FILE_BYTES:
        raise ValueError('adapter file exceeds 128 MB')
    pin = {'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}

    descriptor, temporary_name = tempfile.mkstemp(prefix='.adapter.safetensors.',
                                                   dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    return {'config': config, 'file_pin': pin}


def _read_adapter_snapshot(path, file_pin):
    if not isinstance(file_pin, dict) or set(file_pin) != {'size', 'sha256'}:
        raise ValueError('invalid adapter file pin')
    size, digest = file_pin['size'], file_pin['sha256']
    if type(size) is not int or not 0 < size <= MAX_ADAPTER_FILE_BYTES:
        raise ValueError('adapter file size pin is outside limits')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise ValueError('invalid adapter SHA-256 pin')
    path = Path(path)
    if path.name != ADAPTER_FILE_NAME:
        raise ValueError(f'adapter file must be named {ADAPTER_FILE_NAME}')
    if path.is_symlink():
        raise ValueError('adapter file must not be a symlink')
    if not hasattr(os, 'O_NOFOLLOW'):
        raise OSError('platform does not support no-follow adapter opens')
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('adapter file must be a regular file')
        if info.st_size != size:
            raise ValueError('adapter file size differs from pin')
        with os.fdopen(descriptor, 'rb', closefd=False) as stream:
            raw = stream.read(MAX_ADAPTER_FILE_BYTES + 1)
        if len(raw) != size:
            raise ValueError('adapter file changed or was truncated while reading')
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('adapter file checksum differs from pin')
        return raw
    finally:
        os.close(descriptor)


def _inspect_adapter_header(raw, expected_shapes):
    if len(raw) < 8:
        raise ValueError('truncated adapter safetensors header')
    header_size = struct.unpack('<Q', raw[:8])[0]
    if not 0 < header_size <= MAX_ADAPTER_HEADER_BYTES or 8 + header_size > len(raw):
        raise ValueError('adapter safetensors header exceeds 16 MB or is truncated')
    header = json.loads(raw[8:8 + header_size], object_pairs_hook=model_assets.unique_object)
    if not isinstance(header, dict) or set(header) != set(expected_shapes):
        raise ValueError('adapter tensor names differ from the exact expected set')
    payload_size = len(raw) - 8 - header_size
    ranges = []
    for name, shape in expected_shapes.items():
        entry = header[name]
        if not isinstance(entry, dict) or set(entry) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError(f'{name} has invalid safetensors metadata')
        if entry['dtype'] != 'F32' or entry['shape'] != list(shape):
            raise ValueError(f'{name} must have the expected shape and F32 dtype')
        offsets = entry['data_offsets']
        expected_bytes = math.prod(shape) * 4
        if not isinstance(offsets, list) or len(offsets) != 2 or \
                any(type(offset) is not int for offset in offsets):
            raise ValueError(f'{name} has invalid data offsets')
        start, end = offsets
        if not 0 <= start <= end <= payload_size or end - start != expected_bytes:
            raise ValueError(f'{name} tensor byte range differs from its shape')
        ranges.append((start, end))
    ranges.sort()
    if not ranges or ranges[0][0] != 0 or ranges[-1][1] != payload_size or \
            any(end != next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:])):
        raise ValueError('adapter tensor data has gaps or overlaps')


def load_adapter(model, path, file_pin, config, seed=17):
    """Verify a complete adapter snapshot before attaching or copying any weights."""
    from safetensors.torch import load

    config = validate_adapter_config(config)
    _validate_parameters(config['rank'], config['alpha'], seed)
    expected_shapes = _tensor_shapes(config, model)
    raw = _read_adapter_snapshot(path, file_pin)
    _inspect_adapter_header(raw, expected_shapes)
    tensors = load(raw)
    if set(tensors) != set(expected_shapes):
        raise ValueError('loaded adapter tensor names differ from the exact expected set')
    for name, tensor in tensors.items():
        if tensor.dtype is not torch.float32 or tuple(tensor.shape) != expected_shapes[name]:
            raise ValueError(f'{name} tensor dtype or shape is invalid')
        if not torch.isfinite(tensor).all().detach().cpu().item():
            raise ValueError(f'{name} contains nonfinite values')

    modules = attach_lora(model, config['rank'], config['alpha'], seed)
    with torch.no_grad():
        for name, tensor in tensors.items():
            path_name, suffix = name.rsplit('.', 1)
            parameter = getattr(modules[path_name], suffix)
            parameter.copy_(tensor.to(device=parameter.device))
    return modules


def effective_weights_sha256(base_weights_sha256, adapter_sha256, config):
    config = validate_adapter_config(config)
    for value in (base_weights_sha256, adapter_sha256):
        if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
            raise ValueError('weight identity inputs must be lowercase SHA-256 values')
    body = (f'tack-lora-weight-set-v1\nbase\t{base_weights_sha256}\n'
            f'adapter\t{adapter_sha256}\nrank\t{config["rank"]}\n'
            f'alpha_f64_bits\t{struct.pack(">d", config["alpha"]).hex()}\n'
            f'targets\t{",".join(config["targets"])}\n')
    return hashlib.sha256(body.encode('ascii')).hexdigest()

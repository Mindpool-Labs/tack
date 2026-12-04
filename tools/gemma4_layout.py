"""The Gemma 4 text decoder layout; a mirror of crates/tack-runtime/src/quantized_gemma4.rs.

A Gemma 4 config.json describes a multimodal checkpoint. Only text_config is read, and
only the text decoder tensors under model.language_model are used. The vision and audio
towers are skipped. Every field that the decoder or the GGUF layout depends on must be
present and supported; every feature that neither carries must be off.

Layers at or after first_shared = layers - num_kv_shared_layers reuse the keys and values
of an earlier layer. llama.cpp reads a shared global layer from layer first_shared - 1
and a shared sliding layer from layer first_shared - 2. Hugging Face reads the last owned
layer of the same type. The two agree only when layer first_shared - 1 is global and
layer first_shared - 2 is sliding, so the config must have that order.
"""

import math
import re

from model_assets import require


MODEL_TYPE = 'gemma4'
TEXT_MODEL_TYPE = 'gemma4_text'
SLIDING = 'sliding_attention'
FULL = 'full_attention'
TEXT_PREFIX = 'model.language_model'
# Multimodal towers that a text-only release never reads.
IGNORED_PREFIXES = ('model.vision_tower.', 'model.audio_tower.', 'model.embed_vision.',
                    'model.embed_audio.')
ROPE_FREQS = 'rope_freqs.weight'
# llama.cpp divides the angle of an unrotated proportional RoPE pair by this factor.
UNROTATED_FREQ_FACTOR = 1e30

GLOBAL_PARTS = {
    'embed_tokens.weight': 'token_embd.weight',
    'embed_tokens_per_layer.weight': 'per_layer_token_embd.weight',
    'per_layer_model_projection.weight': 'per_layer_model_proj.weight',
    'per_layer_projection_norm.weight': 'per_layer_proj_norm.weight',
    'norm.weight': 'output_norm.weight',
}
# Hugging Face layer suffix -> GGUF layer part, in the order of quantized_gemma4.rs.
LAYER_PARTS = {
    'input_layernorm.weight': 'attn_norm',
    'self_attn.q_proj.weight': 'attn_q',
    'self_attn.k_proj.weight': 'attn_k',
    'self_attn.v_proj.weight': 'attn_v',
    'self_attn.o_proj.weight': 'attn_output',
    'self_attn.q_norm.weight': 'attn_q_norm',
    'self_attn.k_norm.weight': 'attn_k_norm',
    'post_attention_layernorm.weight': 'post_attention_norm',
    'pre_feedforward_layernorm.weight': 'ffn_norm',
    'mlp.gate_proj.weight': 'ffn_gate',
    'mlp.up_proj.weight': 'ffn_up',
    'mlp.down_proj.weight': 'ffn_down',
    'post_feedforward_layernorm.weight': 'post_ffw_norm',
    'per_layer_input_gate.weight': 'inp_gate',
    'per_layer_projection.weight': 'proj',
    'post_per_layer_input_norm.weight': 'post_norm',
    'layer_scalar': 'layer_output_scale',
}
# Only a layer that owns its cache computes keys and values.
KV_PARTS = {'attn_k', 'attn_v', 'attn_k_norm'}
LAYER_TENSOR = re.compile(r'model\.language_model\.layers\.(0|[1-9][0-9]*)\.(.+)')
# llama-quantize never quantizes this matrix; it keeps the F32 type of the source GGUF.
UNQUANTIZED_MATRICES = {'per_layer_model_proj.weight'}

FALSE_OR_ABSENT = ('attention_bias', 'attention_k_eq_v', 'enable_moe_block')
NULL_OR_ABSENT = ('num_experts', 'top_k_experts', 'expert_intermediate_size',
                  'num_global_key_value_heads', 'use_bidirectional_attention',
                  'attn_logit_softcapping', 'rope_scaling', 'rope_theta', 'per_layer_config',
                  'query_pre_attn_scalar')


def invalid(name):
    return f'invalid Gemma4 configuration {name}'


def positive_real(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def rope_layer(rope, name, rope_type):
    label = f'rope_parameters.{name}'
    layer = rope.get(name)
    require(isinstance(layer, dict)
            and set(layer) <= {'rope_type', 'rope_theta', 'partial_rotary_factor'}
            and layer.get('rope_type') == rope_type, invalid(label))
    require(positive_real(layer.get('rope_theta')), invalid(f'{label}.rope_theta'))
    partial = None
    if 'partial_rotary_factor' in layer:
        partial = layer['partial_rotary_factor']
        require(positive_real(partial) and partial <= 1, invalid(f'{label}.partial_rotary_factor'))
    return float(layer['rope_theta']), partial


def text_shape(config):
    """The validated text decoder shape of a parsed root gemma4 config.json."""
    require(isinstance(config, dict) and config.get('model_type') == MODEL_TYPE, invalid('model_type'))
    text = config.get('text_config')
    require(isinstance(text, dict), invalid('text_config'))
    require(text.get('model_type') == TEXT_MODEL_TYPE, invalid('text_config.model_type'))

    def count(name, maximum):
        value = text.get(name)
        require(type(value) is int and 1 <= value <= maximum, invalid(name))
        return value

    shape = {'family': MODEL_TYPE, 'config': config, 'text': text, 'tied': True}
    for key, name, maximum in (
            ('layers', 'num_hidden_layers', 128), ('hidden', 'hidden_size', 16_384),
            ('intermediate', 'intermediate_size', 65_536), ('heads', 'num_attention_heads', 256),
            ('kv_heads', 'num_key_value_heads', 256), ('head_dim', 'head_dim', 512),
            ('global_head_dim', 'global_head_dim', 512),
            ('ple_dim', 'hidden_size_per_layer_input', 4096), ('vocab', 'vocab_size', 1 << 20),
            ('context', 'max_position_embeddings', 1 << 24)):
        shape[key] = count(name, maximum)
    shape['sliding_window'] = count('sliding_window', shape['context'])
    require(shape['heads'] % shape['kv_heads'] == 0, invalid('num_key_value_heads'))
    require(shape['head_dim'] % 2 == 0, invalid('head_dim'))
    require(shape['global_head_dim'] % 2 == 0, invalid('global_head_dim'))
    per_layer_vocab = text.get('vocab_size_per_layer_input')
    require(type(per_layer_vocab) is int and per_layer_vocab == shape['vocab'],
            invalid('vocab_size_per_layer_input'))
    layers = shape['layers']
    shared = text.get('num_kv_shared_layers')
    require(type(shared) is int and 0 <= shared and shared + 2 <= layers, invalid('num_kv_shared_layers'))
    shape['kv_shared'] = shared
    types = text.get('layer_types')
    require(isinstance(types, list) and len(types) == layers
            and all(kind in (SLIDING, FULL) for kind in types), invalid('layer_types'))
    shape['sliding'] = [kind == SLIDING for kind in types]
    first = layers - shared
    require(shared == 0 or (not shape['sliding'][first - 1] and shape['sliding'][first - 2]),
            invalid('layer_types'))
    rope = text.get('rope_parameters')
    require(isinstance(rope, dict) and set(rope) == {FULL, SLIDING}, invalid('rope_parameters'))
    shape['rope_theta'], partial = rope_layer(rope, FULL, 'proportional')
    require(partial is not None, invalid('rope_parameters.full_attention'))
    rotated = partial * shape['global_head_dim'] / 2
    require(rotated >= 1 and float(rotated).is_integer(),
            invalid('rope_parameters.full_attention.partial_rotary_factor'))
    shape['partial_rotary_factor'] = float(partial)
    shape['rope_local_theta'], local_partial = rope_layer(rope, SLIDING, 'default')
    require(local_partial is None or local_partial == 1,
            invalid('rope_parameters.sliding_attention.partial_rotary_factor'))
    require(text.get('hidden_activation') == 'gelu_pytorch_tanh', invalid('hidden_activation'))
    require(text.get('tie_word_embeddings') is True, invalid('tie_word_embeddings'))
    require(config.get('tie_word_embeddings') is None or config['tie_word_embeddings'] is True,
            invalid('tie_word_embeddings'))
    double_wide = text.get('use_double_wide_mlp', False)
    require(type(double_wide) is bool, invalid('use_double_wide_mlp'))
    shape['double_wide'] = double_wide
    for name in FALSE_OR_ABSENT:
        require(text.get(name) is None or text[name] is False, invalid(name))
    for name in NULL_OR_ABSENT:
        require(text.get(name) is None, invalid(name))
    for key, name in (('rms_norm_eps', 'rms_norm_eps'), ('softcap', 'final_logit_softcapping')):
        require(positive_real(text.get(name)), invalid(name))
        shape[key] = float(text[name])
    return shape


def first_shared(shape):
    return shape['layers'] - shape['kv_shared']


def has_kv(shape, layer):
    return layer < first_shared(shape)


def kv_source(shape, layer):
    if has_kv(shape, layer):
        return layer
    return first_shared(shape) - (2 if shape['sliding'][layer] else 1)


def head_dim_at(shape, layer):
    return shape['head_dim'] if shape['sliding'][layer] else shape['global_head_dim']


def intermediate_at(shape, layer):
    if shape['double_wide'] and not has_kv(shape, layer):
        return 2 * shape['intermediate']
    return shape['intermediate']


def rotated_pairs(shape):
    return int(shape['partial_rotary_factor'] * shape['global_head_dim'] / 2)


def rope_freqs(shape):
    """The llama.cpp proportional RoPE divisors: 1 for each rotated pair, 1e30 otherwise."""
    half = shape['global_head_dim'] // 2
    return [1.0 if pair < rotated_pairs(shape) else UNROTATED_FREQ_FACTOR for pair in range(half)]


def layer_dims(shape, layer, part):
    hidden, ple = shape['hidden'], shape['ple_dim']
    head_dim = head_dim_at(shape, layer)
    q, kv = shape['heads'] * head_dim, shape['kv_heads'] * head_dim
    inter = intermediate_at(shape, layer)
    return {
        'attn_norm': [hidden], 'post_attention_norm': [hidden], 'ffn_norm': [hidden],
        'post_ffw_norm': [hidden], 'post_norm': [hidden],
        'attn_q': [q, hidden], 'attn_k': [kv, hidden], 'attn_v': [kv, hidden],
        'attn_output': [hidden, q], 'attn_q_norm': [head_dim], 'attn_k_norm': [head_dim],
        'ffn_gate': [inter, hidden], 'ffn_up': [inter, hidden], 'ffn_down': [hidden, inter],
        'inp_gate': [ple, hidden], 'proj': [hidden, ple], 'layer_output_scale': [1],
    }[part]


def checkpoint_tensors(shape):
    """Text tensors the GGUF carries: Hugging Face name -> (GGUF name, row-major dims)."""
    all_ple = shape['layers'] * shape['ple_dim']
    global_dims = {
        'token_embd.weight': [shape['vocab'], shape['hidden']],
        'per_layer_token_embd.weight': [shape['vocab'], all_ple],
        'per_layer_model_proj.weight': [all_ple, shape['hidden']],
        'per_layer_proj_norm.weight': [shape['ple_dim']],
        'output_norm.weight': [shape['hidden']],
    }
    tensors = {f'{TEXT_PREFIX}.{suffix}': (target, global_dims[target])
               for suffix, target in GLOBAL_PARTS.items()}
    for layer in range(shape['layers']):
        for suffix, part in LAYER_PARTS.items():
            if has_kv(shape, layer) or part not in KV_PARTS:
                tensors[f'{TEXT_PREFIX}.layers.{layer}.{suffix}'] = (
                    f'blk.{layer}.{part}.weight', layer_dims(shape, layer, part))
    return tensors


def expected_tensors(shape):
    """GGUF tensor names and row-major shapes; mirrors gguf::expected_tensors."""
    tensors = {target: dims for target, dims in checkpoint_tensors(shape).values()}
    tensors[ROPE_FREQS] = [shape['global_head_dim'] // 2]
    return tensors


def unused_tensor(name, shape):
    """For a checkpoint tensor the GGUF omits, its required row-major dims or None.

    Tower tensors need no shape. The keys, values, and key norm of a shared layer are
    never computed; if the checkpoint has them, they must still fit the layer shape.
    Raises for any other name.
    """
    if name.startswith(IGNORED_PREFIXES):
        return None
    match = LAYER_TENSOR.fullmatch(name)
    require(match is not None and int(match[1]) < shape['layers'] and match[2] in LAYER_PARTS
            and LAYER_PARTS[match[2]] in KV_PARTS and not has_kv(shape, int(match[1])),
            f'unsupported Gemma4 tensor: {name}')
    return layer_dims(shape, int(match[1]), LAYER_PARTS[match[2]])


def adapter_targets(shape):
    """LoRA targets: q_proj in every layer, v_proj in each layer that owns its values.

    Returns {tensor prefix: output rows}, in layer order.
    """
    targets = {}
    for layer in range(shape['layers']):
        head_dim = head_dim_at(shape, layer)
        targets[f'{TEXT_PREFIX}.layers.{layer}.self_attn.q_proj'] = shape['heads'] * head_dim
        if has_kv(shape, layer):
            targets[f'{TEXT_PREFIX}.layers.{layer}.self_attn.v_proj'] = shape['kv_heads'] * head_dim
    return targets

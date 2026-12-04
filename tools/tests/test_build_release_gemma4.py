import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_release as br
import gemma4_layout as gemma4
import merge_adapter as merge
import test_build_release as base
from test_build_release import ADAPTER, f32_values, json_bytes, read_gguf, tensor_data, values
from test_merge_adapter import f32, safetensors


# Four text layers: sliding, global, then two layers that read the caches of layers 0
# and 1. The shared layers have a double-wide MLP whose 256-value down_proj rows keep a
# K type in a Q4_K_M file; every other row is shorter.
TEXT_CONFIG = {
    'model_type': 'gemma4_text', 'attention_bias': False, 'attention_k_eq_v': False,
    'enable_moe_block': False, 'bos_token_id': 2, 'eos_token_id': 1, 'pad_token_id': 0,
    'final_logit_softcapping': 30.0, 'global_head_dim': 32, 'head_dim': 16,
    'hidden_activation': 'gelu_pytorch_tanh', 'hidden_size': 32,
    'hidden_size_per_layer_input': 32, 'intermediate_size': 128,
    'layer_types': ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'],
    'max_position_embeddings': 128, 'num_attention_heads': 2, 'num_global_key_value_heads': None,
    'num_hidden_layers': 4, 'num_key_value_heads': 1, 'num_kv_shared_layers': 2,
    'rms_norm_eps': 1e-06,
    'rope_parameters': {
        'full_attention': {'partial_rotary_factor': 0.25, 'rope_theta': 1000000.0,
                           'rope_type': 'proportional'},
        'sliding_attention': {'rope_theta': 10000.0, 'rope_type': 'default'}},
    'sliding_window': 8, 'tie_word_embeddings': True, 'use_bidirectional_attention': None,
    'use_double_wide_mlp': True, 'vocab_size': 40, 'vocab_size_per_layer_input': 40,
}
CONFIG = {
    'model_type': 'gemma4', 'architectures': ['Gemma4ForConditionalGeneration'],
    'eos_token_id': [1, 5], 'tie_word_embeddings': True, 'text_config': TEXT_CONFIG,
    'vision_config': {'model_type': 'gemma4_vision', 'hidden_size': 4},
    'audio_config': {'model_type': 'gemma4_audio', 'hidden_size': 4},
}
SPECIAL = ['<pad>', '<eos>', '<bos>', '<unk>', '<|turn>', '<turn|>', '<|channel>', '<channel|>']
VOCAB = SPECIAL + ['<0x0A>', '▁a'] + [chr(ord('a') + i) for i in range(26)] + ['ab', '<mask>']
TOKENIZER = {
    'version': '1.0',
    'added_tokens': [{'id': index, 'content': text, 'special': True, 'normalized': False}
                     for index, text in enumerate(SPECIAL)]
    + [{'id': 37, 'content': '<mask>', 'special': False, 'normalized': False}],
    'decoder': {'type': 'Sequence', 'decoders': []},
    'model': {'type': 'BPE', 'byte_fallback': True,
              'vocab': {text: index for index, text in enumerate(VOCAB)},
              'merges': [['a', 'b'], ['▁', 'a']]},
}
TOKENIZER_CONFIG = {
    'bos_token': '<bos>', 'eos_token': '<eos>', 'pad_token': '<pad>', 'unk_token': '<unk>',
    'chat_template': '{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}',
}
TEXT = 'model.language_model'
GLOBAL_SHAPES = {
    f'{TEXT}.embed_tokens.weight': [40, 32],
    f'{TEXT}.embed_tokens_per_layer.weight': [40, 128],
    f'{TEXT}.per_layer_model_projection.weight': [128, 32],
    f'{TEXT}.per_layer_projection_norm.weight': [32],
    f'{TEXT}.norm.weight': [32],
}
TOWER_SHAPES = {
    'model.vision_tower.encoder.layers.0.weight': [4, 4],
    'model.audio_tower.encoder.layers.0.weight': [4, 4],
    'model.embed_vision.embedding_projection.weight': [32, 4],
    'model.embed_audio.embedding_projection.weight': [32, 4],
}
# (sliding, owns its cache)
LAYERS = [(True, True), (False, True), (True, False), (False, False)]


def layer_shapes(layer, sliding, owner):
    head = 16 if sliding else 32
    inter = 128 if owner else 256
    prefix = f'{TEXT}.layers.{layer}'
    shapes = {
        'input_layernorm.weight': [32], 'self_attn.q_proj.weight': [2 * head, 32],
        'self_attn.k_proj.weight': [head, 32], 'self_attn.v_proj.weight': [head, 32],
        'self_attn.o_proj.weight': [32, 2 * head], 'self_attn.q_norm.weight': [head],
        'self_attn.k_norm.weight': [head], 'post_attention_layernorm.weight': [32],
        'pre_feedforward_layernorm.weight': [32], 'mlp.gate_proj.weight': [inter, 32],
        'mlp.up_proj.weight': [inter, 32], 'mlp.down_proj.weight': [32, inter],
        'post_feedforward_layernorm.weight': [32], 'per_layer_input_gate.weight': [32, 32],
        'per_layer_projection.weight': [32, 32], 'post_per_layer_input_norm.weight': [32],
        'layer_scalar': [1],
    }
    return {f'{prefix}.{suffix}': dims for suffix, dims in shapes.items()}


TEXT_SHAPES = dict(GLOBAL_SHAPES)
for _layer, (_sliding, _owner) in enumerate(LAYERS):
    TEXT_SHAPES.update(layer_shapes(_layer, _sliding, _owner))
SHARED_KV = {name for name in TEXT_SHAPES
             if name.startswith((f'{TEXT}.layers.2.', f'{TEXT}.layers.3.'))
             and name.rsplit('.', 2)[-2] in ('k_proj', 'v_proj', 'k_norm')}
SHAPES = dict(TEXT_SHAPES, **TOWER_SHAPES)
LAYER_GGUF = {
    'input_layernorm.weight': 'attn_norm', 'self_attn.q_proj.weight': 'attn_q',
    'self_attn.k_proj.weight': 'attn_k', 'self_attn.v_proj.weight': 'attn_v',
    'self_attn.o_proj.weight': 'attn_output', 'self_attn.q_norm.weight': 'attn_q_norm',
    'self_attn.k_norm.weight': 'attn_k_norm', 'post_attention_layernorm.weight': 'post_attention_norm',
    'pre_feedforward_layernorm.weight': 'ffn_norm', 'mlp.gate_proj.weight': 'ffn_gate',
    'mlp.up_proj.weight': 'ffn_up', 'mlp.down_proj.weight': 'ffn_down',
    'post_feedforward_layernorm.weight': 'post_ffw_norm',
    'per_layer_input_gate.weight': 'inp_gate', 'per_layer_projection.weight': 'proj',
    'post_per_layer_input_norm.weight': 'post_norm', 'layer_scalar': 'layer_output_scale',
}
GLOBAL_GGUF = {
    f'{TEXT}.embed_tokens.weight': 'token_embd.weight',
    f'{TEXT}.embed_tokens_per_layer.weight': 'per_layer_token_embd.weight',
    f'{TEXT}.per_layer_model_projection.weight': 'per_layer_model_proj.weight',
    f'{TEXT}.per_layer_projection_norm.weight': 'per_layer_proj_norm.weight',
    f'{TEXT}.norm.weight': 'output_norm.weight',
}


def gguf_name(name):
    """Independent statement of the llama.cpp Gemma 4 tensor names."""
    if name in GLOBAL_GGUF:
        return GLOBAL_GGUF[name]
    layer, suffix = name[len(TEXT) + len('.layers.'):].split('.', 1)
    return f'blk.{layer}.{LAYER_GGUF[suffix]}.weight'


GGUF_NAMES = {name: gguf_name(name) for name in TEXT_SHAPES if name not in SHARED_KV}
ROPE_FREQS = [1.0] * 4 + [1e30] * 12
GEMMA4_KEYS = [
    'general.architecture', 'general.name', 'general.file_type', 'general.alignment',
    'gemma4.block_count', 'gemma4.context_length', 'gemma4.embedding_length',
    'gemma4.feed_forward_length', 'gemma4.attention.head_count', 'gemma4.attention.head_count_kv',
    'gemma4.attention.key_length', 'gemma4.attention.value_length',
    'gemma4.attention.key_length_swa', 'gemma4.attention.value_length_swa',
    'gemma4.rope.dimension_count', 'gemma4.rope.dimension_count_swa', 'gemma4.rope.freq_base',
    'gemma4.rope.freq_base_swa', 'gemma4.attention.layer_norm_rms_epsilon',
    'gemma4.attention.sliding_window', 'gemma4.attention.sliding_window_pattern',
    'gemma4.attention.shared_kv_layers', 'gemma4.embedding_length_per_layer_input',
    'gemma4.final_logit_softcapping',
]
# Adapter targets: q_proj in every layer; v_proj only in layers 0 and 1, which own a cache.
ADAPTER_TARGETS = {f'{TEXT}.layers.0.self_attn.q_proj': 32, f'{TEXT}.layers.0.self_attn.v_proj': 16,
                   f'{TEXT}.layers.1.self_attn.q_proj': 64, f'{TEXT}.layers.1.self_attn.v_proj': 32,
                   f'{TEXT}.layers.2.self_attn.q_proj': 32, f'{TEXT}.layers.3.self_attn.q_proj': 64}


def config_with(root=None, text=None):
    """CONFIG with root and text_config keys replaced; None removes a key."""
    config = json.loads(json.dumps(CONFIG))
    for target, changes in ((config['text_config'], text or {}), (config, root or {})):
        for key, value in changes.items():
            if value is None:
                target.pop(key, None)
            else:
                target[key] = value
    return config


def shape(root=None, text=None):
    return br.config_shape(json_bytes(config_with(root, text)))


def fixture(root, **changes):
    options = dict(config=CONFIG, shapes=SHAPES, tokenizer=TOKENIZER,
                   tokenizer_config=TOKENIZER_CONFIG, model_type='gemma4')
    options.update(changes)
    item = base.Fixture(root, **options)
    entries = []
    for index, (prefix, rows) in enumerate(ADAPTER_TARGETS.items()):
        entries.append((f'{prefix}.lora_A', 'F32', [2, 32], f32(values(64, 2 * index + 1))))
        entries.append((f'{prefix}.lora_B', 'F32', [rows, 2], f32(values(2 * rows, 2 * index + 2))))
    item.adapter = safetensors(entries)
    item.write_record()
    return item


def source_f32(name):
    return merge.to_f32('BF16', tensor_data(name, SHAPES[name]))


class Gemma4LayoutTests(unittest.TestCase):
    def test_config_reads_text_config_and_mirrors_the_runtime_shape(self):
        gemma = shape()
        self.assertEqual((gemma['family'], gemma['layers'], gemma['hidden'], gemma['heads'],
                          gemma['kv_heads'], gemma['head_dim'], gemma['global_head_dim'],
                          gemma['ple_dim'], gemma['vocab'], gemma['kv_shared'], gemma['tied']),
                         ('gemma4', 4, 32, 2, 1, 16, 32, 32, 40, 2, True))
        self.assertEqual(gemma['sliding'], [True, False, True, False])
        self.assertEqual([gemma4.kv_source(gemma, layer) for layer in range(4)], [0, 1, 0, 1])
        self.assertEqual([gemma4.intermediate_at(gemma, layer) for layer in range(4)],
                         [128, 128, 256, 256])
        self.assertEqual(gemma4.rope_freqs(gemma), ROPE_FREQS)
        self.assertEqual(shape(root={'vision_config': None, 'audio_config': None,
                                     'tie_word_embeddings': None})['layers'], 4)

    def test_config_fails_closed(self):
        rope = TEXT_CONFIG['rope_parameters']
        full, local = rope['full_attention'], rope['sliding_attention']
        for root, text, message in [
                ({'model_type': 'gemma3'}, {}, 'Qwen3, Llama, or Gemma4'),
                ({'text_config': None}, {}, 'text_config'),
                ({}, {'model_type': 'gemma4'}, 'text_config.model_type'),
                ({'tie_word_embeddings': False}, {}, 'tie_word_embeddings'),
                ({'tie_word_embeddings': 1}, {}, 'tie_word_embeddings'),
                ({}, {'tie_word_embeddings': None}, 'tie_word_embeddings'),
                ({}, {'num_hidden_layers': 5}, 'layer_types'),
                ({}, {'num_hidden_layers': 0}, 'num_hidden_layers'),
                ({}, {'hidden_size': 32.0}, 'hidden_size'),
                ({}, {'hidden_size': True}, 'hidden_size'),
                ({}, {'num_key_value_heads': 3}, 'num_key_value_heads'),
                ({}, {'head_dim': 15}, 'head_dim'),
                ({}, {'global_head_dim': None}, 'global_head_dim'),
                ({}, {'vocab_size_per_layer_input': 39}, 'vocab_size_per_layer_input'),
                ({}, {'sliding_window': 256}, 'sliding_window'),
                ({}, {'num_kv_shared_layers': 3}, 'num_kv_shared_layers'),
                ({}, {'num_kv_shared_layers': -1}, 'num_kv_shared_layers'),
                ({}, {'layer_types': ['full_attention', 'sliding_attention', 'sliding_attention',
                                      'full_attention']}, 'layer_types'),
                ({}, {'layer_types': ['sliding_attention', 'full_attention', 'sliding_attention',
                                      'chunked_attention']}, 'layer_types'),
                ({}, {'rope_parameters': {'full_attention': full}}, 'rope_parameters'),
                ({}, {'rope_parameters': {'full_attention': dict(full, rope_type='default'),
                                          'sliding_attention': local}}, 'rope_parameters.full_attention'),
                ({}, {'rope_parameters': {'full_attention': dict(full, partial_rotary_factor=0.2),
                                          'sliding_attention': local}}, 'partial_rotary_factor'),
                ({}, {'rope_parameters': {'full_attention': dict(full, factor=8),
                                          'sliding_attention': local}}, 'rope_parameters.full_attention'),
                ({}, {'rope_parameters': {'full_attention': full,
                                          'sliding_attention': dict(local, partial_rotary_factor=0.5)}},
                 'sliding_attention.partial_rotary_factor'),
                ({}, {'hidden_activation': 'gelu'}, 'hidden_activation'),
                ({}, {'use_double_wide_mlp': 1}, 'use_double_wide_mlp'),
                ({}, {'attention_bias': 0}, 'attention_bias'),
                ({}, {'attention_k_eq_v': True}, 'attention_k_eq_v'),
                ({}, {'enable_moe_block': True}, 'enable_moe_block'),
                ({}, {'num_experts': 8}, 'num_experts'),
                ({}, {'num_global_key_value_heads': 1}, 'num_global_key_value_heads'),
                ({}, {'use_bidirectional_attention': 'vision'}, 'use_bidirectional_attention'),
                ({}, {'rope_scaling': {'rope_type': 'yarn'}}, 'rope_scaling'),
                ({}, {'rope_theta': 10000.0}, 'rope_theta'),
                ({}, {'rms_norm_eps': 0}, 'rms_norm_eps'),
                ({}, {'final_logit_softcapping': None}, 'final_logit_softcapping')]:
            with self.subTest(root=root, text=text), self.assertRaisesRegex(ValueError, message):
                shape(root, text)
        duplicate = json_bytes(CONFIG).replace(b'"head_dim": 16,', b'"head_dim": 16, "head_dim": 8,')
        self.assertNotEqual(duplicate, json_bytes(CONFIG))
        with self.assertRaisesRegex(ValueError, 'invalid release config.json|duplicate'):
            br.config_shape(duplicate)

    def test_tensor_layout_skips_towers_and_shared_keys_and_values(self):
        gemma = shape()
        expected = br.expected_tensors(gemma)
        self.assertEqual(set(expected), set(GGUF_NAMES.values()) | {'rope_freqs.weight'})
        self.assertEqual(len(expected), 5 + 17 * 2 + 14 * 2 + 1)
        self.assertEqual({name: expected[target] for name, target in GGUF_NAMES.items()},
                         {name: TEXT_SHAPES[name] for name in GGUF_NAMES})
        self.assertEqual(expected['rope_freqs.weight'], [16])
        for name, target in GGUF_NAMES.items():
            self.assertEqual(br.gguf_tensor_name(name, gemma), target)
        for name in list(TOWER_SHAPES) + sorted(SHARED_KV):
            self.assertIsNone(br.gguf_tensor_name(name, gemma), name)
        self.assertEqual(gemma4.unused_tensor(f'{TEXT}.layers.3.self_attn.k_proj.weight', gemma), [32, 32])
        self.assertIsNone(gemma4.unused_tensor('model.vision_tower.anything', gemma))
        for name in ('lm_head.weight', 'model.layers.0.self_attn.q_proj.weight',
                     f'{TEXT}.layers.4.self_attn.q_proj.weight', f'{TEXT}.layers.0.self_attn.q_proj.bias',
                     f'{TEXT}.layers.1.self_attn.k_proj.weight.extra', f'{TEXT}.embed_tokens',
                     'model.multi_modal_projector.weight', f'{TEXT}.layers.2.mlp.gate.weight'):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'unsupported Gemma4 tensor'):
                br.gguf_tensor_name(name, gemma)
        # Without sharing every layer owns its keys and values.
        flat = shape(text={'num_kv_shared_layers': 0, 'use_double_wide_mlp': False})
        self.assertEqual(len(br.expected_tensors(flat)), 5 + 17 * 4 + 1)
        self.assertEqual(br.gguf_tensor_name(f'{TEXT}.layers.3.self_attn.k_proj.weight', flat),
                         'blk.3.attn_k.weight')

    def test_model_metadata_uses_the_llama_cpp_gemma4_keys(self):
        metadata = br.model_metadata(shape(), 'fixture')
        self.assertEqual([key for key, _, _ in metadata], GEMMA4_KEYS)
        values_by_key = {key: (kind, value) for key, kind, value in metadata}
        for key, kind, value in [
                ('general.architecture', br.STRING, 'gemma4'), ('general.file_type', br.UINT32, 0),
                ('gemma4.block_count', br.UINT32, 4), ('gemma4.context_length', br.UINT32, 128),
                ('gemma4.embedding_length', br.UINT32, 32),
                ('gemma4.feed_forward_length', br.ARRAY, (br.INT32, [128, 128, 256, 256])),
                ('gemma4.attention.head_count', br.UINT32, 2),
                ('gemma4.attention.head_count_kv', br.UINT32, 1),
                ('gemma4.attention.key_length', br.UINT32, 32),
                ('gemma4.attention.value_length', br.UINT32, 32),
                ('gemma4.attention.key_length_swa', br.UINT32, 16),
                ('gemma4.attention.value_length_swa', br.UINT32, 16),
                ('gemma4.rope.dimension_count', br.UINT32, 32),
                ('gemma4.rope.dimension_count_swa', br.UINT32, 16),
                ('gemma4.rope.freq_base', br.FLOAT32, 1000000.0),
                ('gemma4.rope.freq_base_swa', br.FLOAT32, 10000.0),
                ('gemma4.attention.layer_norm_rms_epsilon', br.FLOAT32, 1e-06),
                ('gemma4.attention.sliding_window', br.UINT32, 8),
                ('gemma4.attention.sliding_window_pattern', br.ARRAY, (br.BOOL, [True, False, True, False])),
                ('gemma4.attention.shared_kv_layers', br.UINT32, 2),
                ('gemma4.embedding_length_per_layer_input', br.UINT32, 32),
                ('gemma4.final_logit_softcapping', br.FLOAT32, 30.0)]:
            self.assertEqual(values_by_key[key], (kind, value), key)
        self.assertNotIn('general.dtype', values_by_key)
        narrow = {key: value for key, _, value in br.model_metadata(
            shape(text={'use_double_wide_mlp': False}), 'fixture')}
        self.assertEqual(narrow['gemma4.feed_forward_length'], 128)

    def test_tokenizer_metadata_carries_the_llama_cpp_gemma4_fields(self):
        metadata = {key: (kind, value) for key, kind, value in br.tokenizer_metadata(
            json_bytes(TOKENIZER), json_bytes(TOKENIZER_CONFIG), CONFIG)}
        for key, kind, value in [
                ('tokenizer.ggml.model', br.STRING, 'gemma4'),
                ('tokenizer.ggml.bos_token_id', br.UINT32, 2),
                ('tokenizer.ggml.eos_token_id', br.UINT32, 1),
                ('tokenizer.ggml.unknown_token_id', br.UINT32, 3),
                ('tokenizer.ggml.padding_token_id', br.UINT32, 0),
                ('tokenizer.ggml.add_bos_token', br.BOOL, True),
                ('tokenizer.ggml.add_space_prefix', br.BOOL, False),
                ('tokenizer.chat_template', br.STRING, TOKENIZER_CONFIG['chat_template'])]:
            self.assertEqual(metadata[key], (kind, value), key)
        self.assertNotIn('tokenizer.ggml.pre', metadata)
        self.assertEqual(metadata['tokenizer.ggml.tokens'][1],
                         (br.STRING, VOCAB + ['[PAD38]', '[PAD39]']))
        self.assertEqual(metadata['tokenizer.ggml.scores'][1], (br.FLOAT32, [-1000.0] * 40))
        # Control markup, then the two visible channel tokens, a byte token, normal pieces,
        # a non-special added token of the vocabulary, and padding.
        self.assertEqual(metadata['tokenizer.ggml.token_type'][1],
                         (br.INT32, [3] * 6 + [4, 4] + [6] + [1] * 28 + [1] + [5, 5]))
        self.assertEqual(metadata['tokenizer.ggml.merges'][1], (br.STRING, ['a b', '▁ a']))
        # Without tokenizer_config ids, text_config supplies them.
        fallback = {key: value for key, _, value in br.tokenizer_metadata(
            json_bytes(TOKENIZER), b'{}', CONFIG)}
        self.assertEqual((fallback['tokenizer.ggml.bos_token_id'], fallback['tokenizer.ggml.eos_token_id'],
                          fallback['tokenizer.ggml.padding_token_id']), (2, 1, 0))
        self.assertNotIn('tokenizer.ggml.unknown_token_id', fallback)
        self.assertIs(fallback['tokenizer.ggml.add_bos_token'], True)
        for tokenizer, message in [
                (dict(TOKENIZER, model=dict(TOKENIZER['model'], byte_fallback=False)), 'byte-fallback'),
                (dict(TOKENIZER, decoder={'type': 'ByteLevel'}), 'byte-fallback'),
                (dict(TOKENIZER, model=dict(TOKENIZER['model'], merges=[])), 'merges'),
                (dict(TOKENIZER, model=dict(TOKENIZER['model'], type='Unigram')), 'BPE')]:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                br.tokenizer_metadata(json_bytes(tokenizer), b'{}', CONFIG)

    def test_quantizer_arguments_avoid_a_forced_k_type_on_short_embedding_rows(self):
        self.assertEqual(br.quantizer_arguments(shape(), 'Q4_K_M'), ['--token-embedding-type', 'Q8_0'])
        wide = shape(text={'hidden_size': 256, 'hidden_size_per_layer_input': 64})
        self.assertEqual(br.quantizer_arguments(wide, 'Q4_K_M'), ['--token-embedding-type', 'Q6_K'])
        # A whole-block token row is not enough: the per-layer table needs whole rows too.
        mixed = shape(text={'hidden_size': 256, 'hidden_size_per_layer_input': 32})
        self.assertEqual(br.quantizer_arguments(mixed, 'Q4_K_M'), ['--token-embedding-type', 'Q8_0'])
        self.assertEqual(br.quantizer_arguments(shape(), 'Q8_0'), [])

    def test_adapter_targets_match_the_runtime_golden_vector(self):
        # crates/tack-runtime/src/adapter.rs pins the same shapes for its GEMMA4_CONFIG.
        runtime = config_with(text={
            'num_hidden_layers': 5, 'hidden_size': 64, 'num_attention_heads': 4,
            'num_key_value_heads': 2, 'head_dim': 16, 'global_head_dim': 32,
            'hidden_size_per_layer_input': 64, 'intermediate_size': 256, 'vocab_size': 64,
            'vocab_size_per_layer_input': 64, 'max_position_embeddings': 4096,
            'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention',
                            'sliding_attention', 'full_attention']})
        shapes = merge.expected_adapter_shapes(json_bytes(runtime), dict(ADAPTER))
        prefix = f'{TEXT}.layers'
        self.assertEqual({name: (base_shape, a, b) for name, (base_shape, a, b) in shapes.items()}, {
            f'{prefix}.0.self_attn.q_proj': ([64, 64], [2, 64], [64, 2]),
            f'{prefix}.0.self_attn.v_proj': ([32, 64], [2, 64], [32, 2]),
            f'{prefix}.1.self_attn.q_proj': ([64, 64], [2, 64], [64, 2]),
            f'{prefix}.1.self_attn.v_proj': ([32, 64], [2, 64], [32, 2]),
            f'{prefix}.2.self_attn.q_proj': ([128, 64], [2, 64], [128, 2]),
            f'{prefix}.2.self_attn.v_proj': ([64, 64], [2, 64], [64, 2]),
            f'{prefix}.3.self_attn.q_proj': ([64, 64], [2, 64], [64, 2]),
            f'{prefix}.4.self_attn.q_proj': ([128, 64], [2, 64], [128, 2])})
        self.assertEqual(list(merge.expected_adapter_shapes(json_bytes(CONFIG), dict(ADAPTER))),
                         list(ADAPTER_TARGETS))
        narrow = config_with(text={'head_dim': 2, 'global_head_dim': 8})
        with self.assertRaisesRegex(ValueError, 'rank exceeds'):
            merge.expected_adapter_shapes(json_bytes(narrow), dict(ADAPTER, rank=3))
        with self.assertRaisesRegex(ValueError, 'layer_types'):
            merge.expected_adapter_shapes(json_bytes(config_with(text={'layer_types': None})), dict(ADAPTER))


class Gemma4ReleaseTests(unittest.TestCase):
    def assert_release(self, item, release, digest, quantization, name='release'):
        output = item.root / name
        raw = (output / 'release.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertEqual(raw, merge.canonical_json(release))
        self.assertIs(release['quality_accepted'], False)
        weights = (output / 'model.gguf').read_bytes()
        self.assertEqual(release['weights'], {'size': len(weights),
                                              'sha256': hashlib.sha256(weights).hexdigest()})
        self.assertEqual(sorted(path.name for path in output.iterdir()),
                         sorted(base.METADATA_FILES + ['model.gguf', 'release.json']))
        header, tensors = read_gguf(output / 'model.gguf')
        br.validate_release_gguf(header, len(weights), shape(), quantization)
        return header, tensors

    def test_base_directory_builds_a_text_only_f32_and_q8_gguf(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            release, digest = item.build(item.base, keep_f32=True)
            header, tensors = self.assert_release(item, release, digest, 'Q8_0')
            self.assertIsNone(release['adapter'])
            self.assertEqual([call['argv'] for call in item.quantizer_calls()],
                             [['model-f32.gguf', 'model.gguf', 'Q8_0']])
            self.assertEqual(header['metadata']['general.architecture'], (br.STRING, 'gemma4'))
            self.assertEqual(header['metadata']['general.file_type'], (br.UINT32, 7))
            self.assertEqual(tensors['per_layer_model_proj.weight'][1], br.GGML_F32)
            self.assertEqual({entry[1] for name, entry in tensors.items()
                              if len(entry[0]) == 2 and name != 'per_layer_model_proj.weight'},
                             {br.GGML_Q8_0})

            header, tensors = read_gguf(item.root / 'release.f32.gguf')
            metadata = header['metadata']
            self.assertEqual(list(metadata)[:len(GEMMA4_KEYS)], GEMMA4_KEYS)
            self.assertFalse([key for key in metadata if key.startswith(('qwen3.', 'llama.'))])
            self.assertEqual(metadata['tokenizer.ggml.model'], (br.STRING, 'gemma4'))
            self.assertEqual(metadata['tokenizer.ggml.add_bos_token'], (br.BOOL, True))
            # Text tensors in streaming order, then rope_freqs; no tower, no shared K/V.
            self.assertEqual(list(tensors), [GGUF_NAMES[name] for name in sorted(SHAPES)
                                             if name in GGUF_NAMES] + ['rope_freqs.weight'])
            for name, target in GGUF_NAMES.items():
                dims, kind, data = tensors[target]
                self.assertEqual((dims, kind), (TEXT_SHAPES[name], br.GGML_F32), name)
                self.assertEqual(data, source_f32(name), name)
            dims, kind, data = tensors['rope_freqs.weight']
            self.assertEqual((dims, kind), ([16], br.GGML_F32))
            self.assertEqual(data, struct.pack('<16f', *ROPE_FREQS))
            self.assertEqual(f32_values(data)[3:5], [1.0, struct.unpack('<f', struct.pack('<f', 1e30))[0]])

    def test_shared_keys_and_values_are_optional_in_the_checkpoint(self):
        outputs = []
        for shapes in (SHAPES, {name: dims for name, dims in SHAPES.items() if name not in SHARED_KV}):
            with tempfile.TemporaryDirectory() as root:
                item = fixture(root, shapes=shapes)
                item.build(item.base, keep_f32=True)
                outputs.append((item.root / 'release.f32.gguf').read_bytes())
        self.assertEqual(outputs[0], outputs[1])

    def test_export_and_merged_sources_agree_and_bind_merge_lineage(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            _, merged_digest = item.merge()
            export_release, digest = item.build(keep_f32=True)
            self.assert_release(item, export_release, digest, 'Q8_0')
            training = (item.export / 'training.json').read_bytes()
            self.assertEqual(export_release['adapter'], {
                'config': ADAPTER, 'size': len(item.adapter),
                'sha256': hashlib.sha256(item.adapter).hexdigest(),
                'training_manifest_sha256': hashlib.sha256(training).hexdigest(),
                'merged_manifest_sha256': merged_digest})
            merged_release, _ = item.build(item.root / 'merged', 'from-merged', keep_f32=True)
            self.assertEqual(merged_release['adapter'], export_release['adapter'])
            self.assertEqual((item.root / 'release.f32.gguf').read_bytes(),
                             (item.root / 'from-merged.f32.gguf').read_bytes())
            merged = merge.parse_safetensors((item.root / 'merged' / 'model.safetensors').read_bytes())
            record = json.loads((item.root / 'merged' / 'merged.json').read_bytes())
            self.assertEqual(record['merged_tensors'], sorted(f'{name}.weight' for name in ADAPTER_TARGETS))
            _, tensors = read_gguf(item.root / 'release.f32.gguf')
            for name, target in GGUF_NAMES.items():
                self.assertEqual(tensors[target][2], bytes(merged[name][2]), name)
                changed = name[:-len('.weight')] in ADAPTER_TARGETS
                self.assertEqual(tensors[target][2] != source_f32(name), changed, name)
            # The unused shared value projection keeps its base weights.
            shared_v = f'{TEXT}.layers.2.self_attn.v_proj.weight'
            self.assertEqual(bytes(merged[shared_v][2]), source_f32(shared_v))

    def test_sharded_checkpoint_builds_the_same_tensors(self):
        with tempfile.TemporaryDirectory() as root:
            single = fixture(root)
            single.build(single.base, keep_f32=True)
            expected_header, expected = read_gguf(single.root / 'release.f32.gguf')
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root, sharded=True)
            release, digest = item.build(keep_f32=True)
            self.assert_release(item, release, digest, 'Q8_0')
            _, merged_digest = item.merge()
            self.assertEqual(release['adapter']['merged_manifest_sha256'], merged_digest)
            item.build(item.base, 'from-base', keep_f32=True)
            header, tensors = read_gguf(item.root / 'from-base.f32.gguf')
            # Tensors stream shard by shard, so only the order differs.
            self.assertEqual(tensors, expected)
            self.assertEqual(header['metadata'], expected_header['metadata'])
            self.assertEqual(list(tensors)[-1], 'rope_freqs.weight')

    def test_q4_k_m_keeps_the_ple_projection_f32_and_takes_fallbacks_on_short_rows(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            release, digest = item.build(item.base, quantization='Q4_K_M')
            _, tensors = self.assert_release(item, release, digest, 'Q4_K_M')
            self.assertEqual([call['argv'] for call in item.quantizer_calls()],
                             [['--token-embedding-type', 'Q8_0', 'model-f32.gguf', 'model.gguf', 'Q4_K_M']])
            self.assertEqual(tensors['token_embd.weight'][1], br.GGML_Q8_0)
            self.assertEqual(tensors['per_layer_token_embd.weight'][1], br.GGML_Q8_0)
            self.assertEqual(tensors['per_layer_model_proj.weight'][1], br.GGML_F32)
            self.assertEqual(tensors['blk.0.attn_q.weight'][1], br.GGML_Q5_0)
            self.assertEqual(tensors['blk.0.ffn_down.weight'][1], br.GGML_Q5_0)
            self.assertEqual(tensors['blk.2.ffn_down.weight'][1], br.GGML_Q4_K)
            self.assertEqual(tensors['rope_freqs.weight'][1], br.GGML_F32)
            self.assertEqual(tensors['blk.3.layer_output_scale.weight'][1], br.GGML_F32)
            before = sorted(path.name for path in item.root.iterdir())
            for mode in ('no-fallback', 'quantize-ple-proj'):
                with self.subTest(mode), self.assertRaisesRegex(ValueError, 'dtype differs'):
                    item.build(item.base, 'other', 'Q4_K_M', mode=mode)
                self.assertEqual(sorted(path.name for path in item.root.iterdir()), before)

    def test_release_validation_mirrors_the_runtime_checks(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            item.build(item.base, quantization='Q4_K_M')
            raw = (item.root / 'release' / 'model.gguf').read_bytes()

        def parsed():
            return br.read_gguf_header(io.BytesIO(raw).read)

        br.validate_release_gguf(parsed(), len(raw), shape(), 'Q4_K_M')

        def tensor(header, name):
            return next(entry for entry in header['tensors'] if entry['name'] == name)

        def retype(name, kind):
            return lambda header: tensor(header, name).update(type=kind)

        def meta(key, kind, value):
            return lambda header: header['metadata'].update({key: (kind, value)})

        def drop(key):
            return lambda header: header['metadata'].pop(key)

        cases = [
            (meta('general.architecture', br.STRING, 'gemma3'), 'architecture must be gemma4'),
            (meta('general.file_type', br.UINT32, 7), 'file type'),
            (meta('gemma4.block_count', br.UINT64, 4), 'gemma4.block_count'),
            (meta('gemma4.attention.key_length', br.UINT32, 16), 'gemma4.attention.key_length '),
            (meta('gemma4.attention.key_length_swa', br.UINT32, 32), 'key_length_swa'),
            (meta('gemma4.rope.dimension_count', br.UINT32, 8), 'gemma4.rope.dimension_count '),
            (meta('gemma4.attention.sliding_window', br.UINT32, 16), 'sliding_window '),
            (meta('gemma4.attention.shared_kv_layers', br.UINT32, 0), 'shared_kv_layers'),
            (meta('gemma4.embedding_length_per_layer_input', br.UINT32, 64), 'per_layer_input'),
            (meta('gemma4.feed_forward_length', br.UINT32, 128), 'feed_forward_length'),
            (meta('gemma4.feed_forward_length', br.ARRAY, (br.INT32, [128] * 4)), 'feed_forward_length'),
            (meta('gemma4.attention.sliding_window_pattern', br.ARRAY, (br.BOOL, [True] * 4)),
             'sliding_window_pattern'),
            (meta('gemma4.attention.sliding_window_pattern', br.ARRAY, (br.INT32, [1, 0, 1, 0])),
             'sliding_window_pattern'),
            (meta('gemma4.rope.freq_base', br.FLOAT32, 10000.0), 'gemma4.rope.freq_base '),
            (meta('gemma4.rope.freq_base_swa', br.FLOAT32, 1e6), 'freq_base_swa'),
            (meta('gemma4.final_logit_softcapping', br.FLOAT32, 50.0), 'softcapping'),
            (meta('gemma4.vocab_size', br.UINT32, 41), 'gemma4.vocab_size'),
            (meta('gemma4.expert_count', br.UINT32, 2), 'gemma4.expert_count'),
            (meta('gemma4.rope.scaling.type', br.STRING, 'yarn'), 'rope.scaling'),
            (drop('gemma4.attention.layer_norm_rms_epsilon'), 'layer_norm_rms_epsilon'),
            (drop('gemma4.attention.sliding_window_pattern'), 'sliding_window_pattern'),
            (drop('tokenizer.ggml.merges'), 'tokenizer metadata'),
            (drop('tokenizer.ggml.scores'), 'tokenizer metadata'),
            (meta('tokenizer.ggml.model', br.STRING, 'gpt2'), 'tokenizer metadata'),
            (lambda h: h['tensors'].append({'name': 'blk.2.attn_k.weight', 'dims': [32, 16],
                                            'type': br.GGML_Q5_0, 'offset': 0}), 'differ from the Gemma4 layout'),
            (lambda h: h['tensors'].remove(tensor(h, 'rope_freqs.weight')), 'differ from the Gemma4 layout'),
            (lambda h: tensor(h, 'blk.2.ffn_up.weight').update(dims=[32, 128]), 'shape differs'),
            (lambda h: tensor(h, 'rope_freqs.weight').update(dims=[8]), 'shape differs'),
            (retype('per_layer_model_proj.weight', br.GGML_Q5_0), 'dtype differs'),
            (retype('blk.0.attn_q.weight', br.GGML_Q4_K), 'dtype differs'),
            (retype('blk.2.ffn_down.weight', br.GGML_Q5_0), 'dtype differs'),
            (retype('blk.0.layer_output_scale.weight', br.GGML_F16), 'dtype differs'),
            (lambda h: [tensor(h, f'blk.{layer}.ffn_down.weight').update(type=br.GGML_Q6_K)
                        for layer in (2, 3)], 'primary'),
        ]
        for edit, message in cases:
            header = parsed()
            edit(header)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                br.validate_release_gguf(header, len(raw), shape(), 'Q4_K_M')
        with self.assertRaisesRegex(ValueError, 'outside the file'):
            br.validate_release_gguf(parsed(), len(raw) - 64, shape(), 'Q4_K_M')
        header = parsed()
        header['metadata'].update({'gemma4.vocab_size': (br.UINT32, 40),
                                   'gemma4.expert_count': (br.UINT32, 0),
                                   'gemma4.feed_forward_length': (br.ARRAY, (br.UINT32, [128, 128, 256, 256]))})
        br.validate_release_gguf(header, len(raw), shape(), 'Q4_K_M')
        with self.assertRaisesRegex(ValueError, 'architecture must be qwen3'):
            br.validate_release_gguf(parsed(), len(raw), base.shape(), 'Q4_K_M')

    def test_invalid_gemma4_sources_fail_before_any_output_exists(self):
        wrong_shared = dict(SHAPES, **{f'{TEXT}.layers.3.self_attn.k_proj.weight': [16, 32]})
        cases = [
            (dict(model_type='qwen3'), 'differs from the pinned base'),
            (dict(config=config_with(text={'attention_k_eq_v': True})), 'attention_k_eq_v'),
            (dict(shapes=wrong_shared), 'shape differs'),
            (dict(shapes=dict(SHAPES, **{'lm_head.weight': [40, 32]})), 'unsupported Gemma4 tensor'),
            (dict(shapes=dict(SHAPES, **{f'{TEXT}.layers.0.self_attn.q_proj.bias': [32]})),
             'unsupported Gemma4 tensor'),
            (dict(shapes={name: dims for name, dims in SHAPES.items() if 'o_proj' not in name}),
             'differ from the Gemma4 layout'),
            (dict(shapes=dict(SHAPES, **{f'{TEXT}.layers.2.mlp.down_proj.weight': [32, 128]})),
             'shape differs'),
            (dict(tokenizer=base.TOKENIZER), 'byte-fallback'),
        ]
        for changes, message in cases:
            with self.subTest(message), tempfile.TemporaryDirectory() as root:
                item = fixture(root, **changes)
                with self.assertRaisesRegex(ValueError, message):
                    item.build(item.base)
                self.assertFalse((item.root / 'release').exists())
                self.assertFalse(item.log.exists())


if __name__ == '__main__':
    unittest.main()

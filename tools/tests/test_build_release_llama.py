import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_release as br
import merge_adapter as merge
import test_build_release as base
from test_build_release import (ADAPTER, LAYER, TOKENIZER, f32_values, json_bytes, read_gguf,
                                tensor_data)


# A tied Llama configuration without head_dim, as SmolLM2 ships it. One 256-value row
# (mlp.down_proj) keeps a K type in a Q4_K_M file; every other row is shorter.
CONFIG = {
    'model_type': 'llama', 'architectures': ['LlamaForCausalLM'], 'num_hidden_layers': 1,
    'hidden_size': 32, 'intermediate_size': 256, 'num_attention_heads': 2,
    'num_key_value_heads': 1, 'max_position_embeddings': 128, 'vocab_size': 40,
    'tie_word_embeddings': True, 'rope_theta': 100000, 'rms_norm_eps': 1e-05,
    'rope_scaling': None, 'attention_bias': False, 'mlp_bias': False, 'hidden_act': 'silu',
    'bos_token_id': 30, 'eos_token_id': 31, 'pad_token_id': 31,
}
SMOLLM_PRE_TOKENIZER = {'type': 'Sequence', 'pretokenizers': [
    {'type': 'Digits', 'individual_digits': True},
    {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}]}
LLAMA_TOKENIZER = dict(TOKENIZER, normalizer=None, pre_tokenizer=SMOLLM_PRE_TOKENIZER)
TOKENIZER_CONFIG = {
    'add_prefix_space': False, 'bos_token': '<|endoftext|>', 'eos_token': '<|im_end|>',
    'pad_token': '<|im_end|>', 'unk_token': '<|endoftext|>',
    'chat_template': '{% for m in messages %}{{ m.content }}{% endfor %}',
}
SHAPES = {
    'model.embed_tokens.weight': [40, 32], 'model.norm.weight': [32],
    f'{LAYER}.input_layernorm.weight': [32], f'{LAYER}.post_attention_layernorm.weight': [32],
    f'{LAYER}.self_attn.q_proj.weight': [32, 32], f'{LAYER}.self_attn.k_proj.weight': [16, 32],
    f'{LAYER}.self_attn.v_proj.weight': [16, 32], f'{LAYER}.self_attn.o_proj.weight': [32, 32],
    f'{LAYER}.mlp.gate_proj.weight': [256, 32], f'{LAYER}.mlp.up_proj.weight': [256, 32],
    f'{LAYER}.mlp.down_proj.weight': [32, 256],
}
GGUF_NAMES = {name: target for name, target in base.GGUF_NAMES.items() if name in SHAPES}
HEAD_DIM = 16
LLAMA_KEYS = [
    'general.architecture', 'general.name', 'general.file_type', 'general.alignment',
    'llama.vocab_size', 'llama.block_count', 'llama.context_length', 'llama.embedding_length',
    'llama.feed_forward_length', 'llama.attention.head_count', 'llama.attention.head_count_kv',
    'llama.rope.dimension_count', 'llama.rope.freq_base', 'llama.attention.layer_norm_rms_epsilon',
]
# Opt-in: the path of a real llama-quantize executable.
REAL_QUANTIZER = os.environ.get('TACK_LLAMA_QUANTIZE')


def fixture(root, **changes):
    options = dict(config=CONFIG, shapes=SHAPES, tokenizer=LLAMA_TOKENIZER,
                   tokenizer_config=TOKENIZER_CONFIG, model_type='llama')
    options.update(changes)
    return base.Fixture(root, **options)


def shape(**changes):
    return br.config_shape(json_bytes(dict(CONFIG, **changes)))


def interleaved(rows, heads):
    """Independent statement of the llama.cpp row order: (head, half, pair) -> (head, pair, half)."""
    half = HEAD_DIM // 2
    return [rows[head * HEAD_DIM + part * half + pair]
            for head in range(heads) for pair in range(half) for part in (0, 1)]


def row_list(raw, columns):
    values = f32_values(raw)
    return [values[start:start + columns] for start in range(0, len(values), columns)]


class LlamaLayoutTests(unittest.TestCase):
    def test_config_derives_head_dim_and_fails_closed(self):
        llama = shape()
        self.assertEqual((llama['family'], llama['head_dim'], llama['tied']), ('llama', 16, True))
        self.assertEqual(shape(head_dim=16)['head_dim'], 16)
        for changes, message in [
                ({'head_dim': 8}, 'Llama configuration head_dim'),
                ({'head_dim': True}, 'Llama configuration head_dim'),
                ({'num_attention_heads': 3}, 'Llama configuration hidden_size'),
                ({'num_attention_heads': 32, 'num_key_value_heads': 32}, 'Llama configuration hidden_size'),
                ({'num_attention_heads': 4, 'num_key_value_heads': 3}, 'num_key_value_heads'),
                ({'attention_bias': True}, 'attention_bias'),
                ({'mlp_bias': True}, 'mlp_bias'),
                ({'hidden_act': 'gelu'}, 'hidden_act'),
                ({'rope_scaling': {'rope_type': 'yarn'}}, 'RoPE scaling'),
                ({'tie_word_embeddings': None}, 'Llama configuration tie_word_embeddings'),
                ({'num_hidden_layers': 0}, 'Llama configuration num_hidden_layers'),
                ({'rope_theta': 0}, 'Llama configuration rope_theta'),
                ({'model_type': 'gpt2'}, 'Qwen3, Llama, or Gemma4'),
                ({'model_type': ['llama']}, 'Qwen3, Llama, or Gemma4')]:
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                shape(**changes)
        with self.assertRaisesRegex(ValueError, 'invalid release config.json'):
            br.config_shape(b'{')

    def test_tensor_layout_has_no_head_norms(self):
        llama = shape()
        expected = br.expected_tensors(llama)
        self.assertEqual(set(expected), set(GGUF_NAMES.values()))
        self.assertEqual({name: expected[target] for name, target in GGUF_NAMES.items()}, SHAPES)
        self.assertFalse([name for name in expected if name.endswith(('_q_norm.weight', '_k_norm.weight'))])
        self.assertEqual(len(br.expected_tensors(shape(num_hidden_layers=3))), 2 + 9 * 3)
        untied = shape(tie_word_embeddings=False)
        self.assertEqual(br.expected_tensors(untied)['output.weight'], [40, 32])
        self.assertEqual(br.gguf_tensor_name('lm_head.weight', untied), 'output.weight')
        self.assertIsNone(br.gguf_tensor_name('lm_head.weight', llama))
        for name, target in GGUF_NAMES.items():
            self.assertEqual(br.gguf_tensor_name(name, llama), target)
        for name in (f'{LAYER}.self_attn.q_norm.weight', f'{LAYER}.self_attn.k_norm.weight',
                     f'{LAYER}.self_attn.q_proj.bias', 'model.layers.1.mlp.up_proj.weight'):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'unsupported Llama tensor'):
                br.gguf_tensor_name(name, llama)

    def test_model_metadata_uses_llama_keys_only(self):
        metadata = br.model_metadata(shape(), 'fixture')
        self.assertEqual([key for key, _, _ in metadata], LLAMA_KEYS)
        values = {key: (kind, value) for key, kind, value in metadata}
        for key, kind, value in [
                ('general.architecture', br.STRING, 'llama'), ('general.file_type', br.UINT32, 0),
                ('general.alignment', br.UINT32, 32), ('llama.vocab_size', br.UINT32, 40),
                ('llama.block_count', br.UINT32, 1), ('llama.context_length', br.UINT32, 128),
                ('llama.embedding_length', br.UINT32, 32),
                ('llama.feed_forward_length', br.UINT32, 256),
                ('llama.attention.head_count', br.UINT32, 2),
                ('llama.attention.head_count_kv', br.UINT32, 1),
                ('llama.rope.dimension_count', br.UINT32, 16),
                ('llama.rope.freq_base', br.FLOAT32, 100000.0),
                ('llama.attention.layer_norm_rms_epsilon', br.FLOAT32, 1e-05)]:
            self.assertEqual(values[key], (kind, value), key)

    def test_tokenizer_metadata_carries_the_llama_cpp_fields(self):
        metadata = {key: (kind, value) for key, kind, value in br.tokenizer_metadata(
            json_bytes(LLAMA_TOKENIZER), json_bytes(TOKENIZER_CONFIG), CONFIG)}
        for key, kind, value in [
                ('tokenizer.ggml.model', br.STRING, 'gpt2'), ('tokenizer.ggml.pre', br.STRING, 'smollm'),
                ('tokenizer.ggml.bos_token_id', br.UINT32, 30),
                ('tokenizer.ggml.eos_token_id', br.UINT32, 31),
                ('tokenizer.ggml.unknown_token_id', br.UINT32, 30),
                ('tokenizer.ggml.padding_token_id', br.UINT32, 31),
                ('tokenizer.ggml.add_bos_token', br.BOOL, False),
                ('tokenizer.chat_template', br.STRING, TOKENIZER_CONFIG['chat_template'])]:
            self.assertEqual(metadata[key], (kind, value), key)
        self.assertEqual(len(metadata['tokenizer.ggml.tokens'][1][1]), 40)
        self.assertEqual(len(metadata['tokenizer.ggml.token_type'][1][1]), 40)
        self.assertEqual(metadata['tokenizer.ggml.merges'][1], (br.STRING, ['a b', 'b c', 'ab c', 'Ġ a']))
        without_unknown = dict(TOKENIZER_CONFIG)
        del without_unknown['unk_token']
        self.assertNotIn('tokenizer.ggml.unknown_token_id', {key for key, _, _ in br.tokenizer_metadata(
            json_bytes(LLAMA_TOKENIZER), json_bytes(without_unknown), CONFIG)})
        # A pre-tokenizer without a verified llama.cpp name is refused.
        for tokenizer, message in [
                (TOKENIZER, 'pre-tokenizer'),
                (dict(LLAMA_TOKENIZER, pre_tokenizer={'type': 'ByteLevel', 'add_prefix_space': False,
                                                      'trim_offsets': True, 'use_regex': True}), 'pre-tokenizer'),
                (dict(LLAMA_TOKENIZER, normalizer={'type': 'NFC'}), 'pre-tokenizer'),
                (LLAMA_TOKENIZER, None)]:
            if message is None:
                br.tokenizer_metadata(json_bytes(tokenizer), b'{}', CONFIG)
                continue
            with self.subTest(tokenizer.get('pre_tokenizer')), self.assertRaisesRegex(ValueError, message):
                br.tokenizer_metadata(json_bytes(tokenizer), b'{}', CONFIG)
        with self.assertRaisesRegex(ValueError, 'unk_token'):
            br.tokenizer_metadata(json_bytes(LLAMA_TOKENIZER), b'{"unk_token":"<missing>"}', CONFIG)

    def test_rope_rows_take_the_llama_cpp_order(self):
        # Two heads of four rows and one column: halves (0,1 | 2,3) become pairs (0,2 | 1,3).
        raw = struct.pack('<8f', *range(8))
        self.assertEqual(f32_values(br.interleave_rope_rows(raw, 2, 4, 1)), [0, 2, 1, 3, 4, 6, 5, 7])
        wide = struct.pack('<8f', *range(8))
        self.assertEqual(f32_values(br.interleave_rope_rows(wide, 1, 4, 2)), [0, 1, 4, 5, 2, 3, 6, 7])
        for arguments in [(raw, 2, 4, 2), (raw, 3, 4, 1), (struct.pack('<6f', *range(6)), 2, 3, 1)]:
            with self.subTest(arguments[1:]), self.assertRaisesRegex(ValueError, 'head layout'):
                br.interleave_rope_rows(*arguments)
        llama, qwen = shape(), base.shape()
        data = tensor_data('q', [32, 32])
        data = merge.to_f32('BF16', data)
        self.assertEqual(row_list(br.gguf_tensor_data('blk.0.attn_q.weight', data, llama), 32),
                         interleaved(row_list(data, 32), 2))
        self.assertEqual(row_list(br.gguf_tensor_data('blk.0.attn_k.weight', data[:len(data) // 2], llama), 32),
                         interleaved(row_list(data[:len(data) // 2], 32), 1))
        for target in ('blk.0.attn_v.weight', 'blk.0.attn_output.weight', 'token_embd.weight'):
            self.assertIs(br.gguf_tensor_data(target, data, llama), data)
        for target in ('blk.0.attn_q.weight', 'blk.0.attn_k.weight'):
            self.assertIs(br.gguf_tensor_data(target, data, qwen), data)

    def test_quantizer_arguments_avoid_a_forced_k_type_on_short_rows(self):
        self.assertEqual(br.quantizer_arguments(shape(), 'Q4_K_M'), ['--token-embedding-type', 'Q8_0'])
        self.assertEqual(br.quantizer_arguments(shape(hidden_size=256), 'Q4_K_M'),
                         ['--token-embedding-type', 'Q6_K'])
        self.assertEqual(br.quantizer_arguments(shape(), 'Q8_0'), [])
        # Qwen3 keeps its arguments whatever its hidden size.
        self.assertEqual(br.quantizer_arguments(base.shape(), 'Q4_K_M'), ['--token-embedding-type', 'Q6_K'])
        self.assertEqual(br.quantizer_arguments(base.shape(), 'Q8_0'), [])


class LlamaReleaseTests(unittest.TestCase):
    def assert_release(self, item, release, digest, quantization, name='release'):
        output = item.root / name
        raw = (output / 'release.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertEqual(raw, merge.canonical_json(release))
        self.assertEqual(release['format'], 'tack-release-v1')
        self.assertIs(release['quality_accepted'], False)
        self.assertEqual(release['base_model'], 'fixture')
        weights = (output / 'model.gguf').read_bytes()
        self.assertEqual(release['weights'], {'size': len(weights),
                                              'sha256': hashlib.sha256(weights).hexdigest()})
        self.assertEqual(sorted(path.name for path in output.iterdir()),
                         sorted(base.METADATA_FILES + ['model.gguf', 'release.json']))
        header, tensors = read_gguf(output / 'model.gguf')
        br.validate_release_gguf(header, len(weights), shape(), quantization)
        return header, tensors

    def test_base_directory_builds_dual_compatible_f32_and_q8_gguf(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            release, digest = item.build(item.base, keep_f32=True)
            header, tensors = self.assert_release(item, release, digest, 'Q8_0')
            self.assertIsNone(release['adapter'])
            self.assertEqual(release['quantization_format'], 'gguf-q8_0-v1')
            self.assertEqual([call['argv'] for call in item.quantizer_calls()],
                             [['model-f32.gguf', 'model.gguf', 'Q8_0']])
            self.assertEqual(header['metadata']['general.architecture'], (br.STRING, 'llama'))
            self.assertEqual(header['metadata']['general.file_type'], (br.UINT32, 7))
            self.assertEqual({item[1] for item in tensors.values() if len(item[0]) == 2}, {br.GGML_Q8_0})

            header, tensors = read_gguf(item.root / 'release.f32.gguf')
            metadata = header['metadata']
            self.assertEqual(list(metadata)[:len(LLAMA_KEYS)], LLAMA_KEYS)
            self.assertFalse([key for key in metadata if key.startswith('qwen3.')])
            self.assertNotIn('general.dtype', metadata)
            self.assertEqual(metadata['general.name'], (br.STRING, 'fixture'))
            self.assertEqual(metadata['tokenizer.ggml.pre'], (br.STRING, 'smollm'))
            self.assertEqual(metadata['tokenizer.ggml.unknown_token_id'], (br.UINT32, 30))
            self.assertEqual(list(tensors), [GGUF_NAMES[name] for name in sorted(SHAPES)])
            self.assertFalse([name for name in tensors if name.endswith(('_q_norm.weight', '_k_norm.weight'))])
            for name, target in GGUF_NAMES.items():
                dims, kind, data = tensors[target]
                self.assertEqual((dims, kind), (SHAPES[name], br.GGML_F32), name)
                source = merge.to_f32('BF16', tensor_data(name, SHAPES[name]))
                if name.endswith(('q_proj.weight', 'k_proj.weight')):
                    heads = 2 if 'q_proj' in name else 1
                    self.assertEqual(row_list(data, 32), interleaved(row_list(source, 32), heads), name)
                    self.assertNotEqual(data, source)
                else:
                    self.assertEqual(data, source, name)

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
                # Golden cross-check: the streamed build and merge_adapter.py agree.
                'merged_manifest_sha256': merged_digest})
            merged_release, _ = item.build(item.root / 'merged', 'from-merged', keep_f32=True)
            self.assertEqual(merged_release['adapter'], export_release['adapter'])
            self.assertEqual((item.root / 'release.f32.gguf').read_bytes(),
                             (item.root / 'from-merged.f32.gguf').read_bytes())
            # The merged checkpoint keeps the Hugging Face row order; only the GGUF reorders.
            merged = merge.parse_safetensors((item.root / 'merged' / 'model.safetensors').read_bytes())
            _, tensors = read_gguf(item.root / 'release.f32.gguf')
            for name, target in GGUF_NAMES.items():
                source = bytes(merged[name][2])
                if name.endswith(('q_proj.weight', 'k_proj.weight')):
                    heads = 2 if 'q_proj' in name else 1
                    self.assertEqual(row_list(tensors[target][2], 32),
                                     interleaved(row_list(source, 32), heads), name)
                else:
                    self.assertEqual(tensors[target][2], source, name)
            base_q = merge.to_f32('BF16', tensor_data(f'{LAYER}.self_attn.q_proj.weight', [32, 32]))
            self.assertNotEqual(bytes(merged[f'{LAYER}.self_attn.q_proj.weight'][2]), base_q)
            self.assertEqual(export_release['adapter']['merged_manifest_sha256'],
                             hashlib.sha256((item.root / 'merged' / 'merged.json').read_bytes()).hexdigest())

    def test_sharded_and_untied_llama_checkpoints_build(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root, sharded=True)
            release, digest = item.build(keep_f32=True)
            self.assert_release(item, release, digest, 'Q8_0')
            _, merged_digest = item.merge()
            self.assertEqual(release['adapter']['merged_manifest_sha256'], merged_digest)
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root, tied=False, lm_head=True)
            item.build(keep_f32=True)
            _, tensors = read_gguf(item.root / 'release.f32.gguf')
            self.assertEqual(tensors['output.weight'][2],
                             merge.to_f32('BF16', tensor_data('lm_head.weight', [40, 32])))
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root, tied=True, lm_head=True)
            item.build(keep_f32=True)
            self.assertNotIn('output.weight', read_gguf(item.root / 'release.f32.gguf')[1])
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root, tied=False)
            with self.assertRaisesRegex(ValueError, 'differ from the Llama layout'):
                item.build()
            self.assertFalse((item.root / 'release').exists())

    def test_q4_k_m_takes_fallback_types_only_on_short_rows(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            release, digest = item.build(item.base, quantization='Q4_K_M')
            _, tensors = self.assert_release(item, release, digest, 'Q4_K_M')
            self.assertEqual([call['argv'] for call in item.quantizer_calls()],
                             [['--token-embedding-type', 'Q8_0', 'model-f32.gguf', 'model.gguf', 'Q4_K_M']])
            self.assertEqual(tensors['token_embd.weight'][1], br.GGML_Q8_0)
            self.assertEqual(tensors['blk.0.attn_q.weight'][1], br.GGML_Q5_0)
            self.assertEqual(tensors['blk.0.ffn_gate.weight'][1], br.GGML_Q5_0)
            self.assertEqual(tensors['blk.0.ffn_down.weight'][1], br.GGML_Q4_K)
            self.assertEqual(tensors['output_norm.weight'][1], br.GGML_F32)
            # A K type on a 32-value row is not what llama-quantize writes.
            before = sorted(path.name for path in item.root.iterdir())
            with self.assertRaisesRegex(ValueError, 'dtype differs'):
                item.build(item.base, 'other', 'Q4_K_M', mode='no-fallback')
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

        cases = [
            (lambda h: h['metadata'].update({'general.architecture': (br.STRING, 'qwen3')}), 'architecture must be llama'),
            (lambda h: h['metadata'].update({'general.file_type': (br.UINT32, 7)}), 'file type'),
            (lambda h: h['metadata'].pop('llama.rope.dimension_count'), 'llama.rope.dimension_count'),
            (lambda h: h['metadata'].update({'llama.rope.dimension_count': (br.UINT32, 32)}), 'llama.rope.dimension_count'),
            (lambda h: h['metadata'].update({'llama.vocab_size': (br.UINT32, 41)}), 'llama.vocab_size'),
            (lambda h: h['metadata'].update({'llama.block_count': (br.UINT64, 1)}), 'llama.block_count'),
            (lambda h: h['metadata'].update({'llama.context_length': (br.UINT32, 4096)}), 'llama.context_length'),
            (lambda h: h['metadata'].update({'llama.attention.key_length': (br.UINT32, 32)}), 'llama.attention.key_length'),
            (lambda h: h['metadata'].update({'llama.expert_count': (br.UINT32, 2)}), 'llama.expert_count'),
            (lambda h: h['metadata'].update({'llama.rope.freq_base': (br.FLOAT32, 10000.0)}), 'llama.rope.freq_base'),
            (lambda h: h['metadata'].pop('llama.attention.layer_norm_rms_epsilon'), 'layer_norm_rms_epsilon'),
            (lambda h: h['metadata'].pop('tokenizer.ggml.tokens'), 'tokenizer metadata'),
            (lambda h: h['tensors'].append({'name': 'blk.0.attn_q_norm.weight', 'dims': [16],
                                            'type': br.GGML_F32, 'offset': 0}), 'differ from the Llama layout'),
            (lambda h: h['tensors'].pop(), 'differ from the Llama layout'),
            (lambda h: tensor(h, 'blk.0.attn_k.weight').update(dims=[32, 32]), 'shape differs'),
            (retype('blk.0.attn_q.weight', br.GGML_Q4_K), 'dtype differs'),
            (retype('blk.0.attn_q.weight', br.GGML_F16), 'dtype differs'),
            (retype('blk.0.ffn_down.weight', br.GGML_Q5_0), 'dtype differs'),
            (retype('blk.0.ffn_down.weight', br.GGML_Q6_K), 'primary'),
            (retype('output_norm.weight', br.GGML_F16), 'dtype differs'),
        ]
        for edit, message in cases:
            header = parsed()
            edit(header)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                br.validate_release_gguf(header, len(raw), shape(), 'Q4_K_M')
        with self.assertRaisesRegex(ValueError, 'outside the file'):
            br.validate_release_gguf(parsed(), len(raw) - 64, shape(), 'Q4_K_M')
        # Correct optional keys pass. A Qwen3 configuration never accepts a Llama file.
        header = parsed()
        header['metadata'].update({'llama.attention.key_length': (br.UINT32, 16),
                                   'llama.attention.value_length': (br.UINT32, 16),
                                   'llama.expert_count': (br.UINT32, 0)})
        br.validate_release_gguf(header, len(raw), shape(), 'Q4_K_M')
        with self.assertRaisesRegex(ValueError, 'architecture must be qwen3'):
            br.validate_release_gguf(parsed(), len(raw), base.shape(), 'Q4_K_M')

    def test_invalid_llama_sources_fail_before_any_output_exists(self):
        cases = [
            (dict(model_type='qwen3'), 'differs from the pinned base'),
            (dict(config_changes={'attention_bias': True}), 'attention_bias'),
            (dict(config_changes={'head_dim': 8}), 'head_dim'),
            (dict(tokenizer=TOKENIZER), 'pre-tokenizer'),
            (dict(shapes=dict(SHAPES, **{f'{LAYER}.self_attn.q_norm.weight': [16]})), 'unsupported Llama tensor'),
            (dict(shapes={name: dims for name, dims in SHAPES.items() if 'o_proj' not in name}),
             'differ from the Llama layout'),
            (dict(shapes=dict(SHAPES, **{f'{LAYER}.mlp.down_proj.weight': [32, 128]})), 'shape differs'),
        ]
        for changes, message in cases:
            with self.subTest(message), tempfile.TemporaryDirectory() as root:
                item = fixture(root, **changes)
                with self.assertRaisesRegex(ValueError, message):
                    item.build(item.base)
                self.assertFalse((item.root / 'release').exists())
                self.assertFalse(item.log.exists())

    def test_base_model_is_identified_across_families(self):
        with tempfile.TemporaryDirectory() as root:
            item = fixture(root)
            (Path(root) / 'qwen').mkdir()
            other = base.Fixture(Path(root) / 'qwen')
            manifest = {'version': 1, 'models': {'llama-fixture': item.model, 'qwen-fixture': other.model}}
            item.manifest.write_text(json.dumps(manifest))
            release, _ = item.build(item.base)
            self.assertEqual(release['base_model'], 'llama-fixture')
            item.manifest.write_text(json.dumps(manifest))
            release, _ = item.build(other.base, 'qwen-release')
            self.assertEqual(release['base_model'], 'qwen-fixture')
            header, _ = read_gguf(item.root / 'qwen-release' / 'model.gguf')
            self.assertEqual(header['metadata']['general.architecture'], (br.STRING, 'qwen3'))

    @unittest.skipUnless(REAL_QUANTIZER, 'set TACK_LLAMA_QUANTIZE to a llama-quantize executable')
    def test_real_llama_quantize_output_passes_the_release_checks(self):
        # Q4_K_M keeps Q4_K only outside its higher-precision layers, so use two layers.
        shapes = dict(SHAPES)
        shapes.update({name.replace(LAYER, 'model.layers.1'): dims
                       for name, dims in SHAPES.items() if name.startswith(LAYER)})
        two_layers = br.config_shape(json_bytes(dict(CONFIG, num_hidden_layers=2)))
        for quantization, embedding, short, long in [
                ('Q8_0', br.GGML_Q8_0, br.GGML_Q8_0, br.GGML_Q8_0),
                ('Q4_K_M', br.GGML_Q8_0, br.GGML_Q5_0, br.GGML_Q4_K)]:
            with self.subTest(quantization), tempfile.TemporaryDirectory() as root:
                item = fixture(root, shapes=shapes, config_changes={'num_hidden_layers': 2})
                release, _ = item.build(item.base, quantization=quantization, quantizer=REAL_QUANTIZER)
                raw = (item.root / 'release' / 'model.gguf').read_bytes()
                self.assertEqual(release['weights']['sha256'], hashlib.sha256(raw).hexdigest())
                header, tensors = read_gguf(item.root / 'release' / 'model.gguf')
                br.validate_release_gguf(header, len(raw), two_layers, quantization)
                self.assertEqual(header['metadata']['general.architecture'], (br.STRING, 'llama'))
                self.assertEqual(tensors['token_embd.weight'][1], embedding)
                self.assertEqual(tensors['blk.0.attn_q.weight'][1], short)
                self.assertEqual(tensors['blk.0.ffn_down.weight'][1], long)
                kinds = {entry[1] for entry in tensors.values() if len(entry[0]) == 2}
                self.assertLessEqual(kinds, {br.GGML_Q8_0} if quantization == 'Q8_0' else
                                     {br.GGML_Q4_K, br.GGML_Q6_K, br.GGML_Q5_0, br.GGML_Q8_0})


class QwenNonRegressionTests(unittest.TestCase):
    """SHA-256 of the F32 GGUF that the Qwen3 fixture gave before Llama support."""

    GOLDEN = {
        'base': 'f7110fbdc0b5c76b05ad995bdb85a9c885c7ba9d5e18185a378c2a1ba67f9bc6',
        'export': 'f80a8e4cf7494b0c0ddf3d3bd25e1a5c1a0a7f4f76d626e8739f171d4277d253',
    }

    def test_qwen3_f32_gguf_bytes_and_quantizer_arguments_are_unchanged(self):
        for label, quantization, arguments in [
                ('base', 'Q8_0', []), ('export', 'Q4_K_M', ['--token-embedding-type', 'Q6_K'])]:
            with self.subTest(label), tempfile.TemporaryDirectory() as root:
                item = base.Fixture(root)
                item.build(item.base if label == 'base' else None, quantization=quantization, keep_f32=True)
                raw = (item.root / 'release.f32.gguf').read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), self.GOLDEN[label])
                self.assertEqual(item.quantizer_calls()[0]['argv'],
                                 arguments + ['model-f32.gguf', 'model.gguf', quantization])
                header, tensors = read_gguf(item.root / 'release.f32.gguf')
                self.assertEqual(header['metadata']['general.architecture'], (br.STRING, 'qwen3'))
                self.assertEqual(header['metadata']['tokenizer.ggml.pre'], (br.STRING, 'qwen2'))
                self.assertNotIn('tokenizer.ggml.unknown_token_id', header['metadata'])
                self.assertFalse([key for key in header['metadata'] if key.startswith('llama.')])
                self.assertIn('blk.0.attn_q_norm.weight', tensors)
                source = merge.to_f32('BF16', tensor_data(f'{LAYER}.self_attn.k_proj.weight', [16, 32]))
                self.assertEqual(tensors['blk.0.attn_k.weight'][2], source)


if __name__ == '__main__':
    unittest.main()

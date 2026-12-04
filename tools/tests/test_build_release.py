import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
import unittest
import unittest.mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_release as br
import merge_adapter as merge
import model_assets
from test_merge_adapter import bf16, f32, pin, safetensors


CONFIG = {
    'model_type': 'qwen3', 'num_hidden_layers': 1, 'hidden_size': 32, 'intermediate_size': 64,
    'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 16,
    'max_position_embeddings': 128, 'vocab_size': 40, 'tie_word_embeddings': True,
    'rope_theta': 1000000, 'rms_norm_eps': 1e-06, 'rope_scaling': None,
    'bos_token_id': 30, 'eos_token_id': 31,
}
BASE_TOKENS = [chr(ord('a') + i) for i in range(26)] + ['ab', 'bc', 'abc', 'Ġa']
TOKENIZER = {
    'version': '1.0',
    'added_tokens': [
        {'id': 30, 'content': '<|endoftext|>', 'special': True, 'normalized': False},
        {'id': 31, 'content': '<|im_end|>', 'special': True, 'normalized': False},
        {'id': 32, 'content': '<think>', 'special': False, 'normalized': False},
    ],
    'model': {'type': 'BPE', 'vocab': {text: index for index, text in enumerate(BASE_TOKENS)},
              'merges': [['a', 'b'], ['b', 'c'], ['ab', 'c'], ['Ġ', 'a']]},
}
TOKENIZER_CONFIG = {
    'add_bos_token': False, 'bos_token': None, 'eos_token': '<|im_end|>',
    'pad_token': '<|endoftext|>', 'chat_template': '{% for m in messages %}{{ m.content }}{% endfor %}',
}
ADAPTER = {'format': 'tack-qwen3-lora-v1', 'rank': 2, 'alpha': 4.0, 'targets': ['q_proj', 'v_proj']}
LAYER = 'model.layers.0'
SHAPES = {
    'model.embed_tokens.weight': [40, 32], 'model.norm.weight': [32],
    f'{LAYER}.input_layernorm.weight': [32], f'{LAYER}.post_attention_layernorm.weight': [32],
    f'{LAYER}.self_attn.q_proj.weight': [32, 32], f'{LAYER}.self_attn.k_proj.weight': [16, 32],
    f'{LAYER}.self_attn.v_proj.weight': [16, 32], f'{LAYER}.self_attn.o_proj.weight': [32, 32],
    f'{LAYER}.self_attn.q_norm.weight': [16], f'{LAYER}.self_attn.k_norm.weight': [16],
    f'{LAYER}.mlp.gate_proj.weight': [64, 32], f'{LAYER}.mlp.up_proj.weight': [64, 32],
    f'{LAYER}.mlp.down_proj.weight': [32, 64],
}
GGUF_NAMES = {
    'model.embed_tokens.weight': 'token_embd.weight', 'model.norm.weight': 'output_norm.weight',
    f'{LAYER}.input_layernorm.weight': 'blk.0.attn_norm.weight',
    f'{LAYER}.post_attention_layernorm.weight': 'blk.0.ffn_norm.weight',
    f'{LAYER}.self_attn.q_proj.weight': 'blk.0.attn_q.weight',
    f'{LAYER}.self_attn.k_proj.weight': 'blk.0.attn_k.weight',
    f'{LAYER}.self_attn.v_proj.weight': 'blk.0.attn_v.weight',
    f'{LAYER}.self_attn.o_proj.weight': 'blk.0.attn_output.weight',
    f'{LAYER}.self_attn.q_norm.weight': 'blk.0.attn_q_norm.weight',
    f'{LAYER}.self_attn.k_norm.weight': 'blk.0.attn_k_norm.weight',
    f'{LAYER}.mlp.gate_proj.weight': 'blk.0.ffn_gate.weight',
    f'{LAYER}.mlp.up_proj.weight': 'blk.0.ffn_up.weight',
    f'{LAYER}.mlp.down_proj.weight': 'blk.0.ffn_down.weight',
}
METADATA_FILES = ['LICENSE', 'README.md', 'config.json', 'generation_config.json',
                  'tokenizer.json', 'tokenizer_config.json']

FAKE_QUANTIZER = r'''
import json, os, sys
sys.path.insert(0, TOOLS)
import build_release as br
mode = os.environ.get('FAKE_QUANTIZER_MODE', 'ok')
log = os.environ.get('FAKE_QUANTIZER_LOG')
if log:
    with open(log, 'a') as stream:
        stream.write(json.dumps({'argv': sys.argv[1:], 'entries': sorted(os.listdir('.'))}) + '\n')
if mode == 'fail':
    sys.exit(3)
args = sys.argv[1:]
embedding = None
if args[:1] == ['--token-embedding-type']:
    embedding, args = args[1], args[2:]
source, target, kind = args
with open(source, 'rb') as stream:
    header = br.read_gguf_header(stream.read)
matrix = {'Q8_0': br.GGML_Q8_0, 'Q4_K_M': br.GGML_Q4_K}[kind]
# As llama-quantize: a Llama or Gemma4 row that is not whole K blocks takes the fallback
# type, per_layer_model_proj is never quantized, and --token-embedding-type sets both
# embedding tables.
architecture = header['metadata']['general.architecture'][1]
short_rows = (kind == 'Q4_K_M' and mode != 'no-fallback' and architecture in ('llama', 'gemma4'))
embeddings = {'token_embd.weight', 'per_layer_token_embd.weight'}
file_type = 1 if mode == 'wrong-file-type' else {'Q8_0': 7, 'Q4_K_M': 15}[kind]
metadata = [(key, kind_id, file_type if key == 'general.file_type' else value)
            for key, (kind_id, value) in header['metadata'].items()
            if not (mode == 'drop-dtype' and key == 'general.dtype')]
metadata.append(('general.quantization_version', br.UINT32, 2))
tensors = []
for item in header['tensors']:
    dims = list(reversed(item['dims']))
    kind_id = br.GGML_F32 if len(dims) == 1 else matrix
    if short_rows and len(dims) == 2 and dims[1] % 256:
        kind_id = br.GGML_Q5_0
    if item['name'] in embeddings and embedding is not None:
        kind_id = {'Q6_K': br.GGML_Q6_K, 'Q8_0': br.GGML_Q8_0}[embedding]
    if item['name'] == 'per_layer_model_proj.weight' and mode != 'quantize-ple-proj':
        kind_id = br.GGML_F32
    if mode == 'f16-matrix' and len(dims) == 2:
        kind_id = br.GGML_F16
    tensors.append((item['name'], dims, kind_id))
out_header, layout = br.gguf_header(metadata, tensors)
with open(target, 'xb') as stream:
    stream.write(out_header)
    for _, _, size in layout:
        stream.write(bytes(size + (-size % 32)))
    if mode == 'truncate':
        stream.truncate(stream.tell() - 64)
if mode == 'stray':
    with open('stray.tmp', 'wb') as stream:
        stream.write(b'x')
if mode == 'sibling-race':
    with open(os.path.join('..', os.path.basename(os.getcwd()) + '.f32.gguf'), 'xb') as stream:
        stream.write(b'racer')
if mode == 'symlink':
    os.rename(target, os.path.join('..', 'outside.gguf'))
    os.symlink(os.path.join('..', 'outside.gguf'), target)
'''


def values(count, seed):
    """Small dyadic values; every one is exact in BF16 and F32."""
    return [((index * 7 + seed) % 17 - 8) / 16 for index in range(count)]


def f32_values(raw):
    return list(struct.unpack(f'<{len(raw) // 4}f', raw))


def json_bytes(value):
    return json.dumps(value, indent=2).encode()


def tensor_data(name, shape):
    return bf16(values(math.prod(shape), len(name)))


class Fixture:
    def __init__(self, root, sharded=False, tied=True, lm_head=False, training_format='tack-lora-training-v1',
                 config_changes=None, tokenizer_config=None, *, config=None, shapes=None,
                 tokenizer=None, model_type='qwen3'):
        self.root = Path(root)
        self.export = self.root / 'export'
        self.export.mkdir()
        config = dict(config or CONFIG, tie_word_embeddings=tied, **(config_changes or {}))
        shapes = dict(shapes or SHAPES)
        if lm_head:
            shapes['lm_head.weight'] = [40, 32]
        entries = [(name, 'BF16', shape, tensor_data(name, shape)) for name, shape in sorted(shapes.items())]
        self.entries = entries
        content = {
            'LICENSE': b'Apache License 2.0\n',
            'README.md': b'---\nlicense: apache-2.0\n---\n',
            'config.json': json_bytes(config),
            'generation_config.json': b'{}',
            'tokenizer.json': json_bytes(tokenizer or TOKENIZER),
            'tokenizer_config.json': json_bytes(tokenizer_config or TOKENIZER_CONFIG),
        }
        roles = {name: 'metadata' for name in content}
        if sharded:
            first = [entry for entry in entries if 'mlp' in entry[0]]
            second = [entry for entry in entries if 'mlp' not in entry[0]]
            content['model-00001-of-00002.safetensors'] = safetensors(first)
            content['model-00002-of-00002.safetensors'] = safetensors(second)
            weight_map = {name: 'model-00001-of-00002.safetensors' for name, *_ in first}
            weight_map.update({name: 'model-00002-of-00002.safetensors' for name, *_ in second})
            content['model.safetensors.index.json'] = json.dumps({
                'metadata': {'total_size': sum(len(entry[3]) for entry in entries)},
                'weight_map': weight_map}).encode()
            roles.update({'model-00001-of-00002.safetensors': 'weights',
                          'model-00002-of-00002.safetensors': 'weights',
                          'model.safetensors.index.json': 'metadata'})
        else:
            content['model.safetensors'] = safetensors(entries)
            roles['model.safetensors'] = 'weights'
        self.content = content
        self.model = {'repository': 'fixture/model', 'revision': 'a' * 40, 'license': 'Apache-2.0',
                      'license_evidence': 'README.md', 'model_type': model_type,
                      'files': {name: pin(value, roles[name]) for name, value in content.items()}}
        self.manifest = self.root / 'models.json'
        self.manifest.write_text(json.dumps({'version': 1, 'models': {'fixture': self.model}}))
        for name, value in content.items():
            (self.export / name).write_bytes(value)
        self.base = self.root / 'base'
        shutil.copytree(self.export, self.base)
        self.adapter = safetensors([
            (f'{LAYER}.self_attn.q_proj.lora_A', 'F32', [2, 32], f32(values(64, 1))),
            (f'{LAYER}.self_attn.q_proj.lora_B', 'F32', [32, 2], f32(values(64, 2))),
            (f'{LAYER}.self_attn.v_proj.lora_A', 'F32', [2, 32], f32(values(64, 3))),
            (f'{LAYER}.self_attn.v_proj.lora_B', 'F32', [16, 2], f32(values(32, 4))),
        ])
        self.write_record({'format': training_format})
        self.quantizer = self.root / 'fake-quantize'
        self.quantizer.write_text(f'#!{sys.executable}\nTOOLS = {str(TOOLS)!r}\n{FAKE_QUANTIZER}')
        self.quantizer.chmod(0o755)
        self.log = self.root / 'quantizer.log'

    def write_record(self, changes=None):
        (self.export / merge.ADAPTER_FILE_NAME).write_bytes(self.adapter)
        files = {name: {'size': value['size'], 'sha256': value['sha256']}
                 for name, value in self.model['files'].items()}
        files[merge.ADAPTER_FILE_NAME] = {'size': len(self.adapter),
                                          'sha256': hashlib.sha256(self.adapter).hexdigest()}
        record = {'format': 'tack-lora-training-v1', 'adapter': dict(ADAPTER),
                  'base_model': 'fixture', 'base_revision': 'a' * 40,
                  'base_weights_sha256': model_assets.weights_sha256(self.model),
                  'calibrated': False, 'quality_accepted': False, 'files': files}
        record.update(changes or {})
        (self.export / 'training.json').write_text(json.dumps(record))

    def merge(self, name='merged'):
        return merge.merge_export(self.export, self.root / name, self.manifest, merge.PythonBackend())

    def build(self, source=None, name='release', quantization='Q8_0', mode='ok', keep_f32=False,
              base_model=None, quantizer=None):
        environment = {'FAKE_QUANTIZER_MODE': mode, 'FAKE_QUANTIZER_LOG': str(self.log)}
        with patched_environment(environment):
            return br.build_release(source or self.export, self.root / name, quantization,
                                    self.manifest, quantizer or str(self.quantizer), keep_f32,
                                    base_model, merge.PythonBackend())

    def quantizer_calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@contextlib.contextmanager
def patched_environment(values):
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def read_gguf(path):
    raw = Path(path).read_bytes()
    header = br.read_gguf_header(io.BytesIO(raw).read)
    tensors = {}
    for item in header['tensors']:
        dims = list(reversed(item['dims']))
        start = header['data_offset'] + item['offset']
        tensors[item['name']] = (dims, item['type'], raw[start:start + br.tensor_bytes(dims, item['type'])])
    return header, tensors


def shape():
    return br.config_shape(json_bytes(CONFIG))


class GGUFFormatTests(unittest.TestCase):
    def test_writer_round_trip_preserves_metadata_dims_and_alignment(self):
        metadata = br.model_metadata(shape(), 'fixture') + br.tokenizer_metadata(
            json_bytes(TOKENIZER), json_bytes(TOKENIZER_CONFIG), CONFIG)
        tensors = [('a.weight', [3, 5], br.GGML_F32), ('b.weight', [7], br.GGML_F32)]
        data = {'a.weight': f32(values(15, 1)), 'b.weight': f32(values(7, 2))}
        header, layout = br.gguf_header(metadata, tensors)
        raw = b''.join(br.gguf_chunks(header, layout, [(name, data[name]) for name, _, _ in tensors]))
        self.assertEqual(raw[:4], b'GGUF')
        self.assertEqual(struct.unpack('<IQQ', raw[4:24]), (3, 2, len(metadata)))
        parsed = br.read_gguf_header(io.BytesIO(raw).read)
        rounded = {key: (kind, struct.unpack('<f', struct.pack('<f', value))[0] if kind == br.FLOAT32 else value)
                   for key, kind, value in metadata}
        self.assertEqual(parsed['metadata'], rounded)
        self.assertEqual(len(header) % 32, 0)
        self.assertEqual(parsed['data_offset'], len(header))
        self.assertEqual([(item['name'], item['dims'], item['type'], item['offset'])
                          for item in parsed['tensors']],
                         [('a.weight', [5, 3], br.GGML_F32, 0), ('b.weight', [7], br.GGML_F32, 64)])
        for name, offset, size in layout:
            self.assertEqual(offset % 32, 0)
            start = parsed['data_offset'] + offset
            self.assertEqual(raw[start:start + size], data[name])
        self.assertEqual(len(raw) % 32, 0)
        meta = parsed['metadata']
        for key, kind, value in [
                ('general.architecture', br.STRING, 'qwen3'), ('general.file_type', br.UINT32, 0),
                ('general.dtype', br.UINT32, 0), ('general.alignment', br.UINT32, 32),
                ('qwen3.block_count', br.UINT32, 1), ('qwen3.embedding_length', br.UINT32, 32),
                ('qwen3.feed_forward_length', br.UINT32, 64),
                ('qwen3.attention.head_count', br.UINT32, 2),
                ('qwen3.attention.head_count_kv', br.UINT32, 1),
                ('qwen3.attention.key_length', br.UINT32, 16),
                ('qwen3.attention.value_length', br.UINT32, 16),
                ('qwen3.context_length', br.UINT32, 128),
                ('qwen3.rope.freq_base', br.FLOAT32, 1000000.0),
                ('tokenizer.ggml.model', br.STRING, 'gpt2'), ('tokenizer.ggml.pre', br.STRING, 'qwen2'),
                ('tokenizer.ggml.bos_token_id', br.UINT32, 30),
                ('tokenizer.ggml.eos_token_id', br.UINT32, 31),
                ('tokenizer.ggml.padding_token_id', br.UINT32, 30),
                ('tokenizer.ggml.add_bos_token', br.BOOL, False),
                ('tokenizer.chat_template', br.STRING, TOKENIZER_CONFIG['chat_template'])]:
            self.assertEqual(meta[key], (kind, value), key)
        epsilon = meta['qwen3.attention.layer_norm_rms_epsilon']
        self.assertEqual(epsilon[0], br.FLOAT32)
        self.assertEqual(struct.pack('<f', epsilon[1]), struct.pack('<f', 1e-06))
        kind, tokens = meta['tokenizer.ggml.tokens']
        self.assertEqual(kind, br.ARRAY)
        self.assertEqual(tokens, (br.STRING, BASE_TOKENS + ['<|endoftext|>', '<|im_end|>', '<think>']
                                  + [f'[PAD{i}]' for i in range(33, 40)]))
        self.assertEqual(meta['tokenizer.ggml.token_type'][1],
                         (br.INT32, [1] * 30 + [3, 3, 4] + [5] * 7))
        self.assertEqual(meta['tokenizer.ggml.merges'][1],
                         (br.STRING, ['a b', 'b c', 'ab c', 'Ġ a']))

    def test_tokenizer_metadata_handles_merge_forms_and_special_token_sources(self):
        tokenizer = json.loads(json_bytes(TOKENIZER))
        tokenizer['model']['merges'] = ['a b', ['ab', 'c'], ['x y', 'z']]
        config = {
            'eos_token': {'content': '<|endoftext|>', 'special': True}, 'add_bos_token': True,
        }
        metadata = dict((key, value) for key, _, value in br.tokenizer_metadata(
            json_bytes(tokenizer), json_bytes(config), dict(CONFIG, bos_token_id=None)))
        self.assertEqual(metadata['tokenizer.ggml.merges'], (br.STRING, ['a b', 'ab c', 'xĠy z']))
        self.assertEqual(metadata['tokenizer.ggml.eos_token_id'], 30)
        self.assertNotIn('tokenizer.ggml.bos_token_id', metadata)
        self.assertNotIn('tokenizer.ggml.padding_token_id', metadata)
        self.assertNotIn('tokenizer.chat_template', metadata)
        self.assertIs(metadata['tokenizer.ggml.add_bos_token'], True)
        fallback = dict((key, value) for key, _, value in br.tokenizer_metadata(
            json_bytes(TOKENIZER), b'{}', CONFIG))
        self.assertEqual(fallback['tokenizer.ggml.eos_token_id'], 31)
        self.assertEqual(fallback['tokenizer.ggml.padding_token_id'], 30)
        self.assertIs(fallback['tokenizer.ggml.add_bos_token'], False)
        exact = dict((key, value) for key, _, value in br.tokenizer_metadata(
            json_bytes(TOKENIZER), b'{}', dict(CONFIG, vocab_size=33)))
        self.assertEqual(len(exact['tokenizer.ggml.tokens'][1]), 33)
        self.assertNotIn('[PAD32]', exact['tokenizer.ggml.tokens'][1])

    def test_tokenizer_metadata_fails_closed(self):
        def changed(edit):
            value = json.loads(json_bytes(TOKENIZER))
            edit(value)
            return json_bytes(value)

        cases = [
            (changed(lambda t: t['added_tokens'].append({'id': 3, 'content': '<x>', 'special': True})),
             b'{}', CONFIG, 'conflicts'),
            (changed(lambda t: t['added_tokens'].append({'id': 35, 'content': 'a', 'special': False})),
             b'{}', CONFIG, 'unique'),
            (changed(lambda t: t['added_tokens'].append({'id': 40, 'content': '<x>', 'special': True})),
             b'{}', CONFIG, 'exceeds vocab_size'),
            (changed(lambda t: t['model']['vocab'].update({'zz': 41})), b'{}', CONFIG, 'exceeds vocab_size'),
            (changed(lambda t: t['added_tokens'][0].update(special='yes')), b'{}', CONFIG, 'added token'),
            (changed(lambda t: t['model'].update(merges=['abc'])), b'{}', CONFIG, 'merge'),
            (changed(lambda t: t['model'].update(merges=[['a']])), b'{}', CONFIG, 'merge'),
            (changed(lambda t: t['model'].update(merges=[['a', '']])), b'{}', CONFIG, 'merge'),
            (changed(lambda t: t['model'].update(type='Unigram')), b'{}', CONFIG, 'BPE'),
            (json_bytes(TOKENIZER), b'{"eos_token":"<missing>"}', CONFIG, 'eos_token'),
            (json_bytes(TOKENIZER), b'{"chat_template":[{"name":"x"}]}', CONFIG, 'chat_template'),
            (json_bytes(TOKENIZER), b'{}', dict(CONFIG, bos_token_id=40), 'bos_token_id'),
            (json_bytes(TOKENIZER), b'{"a":1,"a":2}', CONFIG, 'duplicate'),
        ]
        for tokenizer, tokenizer_config, config, message in cases:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    br.tokenizer_metadata(tokenizer, tokenizer_config, config)

    def test_parser_and_writer_reject_malformed_input(self):
        header, _ = br.gguf_header([('general.alignment', br.UINT32, 32)], [('a', [1], br.GGML_F32)])
        nested = b'GGUF' + struct.pack('<IQQ', 3, 0, 1) + br.gguf_string('k') + struct.pack(
            '<IIQ', br.ARRAY, br.ARRAY, 1)
        boolean = b'GGUF' + struct.pack('<IQQ', 3, 0, 1) + br.gguf_string('k') + struct.pack('<I', br.BOOL) + b'\x02'
        duplicate = b'GGUF' + struct.pack('<IQQ', 3, 0, 2) + (br.gguf_string('k') + struct.pack('<IB', br.UINT8, 1)) * 2
        huge = b'GGUF' + struct.pack('<IQQ', 3, 0, 1) + struct.pack('<Q', 1 << 40)
        for raw, message, limit in [
                (b'GGML' + header[4:], 'not a GGUF', br.MAX_GGUF_HEADER_BYTES),
                (b'GGUF' + struct.pack('<I', 2) + header[8:], 'version', br.MAX_GGUF_HEADER_BYTES),
                (header[:30], 'truncated', br.MAX_GGUF_HEADER_BYTES),
                (header, 'size bound', 40),
                (nested, 'nested', br.MAX_GGUF_HEADER_BYTES),
                (boolean, 'boolean', br.MAX_GGUF_HEADER_BYTES),
                (duplicate, 'duplicate', br.MAX_GGUF_HEADER_BYTES),
                (huge, 'size bound', br.MAX_GGUF_HEADER_BYTES)]:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    br.read_gguf_header(io.BytesIO(raw).read, limit)
        for metadata, tensors, message in [
                ([('k', br.UINT32, 1), ('k', br.UINT32, 2)], [], 'duplicate GGUF metadata'),
                ([], [('a', [1], br.GGML_F32), ('a', [1], br.GGML_F32)], 'duplicate GGUF tensor'),
                ([('k', br.UINT32, -1)], [], 'out of range'),
                ([('k', br.UINT32, 1 << 32)], [], 'out of range'),
                ([('k', br.UINT32, True)], [], 'integer'),
                ([('k', br.FLOAT32, math.nan)], [], 'finite'),
                ([('k', br.FLOAT32, 1e39)], [], 'out of range'),
                ([('k', br.BOOL, 1)], [], 'bool'),
                ([('k', br.ARRAY, (br.ARRAY, []))], [], 'item type'),
                ([('k', br.ARRAY, (br.INT32, [1 << 31]))], [], 'out of range'),
                ([('general.alignment', br.UINT32, 64)], [], 'alignment'),
                ([], [('a', [0], br.GGML_F32)], 'shape'),
                ([], [('a', [1, 1, 1, 1, 1], br.GGML_F32)], 'shape'),
                ([], [('a', [33], br.GGML_Q8_0)], 'quantization blocks'),
                ([('k', br.STRING, '\ud800')], [], 'surrogate|encode')]:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    br.gguf_header(metadata, tensors)
        layout = [('a', 0, 4), ('b', 32, 4)]
        with self.assertRaisesRegex(ValueError, 'order'):
            list(br.gguf_chunks(b'', layout, [('b', b'\0' * 4)]))
        with self.assertRaisesRegex(ValueError, 'size differs'):
            list(br.gguf_chunks(b'', layout, [('a', b'\0' * 8)]))
        with self.assertRaisesRegex(ValueError, 'ended early'):
            list(br.gguf_chunks(b'', layout, [('a', b'\0' * 4)]))

    def test_tensor_names_and_config_follow_the_runtime_layout(self):
        tied = shape()
        for name, target in GGUF_NAMES.items():
            self.assertEqual(br.gguf_tensor_name(name, tied), target)
        self.assertIsNone(br.gguf_tensor_name('lm_head.weight', tied))
        untied = br.config_shape(json_bytes(dict(CONFIG, tie_word_embeddings=False)))
        self.assertEqual(br.gguf_tensor_name('lm_head.weight', untied), 'output.weight')
        self.assertEqual(set(br.expected_tensors(tied)), set(GGUF_NAMES.values()))
        self.assertEqual(br.expected_tensors(untied)['output.weight'], [40, 32])
        self.assertEqual(len(br.expected_tensors(br.config_shape(json_bytes(dict(CONFIG, num_hidden_layers=3))))),
                         2 + 11 * 3)
        for name in ('model.layers.0.self_attn.q_proj.bias', 'model.layers.1.mlp.up_proj.weight',
                     'model.layers.00.mlp.up_proj.weight', 'model.rotary_emb.inv_freq'):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'unsupported Qwen3 tensor'):
                br.gguf_tensor_name(name, tied)
        for changes, message in [({'rope_scaling': {'type': 'yarn'}}, 'RoPE scaling'),
                                 ({'num_hidden_layers': True}, 'num_hidden_layers'),
                                 ({'head_dim': 0}, 'head_dim'),
                                 ({'tie_word_embeddings': None}, 'tie_word_embeddings'),
                                 ({'rms_norm_eps': -1.0}, 'rms_norm_eps'),
                                 ({'model_type': 'gpt2'}, 'Qwen3, Llama, or Gemma4')]:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                br.config_shape(json_bytes(dict(CONFIG, **changes)))


class BuildReleaseTests(unittest.TestCase):
    def assert_release(self, fixture, release, digest, name='release'):
        output = fixture.root / name
        raw = (output / 'release.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        self.assertEqual(raw, merge.canonical_json(release))
        self.assertEqual(json.loads(raw), release)
        self.assertEqual(set(release), {'format', 'base_model', 'base_revision', 'base_weights_sha256',
                                        'adapter', 'quantization_format', 'weights', 'metadata',
                                        'quality_accepted'})
        self.assertEqual(release['format'], 'tack-release-v1')
        self.assertIs(release['quality_accepted'], False)
        self.assertEqual((release['base_model'], release['base_revision']), ('fixture', 'a' * 40))
        self.assertEqual(release['base_weights_sha256'], model_assets.weights_sha256(fixture.model))
        weights = (output / 'model.gguf').read_bytes()
        self.assertEqual(release['weights'], {'size': len(weights),
                                              'sha256': hashlib.sha256(weights).hexdigest()})
        self.assertEqual(release['metadata'], {
            name: {'size': entry['size'], 'sha256': entry['sha256']}
            for name, entry in fixture.model['files'].items()
            if entry['role'] == 'metadata' and name != 'model.safetensors.index.json'})
        for name in release['metadata']:
            self.assertEqual((output / name).read_bytes(), fixture.content[name])
        self.assertEqual(sorted(path.name for path in output.iterdir()),
                         sorted(METADATA_FILES + ['model.gguf', 'release.json']))
        self.assertNotIn(str(fixture.root), raw.decode())
        header, _ = read_gguf(output / 'model.gguf')
        br.validate_release_gguf(header, len(weights), shape(),
                                 'Q8_0' if release['quantization_format'] == 'gguf-q8_0-v1' else 'Q4_K_M')

    def test_warmstart_export_builds_q8_release_bound_to_merge_lineage(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, training_format='tack-lora-warmstart-training-v1')
            release, digest = fixture.build()
            self.assert_release(fixture, release, digest)
            self.assertEqual(release['quantization_format'], 'gguf-q8_0-v1')
            training = (fixture.export / 'training.json').read_bytes()
            _, merged_digest = fixture.merge()
            self.assertEqual(release['adapter'], {
                'config': ADAPTER, 'size': len(fixture.adapter),
                'sha256': hashlib.sha256(fixture.adapter).hexdigest(),
                'training_manifest_sha256': hashlib.sha256(training).hexdigest(),
                # Golden cross-check: the streamed build and merge_adapter.py agree.
                'merged_manifest_sha256': merged_digest})
            calls = fixture.quantizer_calls()
            self.assertEqual([call['argv'] for call in calls], [['model-f32.gguf', 'model.gguf', 'Q8_0']])
            self.assertIn('model-f32.gguf', calls[0]['entries'])
            self.assertNotIn('release.json', calls[0]['entries'])
            self.assertFalse((fixture.root / 'release.f32.gguf').exists())
            header, tensors = read_gguf(fixture.root / 'release' / 'model.gguf')
            self.assertEqual(header['metadata']['general.file_type'], (br.UINT32, 7))
            self.assertEqual(header['metadata']['general.dtype'], (br.UINT32, 0))
            self.assertEqual(header['metadata']['general.name'][1],
                             'fixture-lora-' + hashlib.sha256(fixture.adapter).hexdigest()[:12])
            self.assertEqual({item[1] for name, item in tensors.items() if len(item[0]) == 2}, {br.GGML_Q8_0})

    def test_export_and_merged_sources_give_identical_f32_gguf(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            fixture.merge()
            merged_release, merged_digest = fixture.build(fixture.root / 'merged', 'from-merged',
                                                          'Q4_K_M', keep_f32=True)
            self.assert_release(fixture, merged_release, merged_digest, 'from-merged')
            export_release, _ = fixture.build(name='from-export', quantization='Q4_K_M', keep_f32=True)
            self.assertEqual(merged_release['adapter'], export_release['adapter'])
            self.assertEqual(merged_release['adapter']['merged_manifest_sha256'],
                             hashlib.sha256((fixture.root / 'merged' / 'merged.json').read_bytes()).hexdigest())
            self.assertEqual(merged_release['quantization_format'], 'gguf-q4_k_m-v1')
            self.assertEqual([call['argv'] for call in fixture.quantizer_calls()],
                             [['--token-embedding-type', 'Q6_K', 'model-f32.gguf', 'model.gguf', 'Q4_K_M']] * 2)
            merged_f32 = fixture.root / 'from-merged.f32.gguf'
            export_f32 = fixture.root / 'from-export.f32.gguf'
            self.assertEqual(merged_f32.read_bytes(), export_f32.read_bytes())
            header, tensors = read_gguf(merged_f32)
            self.assertEqual(header['metadata']['general.file_type'], (br.UINT32, 0))
            self.assertEqual(list(tensors), [GGUF_NAMES[name] for name in sorted(SHAPES)])
            merged = merge.parse_safetensors((fixture.root / 'merged' / 'model.safetensors').read_bytes())
            for name, target in GGUF_NAMES.items():
                dims, kind, data = tensors[target]
                self.assertEqual((dims, kind), (SHAPES[name], br.GGML_F32))
                self.assertEqual(data, bytes(merged[name][2]), name)
            q_base = f32_values(merge.to_f32('BF16', tensor_data(f'{LAYER}.self_attn.q_proj.weight', [32, 32])))
            self.assertNotEqual(f32_values(tensors['blk.0.attn_q.weight'][2]), q_base)
            _, quantized = read_gguf(fixture.root / 'from-merged' / 'model.gguf')
            self.assertEqual(quantized['token_embd.weight'][1], br.GGML_Q6_K)
            self.assertEqual(quantized['blk.0.attn_q.weight'][1], br.GGML_Q4_K)
            self.assertEqual(quantized['output_norm.weight'][1], br.GGML_F32)

    def test_base_directory_builds_release_without_adapter(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            previous = os.umask(0o022)
            try:
                release, digest = fixture.build(fixture.base, keep_f32=True)
            finally:
                os.umask(previous)
            self.assert_release(fixture, release, digest)
            self.assertIsNone(release['adapter'])
            # The kept F32 leaves the private 0700 release directory; it must stay owner-only.
            self.assertEqual(stat.S_IMODE((fixture.root / 'release.f32.gguf').stat().st_mode), 0o600)
            header, tensors = read_gguf(fixture.root / 'release.f32.gguf')
            self.assertEqual(header['metadata']['general.name'], (br.STRING, 'fixture'))
            for name, target in GGUF_NAMES.items():
                self.assertEqual(tensors[target][2], merge.to_f32('BF16', tensor_data(name, SHAPES[name])))
            with self.assertRaisesRegex(ValueError, 'unknown base model'):
                fixture.build(fixture.base, 'other', base_model='missing')

    def test_sharded_sources_match_merge_tool_and_regenerated_index(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, sharded=True)
            export_release, digest = fixture.build(keep_f32=True)
            self.assert_release(fixture, export_release, digest)
            _, merged_digest = fixture.merge()
            self.assertEqual(export_release['adapter']['merged_manifest_sha256'], merged_digest)
            merged_release, _ = fixture.build(fixture.root / 'merged', 'from-merged', keep_f32=True)
            self.assertEqual(merged_release['adapter'], export_release['adapter'])
            self.assertEqual((fixture.root / 'release.f32.gguf').read_bytes(),
                             (fixture.root / 'from-merged.f32.gguf').read_bytes())
            base_release, _ = fixture.build(fixture.base, 'from-base')
            self.assertIsNone(base_release['adapter'])

    def test_untied_checkpoint_keeps_output_and_tied_checkpoint_drops_lm_head(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, tied=False, lm_head=True)
            fixture.build(keep_f32=True)
            _, tensors = read_gguf(fixture.root / 'release.f32.gguf')
            self.assertEqual(tensors['output.weight'][2],
                             merge.to_f32('BF16', tensor_data('lm_head.weight', [40, 32])))
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, tied=True, lm_head=True)
            release, _ = fixture.build(keep_f32=True)
            _, tensors = read_gguf(fixture.root / 'release.f32.gguf')
            self.assertNotIn('output.weight', tensors)
            _, merged_digest = fixture.merge()
            self.assertEqual(release['adapter']['merged_manifest_sha256'], merged_digest)
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, tied=False)
            with self.assertRaisesRegex(ValueError, 'differ from the Qwen3 layout'):
                fixture.build()
            self.assertFalse((fixture.root / 'release').exists())

    def test_quantizer_failures_roll_back_every_output(self):
        for mode, message in [('fail', 'exit status 3'), ('wrong-file-type', 'file type'),
                              ('drop-dtype', 'general.dtype'), ('f16-matrix', 'dtype differs'),
                              ('truncate', 'outside the file'), ('stray', 'unexpected files')]:
            for keep_f32 in (False, True):
                with self.subTest(mode=mode, keep_f32=keep_f32), tempfile.TemporaryDirectory() as root:
                    fixture = Fixture(root)
                    before = sorted(path.name for path in fixture.root.iterdir())
                    with self.assertRaisesRegex(ValueError, message):
                        fixture.build(mode=mode, keep_f32=keep_f32)
                    after = sorted(path.name for path in fixture.root.iterdir() if path.name != 'quantizer.log')
                    self.assertEqual(after, before)

    def test_racing_sibling_and_symlinked_output_are_never_adopted_or_removed(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            with self.assertRaisesRegex(ValueError, 'must not exist'):
                fixture.build(mode='sibling-race', keep_f32=True)
            self.assertEqual((fixture.root / 'release.f32.gguf').read_bytes(), b'racer')
            self.assertFalse((fixture.root / 'release').exists())
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            with self.assertRaisesRegex(ValueError, 'cannot safely open'):
                fixture.build(mode='symlink', keep_f32=True)
            self.assertTrue((fixture.root / 'outside.gguf').is_file())
            self.assertFalse((fixture.root / 'release').exists())
            self.assertFalse((fixture.root / 'release.f32.gguf').exists())

    def test_failed_publish_removes_the_kept_f32_sibling(self):
        real_link = os.link

        def failing_link(source, target, *args, **kwargs):
            if target == 'release.json':
                raise OSError('link refused')
            return real_link(source, target, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            before = sorted(path.name for path in fixture.root.iterdir())
            with unittest.mock.patch.object(br.os, 'link', failing_link), unittest.mock.patch.object(
                    br.os, 'supports_dir_fd', os.supports_dir_fd | {failing_link}):
                with self.assertRaisesRegex(OSError, 'link refused'):
                    fixture.build(keep_f32=True)
            after = sorted(path.name for path in fixture.root.iterdir() if path.name != 'quantizer.log')
            self.assertEqual(after, before)

    def test_invalid_sources_fail_before_any_output_exists(self):
        def tamper_tokenizer(fixture):
            raw = (fixture.export / 'tokenizer.json').read_bytes()
            (fixture.export / 'tokenizer.json').write_bytes(raw.replace(b'<think>', b'<thonk>'))

        def unknown_format(fixture):
            fixture.write_record({'format': 'tack-lora-training-v9'})

        def accepted(fixture):
            fixture.write_record({'quality_accepted': True})

        def stray_gguf(fixture):
            (fixture.export / 'other.gguf').write_bytes(b'GGUF')

        def both_records(fixture):
            (fixture.export / 'merged.json').write_bytes(b'{}')

        def symlinked_config(fixture):
            (fixture.export / 'config.json').unlink()
            (fixture.export / 'config.json').symlink_to(fixture.base / 'config.json')

        for edit, message in [(tamper_tokenizer, 'checksum'), (unknown_format, 'LoRA training export'),
                              (accepted, 'unaccepted'), (stray_gguf, 'unverified weight'),
                              (both_records, 'both'), (symlinked_config, 'cannot safely open')]:
            with self.subTest(edit.__name__), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root)
                edit(fixture)
                with self.assertRaisesRegex(ValueError, message):
                    fixture.build()
                self.assertFalse((fixture.root / 'release').exists())
                self.assertFalse(fixture.log.exists())
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            (fixture.root / 'release').mkdir()
            with self.assertRaisesRegex(ValueError, 'must not exist'):
                fixture.build()
            (fixture.root / 'kept.f32.gguf').write_bytes(b'keep')
            with self.assertRaisesRegex(ValueError, 'must not exist'):
                fixture.build(name='kept', keep_f32=True)
            self.assertEqual((fixture.root / 'kept.f32.gguf').read_bytes(), b'keep')
            self.assertFalse((fixture.root / 'kept').exists())
            with self.assertRaisesRegex(ValueError, 'quantizer not found'):
                br.build_release(fixture.export, fixture.root / 'none', 'Q8_0', fixture.manifest,
                                 str(fixture.root / 'missing-quantizer'))
            with self.assertRaisesRegex(ValueError, 'Q4_K_M or Q8_0'):
                fixture.build(quantization='F16')

    def test_merged_manifest_must_be_canonical_and_consistent(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            fixture.merge()
            merged = fixture.root / 'merged'
            original = (merged / 'merged.json').read_bytes()
            record = json.loads(original)
            cases = [
                (json.dumps(record, indent=1).encode(), 'canonical'),
                (merge.canonical_json(dict(record, quality_accepted=True)), 'unaccepted'),
                (merge.canonical_json(dict(record, merged_weights_sha256='0' * 64)), 'weights identity'),
                (merge.canonical_json(dict(record, source_weights_sha256='0' * 64)), 'source identity'),
                (merge.canonical_json(dict(record, merged_tensors=[])), 'adapter targets'),
                (merge.canonical_json(dict(record, extra=1)), 'fields'),
                (merge.canonical_json(dict(record, nonfinite_values=False)), 'merged checkpoint fields'),
            ]
            for content, message in cases:
                with self.subTest(message):
                    (merged / 'merged.json').write_bytes(content)
                    with self.assertRaisesRegex(ValueError, message):
                        fixture.build(merged, 'bad')
                    self.assertFalse((fixture.root / 'bad').exists())
            (merged / 'merged.json').write_bytes(original)
            with self.assertRaisesRegex(ValueError, 'differs from --base-model'):
                fixture.build(merged, 'bad', base_model='other')

    def test_nonfinite_weight_rolls_back_after_streaming_starts(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            fixture.merge()
            path = fixture.root / 'merged' / 'model.safetensors'
            raw = bytearray(path.read_bytes())
            header = 8 + struct.unpack('<Q', raw[:8])[0]
            tensors = merge.parse_safetensors(bytes(raw), ('F32',))
            start = header + json.loads(raw[8:header])[f'{LAYER}.mlp.up_proj.weight']['data_offsets'][0]
            raw[start:start + 4] = struct.pack('<f', math.inf)
            path.write_bytes(bytes(raw))
            record = json.loads((fixture.root / 'merged' / 'merged.json').read_bytes())
            record['files']['model.safetensors'] = pin(bytes(raw), 'weights')
            record['merged_weights_sha256'] = record['files']['model.safetensors']['sha256']
            (fixture.root / 'merged' / 'merged.json').write_bytes(merge.canonical_json(record))
            self.assertIn(f'{LAYER}.mlp.up_proj.weight', tensors)
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                fixture.build(fixture.root / 'merged')
            self.assertFalse((fixture.root / 'release').exists())
            self.assertFalse(fixture.log.exists())

    def test_cli_prints_release_summary(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            output = io.StringIO()
            with patched_environment({'FAKE_QUANTIZER_MODE': 'ok'}), contextlib.redirect_stdout(output):
                br.main(['--source', str(fixture.export), '--output', str(fixture.root / 'cli'),
                         '--quantization', 'Q8_0', '--manifest', str(fixture.manifest),
                         '--quantizer', str(fixture.quantizer), '--reference-arithmetic'])
            summary = json.loads(output.getvalue())
            raw = (fixture.root / 'cli' / 'release.json').read_bytes()
            self.assertEqual(summary['release_manifest_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(summary['quantization_format'], 'gguf-q8_0-v1')
            self.assertIs(summary['adapter'], True)
            self.assertIs(summary['quality_accepted'], False)
            self.assertEqual(stat.S_IMODE((fixture.root / 'cli').stat().st_mode), 0o700)


if __name__ == '__main__':
    unittest.main()

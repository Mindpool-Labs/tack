"""Build a quantized tack-release-v1 GGUF bundle offline from verified local files.

The source is one of three verified directories:

* a merged checkpoint written by merge_adapter.py (merged.json);
* a LoRA training export (training.json and adapter.safetensors). The adapter is
  folded into each target weight while the F32 GGUF streams to disk, so no merged
  safetensors copy is written. The merged.json digest that merge_adapter.py would
  write for the same inputs and arithmetic is computed and bound into the release;
* a pinned base model directory, which gives a release without an adapter.

The base is a pinned Qwen3, Llama-family, or Gemma 4 model. The F32 GGUF carries the
qwen3, llama, or gemma4 compute metadata that crates/tack-runtime/src/quantized.rs and
quantized_gemma4.rs check, and the tokenizer metadata that llama.cpp needs. A Llama GGUF
stores the query and key rows in the llama.cpp order. A Gemma 4 GGUF holds only the text
decoder: the vision and audio towers are skipped, the keys and values of shared layers
are omitted, and rope_freqs.weight carries the proportional RoPE of the global layers.
llama-quantize turns the F32 GGUF into
model.gguf, which must pass the same checks as the Rust loader before release.json is
written. The output directory is reserved with an exclusive mkdir, every file is
written relative to its descriptor, and release.json is published last with a
no-replace hard link. On failure the tool removes the reserved directory.

The release is not quality accepted: calibration and qualification are separate gates.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys

import gemma4_layout as gemma4
import merge_adapter as merge
import model_assets


RELEASE_FORMAT = 'tack-release-v1'
RELEASE_MANIFEST_FILE = 'release.json'
RELEASE_WEIGHTS_FILE = 'model.gguf'
F32_FILE = 'model-f32.gguf'
MERGED_MANIFEST_FILE = merge.MANIFEST_FILE_NAME
TRAINING_RECORD_FILE = 'training.json'
INDEX_FILE = merge.INDEX_FILE_NAME
MAX_RELEASE_WEIGHTS_BYTES = 10_000_000_000
MAX_GGUF_HEADER_BYTES = 256 * 1024 * 1024
MAX_GGUF_ARRAY_ITEMS = 1 << 24
READ_CHUNK_BYTES = 1 << 20
U32_MAX = (1 << 32) - 1
SHA256 = merge.SHA256

GGUF_MAGIC = b'GGUF'
GGUF_VERSION = 3
ALIGNMENT = 32

# GGUF metadata value types.
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
SCALAR_CODES = {UINT8: 'B', INT8: 'b', UINT16: 'H', INT16: 'h', UINT32: 'I', INT32: 'i',
                FLOAT32: 'f', UINT64: 'Q', INT64: 'q', FLOAT64: 'd'}
INTEGER_TYPES = {UINT8, INT8, UINT16, INT16, UINT32, INT32, UINT64, INT64}

# ggml tensor types: id -> (name, block elements, block bytes).
GGML_F32, GGML_F16, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_BF16 = 0, 1, 8, 12, 13, 14, 30
GGML_Q5_0, GGML_Q5_1 = 6, 7
GGML_TYPES = {
    GGML_F32: ('F32', 1, 4), GGML_F16: ('F16', 1, 2), GGML_Q8_0: ('Q8_0', 32, 34),
    GGML_Q5_0: ('Q5_0', 32, 22), GGML_Q5_1: ('Q5_1', 32, 24),
    GGML_Q4_K: ('Q4_K', 256, 144), GGML_Q5_K: ('Q5_K', 256, 176),
    GGML_Q6_K: ('Q6_K', 256, 210), GGML_BF16: ('BF16', 1, 2),
}

# llama.cpp token types.
TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNUSED, TOKEN_BYTE = 1, 2, 3, 4, 5, 6
PAD_TOKEN_TYPE = TOKEN_UNUSED

# file_type values are llama.cpp LLAMA_FTYPE_MOSTLY_*; matrix types mirror quantized.rs.
# llama-quantize stores a K type only for rows of whole K_QUANT_BLOCK values. A shorter
# row gets the fallback of the K type: Q4_K -> Q5_0, Q5_K -> Q5_1, Q6_K -> Q8_0. Only a
# Llama or Gemma4 release admits the fallback types, and only for such rows.
K_QUANT_BLOCK = 256
QUANTIZATIONS = {
    'Q4_K_M': {'format': 'gguf-q4_k_m-v1', 'file_type': 15, 'primary': GGML_Q4_K,
               'matrix': {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K},
               'fallback': {GGML_Q5_0, GGML_Q5_1, GGML_Q8_0},
               'arguments': ['--token-embedding-type', 'Q6_K'],
               'fallback_arguments': ['--token-embedding-type', 'Q8_0']},
    'Q8_0': {'format': 'gguf-q8_0-v1', 'file_type': 7, 'primary': GGML_Q8_0,
             'matrix': {GGML_Q8_0}, 'fallback': {GGML_Q8_0}, 'arguments': [],
             'fallback_arguments': []},
}

# config.json model_type -> the GGUF architecture of the same name.
FAMILIES = {'qwen3': 'Qwen3', 'llama': 'Llama', 'gemma4': 'Gemma4'}

LAYER_PARTS = {
    'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'ffn_norm',
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v',
    'self_attn.o_proj': 'attn_output', 'self_attn.q_norm': 'attn_q_norm',
    'self_attn.k_norm': 'attn_k_norm', 'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up',
    'mlp.down_proj': 'ffn_down',
}
# Only Qwen3 normalizes each query and key head.
HEAD_NORM_PARTS = {'attn_q_norm', 'attn_k_norm'}
LAYER_TENSOR = re.compile(r'model\.layers\.(0|[1-9][0-9]*)\.(.+)\.weight')
MERGED_KEYS = {
    'format', 'base_model', 'base_revision', 'base_weights_sha256', 'adapter',
    'source_weights_sha256', 'training_manifest_sha256', 'arithmetic', 'dtype',
    'merged_tensors', 'nonfinite_values', 'files', 'merged_weights_sha256',
    'forward_parity_checked', 'quality_accepted',
}
ARITHMETIC = {merge.PythonBackend.name, merge.NumpyBackend.name}

require = model_assets.require
unique_object = model_assets.unique_object


# GGUF v3 encoding.

def gguf_string(value):
    require(isinstance(value, str), 'GGUF strings must be text')
    data = value.encode('utf-8')
    return struct.pack('<Q', len(data)) + data


def encode_scalar(value_type, value):
    code = SCALAR_CODES[value_type]
    if value_type in INTEGER_TYPES:
        require(type(value) is int, 'GGUF integer values must be integers')
    else:
        require(type(value) in (int, float) and math.isfinite(value), 'GGUF float values must be finite')
    try:
        return struct.pack('<' + code, value)
    except (struct.error, OverflowError) as exception:
        raise ValueError('GGUF value is out of range for its type') from exception


def encode_value(value_type, value):
    if value_type == STRING:
        return gguf_string(value)
    if value_type == BOOL:
        require(type(value) is bool, 'GGUF booleans must be bool')
        return b'\x01' if value else b'\x00'
    if value_type == ARRAY:
        require(isinstance(value, tuple) and len(value) == 2, 'GGUF arrays need an item type')
        item_type, items = value
        require(item_type in SCALAR_CODES or item_type in (BOOL, STRING), 'unsupported GGUF array item type')
        require(isinstance(items, list) and len(items) <= MAX_GGUF_ARRAY_ITEMS, 'invalid GGUF array')
        head = struct.pack('<IQ', item_type, len(items))
        if item_type in SCALAR_CODES:
            for item in items:
                encode_scalar(item_type, item)
            try:
                return head + struct.pack(f'<{len(items)}{SCALAR_CODES[item_type]}', *items)
            except (struct.error, OverflowError) as exception:
                raise ValueError('GGUF array value is out of range for its type') from exception
        return head + b''.join(encode_value(item_type, item) for item in items)
    require(value_type in SCALAR_CODES, 'unsupported GGUF value type')
    return encode_scalar(value_type, value)


def tensor_bytes(shape, ggml_type):
    require(ggml_type in GGML_TYPES, 'unsupported ggml tensor type')
    _, block, size = GGML_TYPES[ggml_type]
    elements = math.prod(shape)
    require(elements > 0 and elements % block == 0, 'tensor is not whole quantization blocks')
    return elements // block * size


def gguf_header(metadata, tensors, alignment=ALIGNMENT):
    """Encode a GGUF v3 header padded to the alignment.

    metadata is [(key, value type, value)]; tensors is [(name, row-major shape, ggml type)].
    GGUF stores dimensions in ggml order, the reverse of row-major. Returns the header
    bytes and [(name, data offset, byte count)]; every offset is a multiple of alignment.
    """
    require(alignment > 0 and alignment & (alignment - 1) == 0, 'GGUF alignment must be a power of two')
    keys = [key for key, _, _ in metadata]
    require(len(set(keys)) == len(keys), 'duplicate GGUF metadata key')
    declared = {key: value for key, _, value in metadata}.get('general.alignment', alignment)
    require(declared == alignment, 'general.alignment differs from the writer alignment')
    names = [name for name, _, _ in tensors]
    require(len(set(names)) == len(names), 'duplicate GGUF tensor name')
    out = bytearray(GGUF_MAGIC + struct.pack('<IQQ', GGUF_VERSION, len(tensors), len(metadata)))
    for key, value_type, value in metadata:
        out += gguf_string(key) + struct.pack('<I', value_type) + encode_value(value_type, value)
    layout, offset = [], 0
    for name, shape, ggml_type in tensors:
        require(isinstance(shape, list) and 1 <= len(shape) <= 4
                and all(type(d) is int and d > 0 for d in shape), f'invalid tensor shape: {name}')
        size = tensor_bytes(shape, ggml_type)
        out += gguf_string(name) + struct.pack('<I', len(shape))
        out += struct.pack(f'<{len(shape)}Q', *reversed(shape)) + struct.pack('<IQ', ggml_type, offset)
        layout.append((name, offset, size))
        offset += size + (-size % alignment)
    out += b'\0' * (-len(out) % alignment)
    return bytes(out), layout


def gguf_chunks(header, layout, tensors, alignment=ALIGNMENT):
    """Yield the header, then each tensor and its padding; no tensor is retained."""
    yield header
    expected = iter(layout)
    for name, data in tensors:
        entry = next(expected, None)
        require(entry is not None and entry[0] == name, f'GGUF tensor order differs at {name}')
        require(len(data) == entry[2], f'GGUF tensor size differs: {name}')
        yield data
        if len(data) % alignment:
            yield bytes(-len(data) % alignment)
    require(next(expected, None) is None, 'GGUF tensor stream ended early')


# GGUF v3 parsing.

class BoundedReader:
    def __init__(self, read, limit):
        self.read, self.remaining, self.position = read, limit, 0

    def take(self, count):
        require(count <= self.remaining, 'GGUF header exceeds its size bound')
        data = self.read(count) if count else b''
        require(len(data) == count, 'truncated GGUF header')
        self.remaining -= count
        self.position += count
        return data

    def unpack(self, code):
        return struct.unpack('<' + code, self.take(struct.calcsize('<' + code)))[0]

    def string(self):
        try:
            return self.take(self.unpack('Q')).decode('utf-8')
        except UnicodeDecodeError as exception:
            raise ValueError('GGUF string is not UTF-8') from exception

    def value(self, value_type, nested=False):
        if value_type == STRING:
            return self.string()
        if value_type == BOOL:
            raw = self.take(1)[0]
            require(raw in (0, 1), 'invalid GGUF boolean')
            return raw == 1
        if value_type == ARRAY:
            require(not nested, 'nested GGUF arrays are unsupported')
            item_type, count = self.unpack('I'), self.unpack('Q')
            require(count <= MAX_GGUF_ARRAY_ITEMS, 'GGUF array is too long')
            if item_type in SCALAR_CODES:
                code = SCALAR_CODES[item_type]
                raw = self.take(count * struct.calcsize('<' + code))
                return item_type, list(struct.unpack(f'<{count}{code}', raw))
            return item_type, [self.value(item_type, True) for _ in range(count)]
        require(value_type in SCALAR_CODES, 'unsupported GGUF value type')
        return self.unpack(SCALAR_CODES[value_type])


def read_gguf_header(read, limit=MAX_GGUF_HEADER_BYTES):
    """Parse a GGUF v3 header from read(n) without reading tensor data.

    Returns metadata {key: (type, value)}, tensors [{name, dims, type, offset}] with
    dims in ggml order, the alignment, and the absolute tensor data offset.
    """
    reader = BoundedReader(read, limit)
    require(reader.take(4) == GGUF_MAGIC, 'not a GGUF file')
    require(reader.unpack('I') == GGUF_VERSION, 'unsupported GGUF version')
    tensor_count, kv_count = reader.unpack('Q'), reader.unpack('Q')
    require(tensor_count <= 1 << 20 and kv_count <= 1 << 16, 'GGUF header counts are out of bounds')
    metadata = {}
    for _ in range(kv_count):
        key = reader.string()
        require(key not in metadata, f'duplicate GGUF metadata key: {key}')
        value_type = reader.unpack('I')
        metadata[key] = (value_type, reader.value(value_type))
    alignment = ALIGNMENT
    if 'general.alignment' in metadata:
        value_type, alignment = metadata['general.alignment']
        require(value_type == UINT32 and alignment > 0 and alignment & (alignment - 1) == 0,
                'invalid general.alignment')
    tensors, names = [], set()
    for _ in range(tensor_count):
        name = reader.string()
        require(name not in names, f'duplicate GGUF tensor: {name}')
        names.add(name)
        dimensions = reader.unpack('I')
        require(1 <= dimensions <= 4, f'invalid GGUF tensor rank: {name}')
        dims = [reader.unpack('Q') for _ in range(dimensions)]
        tensors.append({'name': name, 'dims': dims, 'type': reader.unpack('I'),
                        'offset': reader.unpack('Q')})
    data_offset = reader.position + (-reader.position % alignment)
    return {'version': GGUF_VERSION, 'metadata': metadata, 'tensors': tensors,
            'alignment': alignment, 'data_offset': data_offset}


# Model configuration, tensor layout, and tokenizer metadata.

def config_shape(config_bytes):
    """The fields quantized.rs reads from config.json, with the same checks."""
    try:
        config = json.loads(config_bytes.decode('utf-8'), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exception:
        raise ValueError('invalid release config.json') from exception
    require(isinstance(config, dict) and isinstance(config.get('model_type'), str)
            and config['model_type'] in FAMILIES,
            'quantized releases require a Qwen3, Llama, or Gemma4 configuration')
    family = config['model_type']
    if family == gemma4.MODEL_TYPE:
        shape = gemma4.text_shape(config)
        shape['checkpoint'] = gemma4.checkpoint_tensors(shape)
        return shape
    label = FAMILIES[family]
    shape = {'config': config, 'family': family}

    def integer(field):
        value = config.get(field)
        require(type(value) is int and 0 < value <= U32_MAX, f'invalid {label} configuration {field}')
        return value

    for key, field in (('layers', 'num_hidden_layers'), ('hidden', 'hidden_size'),
                       ('intermediate', 'intermediate_size'), ('heads', 'num_attention_heads'),
                       ('kv_heads', 'num_key_value_heads'),
                       ('context', 'max_position_embeddings'), ('vocab', 'vocab_size')):
        shape[key] = integer(field)
    if family == 'qwen3':
        shape['head_dim'] = integer('head_dim')
    else:
        # The Llama loader takes head_dim as hidden / heads, rotates it in pairs, and
        # repeats each key-value head heads / kv_heads times.
        derived = shape['hidden'] // shape['heads']
        require(shape['hidden'] % shape['heads'] == 0 and derived % 2 == 0,
                f'invalid {label} configuration hidden_size')
        require(shape['heads'] % shape['kv_heads'] == 0,
                f'invalid {label} configuration num_key_value_heads')
        require(config.get('head_dim') is None or integer('head_dim') == derived,
                f'invalid {label} configuration head_dim')
        # Features the GGUF layout and the loader do not carry.
        for field in ('attention_bias', 'mlp_bias'):
            val = config.get(field)
            require(val is None or val is False, f'invalid {label} configuration {field}')
        require(config.get('hidden_act') in (None, 'silu'),
                f'invalid {label} configuration hidden_act')
        shape['head_dim'] = derived
    require(type(config.get('tie_word_embeddings')) is bool,
            f'invalid {label} configuration tie_word_embeddings')
    shape['tied'] = config['tie_word_embeddings']
    for key, field in (('rope_theta', 'rope_theta'), ('rms_norm_eps', 'rms_norm_eps')):
        value = config.get(field)
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                f'invalid {label} configuration {field}')
        shape[key] = float(value)
    # The GGUF carries no RoPE scaling metadata, so a scaled checkpoint would load wrong.
    require(config.get('rope_scaling') is None, 'RoPE scaling is unsupported in releases')
    return shape


def expected_tensors(shape):
    """GGUF tensor names and row-major shapes; mirrors quantized.rs expected_tensors."""
    if shape['family'] == gemma4.MODEL_TYPE:
        return gemma4.expected_tensors(shape)
    q, kv = shape['heads'] * shape['head_dim'], shape['kv_heads'] * shape['head_dim']
    hidden, inter = shape['hidden'], shape['intermediate']
    tensors = {'token_embd.weight': [shape['vocab'], hidden], 'output_norm.weight': [hidden]}
    if not shape['tied']:
        tensors['output.weight'] = [shape['vocab'], hidden]
    for layer in range(shape['layers']):
        for part, dims in (('attn_norm', [hidden]), ('ffn_norm', [hidden]), ('attn_q', [q, hidden]),
                           ('attn_k', [kv, hidden]), ('attn_v', [kv, hidden]),
                           ('attn_output', [hidden, q]), ('attn_q_norm', [shape['head_dim']]),
                           ('attn_k_norm', [shape['head_dim']]), ('ffn_gate', [inter, hidden]),
                           ('ffn_up', [inter, hidden]), ('ffn_down', [hidden, inter])):
            if shape['family'] == 'qwen3' or part not in HEAD_NORM_PARTS:
                tensors[f'blk.{layer}.{part}.weight'] = dims
    return tensors


def gguf_tensor_name(name, shape):
    """Map a Hugging Face tensor name to GGUF, or None for a tied lm_head.

    A Gemma4 tower tensor or shared-layer key, value, or key norm also maps to None.
    """
    if shape['family'] == gemma4.MODEL_TYPE:
        entry = shape['checkpoint'].get(name)
        if entry is not None:
            return entry[0]
        gemma4.unused_tensor(name, shape)
        return None
    if name == 'model.embed_tokens.weight':
        return 'token_embd.weight'
    if name == 'model.norm.weight':
        return 'output_norm.weight'
    if name == 'lm_head.weight':
        # Tied checkpoints reuse token_embd, as Hugging Face and llama.cpp both do.
        return None if shape['tied'] else 'output.weight'
    match = LAYER_TENSOR.fullmatch(name)
    require(match is not None and int(match[1]) < shape['layers'] and match[2] in LAYER_PARTS
            and (shape['family'] == 'qwen3' or LAYER_PARTS[match[2]] not in HEAD_NORM_PARTS),
            f'unsupported {FAMILIES[shape["family"]]} tensor: {name}')
    return f'blk.{match[1]}.{LAYER_PARTS[match[2]]}.weight'


def interleave_rope_rows(data, heads, head_dim, columns):
    """Reorder F32 projection rows from the Hugging Face Llama order to the llama.cpp order.

    Hugging Face rotates row i of a head with row i + head_dim / 2. llama.cpp and the
    quantized Llama loader rotate rows 2i and 2i + 1. Within each head, new row 2i is
    old row i and new row 2i + 1 is old row i + head_dim / 2.
    """
    row, half = columns * 4, head_dim // 2
    require(head_dim % 2 == 0 and len(data) == heads * head_dim * row,
            'projection size differs from its head layout')
    view, out, position = memoryview(data), bytearray(len(data)), 0
    for head in range(heads):
        for pair in range(half):
            for source in (head * head_dim + pair, head * head_dim + half + pair):
                out[position:position + row] = view[source * row:(source + 1) * row]
                position += row
    return bytes(out)


def gguf_tensor_data(target, data, shape):
    """The bytes a GGUF tensor stores for the F32 bytes of its checkpoint tensor."""
    if shape['family'] == 'llama':
        part = target.split('.')[-2]
        if part == 'attn_q':
            return interleave_rope_rows(data, shape['heads'], shape['head_dim'], shape['hidden'])
        if part == 'attn_k':
            return interleave_rope_rows(data, shape['kv_heads'], shape['head_dim'], shape['hidden'])
    return data


def parse_json_object(raw, label):
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exception:
        raise ValueError(f'invalid {label} JSON') from exception
    require(isinstance(value, dict), f'invalid {label}')
    return value


def merge_text(entry):
    if isinstance(entry, str):
        parts = entry.split(' ')
        require(len(parts) == 2 and all(parts), 'invalid tokenizer merge')
        return entry
    require(isinstance(entry, list) and len(entry) == 2
            and all(isinstance(part, str) and part for part in entry), 'invalid tokenizer merge')
    # As gguf-py does: a space inside a list-form part becomes U+0120 so the pair stays two parts.
    return ' '.join(part.replace(' ', 'Ġ') for part in entry)


def token_content(value):
    if isinstance(value, dict):
        value = value.get('content')
    require(isinstance(value, str) and value, 'invalid special token')
    return value


def optional_token_id(config, field, vocab_size):
    value = config.get(field)
    if value is None:
        return None
    require(type(value) is int and 0 <= value < vocab_size, f'invalid config {field}')
    return value


# llama.cpp pre-tokenizer of a Llama-family byte-level BPE tokenizer, keyed by the exact
# tokenizer.json pre_tokenizer value. An unknown layout has no verified llama.cpp name.
LLAMA_PRE_TOKENIZERS = (
    ('smollm', {'type': 'Sequence', 'pretokenizers': [
        {'type': 'Digits', 'individual_digits': True},
        {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}]}),
)


def pre_tokenizer_name(tokenizer, family):
    if family != 'llama':
        return 'qwen2'
    for name, layout in LLAMA_PRE_TOKENIZERS:
        if tokenizer.get('pre_tokenizer') == layout and tokenizer.get('normalizer') is None:
            return name
    raise ValueError('unsupported Llama tokenizer pre-tokenizer')


# llama.cpp renders these Gemma 4 markup tokens as text so that its chat parser reads them;
# the llama.cpp converter stores them as user-defined tokens.
GEMMA4_VISIBLE_TOKENS = {'<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>',
                         '<|tool_response>', '<tool_response|>', '<|"|>'}
# The score llama.cpp LlamaHfVocab gives every token of a Hugging Face BPE tokenizer.
GEMMA4_TOKEN_SCORE = -1000.0
BYTE_TOKEN = re.compile(r'<0x[0-9A-Fa-f]{2}>')


def tokenizer_metadata(tokenizer_bytes, tokenizer_config_bytes, config):
    """GGUF tokenizer metadata for a byte-level BPE tokenizer, as llama.cpp reads it.

    A Gemma4 tokenizer is a byte-fallback BPE tokenizer that llama.cpp loads as the
    gemma4 model: it needs scores, token types, merges, and a leading BOS token.
    """
    tokenizer = parse_json_object(tokenizer_bytes, 'tokenizer')
    family = config.get('model_type')
    gemma = family == gemma4.MODEL_TYPE
    # A Gemma 4 root config keeps the text vocabulary and token ids in text_config.
    ids_config = config['text_config'] if gemma else config
    tokenizer_config = parse_json_object(tokenizer_config_bytes, 'tokenizer config')
    vocab_size = ids_config['vocab_size']
    model = tokenizer.get('model')
    require(isinstance(model, dict) and model.get('type') == 'BPE', 'releases need a BPE tokenizer')
    if gemma:
        decoder = tokenizer.get('decoder')
        require(model.get('byte_fallback') is True and isinstance(decoder, dict)
                and decoder.get('type') == 'Sequence',
                'Gemma4 releases need a byte-fallback BPE tokenizer')
    vocab = model.get('vocab')
    require(isinstance(vocab, dict) and vocab, 'invalid tokenizer vocabulary')
    tokens, types = [None] * vocab_size, [None] * vocab_size
    for text, index in vocab.items():
        require(type(index) is int and 0 <= index < vocab_size, 'tokenizer id exceeds vocab_size')
        require(tokens[index] is None, 'duplicate tokenizer id')
        tokens[index] = text
        types[index] = TOKEN_BYTE if gemma and BYTE_TOKEN.fullmatch(text) else TOKEN_NORMAL
    added = tokenizer.get('added_tokens', [])
    require(isinstance(added, list), 'invalid tokenizer added_tokens')
    for entry in added:
        require(isinstance(entry, dict) and type(entry.get('id')) is int
                and isinstance(entry.get('content'), str) and entry['content']
                and type(entry.get('special')) is bool, 'invalid tokenizer added token')
        index = entry['id']
        require(0 <= index < vocab_size, 'added token id exceeds vocab_size')
        require(tokens[index] in (None, entry['content']), 'added token conflicts with the vocabulary')
        in_vocab = tokens[index] is not None
        tokens[index] = entry['content']
        if entry['special']:
            types[index] = TOKEN_CONTROL
        elif not (gemma and in_vocab):
            # A Gemma4 non-special token of the model vocabulary stays a normal token.
            types[index] = TOKEN_USER_DEFINED
    for index in range(vocab_size):
        if tokens[index] is None:
            tokens[index], types[index] = f'[PAD{index}]', PAD_TOKEN_TYPE
        elif gemma and tokens[index] in GEMMA4_VISIBLE_TOKENS:
            types[index] = TOKEN_USER_DEFINED
    ids = {text: index for index, text in enumerate(tokens)}
    require(len(ids) == vocab_size, 'tokenizer token strings must be unique')
    merges = model.get('merges')
    require(isinstance(merges, list) and merges, 'invalid tokenizer merges')
    merges = [merge_text(entry) for entry in merges]

    def special(name):
        value = tokenizer_config.get(name)
        if value is None:
            return None
        text = token_content(value)
        require(text in ids, f'{name} is not in the tokenizer vocabulary')
        return ids[text]

    bos = special('bos_token') if gemma else None
    if bos is None:
        bos = optional_token_id(ids_config, 'bos_token_id', vocab_size)
    eos = special('eos_token')
    if eos is None:
        eos = optional_token_id(ids_config, 'eos_token_id', vocab_size)
    pad = special('pad_token')
    if pad is None:
        pad = optional_token_id(ids_config, 'pad_token_id', vocab_size) if gemma else bos
    if gemma:
        metadata = [
            ('tokenizer.ggml.model', STRING, gemma4.MODEL_TYPE),
            ('tokenizer.ggml.tokens', ARRAY, (STRING, tokens)),
            ('tokenizer.ggml.scores', ARRAY, (FLOAT32, [GEMMA4_TOKEN_SCORE] * vocab_size)),
            ('tokenizer.ggml.token_type', ARRAY, (INT32, types)),
            ('tokenizer.ggml.merges', ARRAY, (STRING, merges)),
        ]
    else:
        metadata = [
            ('tokenizer.ggml.model', STRING, 'gpt2'),
            ('tokenizer.ggml.pre', STRING, pre_tokenizer_name(tokenizer, family)),
            ('tokenizer.ggml.tokens', ARRAY, (STRING, tokens)),
            ('tokenizer.ggml.token_type', ARRAY, (INT32, types)),
            ('tokenizer.ggml.merges', ARRAY, (STRING, merges)),
        ]
    # A Llama-family or Gemma4 tokenizer names its unknown token; llama.cpp reads it here.
    unknown = special('unk_token') if family in ('llama', gemma4.MODEL_TYPE) else None
    for key, value in (('bos_token_id', bos), ('eos_token_id', eos),
                       ('unknown_token_id', unknown), ('padding_token_id', pad)):
        if value is not None:
            metadata.append((f'tokenizer.ggml.{key}', UINT32, value))
    if gemma:
        # As the llama.cpp converter writes it: Gemma 4 prompts start with BOS.
        metadata += [('tokenizer.ggml.add_bos_token', BOOL, True),
                     ('tokenizer.ggml.add_space_prefix', BOOL, False)]
    else:
        metadata.append(('tokenizer.ggml.add_bos_token', BOOL,
                         bool(tokenizer_config.get('add_bos_token', False))))
    template = tokenizer_config.get('chat_template')
    if template is not None:
        require(isinstance(template, str) and template, 'chat_template must be a string')
        metadata.append(('tokenizer.chat_template', STRING, template))
    return metadata


def model_metadata(shape, name):
    family = shape['family']
    metadata = [
        ('general.architecture', STRING, family),
        ('general.name', STRING, name),
        ('general.file_type', UINT32, 0),
    ]
    if family == 'qwen3':
        # quantized.rs requires F32 compute; otherwise its loader builds F16 RoPE tables.
        metadata.append(('general.dtype', UINT32, 0))
    metadata.append(('general.alignment', UINT32, ALIGNMENT))
    if family == gemma4.MODEL_TYPE:
        return metadata + gemma4_model_metadata(shape)
    if family == 'llama':
        metadata.append(('llama.vocab_size', UINT32, shape['vocab']))
    metadata += [
        (f'{family}.block_count', UINT32, shape['layers']),
        (f'{family}.context_length', UINT32, shape['context']),
        (f'{family}.embedding_length', UINT32, shape['hidden']),
        (f'{family}.feed_forward_length', UINT32, shape['intermediate']),
        (f'{family}.attention.head_count', UINT32, shape['heads']),
        (f'{family}.attention.head_count_kv', UINT32, shape['kv_heads']),
    ]
    if family == 'qwen3':
        # llama.cpp defaults both to hidden / heads, which differs from Qwen3 head_dim.
        metadata += [('qwen3.attention.key_length', UINT32, shape['head_dim']),
                     ('qwen3.attention.value_length', UINT32, shape['head_dim'])]
    else:
        # The quantized Llama loader sizes its RoPE tables from this key.
        metadata.append(('llama.rope.dimension_count', UINT32, shape['head_dim']))
    metadata += [
        (f'{family}.rope.freq_base', FLOAT32, shape['rope_theta']),
        (f'{family}.attention.layer_norm_rms_epsilon', FLOAT32, shape['rms_norm_eps']),
    ]
    return metadata


def gemma4_model_metadata(shape):
    """The gemma4.* keys the llama.cpp converter writes and quantized_gemma4.rs checks."""
    layers = shape['layers']
    widths = [gemma4.intermediate_at(shape, layer) for layer in range(layers)]
    if shape['double_wide']:
        # As the converter writes it: one INT32 width per layer.
        feed_forward = ('gemma4.feed_forward_length', ARRAY, (INT32, widths))
    else:
        feed_forward = ('gemma4.feed_forward_length', UINT32, shape['intermediate'])
    return [
        ('gemma4.block_count', UINT32, layers),
        ('gemma4.context_length', UINT32, shape['context']),
        ('gemma4.embedding_length', UINT32, shape['hidden']),
        feed_forward,
        ('gemma4.attention.head_count', UINT32, shape['heads']),
        ('gemma4.attention.head_count_kv', UINT32, shape['kv_heads']),
        ('gemma4.attention.key_length', UINT32, shape['global_head_dim']),
        ('gemma4.attention.value_length', UINT32, shape['global_head_dim']),
        ('gemma4.attention.key_length_swa', UINT32, shape['head_dim']),
        ('gemma4.attention.value_length_swa', UINT32, shape['head_dim']),
        # Global layers rotate through rope_freqs.weight, so the count is the full head.
        ('gemma4.rope.dimension_count', UINT32, shape['global_head_dim']),
        ('gemma4.rope.dimension_count_swa', UINT32, shape['head_dim']),
        ('gemma4.rope.freq_base', FLOAT32, shape['rope_theta']),
        ('gemma4.rope.freq_base_swa', FLOAT32, shape['rope_local_theta']),
        ('gemma4.attention.layer_norm_rms_epsilon', FLOAT32, shape['rms_norm_eps']),
        ('gemma4.attention.sliding_window', UINT32, shape['sliding_window']),
        ('gemma4.attention.sliding_window_pattern', ARRAY, (BOOL, list(shape['sliding']))),
        ('gemma4.attention.shared_kv_layers', UINT32, shape['kv_shared']),
        ('gemma4.embedding_length_per_layer_input', UINT32, shape['ple_dim']),
        ('gemma4.final_logit_softcapping', FLOAT32, shape['softcap']),
    ]


def embedding_rows(shape):
    """Row lengths of the tensors that --token-embedding-type sets."""
    if shape['family'] == gemma4.MODEL_TYPE:
        return [shape['hidden'], shape['layers'] * shape['ple_dim']]
    return [shape['hidden']]


def quantizer_arguments(shape, quantization):
    """llama-quantize options. A forced K type fails on a row that is not whole K blocks,
    so such a Llama or Gemma4 embedding gets the fallback of that K type instead."""
    spec = QUANTIZATIONS[quantization]
    if shape['family'] != 'qwen3' and any(row % K_QUANT_BLOCK for row in embedding_rows(shape)):
        return list(spec['fallback_arguments'])
    return list(spec['arguments'])


def f32_bits(value):
    return struct.pack('<f', value)


def validate_release_gguf(header, file_size, shape, quantization):
    """Mirror of quantized.rs validate, plus llama.cpp tokenizer presence."""
    spec = QUANTIZATIONS[quantization]
    metadata = header['metadata']
    family = shape['family']

    def typed(key, value_type):
        entry = metadata.get(key)
        return entry[1] if entry is not None and entry[0] == value_type else None

    require(typed('general.architecture', STRING) == family, f'GGUF architecture must be {family}')
    require(typed('general.file_type', UINT32) == spec['file_type'],
            'GGUF file type differs from the release quantization')
    if family == gemma4.MODEL_TYPE:
        validate_gemma4_metadata(metadata, typed, shape)
    else:
        validate_decoder_metadata(metadata, typed, shape)
    tokens = typed('tokenizer.ggml.tokens', ARRAY)
    model = gemma4.MODEL_TYPE if family == gemma4.MODEL_TYPE else 'gpt2'
    require(typed('tokenizer.ggml.model', STRING) == model and tokens is not None
            and tokens[0] == STRING and len(tokens[1]) == shape['vocab'],
            'GGUF tokenizer metadata is missing or differs from config.json')
    if family == gemma4.MODEL_TYPE:
        # llama.cpp fails to load a gemma4 tokenizer without merges.
        merges = typed('tokenizer.ggml.merges', ARRAY)
        scores = typed('tokenizer.ggml.scores', ARRAY)
        types = typed('tokenizer.ggml.token_type', ARRAY)
        require(merges is not None and merges[0] == STRING and merges[1]
                and scores is not None and scores[0] == FLOAT32 and len(scores[1]) == shape['vocab']
                and types is not None and types[0] == INT32 and len(types[1]) == shape['vocab'],
                'GGUF tokenizer metadata is missing or differs from config.json')
    expected = expected_tensors(shape)
    tensors = header['tensors']
    require(len(tensors) == len(expected) and {item['name'] for item in tensors} == set(expected),
            f'GGUF tensor names differ from the {FAMILIES[family]} layout')
    primary_seen, spans, start = False, [], header['data_offset']
    for item in tensors:
        name, dims = item['name'], list(reversed(item['dims']))
        require(dims == expected[name], f'GGUF tensor {name} shape differs from config.json')
        ggml_type = item['type']
        if len(dims) == 1 or (family == gemma4.MODEL_TYPE and name in gemma4.UNQUANTIZED_MATRICES):
            valid = ggml_type == GGML_F32
        else:
            short_row = family != 'qwen3' and dims[1] % K_QUANT_BLOCK != 0
            valid = len(dims) == 2 and ggml_type in spec['fallback' if short_row else 'matrix']
        require(valid, f'GGUF tensor {name} dtype differs from {spec["format"]}')
        primary_seen |= ggml_type == spec['primary']
        require(item['offset'] % header['alignment'] == 0, f'GGUF tensor {name} is misaligned')
        begin = start + item['offset']
        end = begin + tensor_bytes(dims, ggml_type)
        require(end <= file_size, f'GGUF tensor {name} bytes lie outside the file')
        spans.append((begin, end, name))
    require(primary_seen, 'GGUF lacks its primary quantized tensor type')
    spans.sort()
    for (_, end, first), (begin, _, second) in zip(spans, spans[1:]):
        require(begin >= end, f'GGUF tensors {first} and {second} overlap')


def validate_gemma4_metadata(metadata, typed, shape):
    """Mirror of quantized_gemma4.rs gguf::validate for the gemma4.* keys."""
    require(not any(key.startswith('gemma4.rope.scaling.') for key in metadata),
            'GGUF gemma4.rope.scaling.* is unsupported')
    for suffix, expected in (
            ('block_count', shape['layers']), ('context_length', shape['context']),
            ('embedding_length', shape['hidden']), ('attention.head_count', shape['heads']),
            ('attention.head_count_kv', shape['kv_heads']),
            ('attention.key_length', shape['global_head_dim']),
            ('attention.value_length', shape['global_head_dim']),
            ('attention.key_length_swa', shape['head_dim']),
            ('attention.value_length_swa', shape['head_dim']),
            ('rope.dimension_count', shape['global_head_dim']),
            ('rope.dimension_count_swa', shape['head_dim']),
            ('attention.sliding_window', shape['sliding_window']),
            ('attention.shared_kv_layers', shape['kv_shared']),
            ('embedding_length_per_layer_input', shape['ple_dim'])):
        require(typed(f'gemma4.{suffix}', UINT32) == expected,
                f'GGUF gemma4.{suffix} differs from config.json')
    for suffix, expected in (('vocab_size', shape['vocab']), ('expert_count', 0),
                             ('expert_used_count', 0)):
        require(f'gemma4.{suffix}' not in metadata or typed(f'gemma4.{suffix}', UINT32) == expected,
                f'GGUF gemma4.{suffix} differs from config.json')
    key = 'gemma4.feed_forward_length'
    widths = [gemma4.intermediate_at(shape, layer) for layer in range(shape['layers'])]
    entry = metadata.get(key)
    if entry is not None and entry[0] == UINT32:
        valid = all(width == entry[1] for width in widths)
    else:
        array = typed(key, ARRAY)
        valid = array is not None and array[0] in (UINT32, INT32) and array[1] == widths
    require(valid, f'GGUF {key} differs from config.json')
    key = 'gemma4.attention.sliding_window_pattern'
    pattern = typed(key, ARRAY)
    require(pattern is not None and pattern[0] == BOOL and pattern[1] == shape['sliding'],
            f'GGUF {key} differs from config.json')
    for suffix, expected in (('rope.freq_base', shape['rope_theta']),
                             ('rope.freq_base_swa', shape['rope_local_theta']),
                             ('attention.layer_norm_rms_epsilon', shape['rms_norm_eps']),
                             ('final_logit_softcapping', shape['softcap'])):
        value = typed(f'gemma4.{suffix}', FLOAT32)
        require(value is not None and f32_bits(value) == f32_bits(expected),
                f'GGUF gemma4.{suffix} differs from config.json')


def validate_decoder_metadata(metadata, typed, shape):
    """Mirror of quantized.rs validate for the qwen3.* and llama.* keys."""
    family = shape['family']
    required = [('block_count', shape['layers']), ('embedding_length', shape['hidden']),
                ('feed_forward_length', shape['intermediate']),
                ('attention.head_count', shape['heads']),
                ('attention.head_count_kv', shape['kv_heads']),
                ('context_length', shape['context'])]
    # Keys the loader does not need. A present key must still agree with config.json.
    optional = []
    if family == 'qwen3':
        require(typed('general.dtype', UINT32) == 0, 'GGUF must declare F32 compute (general.dtype = 0)')
        required += [('attention.key_length', shape['head_dim']),
                     ('attention.value_length', shape['head_dim'])]
    else:
        require(not any(k.startswith('llama.rope.scaling.') for k in metadata),
                'GGUF llama.rope.scaling.* is unsupported')
        required += [('rope.dimension_count', shape['head_dim']), ('vocab_size', shape['vocab'])]
        optional += [('attention.key_length', shape['head_dim']),
                     ('attention.value_length', shape['head_dim']),
                     ('expert_count', 0), ('expert_used_count', 0)]
    for suffix, expected in required:
        require(typed(f'{family}.{suffix}', UINT32) == expected,
                f'GGUF {family}.{suffix} differs from config.json')
    for suffix, expected in optional:
        require(f'{family}.{suffix}' not in metadata or typed(f'{family}.{suffix}', UINT32) == expected,
                f'GGUF {family}.{suffix} differs from config.json')
    for suffix, expected in (('rope.freq_base', shape['rope_theta']),
                             ('attention.layer_norm_rms_epsilon', shape['rms_norm_eps'])):
        value = typed(f'{family}.{suffix}', FLOAT32)
        require(value is not None and f32_bits(value) == f32_bits(expected),
                f'GGUF {family}.{suffix} differs from config.json')


# Verified sources.

class Source:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def open_regular(path, dir_fd=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0)
    try:
        descriptor = os.open(path, flags, dir_fd=dir_fd)
    except OSError as exception:
        raise ValueError(f'cannot safely open {Path(path).name}') from exception
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        os.close(descriptor)
        raise ValueError(f'{Path(path).name} must be a regular file')
    return descriptor, info


def read_exact(descriptor, count):
    data = bytearray()
    while len(data) < count:
        chunk = os.read(descriptor, count - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def safetensors_layout(path, pin):
    """Tensor names, dtypes, and shapes from one shard header. The full pinned read
    later must parse to exactly this layout."""
    descriptor, info = open_regular(path)
    try:
        require(info.st_size == pin['size'], f'{path.name} size mismatch')
        prefix = read_exact(descriptor, 8)
        require(len(prefix) == 8, 'invalid safetensors header')
        size = struct.unpack('<Q', prefix)[0]
        require(0 < size <= merge.MAX_HEADER_BYTES and size <= info.st_size - 8,
                'invalid safetensors header size')
        raw = read_exact(descriptor, size)
        require(len(raw) == size, 'truncated safetensors header')
    finally:
        os.close(descriptor)
    header = parse_json_object(raw, 'safetensors header')
    header.pop('__metadata__', None)
    layout = {}
    for name, entry in header.items():
        require(isinstance(entry, dict) and isinstance(entry.get('dtype'), str)
                and isinstance(entry.get('shape'), list)
                and all(type(d) is int and d >= 0 for d in entry['shape']),
                f'invalid safetensors entry: {name}')
        layout[name] = (entry['dtype'], entry['shape'])
    return layout


def metadata_pins(pin):
    return {name: entry for name, entry in sorted(pin['files'].items())
            if entry['role'] == 'metadata' and name != INDEX_FILE}


def reject_unverified_weights(folder, allowed):
    for path in folder.iterdir():
        if path.name.endswith(('.safetensors', '.safetensors.index.json', '.gguf')):
            require(path.name in allowed, 'unverified weight file in source directory')


def pinned_base(manifest, key):
    require(key in manifest['models'], 'unknown base model')
    pin = manifest['models'][key]
    require(pin['model_type'] in FAMILIES, 'quantized releases require a pinned Qwen3, Llama, or Gemma4 base')
    return pin


def load_merged(folder, manifest, base_model):
    raw = merge.read_regular(folder / MERGED_MANIFEST_FILE, merge.MAX_RECORD_BYTES)
    record = parse_json_object(raw, 'merged manifest')
    require(set(record) == MERGED_KEYS, 'invalid merged manifest fields')
    require(raw == merge.canonical_json(record), 'merged manifest is not canonical')
    require(record['format'] == merge.MERGED_FORMAT and record['quality_accepted'] is False,
            'source needs an unaccepted tack-merged-checkpoint-v1 manifest')
    require(base_model in (None, record['base_model']), 'merged base model differs from --base-model')
    pin = pinned_base(manifest, record['base_model'])
    base_weights_sha256 = model_assets.weights_sha256(pin)
    require(record['base_revision'] == pin['revision']
            and record['base_weights_sha256'] == base_weights_sha256, 'merged base identity mismatch')
    adapter_record = record['adapter']
    require(isinstance(adapter_record, dict) and set(adapter_record) == {'config', 'sha256', 'size'},
            'invalid merged adapter provenance')
    adapter = merge.validate_adapter_config(adapter_record['config'])
    require(type(adapter_record['size']) is int and 0 < adapter_record['size'] <= merge.MAX_ADAPTER_BYTES
            and isinstance(adapter_record['sha256'], str)
            and SHA256.fullmatch(adapter_record['sha256']) is not None, 'invalid merged adapter pin')
    require(record['source_weights_sha256'] == merge.effective_weights_sha256(
        base_weights_sha256, adapter_record['sha256'], adapter), 'merged source identity mismatch')
    require(isinstance(record['training_manifest_sha256'], str)
            and SHA256.fullmatch(record['training_manifest_sha256']) is not None,
            'invalid merged training manifest digest')
    require(record['dtype'] == 'F32' and type(record['nonfinite_values']) is int
            and record['nonfinite_values'] == 0
            and record['arithmetic'] in ARITHMETIC
            and type(record['forward_parity_checked']) is bool, 'invalid merged checkpoint fields')
    files = record['files']
    shards = model_assets.weight_files(pin)
    sharded = shards != ['model.safetensors']
    metadata = metadata_pins(pin)
    require(isinstance(files, dict)
            and set(files) == set(shards) | set(metadata) | ({INDEX_FILE} if sharded else set()),
            'merged files differ from the pinned base layout')
    for name, entry in files.items():
        require(isinstance(entry, dict) and set(entry) == {'role', 'sha256', 'size'}
                and type(entry['size']) is int and entry['size'] > 0
                and isinstance(entry['sha256'], str) and SHA256.fullmatch(entry['sha256']) is not None,
                f'invalid merged file pin: {name}')
    for name in shards:
        require(files[name]['role'] == 'weights' and files[name]['size'] <= merge.shard_limit(name),
                f'invalid merged weight pin: {name}')
    for name, entry in metadata.items():
        require(files[name] == entry, f'merged checkpoint changed pinned base file: {name}')
    if sharded:
        require(files[INDEX_FILE]['role'] == 'metadata'
                and files[INDEX_FILE]['size'] <= model_assets.INDEX_LIMIT, 'invalid merged index pin')
    require(record['merged_weights_sha256'] == model_assets.weights_sha256({'files': files}),
            'merged weights identity mismatch')
    config_bytes = merge.read_regular(folder / 'config.json', model_assets.METADATA_LIMIT,
                                      metadata['config.json'])
    targets = merge.expected_adapter_shapes(config_bytes, adapter)
    require(record['merged_tensors'] == sorted(f'{prefix}.weight' for prefix in targets),
            'merged tensors differ from the adapter targets')
    reject_unverified_weights(folder, set(files))
    return Source(
        kind='merged', folder=folder, base_model=record['base_model'], pin=pin,
        base_weights_sha256=base_weights_sha256, config_bytes=config_bytes,
        shards=[(name, files[name]) for name in shards], dtypes=('F32',), sharded=sharded,
        index_pin=files.get(INDEX_FILE), metadata=metadata,
        adapter={'config': adapter, 'size': adapter_record['size'],
                 'sha256': adapter_record['sha256'],
                 'training_manifest_sha256': record['training_manifest_sha256'],
                 'merged_manifest_sha256': hashlib.sha256(raw).hexdigest()})


def load_training_export(folder, manifest_path, base_model, backend):
    plan = merge.load_export(folder, manifest_path, backend)
    require(base_model in (None, plan.record['base_model']), 'export base model differs from --base-model')
    pin = plan.pin
    reject_unverified_weights(folder, set(plan.record['files']))
    return Source(
        kind='export', folder=folder, base_model=plan.record['base_model'], pin=pin,
        base_weights_sha256=plan.base_weights_sha256, config_bytes=plan.config_bytes,
        shards=[(name, pin['files'][name]) for name in plan.shards],
        dtypes=tuple(merge.DTYPE_SIZES), sharded=plan.sharded, index_pin=None,
        metadata=metadata_pins(pin), plan=plan,
        adapter={'config': plan.adapter, 'size': plan.adapter_pin['size'],
                 'sha256': plan.adapter_pin['sha256'],
                 'training_manifest_sha256': plan.record_sha256})


def load_base(folder, manifest, base_model):
    if base_model is None:
        digest = hashlib.sha256(merge.read_regular(folder / 'config.json',
                                                   model_assets.METADATA_LIMIT)).hexdigest()
        candidates = [key for key, model in manifest['models'].items()
                      if model['model_type'] in FAMILIES
                      and model['files']['config.json']['sha256'] == digest]
        require(len(candidates) == 1, 'cannot identify one pinned base model; pass --base-model')
        base_model = candidates[0]
    pin = pinned_base(manifest, base_model)
    reject_unverified_weights(folder, set(pin['files']))
    shards = model_assets.weight_files(pin)
    sharded = shards != ['model.safetensors']
    if sharded:
        model_assets.inspect_sharded_index(folder, pin)
    metadata = metadata_pins(pin)
    config_bytes = merge.read_regular(folder / 'config.json', model_assets.METADATA_LIMIT,
                                      metadata['config.json'])
    return Source(
        kind='base', folder=folder, base_model=base_model, pin=pin,
        base_weights_sha256=model_assets.weights_sha256(pin), config_bytes=config_bytes,
        shards=[(name, pin['files'][name]) for name in shards], dtypes=tuple(merge.DTYPE_SIZES),
        sharded=sharded, index_pin=None, metadata=metadata, adapter=None)


def load_source(folder, manifest_path, base_model=None, backend=None):
    """Verify the source before any output exists."""
    folder = Path(folder)
    require(not folder.is_symlink() and folder.is_dir(), 'source must be a regular directory')
    merged = os.path.lexists(folder / MERGED_MANIFEST_FILE)
    training = os.path.lexists(folder / TRAINING_RECORD_FILE)
    require(not (merged and training), 'source must not hold both merged.json and training.json')
    if training:
        source = load_training_export(folder, manifest_path, base_model, backend)
    else:
        manifest = model_assets.load_manifest(Path(manifest_path))
        source = load_merged(folder, manifest, base_model) if merged else load_base(folder, manifest, base_model)
    source.backend = source.plan.backend if source.kind == 'export' else (
        backend or merge.default_backend())
    source.shape = config_shape(source.config_bytes)
    require(source.shape['family'] == source.pin['model_type'],
            'config.json model_type differs from the pinned base')
    tokenizer_bytes = merge.read_regular(folder / 'tokenizer.json', model_assets.METADATA_LIMIT,
                                         source.metadata['tokenizer.json'])
    tokenizer_config_bytes = merge.read_regular(folder / 'tokenizer_config.json',
                                                model_assets.METADATA_LIMIT,
                                                source.metadata['tokenizer_config.json'])
    source.tokenizer = tokenizer_metadata(tokenizer_bytes, tokenizer_config_bytes,
                                          source.shape['config'])
    source.layouts = [(name, safetensors_layout(folder / name, pin)) for name, pin in source.shards]
    source.tensors = gguf_tensor_plan(source.layouts, source.shape)
    return source


def gguf_tensor_plan(layouts, shape):
    """GGUF tensors in streaming order: shard by shard, sorted names within a shard."""
    expected = expected_tensors(shape)
    seen, plan = set(), []
    for _, layout in layouts:
        for name in sorted(layout):
            require(name not in seen, f'duplicate tensor across shards: {name}')
            seen.add(name)
            target = gguf_tensor_name(name, shape)
            if target is None:
                if shape['family'] == gemma4.MODEL_TYPE:
                    dims = gemma4.unused_tensor(name, shape)
                    require(dims is None or layout[name][1] == dims,
                            f'tensor shape differs from config.json: {name}')
                continue
            require(target in expected and layout[name][1] == expected[target],
                    f'tensor shape differs from config.json: {name}')
            plan.append((target, expected[target], GGML_F32))
    if shape['family'] == gemma4.MODEL_TYPE:
        # Not a checkpoint tensor: llama.cpp reads the proportional RoPE from it.
        plan.append((gemma4.ROPE_FREQS, expected[gemma4.ROPE_FREQS], GGML_F32))
    require(sorted(name for name, _, _ in plan) == sorted(expected),
            f'checkpoint tensors differ from the {FAMILIES[shape["family"]]} layout')
    return plan


def widened_tensors(tensors, backend):
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        data = merge.to_f32(dtype, data)
        bad = backend.nonfinite(data)
        require(bad == 0, f'checkpoint has {bad} nonfinite values in {name}')
        yield name, shape, data


def source_tensors(source, evidence):
    """Yield (GGUF name, F32 bytes) one tensor at a time.

    For a training export this also rebuilds the merged checkpoint pins that
    merge_adapter.py would write, without writing them, and stores them in evidence.
    """
    produced, payload, merged_names = {}, 0, []
    for (shard, pin), (_, layout) in zip(source.shards, source.layouts):
        raw = merge.read_regular(source.folder / shard, merge.shard_limit(shard), pin)
        tensors = merge.parse_safetensors(raw, source.dtypes)
        require({name: (dtype, shape) for name, (dtype, shape, _) in tensors.items()} == layout,
                f'{shard} changed while the release was built')
        for name in tensors:
            produced[name] = shard
        header, size, sizes = merge.safetensors_header(
            {name: shape for name, (_, shape, _) in tensors.items()})
        payload += size
        digest = hashlib.sha256(header)
        if source.kind == 'export':
            stream = merge.merged_tensors(source.plan, tensors, merged_names)
        else:
            stream = widened_tensors(tensors, source.backend)
        for name, _, data in stream:
            require(len(data) == sizes[name], f'tensor size differs: {name}')
            digest.update(data)
            target = gguf_tensor_name(name, source.shape)
            if target is not None:
                yield target, gguf_tensor_data(target, data, source.shape)
        evidence['files'][shard] = {'role': 'weights', 'sha256': digest.hexdigest(),
                                    'size': len(header) + size}
        del raw, tensors
    evidence.update(produced=produced, payload=payload, merged_names=merged_names)
    if source.shape['family'] == gemma4.MODEL_TYPE:
        freqs = gemma4.rope_freqs(source.shape)
        yield gemma4.ROPE_FREQS, struct.pack(f'<{len(freqs)}f', *freqs)


def merged_manifest_sha256(source, evidence):
    """Digest of the merged.json merge_adapter.py writes for the same export and backend."""
    files = dict(evidence['files'])
    files.update(source.metadata)
    if source.sharded:
        index = merge.merged_index(evidence['payload'], evidence['produced'])
        files[INDEX_FILE] = {'role': 'metadata', 'sha256': hashlib.sha256(index).hexdigest(),
                             'size': len(index)}
    record = merge.merged_manifest(source.plan, files, evidence['merged_names'])
    return hashlib.sha256(merge.canonical_json(record)).hexdigest()


def check_merged_index(source, evidence):
    raw = merge.read_regular(source.folder / INDEX_FILE, model_assets.INDEX_LIMIT, source.index_pin)
    require(raw == merge.merged_index(evidence['payload'], evidence['produced']),
            'merged safetensors index differs from its shards')


# Output.

class ReleaseDirectory(merge.OutputDirectory):
    """OutputDirectory that also adopts quantizer output and publishes without replacement."""

    def __init__(self, output):
        require(os.listdir in os.supports_fd and os.link in os.supports_dir_fd,
                'descriptor-relative directory access is unavailable')
        super().__init__(output)
        self.sibling = None

    def remove(self, name):
        os.unlink(name, dir_fd=self.descriptor)
        self.created.remove(name)

    def publish(self, name, content, role):
        """Write a hidden file, then hard-link it into place; a link never replaces a file."""
        partial = f'.{name}.partial'
        pin = self.write(partial, [content], role)
        os.link(partial, name, src_dir_fd=self.descriptor, dst_dir_fd=self.descriptor,
                follow_symlinks=False)
        self.created.append(name)
        self.remove(partial)
        return pin

    def move_beside(self, name, sibling):
        """Move a file next to the directory; fails if the sibling already exists.

        The parent may be shared, so the file becomes owner-only before it leaves the
        private reserved directory.
        """
        descriptor, _ = open_regular(name, dir_fd=self.descriptor)
        try:
            os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
        try:
            os.link(name, sibling, src_dir_fd=self.descriptor, dst_dir_fd=self.parent,
                    follow_symlinks=False)
        except FileExistsError as exception:
            raise ValueError(f'{sibling} must not exist') from exception
        self.sibling = sibling
        self.remove(name)

    def abort(self):
        # The directory was created exclusively, so every entry in it is ours.
        for name in os.listdir(self.descriptor):
            try:
                os.unlink(name, dir_fd=self.descriptor)
            except OSError:
                pass
        if self.sibling is not None:
            try:
                os.unlink(self.sibling, dir_fd=self.parent)
            except FileNotFoundError:
                pass
        os.close(self.descriptor)
        try:
            os.rmdir(self.name, dir_fd=self.parent)
        except OSError:
            pass
        finally:
            os.close(self.parent)


class HashingReader:
    def __init__(self, stream):
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def read(self, count):
        data = self.stream.read(count)
        self.digest.update(data)
        self.size += len(data)
        return data


def inspect_release_weights(directory, shape, quantization):
    """Parse, check, and hash model.gguf through one no-follow descriptor."""
    descriptor, info = open_regular(RELEASE_WEIGHTS_FILE, dir_fd=directory.descriptor)
    with os.fdopen(descriptor, 'rb', buffering=READ_CHUNK_BYTES) as stream:
        require(0 < info.st_size <= MAX_RELEASE_WEIGHTS_BYTES, 'model.gguf size is out of bounds')
        reader = HashingReader(stream)
        header = read_gguf_header(reader.read)
        while reader.read(READ_CHUNK_BYTES):
            pass
        after = os.fstat(stream.fileno())
    require(reader.size == info.st_size and (after.st_size, after.st_mtime_ns, after.st_ino)
            == (info.st_size, info.st_mtime_ns, info.st_ino), 'model.gguf changed while it was read')
    validate_release_gguf(header, info.st_size, shape, quantization)
    return {'size': reader.size, 'sha256': reader.digest.hexdigest()}


def run_quantizer(quantizer, directory, quantization, shape):
    """Run llama-quantize inside the reserved directory with relative file names."""
    command = [quantizer, *quantizer_arguments(shape, quantization),
               F32_FILE, RELEASE_WEIGHTS_FILE, quantization]
    descriptor = directory.descriptor
    # The child enters the reserved directory by descriptor, so a renamed path cannot redirect it.
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=2, check=False,
                            preexec_fn=lambda: os.fchdir(descriptor))
    require(result.returncode == 0, f'quantizer failed with exit status {result.returncode}')


def resolve_quantizer(quantizer):
    path = shutil.which(str(quantizer))
    require(path is not None, f'quantizer not found: {quantizer}')
    return os.path.abspath(path)


def release_name(source):
    if source.adapter is None:
        return source.base_model
    return f'{source.base_model}-lora-{source.adapter["sha256"][:12]}'


def build_release(source, output, quantization='Q4_K_M', manifest_path=model_assets.MANIFEST,
                  quantizer='llama-quantize', keep_f32=False, base_model=None, backend=None):
    output = Path(output)
    require(quantization in QUANTIZATIONS, 'quantization must be Q4_K_M or Q8_0')
    require(not output.exists() and not output.is_symlink(), 'output directory must not exist')
    quantizer = resolve_quantizer(quantizer)
    source = load_source(source, manifest_path, base_model, backend)
    sibling = f'{output.name}.f32.gguf' if keep_f32 else None
    if sibling is not None:
        require(not os.path.lexists(output.parent / sibling), f'{sibling} must not exist')
    metadata = model_metadata(source.shape, release_name(source)) + source.tokenizer
    header, layout = gguf_header(metadata, source.tensors)
    destination = ReleaseDirectory(output)
    try:
        release_metadata = {}
        for name, pin in source.metadata.items():
            content = merge.read_regular(source.folder / name, model_assets.METADATA_LIMIT, pin)
            written = destination.write(name, [content], 'metadata')
            require(written == pin, f'metadata copy differs from its pin: {name}')
            release_metadata[name] = {'size': pin['size'], 'sha256': pin['sha256']}
        evidence = {'files': {}}
        destination.write(F32_FILE, gguf_chunks(header, layout, source_tensors(source, evidence)),
                          'weights')
        adapter = source.adapter
        if source.kind == 'export':
            adapter = dict(adapter, merged_manifest_sha256=merged_manifest_sha256(source, evidence))
        elif source.kind == 'merged':
            for shard, pin in source.shards:
                require(evidence['files'][shard]['sha256'] == pin['sha256'],
                        f'merged shard is not canonical F32 safetensors: {shard}')
            if source.sharded:
                check_merged_index(source, evidence)
        run_quantizer(quantizer, destination, quantization, source.shape)
        destination.created.append(RELEASE_WEIGHTS_FILE)
        weights = inspect_release_weights(destination, source.shape, quantization)
        if sibling is None:
            destination.remove(F32_FILE)
        else:
            destination.move_beside(F32_FILE, sibling)
        entries = set(os.listdir(destination.descriptor))
        require(entries == set(release_metadata) | {RELEASE_WEIGHTS_FILE},
                'unexpected files in the release directory')
        release = {
            'format': RELEASE_FORMAT,
            'base_model': source.base_model,
            'base_revision': source.pin['revision'],
            'base_weights_sha256': source.base_weights_sha256,
            'adapter': adapter,
            'quantization_format': QUANTIZATIONS[quantization]['format'],
            'weights': weights,
            'metadata': release_metadata,
            'quality_accepted': False,
        }
        content = merge.canonical_json(release)
        require(len(content) <= merge.MAX_RECORD_BYTES, 'release manifest exceeds 1 MiB')
        destination.publish(RELEASE_MANIFEST_FILE, content, 'manifest')
    except BaseException:
        destination.abort()
        raise
    destination.close()
    return release, hashlib.sha256(content).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', required=True, type=Path,
                        help='merged checkpoint, LoRA training export, or pinned base directory')
    parser.add_argument('--output', required=True, type=Path, help='new release directory')
    parser.add_argument('--quantization', choices=sorted(QUANTIZATIONS), default='Q4_K_M')
    parser.add_argument('--manifest', type=Path, default=model_assets.MANIFEST)
    parser.add_argument('--quantizer', default='llama-quantize',
                        help='llama-quantize executable name or path')
    parser.add_argument('--keep-f32', action='store_true',
                        help='keep the F32 GGUF beside the release as <output>.f32.gguf')
    parser.add_argument('--base-model', help='pinned base key, needed when config.json is ambiguous')
    parser.add_argument('--reference-arithmetic', action='store_true',
                        help='merge a training export with the slow pure-Python reference backend')
    args = parser.parse_args(argv)
    backend = merge.PythonBackend() if args.reference_arithmetic else None
    release, digest = build_release(args.source, args.output, args.quantization, args.manifest,
                                    args.quantizer, args.keep_f32, args.base_model, backend)
    print(json.dumps({'release_manifest_sha256': digest,
                      'quantization_format': release['quantization_format'],
                      'weights_sha256': release['weights']['sha256'],
                      'weights_size': release['weights']['size'],
                      'adapter': release['adapter'] is not None,
                      'quality_accepted': False}, sort_keys=True))


if __name__ == '__main__':
    main()

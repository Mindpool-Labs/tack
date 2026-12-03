"""Check development input admission offline; do not run model inference or select a model."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import model_assets

MAX_DATA_BYTES = 134_217_728
DIAGNOSTIC_ANSWER_LIMIT = 64  # Current check-forward batch gate; not a model limit.


def require(condition, message):
    model_assets.require(condition, message)


def development_cases(records):
    selected = [record for record in records if record['split'] == 'development']
    require(bool(selected), 'dataset has no development cases')
    require(len({case['id'] for case in selected}) == len(selected), 'duplicate development case ID')
    return selected


def parse_records(data):
    lines = data.decode('utf-8').split('\n')
    if lines[-1] == '':
        lines.pop()
    return [json.loads(line, object_pairs_hook=model_assets.unique_object) for line in lines]


def answer_ids(question):
    if question['type'] == 'yes_no':
        return ['no', 'yes']
    return [item['id'] for item in question['options' if question['type'] == 'choice' else 'levels']]


def answer_lengths(tokenizer, question, end, special):
    lengths = []
    unique = set()
    for label in answer_ids(question):
        text = json.dumps(label, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e')
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        require(bool(ids) and not set(ids) & special, 'answer contains empty encoding or special tokens')
        sequence = tuple(ids + [end])
        require(sequence not in unique, 'distinct labels have identical answer token sequences')
        unique.add(sequence)
        require(len(sequence) <= 256, 'answer exceeds 256 tokens')
        lengths.append(len(sequence))
    return lengths


def inspect_model(binary, directory, key, pin, cases, tokenizer, config, temporary):
    groups = {}
    failures = []
    admitted = diagnostic_exceeded = 0
    end = tokenizer.token_to_id('<|im_end|>')
    special = {id for id, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    require(end in special and end == config['eos_token_id'], 'end token differs from pinned EOS')
    for case in cases:
        require(case['split'] == 'development', 'non-development case reached model preparation')
        request_path = temporary / 'request.json'
        request_path.write_text(json.dumps(case['request'], ensure_ascii=False), encoding='utf-8')
        result = subprocess.run([str(binary.resolve()), 'prepare', str(directory.resolve()), key, str(request_path)],
                                capture_output=True, text=True, timeout=30)
        prepared = None
        if result.returncode:
            require(not result.stdout and 'exceeds the model input token limit' in result.stderr,
                    'Rust preparation failed outside the input token limit')
        else:
            prepared = json.loads(result.stdout)
            require(prepared['model'] == key and prepared['revision'] == pin['revision'], 'model identity differs')
            require(prepared['format'] == 'tack-single-question-json-label-v1' and prepared['tokenizer_version'] == '0.23.2', 'input format differs')
            require(prepared['tokenizer_sha256'] == pin['files']['tokenizer.json']['sha256'], 'tokenizer hash differs')
            require(prepared['template_sha256'] == pin['files']['tokenizer_config.json']['sha256'], 'template hash differs')
            require([item['question_id'] for item in prepared['questions']] == sorted(case['request']['questions']), 'question IDs differ')
        failed = False
        total_labels = sum(len(answer_ids(question)) for question in case['request']['questions'].values())
        diagnostic_exceeded += int(total_labels > DIAGNOSTIC_ANSWER_LIMIT)
        for index, (question_id, question) in enumerate(sorted(case['request']['questions'].items())):
            group_key = '/'.join([case['source']['kind'], case['source']['dataset'], question['type']])
            group = groups.setdefault(group_key, {'questions': 0, 'admitted': 0, 'rejected': 0,
                                                 'max_admitted_prompt_tokens': 0, 'max_admitted_answer_tokens': 0,
                                                 'admitted_answer_sequences': 0})
            group['questions'] += 1
            reason = None
            if prepared is None:
                reason = 'request_input_token_limit'
            else:
                item = prepared['questions'][index]
                decoded = json.loads(item['messages'][1]['content'])
                require(decoded == {'version': 1, 'state': case['request']['state'], 'questions': {question_id: question}}, 'prepared request differs')
                ids = tokenizer.encode(item['prompt'], add_special_tokens=False).ids
                require(ids == item['token_ids'] and len(ids) == item['token_count'], 'Rust/Python input token IDs differ')
                require(hashlib.sha256(item['prompt'].encode()).hexdigest() == item['prompt_sha256'], 'prompt hash differs')
                require(1 <= len(ids) <= 2048, 'Rust admitted an invalid token count')
                try:
                    lengths = answer_lengths(tokenizer, question, end, special)
                    require(len(ids) + max(lengths) <= config['max_position_embeddings'], 'full sequence exceeds model context')
                except ValueError as error:
                    reason = str(error)
                if reason is None:
                    group['max_admitted_prompt_tokens'] = max(group['max_admitted_prompt_tokens'], len(ids))
                    group['max_admitted_answer_tokens'] = max(group['max_admitted_answer_tokens'], max(lengths))
                    group['admitted_answer_sequences'] += len(lengths)
            if reason is None:
                group['admitted'] += 1
            else:
                failed = True
                group['rejected'] += 1
                failures.append({'case_id': case['id'], 'question_id': question_id, 'reason': reason})
        admitted += int(not failed)
    return {'model': key, 'revision': pin['revision'], 'tokenizer_sha256': pin['files']['tokenizer.json']['sha256'],
            'template_sha256': pin['files']['tokenizer_config.json']['sha256'], 'cases_checked': len(cases),
            'admitted_cases': admitted, 'rejected_cases': len(cases) - admitted,
            'requests_above_diagnostic_answer_limit': diagnostic_exceeded,
            'diagnostic_answer_limit': DIAGNOSTIC_ANSWER_LIMIT,
            'ready_for_check_forward': admitted == len(cases) and diagnostic_exceeded == 0,
            'groups': groups, 'failures': failures, 'inference_run': False}


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    require(importlib.metadata.version('tokenizers') == '0.23.2', 'tokenizers must be 0.23.2')
    # Validate the exact bytes later parsed and hashed, even if the source file changes.
    with args.dataset.open('rb') as source:
        data = source.read(MAX_DATA_BYTES + 1)
    require(len(data) <= MAX_DATA_BYTES, 'dataset exceeds 128 MiB')
    with tempfile.TemporaryDirectory(prefix='tack-development-') as temporary:
        temporary = Path(temporary)
        snapshot = temporary / 'cases.jsonl'
        snapshot.write_bytes(data)
        validation = subprocess.run([str(args.binary.resolve()), 'validate', str(snapshot)], capture_output=True, text=True, timeout=30)
        require(validation.returncode == 0, 'dataset validation failed: ' + validation.stderr)
        summary = json.loads(validation.stdout)
        require(set(summary['splits']) == {'train', 'development', 'calibration', 'test'}, 'dataset must contain all four splits')
        records = parse_records(data)
        cases = development_cases(records)
        manifest = model_assets.load_manifest()
        results = []
        for key, pin in manifest['models'].items():
            model_assets.verify_model(manifest, key, args.directory)
            folder = args.directory / key / pin['revision']
            tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
            tokenizer.no_padding()
            tokenizer.no_truncation()
            config = json.loads((folder / 'config.json').read_text())
            print(f'{key}: checking {len(cases)} development cases', file=sys.stderr, flush=True)
            results.append(inspect_model(args.binary, args.directory, key, pin, cases, tokenizer, config, temporary))
        print(json.dumps({'format': 'tack-development-admission-v1', 'data_sha256': hashlib.sha256(data).hexdigest(),
                          'development_cases': len(cases), 'development_record_sha256': hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
                          'development_record_encoding': 'python-json-sorted-compact-utf8-v1',
                          'development_sources': dict(Counter(case['source']['kind'] for case in cases)),
                          'tokenizer_version': '0.23.2', 'models': results}, indent=2, sort_keys=True))
        if any(result['rejected_cases'] for result in results):
            raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Recompute development metrics offline and check fixed pilot gates; read scores from stdin."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import check_development_admission as admission
import model_assets

MAX_BYTES = 134_217_728


def require(condition, message):
    model_assets.require(condition, message)


def reject_constant(value):
    raise ValueError('nonfinite JSON number: ' + value)


def parse_json(data):
    return json.loads(data, object_pairs_hook=model_assets.unique_object, parse_constant=reject_constant)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_device_backend(device, backend):
    return (device == 'cpu' and backend in ('candle-gemm', 'apple-accelerate')) or \
        (device == 'metal' and backend == 'metal')


def assess(report, uniform):
    """Call only after both reports have been recomputed and verified by Rust."""
    groups = report['groups']
    require(bool(groups) and set(groups) == set(uniform['groups']), 'metric groups differ')
    require({key.rsplit('/', 1)[-1] for key in groups if key.startswith('development/synthetic/')} ==
            {'choice', 'score', 'yes_no'}, 'all three synthetic modes are required')
    gates = {}
    for key, metrics in groups.items():
        require(key.startswith('development/'), 'non-development metric group')
        baseline = uniform['groups'][key]
        require(metrics['questions'] > 0 and metrics['questions'] == baseline['questions'], 'question counts differ')
        require(number(metrics['brier']) and number(baseline['brier']), 'invalid Brier score')
        checks = {'brier_beats_uniform': metrics['brier'] < baseline['brier'],
                  'log_loss_beats_uniform': number(metrics['log_loss']) and number(baseline['log_loss']) and
                  metrics['log_loss'] < baseline['log_loss']}
        if key.startswith('development/synthetic/'):
            checks['accuracy_at_least_95_percent'] = number(metrics['accuracy']) and metrics['accuracy'] >= 0.95
            kinds = ['changed_criteria'] + (['option_order'] if key.endswith('/choice') else [])
            for kind in kinds:
                require(key + '/' + kind in report['diagnostics'], 'missing diagnostic group: ' + key + '/' + kind)
        gates[key] = checks
    for key, metrics in report['diagnostics'].items():
        group, kind = key.rsplit('/', 1)
        require(group in groups and metrics['pairs'] > 0, 'invalid diagnostic group')
        if kind == 'option_order':
            require(number(metrics['top_label_agreement']) and number(metrics['mean_total_variation']), 'invalid option-order metrics')
            gates[key] = {'top_agreement_at_least_95_percent': metrics['top_label_agreement'] >= 0.95,
                          'mean_total_variation_at_most_002': metrics['mean_total_variation'] <= 0.02}
        else:
            require(kind == 'changed_criteria' and metrics['hard_target_pairs'] > 0, 'invalid changed-criteria group')
            gates[key] = {'both_correct_at_least_90_percent': number(metrics['both_correct']) and metrics['both_correct'] >= 0.90}
    return {'gates': gates, 'pilot_gates_pass': all(passed for checks in gates.values() for passed in checks.values())}


def rust(binary, *args, allowed_statuses=(0,)):
    # Weight verification hashes several GiB; keep small data checks on their shorter budget.
    timeout = 300 if args and args[0] == 'verify-trained' else 30
    result = subprocess.run([str(binary.resolve()), *map(str, args)], capture_output=True, timeout=timeout)
    require(result.returncode in allowed_statuses, 'Rust check failed: ' + result.stderr.decode('utf-8', errors='replace'))
    return parse_json(result.stdout)


def core_report(report):
    return {key: value for key, value in report.items() if key != 'input_sha256'}


def same_report(left, right):
    # Python dictionary equality treats True as equal to 1; serialized types must match.
    return json.dumps(core_report(left), sort_keys=True, allow_nan=False) == json.dumps(
        core_report(right), sort_keys=True, allow_nan=False)


def write_jsonl(path, records):
    path.write_text(''.join(json.dumps(record, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
                            for record in records), encoding='utf-8')


def check_identity(binary, scored, manifest, trained_export):
    require(scored['model'] in manifest['models'], 'unreviewed model')
    pin = manifest['models'][scored['model']]
    if 'trained' not in scored:
        require(trained_export is None, 'base scoring cannot be bound to a trained export')
        require(scored['weights_sha256'] == pin['files']['model.safetensors']['sha256'],
                'weights_sha256 differs from the pinned scoring contract')
        return None
    require(trained_export is not None and isinstance(scored['trained'], dict),
            'trained scoring requires an explicit verified export')
    verified = rust(binary, 'verify-trained', trained_export)
    require(json.dumps(scored['trained'], sort_keys=True, allow_nan=False) ==
            json.dumps(verified, sort_keys=True, allow_nan=False), 'trained identity differs from verified export')
    require(verified['base_model'] == scored['model'] and verified['base_revision'] == pin['revision'] and
            verified['base_weights_sha256'] == pin['files']['model.safetensors']['sha256'],
            'trained base identity differs from pinned candidate')
    require(verified['quality_accepted'] is False, 'trained pilot cannot claim accepted quality')
    require(scored['weights_sha256'] == verified['weights_sha256'], 'trained scoring weights differ from export')
    return verified


def check(binary, data, scored, manifest, trained_export=None, *, require_confidence_support=False):
    require(isinstance(scored, dict), 'scoring output must be an object')
    require(isinstance(scored['report'], dict) and isinstance(scored['uniform_report'], dict), 'reports must be objects')
    require(isinstance(scored['predictions'], list), 'predictions must be an array')
    require(scored['format'] == 'tack-development-scoring-v1' and scored['split'] == 'development', 'scoring format differs')
    trained = check_identity(binary, scored, manifest, trained_export)
    pin = manifest['models'][scored['model']]
    for field, expected in [('revision', pin['revision']),
                            ('tokenizer_sha256', pin['files']['tokenizer.json']['sha256']),
                            ('template_sha256', pin['files']['tokenizer_config.json']['sha256']),
                            ('input_format', 'tack-single-question-json-label-v1'), ('tokenizer_version', '0.23.2'),
                            ('score_format', 'tack-answer-sequence-logsum-v1'), ('runtime', 'candle-0.11.0'),
                            ('precision', 'f32')]:
        require(scored[field] == expected, field + ' differs from the pinned scoring contract')
    require(valid_device_backend(scored['device'], scored['cpu_backend']), 'unsupported device/backend pair')
    require(scored['calibrated'] is False and scored['prefix_cache_reused'] is True, 'scoring mode differs')
    digest = hashlib.sha256(data).hexdigest()
    require(scored['report']['input_sha256'] == {'data': digest, 'predictions': None}, 'source data digest differs')
    # Validate one immutable snapshot, then evaluate only its development records.
    with tempfile.TemporaryDirectory(prefix='tack-development-gates-') as temporary:
        temporary = Path(temporary)
        source = temporary / 'source.jsonl'
        source.write_bytes(data)
        validation = rust(binary, 'validate', source)
        require(set(validation['splits']) == {'train', 'development', 'calibration', 'test'}, 'all four splits are required')
        cases = admission.development_cases(admission.parse_records(data))
        predictions = scored['predictions']
        require([prediction['case_id'] for prediction in predictions] == [case['id'] for case in cases],
                'prediction case IDs or order differ from development selection')
        selected_path = temporary / 'development.jsonl'
        prediction_path = temporary / 'predictions.jsonl'
        write_jsonl(selected_path, cases)
        write_jsonl(prediction_path, predictions)
        recomputed = rust(binary, 'evaluate', selected_path, prediction_path)
        uniform = rust(binary, 'uniform', selected_path)['report']
        require(all(answer['abstained'] is False for prediction in predictions for answer in prediction['answers'].values()),
                'diagnostic scoring cannot claim fitted abstention')
        require(same_report(recomputed, scored['report']), 'reported metrics or record digests differ from Rust evaluation')
        require(same_report(uniform, scored['uniform_report']), 'reported uniform baseline differs from Rust evaluation')
        result = assess(recomputed, uniform)
        result = {'format': 'tack-development-gates-v1', 'model': scored['model'], 'revision': pin['revision'],
                'device': scored['device'], 'cpu_backend': scored['cpu_backend'], 'calibrated': False, 'data_sha256': digest,
                'digests': recomputed['digests'], 'development_cases': len(cases),
                'development_sources': dict(Counter(case['source']['kind'] for case in cases)),
                'groups': recomputed['groups'], 'diagnostics': recomputed['diagnostics'], **result}
        if require_confidence_support:
            support = rust(binary, 'confidence-support-development', selected_path, prediction_path,
                           allowed_statuses=(0, 2))
            require(support['format'] == 'tack-development-confidence-support-v1' and
                    support['split'] == 'development' and support['calibrated'] is False and
                    support['quality_accepted'] is False and type(support['feasible']) is bool,
                    'confidence support contract differs')
            require(same_report({'digests': support['digests']}, {'digests': recomputed['digests']}) and
                    support['input_sha256'] == recomputed['input_sha256'],
                    'confidence support input digests differ')
            require(same_report({'requirements': support['requirements']}, {'requirements': {
                'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8}}),
                'confidence support requirements differ')
            require(set(support['modes']) == {'choice', 'score', 'yes_no'}, 'confidence support modes differ')
            result['confidence_support'] = support
            result['gates']['development_confidence_support'] = {'feasible': support['feasible']}
            result['pilot_gates_pass'] = result['pilot_gates_pass'] and support['feasible']
        if trained is not None:
            result['trained'] = trained
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path, help='current Rust evaluator with exact JSON float round trips')
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--trained-export', type=Path, help='verify and bind a local pilot export; required for trained scoring')
    parser.add_argument('--require-confidence-support', action='store_true',
                        help='also require source-separated development support for 95 percent accuracy and 80 percent coverage')
    args = parser.parse_args()
    try:
        with args.dataset.open('rb') as source:
            data = source.read(MAX_BYTES + 1)
        scored_bytes = sys.stdin.buffer.read(MAX_BYTES + 1)
        require(len(data) <= MAX_BYTES and len(scored_bytes) <= MAX_BYTES, 'input exceeds 128 MiB')
        result = check(args.binary, data, parse_json(scored_bytes), model_assets.load_manifest(), args.trained_export,
                       require_confidence_support=args.require_confidence_support)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if result['pilot_gates_pass'] else 2
    except (ValueError, KeyError, TypeError, OSError, RecursionError, subprocess.SubprocessError) as error:
        print('development gate check failed: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

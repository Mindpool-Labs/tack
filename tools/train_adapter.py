"""Offline train-only Qwen3 and Llama LoRA adapter pilot; no quality or calibration claim."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import check_development_admission as admission
from check_forward_parity import VERSIONS
import lora
import model_assets
import train_local


require = model_assets.require


def _adapter_models():
    """Every pinned model of a family that takes q_proj and v_proj adapters."""
    manifest = model_assets.load_manifest(model_assets.MANIFEST)
    return tuple(sorted(key for key, model in manifest['models'].items()
                        if model['model_type'] in model_assets.MODEL_TYPES))


MODELS = _adapter_models()
MAX_ADAPTER_TRAINING_QUESTIONS = 3500
ADAPTER_OBJECTIVE_CHOICES = {
    **train_local.OBJECTIVE_CHOICES,
    'public-answer-synthetic-candidate':
        train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
}
INPUT_FORMAT = train_local.INPUT_FORMAT
TRAINING_CODE_FILES = (
    'check_development_admission.py', 'check_forward_parity.py', 'lora.py',
    'model_assets.py', 'train_local.py',
)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _training_code_hashes(public_order_epochs=False):
    root = Path(__file__).resolve().parent
    names = TRAINING_CODE_FILES + (('public_order_epochs.py',) if public_order_epochs else ())
    return {name: train_local.hash_file(root / name)['sha256'] for name in names}


def _validate_task(task):
    expected = {'folder', 'export', 'examples', 'steps', 'learning_rate', 'seed',
                'device', 'objective', 'rank', 'alpha', 'gradient_checkpointing'}
    require(isinstance(task, dict), 'adapter worker task must be an object')
    if 'second_epoch_views' in task:
        expected.add('second_epoch_views')
    if 'cosine_min_lr_ratio' in task:
        expected.add('cosine_min_lr_ratio')
    if 'order_consistency_weight' in task:
        expected.add('order_consistency_weight')
    require(set(task) == expected,
            'adapter worker task has invalid fields')
    require(type(task['steps']) is int and 1 <= task['steps'] <= 10_000,
            'invalid training steps')
    require(isinstance(task['learning_rate'], (int, float)) and
            not isinstance(task['learning_rate'], bool) and
            math.isfinite(task['learning_rate']) and
            0 < task['learning_rate'] <= 0.1, 'invalid learning rate')
    require(type(task['seed']) is int and 0 <= task['seed'] <= 0xFFFFFFFF,
            'invalid training seed')
    require(task['device'] in ('cpu', 'mps', 'cuda'), 'invalid training device')
    train_local.validate_objective(task['objective'])
    require(type(task['gradient_checkpointing']) is bool,
            'gradient_checkpointing must be a boolean')
    require(type(task['rank']) is int and type(task['alpha']) is float and
            math.isfinite(task['alpha']),
            'invalid worker adapter rank or alpha')
    lora.validate_adapter_config({
        'format': lora.ADAPTER_FORMAT,
        'rank': task['rank'], 'alpha': float(task['alpha']),
        'targets': list(lora.TARGETS),
    })
    require(isinstance(task['folder'], str) and isinstance(task['export'], str),
            'invalid worker paths')
    folder = Path(task['folder'])
    export = Path(task['export'])
    require(folder.is_dir() and not folder.is_symlink(),
            'worker base folder is missing or is a symlink')
    require(not export.exists() and not export.is_symlink(),
            'worker export path already exists')
    require(isinstance(task['examples'], list) and bool(task['examples']),
            'worker requires prepared training examples')
    require(len(task['examples']) <= MAX_ADAPTER_TRAINING_QUESTIONS,
            f'adapter training supports at most {MAX_ADAPTER_TRAINING_QUESTIONS} training examples')
    if task['objective'] == train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE:
        train_local.validate_candidate_examples(task['examples'])
    elif task['objective'] == train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE:
        train_local.validate_mixed_examples(task['examples'])
    elif task['objective'] == train_local.MARKER_CHOICE_OBJECTIVE:
        train_local.validate_marker_examples(task['examples'])
    if 'second_epoch_views' in task:
        require(task['objective'] == train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                'public order epochs require the mixed objective')
        train_local.validate_mixed_examples(task['second_epoch_views'])
        _schedule_binding(task)


def _schedule_binding(task):
    if 'second_epoch_views' not in task:
        return None
    import public_order_epochs
    schedule = public_order_epochs.make_schedule(
        task['examples'], task['second_epoch_views'], task['steps'], task['seed'])
    return public_order_epochs.schedule_manifest(
        task['examples'], task['second_epoch_views'], schedule)


def _memory_measurements(torch, device):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != 'Darwin':
        peak *= 1024
    result = {'ru_maxrss_bytes': int(peak),
              'mps_current_allocated_bytes': None,
              'mps_driver_allocated_bytes': None}
    if device == 'mps':
        torch.mps.synchronize()
        result['mps_current_allocated_bytes'] = int(torch.mps.current_allocated_memory())
        result['mps_driver_allocated_bytes'] = int(torch.mps.driver_allocated_memory())
    elif device == 'cuda':
        torch.cuda.synchronize()
        result.update({
            'cuda_current_allocated_bytes': int(torch.cuda.memory_allocated()),
            'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'cuda_current_reserved_bytes': int(torch.cuda.memory_reserved()),
            'cuda_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
        })
    return result


def worker(task_path):
    """Train one prepared task and save only adapter tensors."""
    started = time.monotonic()
    task = json.loads(Path(task_path).read_text(encoding='utf-8'),
                      object_pairs_hook=model_assets.unique_object)
    _validate_task(task)
    schedule_binding = _schedule_binding(task)
    device = train_local.select_device(task['device'])
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(task['seed'])
    model = AutoModelForCausalLM.from_pretrained(
        task['folder'], local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32,
        attn_implementation='eager')
    if getattr(getattr(model, 'config', None), 'model_type', None) == 'gemma4' and hasattr(model, 'model'):
        for tower in ('vision_tower', 'audio_tower', 'embed_vision', 'embed_audio'):
            if hasattr(model.model, tower):
                setattr(model.model, tower, None)
    model = model.to(device)
    require(all(parameter.dtype is torch.float32 for parameter in model.parameters()),
            'base model parameters must use f32')
    model.config.use_cache = False
    modules = lora.attach_lora(model, task['rank'], float(task['alpha']), task['seed'])
    require(all(parameter.device.type == device for parameter in model.parameters()),
            'model parameters are not on the requested training device')
    adapter_parameters = [parameter for module in modules.values()
                          for parameter in (module.lora_A, module.lora_B)]
    require(adapter_parameters and all(parameter.requires_grad for parameter in adapter_parameters),
            'adapter factors must be trainable')
    require(all(parameter.device.type == device for parameter in adapter_parameters),
            'adapter parameters are not on the requested training device')
    require({id(parameter) for parameter in model.parameters() if parameter.requires_grad} ==
            {id(parameter) for parameter in adapter_parameters},
            'only adapter factors may be trainable')
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in adapter_parameters)

    result = train_local.train_loop(
        model, task['examples'], task['steps'], task['learning_rate'], task['seed'],
        objective=task['objective'],
        gradient_checkpointing=task['gradient_checkpointing'],
        cosine_min_lr_ratio=task.get('cosine_min_lr_ratio'),
        order_consistency_weight=task.get('order_consistency_weight', 0.0),
        **({'second_epoch_views': task['second_epoch_views']}
           if schedule_binding is not None else {}))
    require(_schedule_binding(task) == schedule_binding,
            'prepared training views or schedule changed during training')
    model.eval()
    export = Path(task['export'])
    require(not export.exists() and not export.is_symlink(),
            'worker export path already exists')
    export.mkdir()
    adapter = lora.save_adapter(model, export / lora.ADAPTER_FILE_NAME)
    measurements = {
        'trainable_parameters': trainable_parameters,
        'total_parameters': total_parameters,
        'elapsed_seconds': max(0.0, time.monotonic() - started),
        **_memory_measurements(torch, device),
    }
    print(json.dumps({'losses': result, 'adapter': adapter,
                      'measurements': measurements,
                      **({'training_schedule': schedule_binding}
                         if schedule_binding is not None else {})}, allow_nan=False,
                     sort_keys=True))


def _training_record(args, pin, data, cases, examples, losses, adapter,
                     files, device, *, code_hashes=None, tool_hash=None,
                     training_schedule=None):
    code_hashes = (_training_code_hashes(training_schedule is not None)
                   if code_hashes is None else code_hashes)
    objective = train_local.validate_objective(ADAPTER_OBJECTIVE_CHOICES[args.objective])
    record = {
        'format': 'tack-lora-training-v1',
        'adapter': adapter['config'],
        'training_code_sha256': code_hashes,
        'gradient_checkpointing': args.gradient_checkpointing,
        'base_model': args.model,
        'base_revision': pin['revision'],
        'base_weights_sha256': model_assets.weights_sha256(pin),
        'data_sha256': hashlib.sha256(data).hexdigest(),
        'split': 'train',
        'training_cases': len(cases),
        'training_questions': len(examples),
        'training_sources': [json.loads(source) for source in sorted({
            json.dumps(case['source'], sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) for case in cases})],
        'training_records_sha256': hashlib.sha256(_json_bytes(cases)).hexdigest(),
        'record_digest_encoding': 'python-json-sort-keys-array-v1',
        'objective': objective,
        'runtime_versions': dict(VERSIONS),
        'device': device,
        'precision': 'f32',
        'input_format': train_local.objective_input_format(objective),
        'optimizer': {'name': 'adamw', 'betas': [0.9, 0.999], 'eps': 1e-8,
                      'weight_decay': 0.01},
        'gradient_norm_limit': 1.0,
        'torch_threads': 4,
        'torch_interop_threads': 1,
        'deterministic_algorithms': True,
        'training_tool_sha256': train_local.hash_file(Path(__file__))['sha256'] if tool_hash is None else tool_hash,
        'learning_rate': args.learning_rate,
        'seed': args.seed,
        'max_seconds': args.max_seconds,
        'calibrated': False,
        'quality_accepted': False,
        'steps': losses['steps'],
        'first_step_nll': losses['first_step_nll'],
        'last_step_nll': losses['last_step_nll'],
        'files': files,
    }
    if training_schedule is not None:
        record['training_schedule'] = training_schedule
    return record


def _link_base_files(folder, pin, export):
    files = {}
    for name, expected in sorted(pin['files'].items()):
        source = folder / name
        require(source.is_file() and not source.is_symlink(),
                f'pinned base asset is missing or is a symlink: {name}')
        actual = train_local.hash_file(source)
        require(actual == {'size': expected['size'], 'sha256': expected['sha256']},
                f'pinned base asset changed: {name}')
        os.link(source, export / name)
        files[name] = actual
    return files


def _verify_native(binary, export, key, pin, adapter):
    result = subprocess.run([str(binary.resolve()), 'verify-trained', str(export.resolve())],
                            capture_output=True, text=True, timeout=300)
    require(result.returncode == 0 and bool(result.stdout),
            'native trained-export verification failed: ' + result.stderr)
    identity = json.loads(result.stdout, object_pairs_hook=model_assets.unique_object)
    require(identity['base_model'] == key and
            identity['base_revision'] == pin['revision'] and
            identity['base_weights_sha256'] == model_assets.weights_sha256(pin) and
            identity['quality_accepted'] is False and
            identity.get('adapter') == adapter['config'],
            'native trained-export identity differs')
    expected_weights = lora.effective_weights_sha256(
        identity['base_weights_sha256'], adapter['file_pin']['sha256'],
        adapter['config'])
    require(identity['weights_sha256'] == expected_weights,
            'native effective-weight identity differs')
    with (export / 'training.json').open('rb') as source:
        metadata = source.read(1_048_577)
    require(len(metadata) <= 1_048_576 and identity['training_manifest_sha256'] == hashlib.sha256(metadata).hexdigest(),
            'native training-manifest identity differs')
    return identity


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', required=True, type=int)
    parser.add_argument('--max-seconds', required=True, type=int)
    parser.add_argument('--learning-rate', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--objective', choices=tuple(ADAPTER_OBJECTIVE_CHOICES),
                        default='candidate-distribution')
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--alpha', type=float, default=16.0)
    parser.add_argument('--public-order-epochs', action='store_true',
                        help='use distinct public option views across exactly two mixed-objective epochs')
    checkpointing = parser.add_mutually_exclusive_group()
    checkpointing.add_argument('--gradient-checkpointing', dest='gradient_checkpointing',
                               action='store_true')
    checkpointing.add_argument('--no-gradient-checkpointing', dest='gradient_checkpointing',
                               action='store_false')
    parser.set_defaults(gradient_checkpointing=True)
    return parser


def _validate_args(args):
    train_local.validate_objective(ADAPTER_OBJECTIVE_CHOICES[args.objective])
    train_local.select_device(args.device)
    require(1 <= args.steps <= 10_000 and 1 <= args.max_seconds <= 86_400,
            'invalid step or time limit')
    require(math.isfinite(args.learning_rate) and 0 < args.learning_rate <= 0.1,
            'invalid learning rate')
    require(type(args.seed) is int and 0 <= args.seed <= 0xFFFFFFFF,
            'invalid training seed')
    lora.validate_adapter_config({'format': lora.ADAPTER_FORMAT, 'rank': args.rank,
                                  'alpha': args.alpha, 'targets': list(lora.TARGETS)})
    require(type(args.gradient_checkpointing) is bool,
            'gradient_checkpointing must be a boolean')
    require(not args.public_order_epochs or
            args.objective == 'public-answer-synthetic-candidate',
            'public order epochs require the mixed objective')
    require(args.binary.is_file(), 'native binary is missing')
    require(args.dataset.is_file(), 'dataset is missing')
    require(not args.output.exists() and not args.output.is_symlink(),
            'output already exists')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    if len(argv) == 2 and argv[0] == '--worker':
        worker(Path(argv[1]))
        return 0
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
        device = train_local.select_device(args.device)
        for package, version in VERSIONS.items():
            require(importlib.metadata.version(package) == version,
                    f'{package} must be {version}')
        code_hashes = _training_code_hashes(args.public_order_epochs)
        tool_hash = train_local.hash_file(Path(__file__))['sha256']
        from tokenizers import Tokenizer

        manifest = model_assets.load_manifest()
        model_assets.verify_model(manifest, args.model, args.directory, require_weights=True)
        pin = manifest['models'][args.model]
        folder = args.directory / args.model / pin['revision']
        tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'),
                            object_pairs_hook=model_assets.unique_object)
        with args.dataset.open('rb') as source:
            data = source.read(admission.MAX_DATA_BYTES + 1)
        require(len(data) <= admission.MAX_DATA_BYTES, 'dataset exceeds 128 MiB')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.tack-adapter-training-',
                                         dir=args.output.parent) as temporary:
            temporary = Path(temporary)
            snapshot = temporary / 'dataset.jsonl'
            snapshot.write_bytes(data)
            validation = subprocess.run(
                [str(args.binary.resolve()), 'validate', str(snapshot)],
                capture_output=True, text=True, timeout=30)
            require(validation.returncode == 0,
                    'Rust dataset validation failed: ' + validation.stderr)
            splits = json.loads(validation.stdout, object_pairs_hook=model_assets.unique_object)['splits']
            require(set(splits) == {'train', 'development', 'calibration', 'test'},
                    'training requires all four dataset splits')
            records = admission.parse_records(data)
            cases = train_local.train_cases(records)
            examples = train_local.prepare_examples(
                args.binary, args.directory, args.model, pin, cases, tokenizer,
                config, temporary,
                objective=ADAPTER_OBJECTIVE_CHOICES[args.objective],
                max_training_questions=MAX_ADAPTER_TRAINING_QUESTIONS)
            require(bool(examples), 'dataset has no prepared training questions')
            export = temporary / 'export'
            task = {
                'folder': str(folder.resolve()), 'export': str(export),
                'examples': examples, 'steps': args.steps,
                'learning_rate': args.learning_rate, 'seed': args.seed,
                'device': device,
                'objective': ADAPTER_OBJECTIVE_CHOICES[args.objective],
                'rank': args.rank, 'alpha': args.alpha,
                'gradient_checkpointing': args.gradient_checkpointing,
            }
            if args.public_order_epochs:
                import public_order_epochs
                public_cases = public_order_epochs.public_epoch_two_cases(cases, args.seed)
                task['second_epoch_views'] = train_local.prepare_examples(
                    args.binary, args.directory, args.model, pin, public_cases, tokenizer,
                    config, temporary,
                    objective=ADAPTER_OBJECTIVE_CHOICES[args.objective],
                    max_training_questions=MAX_ADAPTER_TRAINING_QUESTIONS)
            _validate_task(task)
            schedule_binding = _schedule_binding(task)
            task_path = temporary / 'task.json'
            task_path.write_text(json.dumps(task, allow_nan=False), encoding='utf-8')
            result = train_local.run_training_worker(
                [sys.executable, str(Path(__file__).resolve()), '--worker', str(task_path)],
                args.max_seconds)
            require(result.returncode == 0,
                    f'adapter worker failed with exit code {result.returncode}; see worker stderr above')
            worker_result = json.loads(result.stdout,
                                       object_pairs_hook=model_assets.unique_object)
            expected_fields = {'losses', 'adapter', 'measurements'}
            if schedule_binding is not None:
                expected_fields.add('training_schedule')
            require(set(worker_result) == expected_fields,
                    'adapter worker result has invalid fields')
            require(worker_result.get('training_schedule') == schedule_binding and
                    _schedule_binding(task) == schedule_binding,
                    'adapter worker training schedule differs')
            losses = worker_result['losses']
            require(set(losses) == {'steps', 'first_step_nll', 'last_step_nll'} and
                    losses['steps'] == args.steps and
                    all(isinstance(losses[name], (int, float)) and
                        math.isfinite(losses[name]) and losses[name] >= 0
                        for name in ('first_step_nll', 'last_step_nll')),
                    'adapter worker returned invalid loss measurements')
            adapter = worker_result['adapter']
            require(adapter['config'] == {
                'format': lora.ADAPTER_FORMAT, 'rank': args.rank,
                'alpha': args.alpha, 'targets': list(lora.TARGETS)},
                'adapter worker configuration differs')
            require(adapter['file_pin'] == train_local.hash_file(
                export / lora.ADAPTER_FILE_NAME), 'adapter worker file pin differs')

            current_manifest = model_assets.load_manifest()
            require(current_manifest['models'][args.model] == pin,
                    'pinned base model metadata changed during training')
            model_assets.verify_model(current_manifest, args.model, args.directory,
                                      require_weights=True)
            files = _link_base_files(folder, pin, export)
            require(_training_code_hashes(args.public_order_epochs) == code_hashes and
                    train_local.hash_file(Path(__file__))['sha256'] == tool_hash,
                    'training code changed during the job')
            files[lora.ADAPTER_FILE_NAME] = adapter['file_pin']
            require({path.name for path in export.iterdir()} == set(files),
                    'worker export contains unexpected files')
            record = _training_record(args, pin, data, cases, examples, losses,
                                      adapter, files, device, code_hashes=code_hashes,
                                      tool_hash=tool_hash, training_schedule=schedule_binding)
            (export / 'training.json').write_text(
                json.dumps(record, sort_keys=True, allow_nan=False) + '\n',
                encoding='utf-8')
            identity = _verify_native(args.binary, export, args.model, pin, adapter)
            train_local.publish_directory(export, args.output)
            print(json.dumps({'training_manifest': record,
                              'trained_identity': identity,
                              'measurements': worker_result['measurements']},
                             sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError, subprocess.SubprocessError,
            KeyError, TypeError) as error:
        print('adapter training failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

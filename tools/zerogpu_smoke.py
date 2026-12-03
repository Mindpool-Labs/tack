"""Private, fixed-input CUDA compatibility smoke for a ZeroGPU Space."""

import copy
import importlib.metadata
import json
import os
import platform
import resource
import threading
import time

from check_forward_parity import VERSIONS


COMPARISON_VERSIONS = dict(VERSIONS)
COMPARISON_VERSIONS['torch'] = '2.13.0'


def check_runtime_versions():
    for package, expected in COMPARISON_VERSIONS.items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise RuntimeError(f'pinned runtime version mismatch for {package}: {actual}')
    return dict(COMPARISON_VERSIONS)


def select_device(name):
    import train_local
    return train_local.select_device(name)


def _fixed_examples():
    return [
        {'case_id': 'fixed-public', 'question_id': 'decision', 'source_kind': 'public',
         'prompt_ids': [1, 3, 4],
         'answers': [{'ids': [11, 2], 'weight': 1.0}]},
        {'case_id': 'fixed-synthetic', 'question_id': 'decision',
         'source_kind': 'synthetic', 'prompt_ids': [1, 5],
         'answers': [{'label_id': 'a', 'ids': [12, 2], 'weight': 0.75},
                     {'label_id': 'b', 'ids': [13, 14, 2], 'weight': 0.25}]},
    ]


def _tiny_model():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, attention_dropout=0.0,
        tie_word_embeddings=True, use_cache=False, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = 'eager'
    torch.manual_seed(17)
    return Qwen3ForCausalLM(config)


def _adapter_parameters(model):
    from lora import LoRALinear

    return {
        f'{path}.{suffix}': parameter
        for path, module in model.named_modules() if isinstance(module, LoRALinear)
        for suffix, parameter in (('lora_A', module.lora_A), ('lora_B', module.lora_B))
    }


def _base_state(model):
    return {name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if not name.endswith(('.lora_A', '.lora_B'))}


def _comparison_snapshot(model):
    factors = {name: parameter.detach().cpu().clone()
               for name, parameter in _adapter_parameters(model).items()}
    return _base_state(model), factors


def _place_model(model, device):
    return model.to(device)


def _model_is_on_device(model, device):
    return all(parameter.device.type == device for parameter in model.parameters())


def _check_close(left, right, *, rtol, atol, description):
    import torch

    if left.shape != right.shape or not torch.allclose(left, right, rtol=rtol, atol=atol):
        raise RuntimeError(f'{description} differs from CPU reference')


class SmokeEngine:
    """A single-use engine with fixed tiny data and a local CPU reference."""

    def __init__(self, device='cpu'):
        if device not in ('cpu', 'cuda'):
            raise ValueError('smoke device must be cpu or cuda')
        import torch
        import train_local
        from lora import attach_lora

        self.versions = check_runtime_versions()
        self.device = device
        self._used = False
        self._lock = threading.Lock()
        self._examples = _fixed_examples()
        initial = _tiny_model()
        reference = copy.deepcopy(initial)
        actual = copy.deepcopy(initial)
        del initial
        reference.config.use_cache = False
        actual.config.use_cache = False
        attach_lora(reference, rank=2, alpha=4.0, seed=17)
        attach_lora(actual, rank=2, alpha=4.0, seed=17)
        if not all(parameter.dtype == torch.float32
                   for model in (reference, actual) for parameter in model.parameters()):
            raise RuntimeError('smoke model and adapter parameters must use f32')
        self._base_state, self._initial_factors = _comparison_snapshot(actual)
        if device == 'cpu':
            self._reference, self._reference_factors = self._train_reference(
                train_local, reference)
            self._reference_model = None
        else:
            self._reference = None
            self._reference_factors = None
            self._reference_model = reference
        self._model = _place_model(actual, device)
        if not _model_is_on_device(self._model, device):
            raise RuntimeError('smoke model parameters are not on the requested device')

    def _train_reference(self, train_local, reference):
        if not _model_is_on_device(reference, 'cpu'):
            raise RuntimeError('CPU reference model is not on CPU')
        result = train_local.train_loop(
            reference, self._examples, steps=2, learning_rate=1e-3, seed=17,
            objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
            gradient_checkpointing=False)
        factors = {
            name: value.detach().cpu().clone()
            for name, value in _adapter_parameters(reference).items()}
        return result, factors

    def run(self):
        with self._lock:
            if self._used:
                raise RuntimeError('this smoke engine is single-use')
            self._used = True
        if self.device == 'cuda':
            select_device('cuda')
        return self._run_once()

    def _run_once(self):
        import torch
        import train_local

        started = time.monotonic()
        if self.device == 'cuda':
            reference = self._reference_model
            if reference is None:
                raise RuntimeError('CPU reference model is unavailable')
            self._reference, self._reference_factors = self._train_reference(
                train_local, reference)
            self._reference_model = None
            del reference
            torch.cuda.synchronize()
        measured = train_local.train_loop(
            self._model, self._examples, steps=2, learning_rate=1e-3, seed=17,
            objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
            gradient_checkpointing=True)
        if self.device == 'cuda':
            torch.cuda.synchronize()

        factors = _adapter_parameters(self._model)
        max_factor_difference = 0.0
        adapter_updated = False
        factors_finite = True
        parameters = dict(self._model.named_parameters())
        for name, parameter in factors.items():
            current = parameter.detach().cpu()
            factors_finite = factors_finite and bool(torch.isfinite(current).all())
            _check_close(current, self._reference_factors[name], rtol=1e-4, atol=1e-6,
                         description=f'adapter factor {name}')
            max_factor_difference = max(
                max_factor_difference,
                float((current - self._reference_factors[name]).abs().max()))
            adapter_updated = adapter_updated or not torch.equal(
                current, self._initial_factors[name])

        base_unchanged = True
        for name, expected in self._base_state.items():
            current = parameters[name].detach().cpu()
            if not torch.equal(current, expected):
                base_unchanged = False
                break
        if not factors_finite or not base_unchanged or not adapter_updated:
            raise RuntimeError('smoke integrity check failed')
        loss_difference = max(
            abs(measured[key] - self._reference[key])
            for key in ('first_step_nll', 'last_step_nll'))
        if loss_difference > 1e-3:
            raise RuntimeError('checkpointed loss differs from CPU reference')

        report = {
            'compatibility_only': True,
            'comparison_runtime': dict(COMPARISON_VERSIONS),
            'mac_training_runtime_match': False,
            'quality_accepted': False,
            'device': self.device,
            'precision': 'f32',
            'attention_implementation': self._model.config._attn_implementation,
            'all_parameters_f32': all(
                parameter.dtype == torch.float32 for parameter in self._model.parameters()),
            'versions': self.versions,
            'training_examples': len(self._examples),
            'steps': measured['steps'],
            'first_step_nll': measured['first_step_nll'],
            'last_step_nll': measured['last_step_nll'],
            'max_loss_difference': loss_difference,
            'max_factor_difference': max_factor_difference,
            'factors_finite': factors_finite,
            'base_unchanged': base_unchanged,
            'adapter_updated': adapter_updated,
            'elapsed_seconds': max(0.0, time.monotonic() - started),
            'ru_maxrss_bytes': self._rss_bytes(),
        }
        if self.device == 'cuda':
            report.update({
                'cuda_current_allocated_bytes': int(torch.cuda.memory_allocated()),
                'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                'cuda_current_reserved_bytes': int(torch.cuda.memory_reserved()),
                'cuda_peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
            })
        return report

    @staticmethod
    def _rss_bytes():
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if platform.system() == 'Darwin' else value * 1024)


def run_smoke(device='cpu'):
    return SmokeEngine(device).run()


def build_app():
    if os.environ.get('TACK_ZEROGPU_ENABLED') != '1':
        return None

    check_runtime_versions()
    import spaces
    import gradio as gr

    engine = SmokeEngine('cuda')

    @spaces.GPU(duration=30)
    def run_cuda_smoke():
        return json.dumps(engine.run(), sort_keys=True)

    web_lock = threading.Lock()
    web_used = False

    def run_once():
        nonlocal web_used
        with web_lock:
            if web_used:
                raise RuntimeError('this Space process is single-use')
            web_used = True
        return run_cuda_smoke()

    with gr.Blocks() as app:
        gr.Markdown('Private fixed-input CUDA compatibility smoke. No user data is accepted.')
        run_button = gr.Button('Run one compatibility smoke')
        output = gr.Code(label='Compatibility report', language='json')
        run_button.click(run_once, inputs=None, outputs=output,
                         api_name='run_smoke', concurrency_limit=1)
    return app


def main():
    app = build_app()
    if app is None:
        print('ZeroGPU smoke is disabled. Set TACK_ZEROGPU_ENABLED=1 to build the private app.')
        return 0
    app.launch()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(os.environ.get('TACK_TRAINING_TESTS'),
                     'set TACK_TRAINING_TESTS with pinned Python libraries')
class LoRATests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def assert_linear_oracle(self, device):
        torch = self.torch
        import lora

        torch.manual_seed(31)
        base = torch.nn.Linear(5, 4, bias=False, device=device, dtype=torch.float32)
        layer = lora.LoRALinear(base, rank=2, alpha=3.0, seed=17)
        with torch.no_grad():
            layer.lora_A.copy_(torch.arange(10, dtype=torch.float32, device=device).reshape(2, 5) / 10)
            layer.lora_B.copy_(torch.arange(8, dtype=torch.float32, device=device).reshape(4, 2) / 10)
        inputs = torch.randn(3, 5, device=device, dtype=torch.float32, requires_grad=True)
        probe = torch.randn(3, 4, device=device, dtype=torch.float32)
        actual = layer(inputs)
        actual_grads = torch.autograd.grad((actual * probe).sum(),
                                           (inputs, layer.lora_A, layer.lora_B))

        oracle_inputs = inputs.detach().clone().requires_grad_(True)
        oracle_a = layer.lora_A.detach().clone().requires_grad_(True)
        oracle_b = layer.lora_B.detach().clone().requires_grad_(True)
        scale = layer.alpha / layer.rank
        dense_weight = base.weight.detach() + scale * (oracle_b @ oracle_a)
        expected = torch.nn.functional.linear(oracle_inputs, dense_weight)
        expected_grads = torch.autograd.grad((expected * probe).sum(),
                                             (oracle_inputs, oracle_a, oracle_b))

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(layer.merged_weight(), dense_weight.detach(), rtol=1e-6, atol=1e-6)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)
        self.assertFalse(base.weight.requires_grad)
        self.assertIsNone(base.weight.grad)

    def test_linear_output_and_input_factor_gradients_match_dense_matrix_oracle(self):
        self.assert_linear_oracle('cpu')

    def test_zero_b_initialization_preserves_base_output_and_local_seed(self):
        torch = self.torch
        import lora

        base = torch.nn.Linear(4, 3, bias=False)
        state_before = torch.random.get_rng_state().clone()
        first = lora.LoRALinear(copy.deepcopy(base), rank=2, alpha=4, seed=123)
        second = lora.LoRALinear(copy.deepcopy(base), rank=2, alpha=4, seed=123)
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first.lora_A, second.lora_A))
        self.assertTrue(torch.equal(first.lora_B, torch.zeros_like(first.lora_B)))
        values = torch.randn(2, 4)
        torch.testing.assert_close(first(values), base(values), rtol=0, atol=0)

    def test_invalid_linear_parameters_are_rejected(self):
        torch = self.torch
        import lora

        base = torch.nn.Linear(4, 3, bias=False)
        for kwargs in ({'rank': 0, 'alpha': 1, 'seed': 1},
                       {'rank': 33, 'alpha': 1, 'seed': 1},
                       {'rank': 2, 'alpha': float('inf'), 'seed': 1},
                       {'rank': 2, 'alpha': 65, 'seed': 1},
                       {'rank': 2, 'alpha': 1, 'seed': -1},
                       {'rank': 2, 'alpha': 1, 'seed': 0x1_0000_0000},
                       {'rank': 4, 'alpha': 1, 'seed': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                lora.LoRALinear(base, **kwargs)
        with self.assertRaisesRegex(ValueError, 'bias-free'):
            lora.LoRALinear(torch.nn.Linear(4, 3, bias=True), rank=2, alpha=1, seed=1)
        with self.assertRaisesRegex(ValueError, 'f32'):
            lora.LoRALinear(torch.nn.Linear(4, 3, bias=False, dtype=torch.float64),
                            rank=2, alpha=1, seed=1)

    def test_attach_freezes_base_and_tied_embeddings_and_trains_only_adapters(self):
        torch = self.torch
        import lora

        model = QwenFixture(torch)
        tied = model.model.embed_tokens.weight
        self.assertIs(tied, model.lm_head.weight)
        base_values = {id(parameter): (parameter, parameter.detach().clone())
                       for parameter in model.parameters()}
        adapters = lora.attach_lora(model, rank=2, alpha=4, seed=29)
        self.assertEqual(set(adapters), {
            'model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.v_proj',
            'model.layers.1.self_attn.q_proj', 'model.layers.1.self_attn.v_proj',
        })
        self.assertFalse(torch.equal(adapters['model.layers.0.self_attn.q_proj'].lora_A,
                                     adapters['model.layers.0.self_attn.v_proj'].lora_A))
        adapter_parameters = {id(parameter) for module in adapters.values()
                              for parameter in (module.lora_A, module.lora_B)}
        current_parameters = list(model.parameters())
        self.assertTrue(all(parameter.requires_grad == (id(parameter) in adapter_parameters)
                            for parameter in current_parameters))
        self.assertFalse(model.model.embed_tokens.weight.requires_grad)
        self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)

        optimizer = torch.optim.SGD([parameter for parameter in current_parameters
                                     if parameter.requires_grad], lr=0.1)
        optimizer.zero_grad(set_to_none=True)
        values = torch.randn(2, 4)
        loss = sum(module(values).square().sum() for module in adapters.values())
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(module.lora_B, torch.zeros_like(module.lora_B))
                            for module in adapters.values()))
        self.assertTrue(all(torch.equal(parameter, value)
                            for parameter, value in base_values.values()
                            if id(parameter) not in adapter_parameters))
        self.assertTrue(torch.equal(tied, model.lm_head.weight))

    def test_attach_supports_full_transformers_qwen3_causal_lm(self):
        self.assert_causal_model_adapter_path('cpu')

    def assert_causal_model_adapter_path(self, device):
        torch = self.torch
        import lora
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, attention_dropout=0.0, tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(config).to(device)
        tied = model.model.embed_tokens.weight
        self.assertIs(tied, model.lm_head.weight)
        adapters = lora.attach_lora(model, rank=2, alpha=4, seed=13)
        self.assertEqual(set(adapters), {
            'model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.v_proj',
            'model.layers.1.self_attn.q_proj', 'model.layers.1.self_attn.v_proj',
        })
        adapter_parameters = {id(parameter) for module in adapters.values()
                              for parameter in (module.lora_A, module.lora_B)}
        self.assertEqual({id(parameter) for parameter in model.parameters()
                          if parameter.requires_grad}, adapter_parameters)
        self.assertFalse(tied.requires_grad)
        self.assertIs(tied, model.lm_head.weight)

        model.zero_grad(set_to_none=True)
        output = model(input_ids=torch.tensor([[1, 3, 5, 7]], dtype=torch.long, device=device))
        output.logits[:, -1, :].square().mean().backward()
        factors = [parameter for module in adapters.values()
                   for parameter in (module.lora_A, module.lora_B)]
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in factors))
        self.assertTrue(any(parameter.grad.abs().sum().item() > 0 for parameter in factors))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()
                            if id(parameter) not in adapter_parameters))

    def test_attach_validates_all_layers_before_mutating_model(self):
        torch = self.torch
        import lora

        model = QwenFixture(torch)
        missing = model.model.layers[1].self_attn.v_proj
        del model.model.layers[1].self_attn.v_proj
        modules_before = dict(model.named_modules())
        flags_before = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, 'v_proj'):
            lora.attach_lora(model, rank=2, alpha=4, seed=1)
        self.assertEqual(dict(model.named_modules()), modules_before)
        self.assertEqual({name: parameter.requires_grad for name, parameter in model.named_parameters()},
                         flags_before)
        model.model.layers[1].self_attn.v_proj = missing

        model.model.layers[1].self_attn.v_proj = torch.nn.Linear(4, 4, bias=True)
        modules_before = dict(model.named_modules())
        flags_before = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, 'bias-free'):
            lora.attach_lora(model, rank=2, alpha=4, seed=1)
        self.assertEqual(dict(model.named_modules()), modules_before)
        self.assertEqual({name: parameter.requires_grad for name, parameter in model.named_parameters()},
                         flags_before)

    def test_attach_rejects_wrong_model_rank_and_repeated_injection_without_partial_change(self):
        torch = self.torch
        import lora

        wrong = QwenFixture(torch)
        wrong.config.model_type = 'llama'
        with self.assertRaisesRegex(ValueError, 'qwen3'):
            lora.attach_lora(wrong, rank=2, alpha=4, seed=1)

        model = QwenFixture(torch)
        before = dict(model.named_modules())
        with self.assertRaisesRegex(ValueError, 'rank'):
            lora.attach_lora(model, rank=5, alpha=4, seed=1)
        self.assertEqual(dict(model.named_modules()), before)

        adapters = lora.attach_lora(model, rank=2, alpha=4, seed=1)
        after = dict(model.named_modules())
        with self.assertRaisesRegex(ValueError, 'already|LoRA|injected'):
            lora.attach_lora(model, rank=2, alpha=4, seed=2)
        self.assertEqual(dict(model.named_modules()), after)
        self.assertEqual(len(adapters), 4)


class QwenFixture:
    def __new__(cls, torch):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 4, bias=False)
                self.v_proj = torch.nn.Linear(4, 4, bias=False)
                self.k_proj = torch.nn.Linear(4, 4, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type='qwen3', num_hidden_layers=2)
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([Layer(), Layer()])
                self.model.embed_tokens = torch.nn.Embedding(8, 4)
                self.lm_head = torch.nn.Linear(4, 8, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight

        return Model()


@unittest.skipUnless(os.environ.get('TACK_MPS_TRAINING_TESTS'),
                     'set TACK_MPS_TRAINING_TESTS on Apple Silicon')
class MpsLoRATests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def test_linear_output_and_input_factor_gradients_match_dense_matrix_oracle_on_mps(self):
        torch = self.torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            self.skipTest('MPS regression requires CPU fallback disabled')
        LoRATests.assert_linear_oracle(self, 'mps')

    def test_attach_supports_full_transformers_qwen3_causal_lm_on_mps(self):
        torch = self.torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            self.skipTest('MPS regression requires CPU fallback disabled')
        LoRATests.assert_causal_model_adapter_path(self, 'mps')

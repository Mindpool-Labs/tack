import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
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

    def test_attach_supports_full_transformers_llama_causal_lm(self):
        torch = self.torch
        import lora
        from transformers import LlamaConfig, LlamaForCausalLM

        # head_dim is not passed: the Llama family derives it as hidden_size / heads.
        config = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            attention_dropout=0.0, tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config)
        self.assertEqual(model.config.model_type, 'llama')
        tokens = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            before = model(tokens).logits.clone()
        adapters = lora.attach_lora(model, rank=2, alpha=4, seed=13)
        self.assertEqual(set(adapters), {
            'model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.v_proj',
            'model.layers.1.self_attn.q_proj', 'model.layers.1.self_attn.v_proj',
        })
        self.assertEqual(adapters['model.layers.0.self_attn.q_proj'].lora_B.shape, (16, 2))
        self.assertEqual(adapters['model.layers.0.self_attn.v_proj'].lora_B.shape, (8, 2))
        self.assertEqual({id(parameter) for parameter in model.parameters() if parameter.requires_grad},
                         {id(parameter) for module in adapters.values()
                          for parameter in (module.lora_A, module.lora_B)})
        with torch.no_grad():
            # B starts at zero, so the adapted model equals the base model.
            torch.testing.assert_close(model(tokens).logits, before)
        state = lora.adapter_state_dict(model)
        self.assertEqual(len(state), 8)
        model.config.head_dim = 4
        with self.assertRaisesRegex(ValueError, 'Llama config head_dim'):
            lora.adapter_state_dict(model)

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
        wrong.config.model_type = 'gpt2'
        with self.assertRaisesRegex(ValueError, 'qwen3, llama, or gemma4'):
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

    def test_gemma4_wraps_text_queries_and_owned_values_only(self):
        torch = self.torch
        import lora

        model = Gemma4Fixture(torch)
        tower = dict(model.model.vision_tower.named_parameters())
        adapters = lora.attach_lora(model, rank=2, alpha=4, seed=1)
        prefix = 'model.language_model.layers'
        # Layers 3 and 4 read the caches of layers 1 and 2, so they get no v_proj adapter.
        self.assertEqual(sorted(adapters), sorted(
            [f'{prefix}.{layer}.self_attn.q_proj' for layer in range(5)]
            + [f'{prefix}.{layer}.self_attn.v_proj' for layer in range(3)]))
        for layer, (q_rows, v_rows) in enumerate([(8, 4), (8, 4), (16, 8), (8, None), (16, None)]):
            self.assertEqual(adapters[f'{prefix}.{layer}.self_attn.q_proj'].lora_B.shape, (q_rows, 2))
            if v_rows is None:
                self.assertIsInstance(model.model.language_model.layers[layer].self_attn.v_proj,
                                      torch.nn.Linear)
            else:
                self.assertEqual(adapters[f'{prefix}.{layer}.self_attn.v_proj'].lora_B.shape,
                                 (v_rows, 2))
        self.assertTrue(all(not parameter.requires_grad for parameter in tower.values()))
        state = lora.adapter_state_dict(model)
        self.assertEqual(len(state), 16)
        self.assertEqual(state[f'{prefix}.2.self_attn.v_proj.lora_A'].shape, (2, 8))

        # llama.cpp and Hugging Face disagree on the shared sources of this layer order.
        wrong = Gemma4Fixture(torch)
        wrong.config.text_config.layer_types = [
            'sliding_attention', 'full_attention', 'sliding_attention', 'sliding_attention',
            'full_attention']
        with self.assertRaisesRegex(ValueError, 'layer_types'):
            lora.attach_lora(wrong, rank=2, alpha=4, seed=1)
        flat = Gemma4Fixture(torch)
        flat.model.layers = flat.model.language_model.layers
        del flat.model.language_model
        with self.assertRaisesRegex(ValueError, 'language_model.layers'):
            lora.attach_lora(flat, rank=2, alpha=4, seed=1)


class Gemma4Fixture:
    """A Gemma 4 conditional-generation module tree: five text layers, the last two
    shared, sliding head size 4, global head size 8, and a vision tower."""

    def __new__(cls, torch):
        sliding = [True, True, False, True, False]

        class Attention(torch.nn.Module):
            def __init__(self, head_dim):
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 2 * head_dim, bias=False)
                self.k_proj = torch.nn.Linear(8, head_dim, bias=False)
                self.v_proj = torch.nn.Linear(8, head_dim, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self, head_dim):
                super().__init__()
                self.self_attn = Attention(head_dim)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                text = SimpleNamespace(
                    model_type='gemma4_text', num_hidden_layers=5, hidden_size=8,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                    global_head_dim=8, num_kv_shared_layers=2,
                    layer_types=['sliding_attention' if s else 'full_attention' for s in sliding])
                self.config = SimpleNamespace(model_type='gemma4', text_config=text)
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList(
                    [Layer(4 if s else 8) for s in sliding])
                self.model.vision_tower = torch.nn.Linear(8, 8, bias=False)

        return Model()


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
                self.config = SimpleNamespace(model_type='qwen3', num_hidden_layers=2,
                                              hidden_size=4, num_attention_heads=1,
                                              num_key_value_heads=1, head_dim=4)
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([Layer(), Layer()])
                self.model.embed_tokens = torch.nn.Embedding(8, 4)
                self.lm_head = torch.nn.Linear(4, 8, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight

        return Model()


@unittest.skipUnless(os.environ.get('TACK_TRAINING_TESTS'),
                     'set TACK_TRAINING_TESTS with pinned Python libraries')
class LoRAAdapterFileTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def tiny_causal_model(self, device='cpu'):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        return Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, attention_dropout=0.0, tie_word_embeddings=True,
        )).to(device)

    @staticmethod
    def expected_config():
        return {'format': 'tack-qwen3-lora-v1', 'rank': 2, 'alpha': 4.0,
                'targets': ['q_proj', 'v_proj']}

    def create_saved_adapter(self, folder, device='cpu'):
        import lora
        model = self.tiny_causal_model(device)
        original = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        modules = lora.attach_lora(model, rank=2, alpha=4.0, seed=19)
        with self.torch.no_grad():
            for index, module in enumerate(modules.values(), 1):
                module.lora_B.fill_(index / 100)
        path = Path(folder) / 'adapter.safetensors'
        result = lora.save_adapter(model, path)
        return model, original, modules, path, result

    @staticmethod
    def model_snapshot(model):
        return (dict(model.named_modules()),
                {id(parameter): (parameter, parameter.detach().clone(), parameter.requires_grad)
                 for parameter in model.parameters()})

    def assert_model_snapshot(self, model, snapshot):
        modules, parameters = snapshot
        self.assertEqual(dict(model.named_modules()), modules)
        for parameter, value, requires_grad in parameters.values():
            self.assertEqual(parameter.requires_grad, requires_grad)
            self.assertTrue(self.torch.equal(parameter, value))

    def assert_roundtrip(self, device):
        import lora
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, base_state, modules, path, saved = self.create_saved_adapter(root, device)
            self.assertEqual(saved['config'], self.expected_config())
            self.assertEqual(set(saved['file_pin']), {'size', 'sha256'})
            self.assertLessEqual(saved['file_pin']['size'], lora.MAX_ADAPTER_FILE_BYTES)
            self.assertEqual(saved['file_pin']['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            state = lora.adapter_state_dict(source)
            self.assertTrue(state)
            self.assertEqual(set(state), {
                f'model.layers.{index}.self_attn.{projection}.lora_{factor}'
                for index in range(2) for projection in ('q_proj', 'v_proj')
                for factor in ('A', 'B')
            })
            self.assertTrue(all(value.device.type == 'cpu' and value.grad_fn is None
                                for value in state.values()))

            target = self.tiny_causal_model(device)
            target.load_state_dict(base_state)
            loaded = lora.load_adapter(target, path, saved['file_pin'], saved['config'], seed=19)
            self.assertEqual(set(loaded), set(modules))
            restored = lora.adapter_state_dict(target)
            self.assertEqual(set(restored), set(state))
            for name in state:
                self.assertTrue(self.torch.equal(restored[name], state[name]))
            tokens = self.torch.tensor([[1, 4, 7]], dtype=self.torch.long, device=device)
            self.torch.testing.assert_close(source(input_ids=tokens).logits,
                                            target(input_ids=tokens).logits, rtol=0, atol=0)
            adapter_parameters = {id(parameter) for module in loaded.values()
                                  for parameter in (module.lora_A, module.lora_B)}
            self.assertTrue(all(not parameter.requires_grad
                                for parameter in target.parameters()
                                if id(parameter) not in adapter_parameters))

    def test_cpu_adapter_file_roundtrip_and_exact_tensor_contract(self):
        self.assert_roundtrip('cpu')

    def test_effective_weight_identity_matches_fixed_independent_vector(self):
        import lora
        config = self.expected_config()
        identity = lora.effective_weights_sha256('0' * 64, '1' * 64, config)
        body = ('tack-lora-weight-set-v1\n'
                f'base\t{"0" * 64}\n'
                f'adapter\t{"1" * 64}\n'
                'rank\t2\n'
                f'alpha_f64_bits\t{struct.pack(">d", 4.0).hex()}\n'
                'targets\tq_proj,v_proj\n')
        self.assertEqual(hashlib.sha256(body.encode('ascii')).hexdigest(),
                         'ea76dbf39f942cf395409537a9ef18adb2e690b8c5dba3cf285f4e1089016e50')
        self.assertEqual(identity, 'ea76dbf39f942cf395409537a9ef18adb2e690b8c5dba3cf285f4e1089016e50')

    def test_bad_adapter_bytes_fail_before_any_model_mutation(self):
        import lora
        from safetensors.torch import save

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, base_state, _, valid_path, saved = self.create_saved_adapter(root)
            good_state = lora.adapter_state_dict(source)
            first_name = next(iter(good_state))
            bad_shape = dict(good_state)
            bad_shape[first_name] = bad_shape[first_name].reshape(-1)[:-1]
            bad_dtype = dict(good_state)
            bad_dtype[first_name] = bad_dtype[first_name].double()
            bad_nonfinite = dict(good_state)
            bad_nonfinite[first_name] = bad_nonfinite[first_name].clone()
            bad_nonfinite[first_name].view(-1)[0] = float('nan')
            bad_name = dict(good_state)
            bad_name['not-an-adapter.weight'] = self.torch.zeros(1)

            duplicate_entry = json.dumps({'dtype': 'F32', 'shape': [1],
                                          'data_offsets': [0, 4]}, separators=(',', ':'))
            duplicate_name = first_name
            duplicate_header = ('{"' + duplicate_name + '":' + duplicate_entry +
                                ',"' + duplicate_name + '":' + duplicate_entry + '}').encode()
            duplicate_json = struct.pack('<Q', len(duplicate_header)) + duplicate_header + b'\0' * 4
            malformed = [
                ('changed-bytes', valid_path.read_bytes()[:-1] + bytes([valid_path.read_bytes()[-1] ^ 1]),
                 saved['file_pin'], 'checksum|SHA'),
                ('unknown-name', save(bad_name), None, 'tensor|name'),
                ('wrong-shape', save(bad_shape), None, 'shape'),
                ('wrong-dtype', save(bad_dtype), None, 'F32|dtype'),
                ('nonfinite', save(bad_nonfinite), None, 'finite'),
                ('duplicate-header', duplicate_json, None, 'duplicate'),
            ]
            for name, payload, pin, expected_error in malformed:
                with self.subTest(name=name):
                    case_dir = root / name
                    case_dir.mkdir()
                    path = case_dir / 'adapter.safetensors'
                    path.write_bytes(payload)
                    file_pin = pin or {'size': len(payload),
                                       'sha256': hashlib.sha256(payload).hexdigest()}
                    target = self.tiny_causal_model()
                    target.load_state_dict(base_state)
                    snapshot = self.model_snapshot(target)
                    with self.assertRaisesRegex((ValueError, OSError), expected_error):
                        lora.load_adapter(target, path, file_pin, saved['config'], seed=19)
                    self.assert_model_snapshot(target, snapshot)

    def test_adapter_symlink_is_rejected_before_mutation(self):
        import lora
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, base_state, _, path, saved = self.create_saved_adapter(root)
            link_dir = root / 'symlink'
            link_dir.mkdir()
            link = link_dir / 'adapter.safetensors'
            link.symlink_to(path)
            target = self.tiny_causal_model()
            target.load_state_dict(base_state)
            snapshot = self.model_snapshot(target)
            with self.assertRaisesRegex(ValueError, 'symlink|regular'):
                lora.load_adapter(target, link, saved['file_pin'], saved['config'], seed=19)
            self.assert_model_snapshot(target, snapshot)

    def test_save_refuses_overwrite_and_bad_config_does_not_change_model(self):
        import lora
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, _, _, path, _ = self.create_saved_adapter(root)
            saved = path.read_bytes()
            with self.assertRaises(FileExistsError):
                lora.save_adapter(model, path)
            self.assertEqual(path.read_bytes(), saved)
            target = self.tiny_causal_model()
            snapshot = self.model_snapshot(target)
            bad_config = dict(self.expected_config(), unexpected='value')
            with self.assertRaisesRegex(ValueError, 'config|keys'):
                lora.load_adapter(target, root / 'missing' / 'adapter.safetensors',
                                  {'size': 1, 'sha256': '0' * 64}, bad_config)
            self.assert_model_snapshot(target, snapshot)

    def tiny_causal_model_from_state(self, state):
        model = self.tiny_causal_model()
        model.load_state_dict(state)
        return model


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


@unittest.skipUnless(os.environ.get('TACK_MPS_TRAINING_TESTS'),
                     'set TACK_MPS_TRAINING_TESTS on Apple Silicon')
class MpsLoRAAdapterFileTests(unittest.TestCase):
    tiny_causal_model = LoRAAdapterFileTests.tiny_causal_model
    create_saved_adapter = LoRAAdapterFileTests.create_saved_adapter
    expected_config = staticmethod(LoRAAdapterFileTests.expected_config)

    def setUp(self):
        import torch
        self.torch = torch

    def test_mps_adapter_file_roundtrip(self):
        torch = self.torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            self.skipTest('MPS regression requires CPU fallback disabled')
        LoRAAdapterFileTests.assert_roundtrip(self, 'mps')

"""The explicit block-diagonal application matches the implicit default."""
import copy
import json
import tempfile
import unittest
from contextvars import copy_context
from pathlib import Path

import torch
from torch import nn

from quic_petf_vla import (
    COMPOUND_APPLICATIONS, EXPLICIT_BLOCKDIAG, IMPLICIT_C2, AdapterConfig, CompoundOperator, QuICConv2d,
    QuICLinear, compound_application, inject, load_adapter, save_adapter, saved_compound_application,
    set_compound_application, use_compound_application,
)

HOST = {"checkpoint_id": "unit-test-host", "revision": "a" * 40, "checkpoint_sha256": "b" * 64}

CONFIGS = [
    dict(orders=(1,), block_count=2, base_size=4),           # C1 + padding
    dict(orders=(1,), block_count=4, base_size=8),           # C1 without padding (unchanged path)
    dict(orders=(1, 2), block_count=2, base_size=4),
    dict(orders=(1, 2), block_count=2, base_size=4, share_across_blocks=True),
    dict(orders=(1, 2), block_count=2, base_size=4, orthogonal=False),
    dict(orders=(2,), block_count=2, base_size=5),
    dict(orders=(1, 3), block_count=2, base_size=4),
    dict(orders=(1, 2, 3), block_count=2, base_size=4),
]


def outputs_and_grads(operator, values, readout):
    result = operator(values)
    grads = torch.autograd.grad((result * readout).sum(), (values, operator.parameter))
    return (result.detach(),) + grads


class ExplicitApplicationTests(unittest.TestCase):
    def tearDown(self):
        set_compound_application(IMPLICIT_C2)

    def test_selection_and_context_restore(self):
        self.assertEqual(compound_application(), IMPLICIT_C2)
        self.assertEqual(COMPOUND_APPLICATIONS, (IMPLICIT_C2, EXPLICIT_BLOCKDIAG))
        with use_compound_application(EXPLICIT_BLOCKDIAG):
            self.assertEqual(compound_application(), EXPLICIT_BLOCKDIAG)
        self.assertEqual(compound_application(), IMPLICIT_C2)
        with self.assertRaises(ValueError):
            set_compound_application("blockdiag")

    def test_scoped_application_does_not_change_other_contexts(self):
        other = copy_context()
        with use_compound_application(EXPLICIT_BLOCKDIAG):
            self.assertEqual(other.run(compound_application), IMPLICIT_C2)
            with use_compound_application(IMPLICIT_C2):
                self.assertEqual(compound_application(), IMPLICIT_C2)
            self.assertEqual(compound_application(), EXPLICIT_BLOCKDIAG)
        self.assertEqual(compound_application(), IMPLICIT_C2)

    def test_float64_outputs_and_gradients_match_implicit(self):
        torch.manual_seed(7)
        for kwargs in CONFIGS:
            operator = CompoundOperator(32, AdapterConfig(construction_dtype="float64", **kwargs),
                                        device=torch.device("cpu"))
            with torch.no_grad():
                operator.parameter.normal_(std=0.1)
            for shape in ((32,), (3, 32), (2, 3, 4, 32)):
                with self.subTest(config=kwargs, shape=shape):
                    # A strided last axis also covers the convolution movedim view.
                    values = torch.randn(*shape[:-1], 64, dtype=torch.float64)[..., ::2].requires_grad_()
                    readout = torch.randn(shape, dtype=torch.float64)
                    expected = outputs_and_grads(operator, values, readout)
                    with use_compound_application(EXPLICIT_BLOCKDIAG):
                        actual = outputs_and_grads(operator, values, readout)
                    for found, reference in zip(actual, expected):
                        torch.testing.assert_close(found, reference, atol=1e-12, rtol=1e-12)

    def test_rotation_blocks_match_compound_matrices(self):
        torch.manual_seed(3)
        operator = CompoundOperator(32, AdapterConfig(orders=(1, 2, 3), block_count=2, base_size=4,
                                                      construction_dtype="float64"), device=torch.device("cpu"))
        with torch.no_grad():
            operator.parameter.normal_(std=0.2)
        rotation, start = operator.rotation_blocks(), 0
        for matrix in operator.matrices():
            end = start + matrix.shape[-1]
            torch.testing.assert_close(rotation[:, start:end, start:end], matrix, atol=1e-13, rtol=1e-13)
            start = end
        torch.testing.assert_close(rotation[:, start:, start:], torch.eye(16 - start, dtype=torch.float64).expand(2, -1, -1))

    def test_bf16_identity_at_initialization_is_exact(self):
        torch.manual_seed(11)
        layer = nn.Linear(24, 32, bias=True).to(torch.bfloat16)
        values = torch.randn(5, 24, dtype=torch.bfloat16)
        for kwargs in CONFIGS:
            with self.subTest(config=kwargs), use_compound_application(EXPLICIT_BLOCKDIAG):
                module = QuICLinear(layer, AdapterConfig(**kwargs))
                self.assertTrue(torch.equal(module(values), layer(values)))
                with torch.inference_mode():
                    self.assertTrue(torch.equal(module(values), layer(values)))

    def test_inference_cache_is_exact_and_invalidated(self):
        torch.manual_seed(5)
        module = QuICLinear(nn.Linear(24, 32), AdapterConfig(orders=(1, 2), block_count=2, base_size=4))
        values = torch.randn(6, 24)
        with use_compound_application(EXPLICIT_BLOCKDIAG):
            # First call in inference mode, then a training step: cached selectors stay usable for backward.
            with torch.inference_mode():
                module.eval()
                module(values)
            module.train()
            with torch.no_grad():
                module.adapter.parameter.normal_(std=0.1)
            module(values).sum().backward()
            self.assertTrue(torch.isfinite(module.adapter.parameter.grad).all())
            with torch.no_grad():
                rebuilt = module(values)
                module.eval()
                first, second = module(values), module(values)
            self.assertTrue(torch.equal(first, rebuilt) and torch.equal(second, rebuilt))
            self.assertIn("_explicit_cache", module.adapter.__dict__)
            with torch.no_grad():
                module.adapter.parameter.add_(0.01)
                changed = module(values)
                module.train()
                reference = module(values)
            self.assertTrue(torch.equal(changed, reference))
            self.assertFalse(torch.equal(changed, rebuilt))
            self.assertNotIn("_explicit_cache", module.adapter.__dict__)

    def test_conv2d_matches_implicit(self):
        torch.manual_seed(13)
        layer = nn.Conv2d(3, 16, 3, padding=1, dtype=torch.float64)
        module = QuICConv2d(layer, AdapterConfig(orders=(1, 2), block_count=2, base_size=3,
                                                 construction_dtype="float64"))
        with torch.no_grad():
            module.adapter.parameter.normal_(std=0.1)
        values = torch.randn(2, 3, 5, 5, dtype=torch.float64)
        expected = module(values)
        with use_compound_application(EXPLICIT_BLOCKDIAG):
            torch.testing.assert_close(module(values), expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(module.merged_conv2d()(values), expected, atol=1e-12, rtol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_openvla_vocabulary_head_batch4_forward_backward_memory(self):
        operator = CompoundOperator(32064, AdapterConfig(block_count=8), device=torch.device("cuda"))
        values = torch.randn(4, 294, 32064, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with use_compound_application(EXPLICIT_BLOCKDIAG):
            actual = operator(values)
            torch.testing.assert_close(actual, values, atol=0, rtol=0)
            actual.float().mean().backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        # Speed for memory: explicit C2 pieces of 3828^2 per block (n = 88) are saved for backward.
        # RTX 4090, torch 2.2: 3.89 GiB here vs 1.46 GiB implicit.
        self.assertLess(peak, 4.5 * 1024**3)
        self.assertTrue(torch.isfinite(values.grad).all())
        self.assertTrue(torch.isfinite(operator.parameter.grad).all())
        print(f"explicit QP2 vocabulary head batch4 forward/backward peak delta: {peak / 1024**3:.3f} GiB")


if __name__ == "__main__":
    unittest.main()


class ArtifactRecordTests(unittest.TestCase):
    """Adapters record the application they were saved under and refuse another one."""

    def setUp(self):
        torch.manual_seed(5)
        self.original = nn.Sequential(nn.Linear(4, 20))   # block 10 = C1 (4) + C2 (6)
        self.model = copy.deepcopy(self.original)
        inject(self.model, {"0": AdapterConfig(orders=(1, 2), block_count=2, base_size=4)})
        with torch.no_grad():
            self.model[0].adapter.parameter.normal_(std=0.2)
        self.values = torch.randn(3, 4, dtype=torch.bfloat16)

    def tearDown(self):
        set_compound_application(IMPLICIT_C2)

    def test_default_is_recorded_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = save_adapter(self.model, tmp, HOST)
            self.assertEqual(report["compound_application"], IMPLICIT_C2)
            self.assertEqual(saved_compound_application(tmp), IMPLICIT_C2)
            restored = copy.deepcopy(self.original)
            load_adapter(restored, tmp, HOST)
            with use_compound_application(EXPLICIT_BLOCKDIAG):
                with self.assertRaisesRegex(ValueError, "implicit-c2"):
                    load_adapter(copy.deepcopy(self.original), tmp, HOST)

    def test_explicit_artifact_needs_explicit_process(self):
        model = self.model.to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            with use_compound_application(EXPLICIT_BLOCKDIAG):
                expected = model(self.values)
                save_adapter(model, tmp, HOST)
            self.assertEqual(saved_compound_application(tmp), EXPLICIT_BLOCKDIAG)
            fresh = copy.deepcopy(self.original).to(torch.bfloat16)
            with self.assertRaisesRegex(ValueError, "set_compound_application"):
                load_adapter(fresh, tmp, HOST)
            self.assertIs(type(fresh[0]), nn.Linear)   # refused before injection
            with use_compound_application(EXPLICIT_BLOCKDIAG):
                load_adapter(fresh, tmp, HOST)
                torch.testing.assert_close(fresh(self.values), expected, atol=0, rtol=0)

    def test_legacy_artifact_without_record_loads_under_either(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(self.model, tmp, HOST)
            path = Path(tmp) / "adapter.json"
            payload = json.loads(path.read_text())
            del payload["compound_application"]
            path.write_text(json.dumps(payload))
            self.assertIsNone(saved_compound_application(tmp))
            load_adapter(copy.deepcopy(self.original), tmp, HOST)
            with use_compound_application(EXPLICIT_BLOCKDIAG):
                load_adapter(copy.deepcopy(self.original), tmp, HOST)

    def test_unknown_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_adapter(self.model, tmp, HOST)
            path = Path(tmp) / "adapter.json"
            payload = json.loads(path.read_text())
            payload["compound_application"] = "blockdiag"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "unknown compound application"):
                saved_compound_application(tmp)
            with self.assertRaisesRegex(ValueError, "unknown compound application"):
                load_adapter(copy.deepcopy(self.original), tmp, HOST)

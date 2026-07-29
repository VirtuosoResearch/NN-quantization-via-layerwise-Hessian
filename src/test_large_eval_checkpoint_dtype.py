import unittest

import torch

from large_eval import _align_weight_clip_dtypes, _weight_clip_dtype_names


class _TinyQuantizedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        self.proj.weight_clip_val = torch.nn.Parameter(
            torch.ones(2, 1, dtype=torch.float32)
        )


class CheckpointScaleDtypeTest(unittest.TestCase):
    def test_restores_bfloat16_checkpoint_scale_dtype(self):
        model = _TinyQuantizedModel()
        checkpoint_state = {
            "proj.weight": model.proj.weight.detach().clone(),
            "proj.weight_clip_val": torch.ones(2, 1, dtype=torch.bfloat16),
        }

        restored_dtypes = _align_weight_clip_dtypes(model, checkpoint_state)

        self.assertEqual(restored_dtypes, ("torch.bfloat16",))
        self.assertEqual(model.proj.weight.dtype, torch.float32)
        self.assertEqual(model.proj.weight_clip_val.dtype, torch.bfloat16)
        self.assertEqual(_weight_clip_dtype_names(model), ("torch.bfloat16",))

    def test_keeps_float32_checkpoint_scale_dtype(self):
        model = _TinyQuantizedModel().to(dtype=torch.bfloat16)
        checkpoint_state = {
            "proj.weight_clip_val": torch.ones(2, 1, dtype=torch.float32),
        }

        restored_dtypes = _align_weight_clip_dtypes(model, checkpoint_state)

        self.assertEqual(restored_dtypes, ("torch.float32",))
        self.assertEqual(model.proj.weight.dtype, torch.bfloat16)
        self.assertEqual(model.proj.weight_clip_val.dtype, torch.float32)

    def test_rejects_scale_for_unknown_model_parameter(self):
        model = _TinyQuantizedModel()
        with self.assertRaises(KeyError):
            _align_weight_clip_dtypes(
                model,
                {
                    "missing.weight_clip_val": torch.ones(
                        1, 1, dtype=torch.bfloat16
                    )
                },
            )

    def test_rejects_checkpoint_without_model_scale(self):
        model = _TinyQuantizedModel()
        with self.assertRaises(KeyError):
            _align_weight_clip_dtypes(
                model,
                {"proj.weight": model.proj.weight.detach().clone()},
            )


if __name__ == "__main__":
    unittest.main()

"""Exercise offline video conversion on tiny CPU tensors without model downloads."""
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch and safetensors packages")
class PruneTest(unittest.TestCase):
    def test_streamed_checkpoint(self):
        from tools.prepare_video import prune

        gen = torch.Generator().manual_seed(17)

        def matrix(*dims):
            return torch.randn(dims, generator=gen) / 12

        tensors = {
            "time_embedder.proj_in.weight": matrix(12, 256),
            "time_embedder.proj_in.bias": matrix(12),
            "time_embedder.proj_out.weight": matrix(16, 12),
            "time_embedder.proj_out.bias": matrix(16),
            "audio_patch_proj.weight": matrix(12, 32).bfloat16(),
        }
        for i in range(51):
            prefix = f"blocks.{i}" if i < 50 else "final_layer"
            tensors[prefix + ".adaln_proj.linear.weight"] = matrix(24, 16).bfloat16()
            tensors[prefix + ".adaln_proj.linear.bias"] = matrix(24).bfloat16()

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "full.safetensors"
            dst = Path(tmp) / "pruned.safetensors"
            save_file(tensors, src)
            prune(src, dst, "cpu")
            out = load_file(dst)
            with self.assertRaises(FileExistsError):
                prune(src, dst, "cpu")
            with self.assertRaises(ValueError):
                prune(dst, src.with_suffix(".again"), "cpu")

        self.assertEqual(len(out), len(tensors) - 3)
        self.assertTrue(torch.equal(out["audio_patch_proj.weight"], tensors["audio_patch_proj.weight"]))
        self.assertEqual(out["adaln_t_table"].shape, (1025, 8))
        # The t=0 endpoint has unit cosine and zero sine lanes.
        x = torch.cat([torch.ones(128), torch.zeros(128)])
        for layer in ["time_embedder.proj_in", "time_embedder.proj_out"]:
            x = torch.nn.functional.silu(tensors[layer + ".weight"] @ x + tensors[layer + ".bias"])
        for prefix in ["blocks.0", "blocks.49", "final_layer"]:
            name = prefix + ".adaln_proj.linear."
            ref = tensors[name + "weight"].float() @ x + tensors[name + "bias"].float()
            actual = out[name + "weight"].float() @ out["adaln_t_table"][0] + out[name + "bias"].float()
            torch.testing.assert_close(actual, ref, atol=.0003, rtol=.001)

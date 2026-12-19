"""Exercise CLI LoRA selection using headers only, before CUDA initialization."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

BINARY = Path(__file__).resolve().parents[1] / "build" / "h3"


@unittest.skipUnless(BINARY.exists(), "requires build/h3")
class VideoLoRA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "h3 video" not in subprocess.run([BINARY, "video", "--help"], text=True,
                                            capture_output=True).stdout:
            raise unittest.SkipTest("requires a video build")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def checkpoint(self, name, fold=None, packed=True):
        header = {}
        if packed:
            header["h3.sm120.v1.adaln_t_table"] = {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}
        if fold:
            header["__metadata__"] = {"h3.folded_lora": fold}
        data = json.dumps(header).encode()
        path = self.root / name
        path.write_bytes(struct.pack("<Q", len(data)) + data)
        return path

    def expect(self, message, *args):
        result = subprocess.run([BINARY, *args], cwd=self.root, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertFalse((self.root / "output.mp4").exists())
        self.assertFalse((self.root / "preview.mp4").exists())

    def video(self, message, model, *args):
        self.expect(message, "video", "--model", model, "--prompt", "test", *args)

    def test_legacy(self):
        model = self.checkpoint("sulphur-3-ref2va-flex.h3")
        for adapter in ("flex", "turbo", "custom.safetensors"):
            self.video("already has a folded", model, "--lora", adapter)
        self.video("--fast-preview", model, "--fast-preview")
        self.video("Use --schedule flex", model, "--schedule", "base")
        self.video("no LoRA metadata", model.rename(self.root / "renamed.h3"), "--lora", "flex")

    def test_metadata(self):
        for packed in (True, False):
            model = self.checkpoint("renamed", "flex", packed)
            self.video("already has a folded", model, "--lora", "turbo")
            self.video("Use --schedule flex", model, "--schedule", "turbo")
            # A valid combination gets as far as the missing tensors in this fixture.
            self.video("audio_patch_proj.weight", model, "--schedule", "flex", "--lora", "none")
        self.video("already has a folded", self.checkpoint("style", "custom"), "--lora", "flex")
        self.video("audio_patch_proj.weight", self.checkpoint("accel", "turbo"), "--fast-preview")
        self.video("missing LoRA", self.checkpoint("plain", "none"), "--lora", "flex")

    def test_duplicates(self):
        adapter = self.checkpoint("pika_h3_flex_ref2va_v1_bf16.safetensors", packed=False)
        self.video("only once", "fl2va", "--lora", "flex", "--lora", "turbo")
        self.expect("same LoRA twice", "convert", "--fold", adapter, "--fold", adapter)
        other = self.checkpoint("minimax_h3_ref2v_turbo_4step.safetensors", packed=False)
        self.expect("two acceleration LoRAs", "convert", "--fold", adapter, "--fold", other)

    def test_step_reuse_requires_six_step_flex(self):
        flex = self.checkpoint("flex.h3", "flex")
        turbo = self.checkpoint("turbo.h3", "turbo")
        self.video("conflicts with --fast-preview", flex, "--step-reuse", "--fast-preview")
        self.video("requires Flex with 6 steps", turbo, "--step-reuse", "--steps", "6")
        self.video("requires Flex with 6 steps", flex, "--steps", "4", "--step-reuse")
        self.video("audio_patch_proj.weight", flex, "--step-reuse")
        self.video("audio_patch_proj.weight", flex, "--no-step-reuse")
        self.video("audio_patch_proj.weight", flex, "--steps", "4")
        self.video("audio_patch_proj.weight", turbo, "--fast-preview", "--no-step-reuse")
        for first, second in [("--step-reuse", "--no-step-reuse"), ("--no-step-reuse", "--step-reuse")]:
            self.video("conflicts with --no-step-reuse", flex, first, second)

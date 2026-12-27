"""Image generation via local GPU inference using diffusers (FLUX models).

Portable across vendors/architectures: ROCm (AMD, hackathon build) and CUDA
(GTX 1080 / Pascal, RTX 20-50). Pascal has **no bf16 support**, so the dtype
is chosen from the device compute capability (fp16 ≤ 7.5, bf16 above).

Model directories are configurable so the same code works whether the weights
live in ``/root/FLUX.*`` (AMD hackathon box) or ``/workspace/models/FLUX.*``:

  FLUXREEL_MODEL_ROOT  parent dir for FLUX.<variant> (default: /root)
  FLUX_SCHNELL_DIR / FLUX_DEV_DIR / FLUX_2DEV_DIR  explicit per-variant paths
  FLUXREEL_WIDTH/FLUXREEL_HEIGHT  generation size (default 1024x768, 4:3)
  FLUXREEL_OFFLOAD  sequential (default) | model | none
"""

import os
import tempfile
import time
from pathlib import Path

from .base import ImageProvider


# Lazy import — only import torch/diffusers when actually used
_torch = None
_diffusers = None
_Pipeline = None


def _ensure_imports():
    global _torch, _diffusers, _Pipeline
    if _torch is not None:
        return
    import torch as _torch
    from diffusers import FluxPipeline as _Pipeline
    import diffusers as _diffusers


def _model_root() -> str:
    return os.environ.get("FLUXREEL_MODEL_ROOT", "/root")


def _model_paths() -> dict[str, str]:
    root = _model_root()
    return {
        "schnell": os.environ.get("FLUX_SCHNELL_DIR", f"{root}/FLUX.1-schnell"),
        "dev": os.environ.get("FLUX_DEV_DIR", f"{root}/FLUX.1-dev"),
        "2-dev": os.environ.get("FLUX_2DEV_DIR", f"{root}/FLUX.2-dev"),
    }


# Map short names to model paths (recomputed per provider instance)
MODEL_PATHS = _model_paths()

# Default generation params per model variant
MODEL_PARAMS = {
    "schnell": {"steps": 4, "guidance": 0.0},
    "dev": {"steps": 28, "guidance": 3.5},
    "2-dev": {"steps": 28, "guidance": 3.5},
}


def _device_dtype():
    """Pick a dtype the device actually supports (Pascal/GTX 10xx → fp16)."""
    if not _torch.cuda.is_available():
        return _torch.float32
    major, _minor = _torch.cuda.get_device_capability(0)
    if major < 8:  # Turing and older: no bf16
        return _torch.float16
    return _torch.bfloat16


class LocalGPUProvider(ImageProvider):
    """Generate images locally using diffusers on the local GPU (CUDA or ROCm).

    Uses FLUX models from FLUXREEL_MODEL_ROOT (default /root/FLUX.*).
    """

    def __init__(self, variant: str = "schnell"):
        if variant not in MODEL_PATHS:
            valid = list(MODEL_PATHS.keys())
            raise ValueError(f"Unknown variant '{variant}'. Valid: {valid}")
        self._variant = variant
        self._model_dir = _model_paths()[variant]
        self._pipe = None
        self._loaded = False
        self._width = int(os.environ.get("FLUXREEL_WIDTH", 1024))
        self._height = int(os.environ.get("FLUXREEL_HEIGHT", 768))
        self._offload = os.environ.get("FLUXREEL_OFFLOAD", "sequential")

    @property
    def name(self) -> str:
        return f"Local GPU (FLUX.{self._variant})"

    @property
    def model_name(self) -> str:
        return f"black-forest-labs/FLUX.1-{self._variant}"

    def available(self) -> tuple[bool, str]:
        if not os.path.isdir(self._model_dir):
            return False, f"Model directory not found: {self._model_dir}"
        return True, "ok"

    def _load_model(self):
        """Load the FLUX pipeline (lazy, on first use)."""
        if self._loaded and self._pipe is not None:
            return

        _ensure_imports()

        if not os.path.isdir(self._model_dir):
            raise RuntimeError(
                f"Model directory not found: {self._model_dir}\n"
                f"Download it first with: fluxreel download flux {self._variant}"
            )

        dtype = _device_dtype()
        print(f"  Loading model from {self._model_dir} (dtype={dtype})...")
        t0 = time.time()
        self._pipe = _Pipeline.from_pretrained(self._model_dir, torch_dtype=dtype)

        # Small-VRAM cards (8 GB GTX 1080) need the staged offload path;
        # enable_model_cpu_offload() is the faster option when RAM is tight.
        if self._offload == "model" and hasattr(self._pipe, "enable_model_cpu_offload"):
            self._pipe.enable_model_cpu_offload()
        elif self._offload != "none":
            self._pipe.enable_sequential_cpu_offload()
        self._pipe.enable_attention_slicing()
        print(f"  Model loaded in {time.time() - t0:.1f}s")
        self._loaded = True

    def generate_image(self, prompt: str, scene_index: int = 0) -> str | None:
        """Generate an image using the local GPU.

        Returns path to the image file, or None on failure.
        """
        try:
            self._load_model()
        except Exception as e:
            print(f"  Error loading model: {e}")
            return None

        params = MODEL_PARAMS[self._variant]

        print(
            f"  Generating image (local GPU, {self._variant}, "
            f"{params['steps']} steps, {self._width}x{self._height})..."
        )
        t0 = time.time()
        try:
            image = self._pipe(
                prompt,
                num_inference_steps=params["steps"],
                guidance_scale=params["guidance"],
                width=self._width,
                height=self._height,
            ).images[0]
            elapsed = time.time() - t0
            print(f"  Image generated in {elapsed:.1f}s")
        except Exception as e:
            print(f"  Error during inference: {e}")
            return None

        # Save to temp file
        temp_dir = Path(tempfile.mkdtemp(prefix=f"local_img_{scene_index}_"))
        out_path = str(temp_dir / f"local_scene_{scene_index:03d}.png")
        image.save(out_path)
        print(f"  Saved: {out_path}")

        # Report VRAM usage
        try:
            vram = _torch.cuda.max_memory_allocated() / 1e9
            print(f"  Max VRAM: {vram:.2f} GB")
            _torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        return out_path

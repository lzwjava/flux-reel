"""Image generation via local stable-diffusion.cpp (FLUX.1-schnell GGUF).

Runs `sd-cli` (CUDA build) with the quantized FLUX GGUF weights — no
diffusers/torch needed. Works on small-VRAM cards (GTX 1080 / 8 GB, Pascal)
because the weights are 4-bit and the bit that does not fit can be offloaded.

Each generation spawns a fresh sd-cli process; a lock serializes runs so
concurrent scene threads don't exhaust VRAM.

Config via env vars:
  SDCPP_BIN            path to the sd-cli binary (auto-detected if unset)
  SDCPP_MODEL_DIR      path to the models directory (auto-detected if unset)
  SDCPP_WIDTH          image width  (default 640 — 4:3 for the video slide)
  SDCPP_HEIGHT         image height (default 480)
  SDCPP_STEPS          inference steps (default 4 — FLUX.1-schnell)
  SDCPP_MAX_VRAM       --max-vram budget in GB (default: detected free VRAM - 1)
  SDCPP_BACKEND        --backend string (auto-detected for the build's syntax)
  SDCPP_VAE_CPU        1 → decode the VAE on CPU (saves ~1 GB VRAM, ~5x slower)
  SDCPP_THREADS        CPU threads for the text encoders (default: min(24, cores))
  SDCPP_OFFLOAD_CPU    1 → add --offload-to-cpu (shared / very small GPUs)
  SDCPP_PAUSE_SERVICES comma-separated supervisor programs to stop while
                       generating and restart afterwards (e.g. "llamacpp" on a
                       box where an LLM server holds most of the VRAM)
  SDCPP_EXTRA_ARGS     extra raw flags appended to every sd-cli call
"""

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .base import ImageProvider

DEFAULT_BIN_CANDIDATES = [
    os.environ.get("SDCPP_BIN") or "",
    "/workspace/stable-diffusion.cpp/build/bin/sd-cli",
    "/workspace/fluxreel/sd_cpp/build/bin/sd-cli",
    "/mnt/data/zz/flux/sd_cpp/build/bin/sd-cli",
]

DEFAULT_MODEL_DIR_CANDIDATES = [
    os.environ.get("SDCPP_MODEL_DIR") or "",
    "/workspace/fluxreel/models",
    "/mnt/data/zz/flux/models",
]

# First existing file wins — lets the same provider work with the Q4_0/Q8_0
# GGUF set, the upstream fp16 safetensors set, or any mix of them.
MODEL_FILE_CANDIDATES = {
    "diffusion": [
        "flux1-schnell-Q4_0.gguf",
        "flux1-schnell-Q4_K_S.gguf",
        "flux1-schnell-Q8_0.gguf",
        "flux1-dev-Q4_0.gguf",
        "flux1-schnell.safetensors",
    ],
    "vae": ["ae.safetensors", "ae.sft", "diffusion_pytorch_model.safetensors"],
    "clip_l": ["clip_l.safetensors", "clip_l.sft"],
    "t5xxl": [
        "t5-v1_1-xxl-encoder-Q8_0.gguf",
        "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
        "t5-v1_1-xxl-encoder-fp16.gguf",
        "t5xxl_fp16.safetensors",
        "t5xxl_fp8_e4m3fn.safetensors",
    ],
}

# Backwards-compatible aliases (older deployments / docs referenced these).
DEFAULT_SD_CPP_DIR = "/workspace/fluxreel"
DEFAULT_BIN = DEFAULT_BIN_CANDIDATES[1]
DEFAULT_MODEL_DIR = DEFAULT_MODEL_DIR_CANDIDATES[1]
MODEL_FILES = {k: v[0] for k, v in MODEL_FILE_CANDIDATES.items()}

_help_cache: dict[str, str] = {}

# One sd-cli process at a time, process-wide: scenes from *different* jobs
# would otherwise fight over the same VRAM and over the pause/resume of the
# co-resident LLM server.
_GPU_LOCK = threading.Lock()


def _detect_free_vram_gb() -> int | None:
    """Best-effort free VRAM in GB (nvidia-smi). None when unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return None
        total, used = [int(x) for x in out.stdout.strip().splitlines()[0].split(",")]
        return max(0, (total - used) // 1024)
    except Exception:
        return None


def _pause_services() -> list[str]:
    """Stop the services listed in SDCPP_PAUSE_SERVICES; return those stopped."""
    names = [
        n.strip()
        for n in os.environ.get("SDCPP_PAUSE_SERVICES", "").split(",")
        if n.strip()
    ]
    stopped = []
    for name in names:
        r = subprocess.run(
            ["supervisorctl", "stop", name], capture_output=True, text=True
        )
        ok = r.returncode == 0 and "stopped" in (r.stdout + r.stderr).lower()
        print(
            f"  GPU: {'paused' if ok else 'could not pause'} {name}"
            if ok
            else f"  GPU: could not pause {name} ({(r.stdout + r.stderr).strip()[:120]})"
        )
        if ok:
            stopped.append(name)
    if stopped:
        time.sleep(3)  # let the driver reclaim VRAM
    return stopped


def _resume_services(names: list[str]) -> None:
    for name in names:
        subprocess.run(["supervisorctl", "start", name], capture_output=True, text=True)
        print(f"  GPU: resumed {name}")


class SdCppProvider(ImageProvider):
    """Generate images locally via stable-diffusion.cpp + FLUX.1-schnell GGUF."""

    def __init__(
        self,
        bin_path: str | None = None,
        model_dir: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        max_vram: int | None = None,
        seed: int = 42,
    ):
        self._bin = (
            bin_path
            or os.environ.get("SDCPP_BIN")
            or next(
                (p for p in DEFAULT_BIN_CANDIDATES if p and os.path.isfile(p)),
                DEFAULT_BIN,
            )
        )
        self._model_dir = (
            model_dir
            or os.environ.get("SDCPP_MODEL_DIR")
            or next(
                (p for p in DEFAULT_MODEL_DIR_CANDIDATES if p and os.path.isdir(p)),
                DEFAULT_MODEL_DIR,
            )
        )
        # 4:3 aspect (640x480) — small enough for an 8 GB Pascal card
        self._width = int(os.environ.get("SDCPP_WIDTH", width or 640))
        self._height = int(os.environ.get("SDCPP_HEIGHT", height or 480))
        self._steps = int(os.environ.get("SDCPP_STEPS", steps or 4))
        free = _detect_free_vram_gb()
        default_vram = max(2, (free if free is not None else 10) - 1)
        self._max_vram = int(
            os.environ.get("SDCPP_MAX_VRAM", max_vram or default_vram)
        )
        self._backend = os.environ.get("SDCPP_BACKEND", None)
        self._vae_cpu = os.environ.get("SDCPP_VAE_CPU", "") not in ("", "0", "false")
        self._threads = int(
            os.environ.get("SDCPP_THREADS", min(24, os.cpu_count() or 8))
        )
        self._offload_cpu = os.environ.get("SDCPP_OFFLOAD_CPU", "") not in ("", "0", "false")
        self._extra_args = os.environ.get("SDCPP_EXTRA_ARGS", "").split()
        self._seed = seed
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "Local sd-cpp (FLUX.1-schnell GGUF)"

    @property
    def model_name(self) -> str:
        found = self._model_paths()
        quant = os.path.basename(found.get("diffusion", "")) or "flux1-schnell"
        return f"black-forest-labs/FLUX.1-schnell ({quant} via stable-diffusion.cpp)"

    # ── capability probing ───────────────────────────────────────────────

    def _help_text(self) -> str:
        """Cached `sd-cli --help` output (used to feature-detect flags)."""
        if self._bin not in _help_cache:
            try:
                r = subprocess.run(
                    [self._bin, "--help"], capture_output=True, text=True, timeout=30
                )
                _help_cache[self._bin] = r.stdout + r.stderr
            except Exception:
                _help_cache[self._bin] = ""
        return _help_cache[self._bin]

    def _supports(self, flag: str) -> bool:
        return flag in self._help_text()

    def _default_backend(self) -> str:
        """Backend string in the syntax the installed sd.cpp understands.

        Old builds: ``diffusion=cuda,clip=cpu,vae=cuda,t5xxl=cpu``
        New builds (2025+): ``clip=cpu`` / ``te=cpu`` / ``vae=cuda0`` style.
        """
        help_text = self._help_text()
        if "te=cpu" in help_text or "vae=cuda0" in help_text or "diffusion=vulkan0" in help_text:
            return "clip=cpu"  # text encoders on CPU: the 8 GB card keeps the DiT
        return "diffusion=cuda,clip=cpu,vae=cuda,t5xxl=cpu"

    # ── model file checks ────────────────────────────────────────────────

    def _model_paths(self) -> dict[str, str]:
        paths = {}
        for role, candidates in MODEL_FILE_CANDIDATES.items():
            for name in candidates:
                candidate = os.path.join(self._model_dir, name)
                if os.path.isfile(candidate):
                    paths[role] = candidate
                    break
        return paths

    def _as_dict(self) -> dict:
        """Full role → filename map with the canonical name filled in."""
        return {k: v[0] for k, v in MODEL_FILE_CANDIDATES.items()}

    def available(self) -> tuple[bool, str]:
        """Return (ok, message) — whether binary + all model files exist."""
        if not os.path.isfile(self._bin):
            return False, (
                f"sd-cli binary not found: {self._bin}\n"
                f"Set SDCPP_BIN, or build stable-diffusion.cpp with CUDA "
                f"(scripts/setup_rtx1080.sh)."
            )
        missing = [
            candidates[0]
            for role, candidates in MODEL_FILE_CANDIDATES.items()
            if role not in self._model_paths()
        ]
        if missing:
            return False, (
                f"Model file(s) missing in {self._model_dir}: {', '.join(missing)}"
            )
        return True, "ok"

    def _check_files(self) -> str | None:
        """Return an error string if the binary or model files are missing."""
        ok, msg = self.available()
        return None if ok else msg

    def _load_model(self):
        """No persistent pipeline — sd-cli loads per process. Just verify files."""
        err = self._check_files()
        if err:
            raise RuntimeError(err)

    # ── generation ───────────────────────────────────────────────────────

    def _build_cmd(self, files: dict[str, str], prompt: str, out_path: str) -> list[str]:
        cmd = [
            self._bin,
            "--diffusion-model", files["diffusion"],
            "--vae", files["vae"],
            "--clip_l", files["clip_l"],
            "--t5xxl", files["t5xxl"],
            "--prompt", prompt,
            "--cfg-scale", "1.0",
            "--sampling-method", "euler",
            "--steps", str(self._steps),
            "--width", str(self._width),
            "--height", str(self._height),
            "--seed", str(self._seed),
            "--output", out_path,
            "--max-vram", str(self._max_vram),
            "--threads", str(self._threads),
        ]

        if self._supports("--vae-tiling"):
            cmd.append("--vae-tiling")
        if self._vae_cpu and self._supports("--vae-on-cpu"):
            cmd.append("--vae-on-cpu")
        if self._offload_cpu:
            for flag in ("--offload-to-cpu", "--clip-on-cpu"):
                if self._supports(flag):
                    cmd.append(flag)

        # Newer sd.cpp builds compile the backend in (e.g. Vulkan) and reject
        # --backend. Omit it when SDCPP_BACKEND is set to empty; otherwise
        # default to the CUDA backend string for classic builds.
        if self._backend is None:
            self._backend = self._default_backend()
        if self._backend:
            cmd += ["--backend", self._backend]

        cmd += self._extra_args
        return cmd

    def generate_image(self, prompt: str, scene_index: int = 0) -> str | None:
        err = self._check_files()
        if err:
            print(f"  Error: {err}")
            return None

        files = self._model_paths()
        temp_dir = Path(tempfile.mkdtemp(prefix=f"sdcpp_img_{scene_index}_"))
        out_path = str(temp_dir / f"scene_{scene_index:03d}.png")
        cmd = self._build_cmd(files, prompt, out_path)

        print(
            f"  Generating image via sd-cpp "
            f"({self._width}x{self._height}, {self._steps} steps, "
            f"max-vram {self._max_vram} GB)..."
        )
        t0 = time.time()
        paused: list[str] = []
        with _GPU_LOCK:  # serialize: each run needs most of the GPU
            paused = _pause_services()
            try:
                result = subprocess.run(cmd, capture_output=True, text=True)
            finally:
                _resume_services(paused)
        elapsed = time.time() - t0

        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0 or not os.path.isfile(out_path):
            tail = "\n".join(
                line
                for line in out.splitlines()
                if re.search(r"error|failed|out of memory|OOM", line, re.I)
            )
            print(f"  sd-cpp failed (rc={result.returncode}):")
            print(f"    {(tail or out[-2000:])[:2000]}")
            return None

        print(f"  Image generated in {elapsed:.1f}s: {out_path}")
        return out_path

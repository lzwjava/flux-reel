"""FluxReel smoke tests.

Three levels, cheapest first:

  python tests/smoke_test.py --check
      Environment report: python deps, ffmpeg, GPU (torch/ROCm or sd-cpp), models.

  python tests/smoke_test.py --provider stub
      Full pipeline (scenes -> slides -> ffmpeg -> mp4) with the LLM and the
      image backend stubbed out. No network, no GPU, no API key. ~10 s.

  python tests/smoke_test.py --provider sdcpp     (or: local)
      Same pipeline but scene images are really generated on the GPU through
      the selected provider. Scene planning is still stubbed, so no LLM key is
      needed. Slow: 5 images x (model load + 4 steps).

Exit code 0 means the smoke test passed.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ── stubbed scene plan (no LLM call) ────────────────────────────────────────

SCENES = [
    {
        "title": "ROCm on AMD GPUs",
        "subtitle": "Local FLUX image generation, no cloud",
        "image_prompt": "a glowing AMD GPU die on a dark workbench, macro photo",
    },
    {
        "title": "Smoke Test",
        "subtitle": "Stubbed LLM + real image backend",
        "image_prompt": "a neon test tube rack in a dark lab, cinematic",
    },
    {
        "title": "中文字幕测试",
        "subtitle": "CJK-aware wrapping and Noto fonts",
        "image_prompt": "chinese calligraphy brush on rice paper, soft light",
    },
    {
        "title": "Compose",
        "subtitle": "1080x1920 slides with title/subtitle bars",
        "image_prompt": "vertical smartphone screen mockup on a desk, minimal",
    },
    {
        "title": "Assemble",
        "subtitle": "ffmpeg H.264 + background music",
        "image_prompt": "film clapperboard and reel on a dark table, dramatic light",
    },
]

STUB_COLORS = [(30, 40, 90), (90, 30, 60), (20, 80, 70), (80, 60, 20), (40, 30, 80)]


def _stub_scenes(markdown_text, model=None, api_key=None, language=None):
    print("  [stub] scene planning -> 5 scenes")
    return [dict(s) for s in SCENES]


def _stub_image(scene_index, prompt, temp_dir, image_model):
    """Draw a 4:3 gradient so slide composition gets realistic input."""
    w, h = 1024, 768
    base = STUB_COLORS[scene_index % len(STUB_COLORS)]
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    for y in range(h):
        k = y / h
        d.line(
            [(0, y), (w, y)],
            fill=tuple(int(c * (0.4 + 0.8 * k)) for c in base),
        )
    d.ellipse([w * 0.3, h * 0.2, w * 0.7, h * 0.8], outline=(255, 255, 255), width=6)
    out = Path(temp_dir) / f"raw_scene_{scene_index:03d}.png"
    img.save(out)
    print(f"  [stub] image {scene_index} -> {out.name}")
    return scene_index, str(out)


# ── environment report ──────────────────────────────────────────────────────


def check_env() -> int:
    ok = True
    print("== python ==")
    print(f"  {sys.version.split()[0]}  ({sys.executable})")
    for mod in ("fastapi", "uvicorn", "PIL", "dotenv", "requests"):
        try:
            __import__(mod)
            print(f"  {mod}: ok")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {mod}: MISSING ({e})")

    print("== ffmpeg ==")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        ver = subprocess.run(
            [ffmpeg, "-hide_banner", "-version"], capture_output=True, text=True
        ).stdout.splitlines()[0]
        enc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True
        ).stdout
        print(f"  {ffmpeg}\n  {ver}\n  libx264: {'yes' if 'libx264' in enc else 'NO'}")
        if "libx264" not in enc:
            ok = False
    else:
        ok = False
        print("  MISSING — install ffmpeg (needs libx264)")

    print("== GPU (torch/ROCm) ==")
    # Run in a subprocess: a wheel without kernels for this GPU aborts the
    # process (SIGABRT from rocBLAS), which a try/except cannot catch.
    probe = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--torch-probe"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    body = (probe.stdout + probe.stderr).strip()
    print("  " + body.replace("\n", "\n  ") if body else "  no output")
    if probe.returncode != 0:
        print(f"  torch probe failed (rc={probe.returncode})")

    print("== GPU (stable-diffusion.cpp) ==")
    sd_bin = os.environ.get("SDCPP_BIN")
    if sd_bin and os.path.isfile(sd_bin):
        out = subprocess.run(
            [sd_bin, "--list-devices"], capture_output=True, text=True
        )
        print("  " + (out.stdout or out.stderr).strip().replace("\n", "\n  "))
    else:
        print("  SDCPP_BIN not set / not found")

    print("== models ==")
    model_dir = os.environ.get("SDCPP_MODEL_DIR")
    if model_dir and os.path.isdir(model_dir):
        for f in sorted(os.listdir(model_dir)):
            p = Path(model_dir) / f
            print(f"  {f}: {p.stat().st_size / 1e9:.2f} GB")
    else:
        print("  SDCPP_MODEL_DIR not set / not found")

    print("\nRESULT:", "ok" if ok else "problems found")
    return 0 if ok else 1


# ── pipeline smoke test ─────────────────────────────────────────────────────


def run_pipeline(provider: str, out: Path, keep_temp: bool) -> int:
    from fluxreel.gen_video import video as V

    V._generate_scenes = _stub_scenes
    if provider == "stub":
        V._generate_scene_image = _stub_image

    if out.exists():
        out.unlink()

    t0 = time.time()
    ok, path, err = V.generate_video_from_content(
        "# Smoke test article\n\nBody text used only as pipeline input.",
        str(out),
        provider=None if provider == "stub" else provider,
        verbose=True,
    )
    elapsed = time.time() - t0

    print(f"\nresult: ok={ok} path={path} err={err} elapsed={elapsed:.1f}s")
    if not ok or not out.exists() or out.stat().st_size == 0:
        return 1

    probe = subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-hide_banner",
            "-i",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    for line in probe.stderr.splitlines():
        if "Duration" in line or "Stream #" in line:
            print("  " + line.strip())

    frame = out.with_suffix(".frame.png")
    subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(out),
            "-vf",
            "select=eq(n\\,45)",
            "-frames:v",
            "1",
            str(frame),
        ],
        capture_output=True,
    )
    print(f"  sample frame: {frame}")
    print(f"  video: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def torch_probe() -> int:
    """Minimal torch/ROCm check, executed in a throwaway subprocess."""
    import torch

    print(f"torch {torch.__version__}  hip={torch.version.hip}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        return 1
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"archs:  {torch.cuda.get_arch_list()}")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    print(f"fp16 matmul: ok ({(a @ a).sum().item():.1f})")
    return 0


def main() -> int:
    if "--torch-probe" in sys.argv:
        return torch_probe()

    ap = argparse.ArgumentParser(description="FluxReel smoke test")
    ap.add_argument("--check", action="store_true", help="environment report only")
    ap.add_argument(
        "--provider",
        default="stub",
        choices=["stub", "sdcpp", "local"],
        help="image backend: stub (no GPU), sdcpp (stable-diffusion.cpp), local (diffusers)",
    )
    ap.add_argument("--output", default=None, help="output mp4 path")
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    try:
        from fluxreel.env import load_env

        load_env()
    except Exception:  # noqa: BLE001
        pass

    if args.check:
        return check_env()

    out = Path(args.output or tempfile.gettempdir()) / f"fluxreel_smoke_{args.provider}.mp4"
    return run_pipeline(args.provider, out, args.keep_temp)


if __name__ == "__main__":
    sys.exit(main())

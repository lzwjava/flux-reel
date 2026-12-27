"""Factory for creating image providers."""

import os

from .base import ImageProvider
from .openrouter_provider import OpenRouterProvider


def available_local_providers() -> list[str]:
    """Names of local providers that can actually run on this machine."""
    found = []

    from .sd_cpp_provider import SdCppProvider

    try:
        ok, _msg = SdCppProvider().available()
        if ok:
            found.append("sdcpp")
    except Exception:
        pass

    try:
        from .local_provider import LocalGPUProvider, _model_paths

        for variant, path in _model_paths().items():
            if os.path.isdir(path):
                found.append(f"local:{variant}")
    except Exception:
        pass

    return found


def default_provider() -> str:
    """Provider to use when the caller doesn't pick one.

    ``FLUXREEL_PROVIDER`` wins; otherwise prefer a local backend (fully
    offline) and fall back to OpenRouter only when nothing local exists.
    """
    env = os.environ.get("FLUXREEL_PROVIDER")
    if env:
        return env.lower()
    local = available_local_providers()
    if "sdcpp" in local:
        return "sdcpp"
    if local:
        return "local"
    return "openrouter"


def create_provider(
    provider: str = "auto",
    model: str | None = None,
    local_variant: str = "schnell",
    api_key: str | None = None,
) -> ImageProvider:
    """Create an image provider by name.

    Args:
        provider: 'openrouter', 'local', 'sdcpp', or 'auto' (try local first, fallback to openrouter).
            - 'local'  = diffusers FLUX on the local GPU (CUDA or ROCm)
            - 'sdcpp'  = local stable-diffusion.cpp FLUX GGUF (small VRAM, no torch)
        model: Model name override (for openrouter, e.g. 'black-forest-labs/flux.2-pro').
        local_variant: Which local FLUX variant to use ('schnell', 'dev', '2-dev').

    Returns:
        An ImageProvider instance.

    Raises:
        ValueError: If provider name is unknown.
    """
    provider = provider.lower()

    if provider == "openrouter":
        return OpenRouterProvider(model=model or "black-forest-labs/flux.2-pro", api_key=api_key)

    elif provider == "sdcpp":
        from .sd_cpp_provider import SdCppProvider

        return SdCppProvider()

    elif provider == "local":
        from .local_provider import LocalGPUProvider

        return LocalGPUProvider(variant=local_variant)

    elif provider == "auto":
        # Try local first, fall back to openrouter
        from .sd_cpp_provider import SdCppProvider

        try:
            cand = SdCppProvider()
            ok, _msg = cand.available()
            if ok:
                print("  Auto: using local sd-cpp (FLUX.1-schnell GGUF)")
                return cand
        except Exception:
            pass

        try:
            from .local_provider import LocalGPUProvider, _model_paths

            if os.path.isdir(_model_paths().get(local_variant, "")):
                print(f"  Auto: using local GPU (FLUX.{local_variant})")
                return LocalGPUProvider(variant=local_variant)
        except Exception:
            pass

        print("  Auto: falling back to OpenRouter")
        return OpenRouterProvider(model=model or "black-forest-labs/flux.2-pro", api_key=api_key)

    else:
        valid = ["openrouter", "local", "sdcpp", "auto"]
        raise ValueError(f"Unknown provider '{provider}'. Valid: {valid}")

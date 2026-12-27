"""Fabric deployment file for fluxreel.

Deploys the local source tree to /workspace/fluxreel on the remote GPU host
(vast.ai GTX 1080 box by default) and installs it into that host's venv.

Usage:
    fab -H 182.221.142.251:42342 deploy    # deploy to the default host
    fab deploy                            # same, using DEFAULT_HOST/PORT
    fab -H 182.221.142.251:42342 status   # deployed version + service state
    fab -H 182.221.142.251:42342 shell -- cmd="nvidia-smi"

Prefer `fluxreel deploy` (no Fabric dependency, honours FLUXREEL_HOST /
FLUXREEL_PORT / FLUXREEL_REMOTE_DIR / FLUXREEL_REMOTE_PY env vars).
"""

from fabric import Connection, task

import os

DEFAULT_HOST = os.getenv("FLUXREEL_HOST", "182.221.142.251")
DEFAULT_PORT = int(os.getenv("FLUXREEL_PORT", "42342"))
DEFAULT_USER = os.getenv("FLUXREEL_USER", "root")
REMOTE_DIR = os.getenv("FLUXREEL_REMOTE_DIR", "/workspace/fluxreel")
REMOTE_PY = os.getenv("FLUXREEL_REMOTE_PY", "/venv/main/bin/python")

EXCLUDE = [
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    ".git",
    ".venv",
    "venv",
    "env",
    "*.egg-info",
    ".env",
    "*.png",
    "*.mp4",
    "cat_hd.png",
    "cat.png",
    "flux_output_*.png",
    "*.jpg",
    "models",
    "outputs",
]


def _conn(c):
    """Create a Fabric Connection from the invoke context.

    Uses -H flag if provided, otherwise falls back to defaults.
    """
    # Try to extract host/port from -H flag
    hosts = getattr(c.config, "hosts", None)
    if hosts:
        host_str = hosts[0]  # e.g. "root@host:31005" or "host:31005"
        user = DEFAULT_USER
        host = host_str
        port = DEFAULT_PORT

        if "@" in host_str:
            user, host = host_str.split("@", 1)
        if ":" in host:
            host, port_str = host.split(":", 1)
            port = int(port_str)

        return Connection(
            host=host,
            port=port,
            user=user,
            connect_kwargs={"allow_agent": True},
        )

    # Fall back to defaults
    return Connection(
        host=DEFAULT_HOST,
        port=DEFAULT_PORT,
        user=DEFAULT_USER,
        connect_kwargs={"allow_agent": True},
    )


@task
def deploy(c):
    """Rsync local source tree to /root/fluxreel on remote, then pip install -e ."""
    conn = _conn(c)
    print(f"🚀 Deploying to {conn.user}@{conn.host}:{conn.port} → {REMOTE_DIR}")

    # Ensure remote dir exists
    conn.run(f"mkdir -p {REMOTE_DIR}", hide=True)

    # Rsync with exclusions
    exclude_args = " ".join(f"--exclude={e}" for e in EXCLUDE)
    ssh_cmd = f"ssh -o StrictHostKeyChecking=no -p {conn.port}"
    rsync_cmd = (
        f"rsync -avz --delete -e '{ssh_cmd}' {exclude_args} "
        f"./ {conn.user}@{conn.host}:{REMOTE_DIR}/"
    )

    print("  Rsyncing files...")
    # Use local subprocess instead of c.local for clarity
    import subprocess as sp
    result = sp.run(rsync_cmd, shell=True, text=True)
    if result.returncode != 0:
        print("❌ Rsync failed")
        return

    print("  Installing package...")
    conn.run(f"cd {REMOTE_DIR} && {REMOTE_PY} -m pip install -q -e .", hide=False, pty=True)
    print("✅ Deploy complete")


@task
def install(c):
    """Deploy + pip install (alias for deploy)."""
    deploy(c)


@task
def status(c):
    """Show deployed version and check service status."""
    conn = _conn(c)
    print("=== Deployed version ===")
    conn.run(
        f"cd {REMOTE_DIR} && "
        f"{REMOTE_PY} -c \"from fluxreel import __version__; print(__version__)\" 2>/dev/null || "
        "grep 'version' pyproject.toml | head -1 || "
        "echo '(version not found)'"
    )
    print()
    print("=== Package info ===")
    conn.run(f"{REMOTE_PY} -m pip show fluxreel 2>/dev/null | head -5 || echo '(not installed via pip)'")
    print()
    print("=== Service ===")
    conn.run("supervisorctl status fluxreel 2>/dev/null || echo '(no fluxreel supervisor service)'")
    print()
    print("=== Remote files ===")
    conn.run(f"ls -la {REMOTE_DIR}/")


@task
def shell(c, cmd=""):
    """Run an arbitrary shell command on the remote server.

    Usage: fab -H host:port shell -- cmd="ls -la /root/fluxreel"
    """
    conn = _conn(c)
    conn.run(cmd or "echo 'Usage: fab shell -- cmd=\"ls -la /root/fluxreel\"'", pty=True)

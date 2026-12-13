"""Sanitised platform manifest for benchmark runs and bug reports.

Run ``python -m emeans_core.env`` and paste the output into an issue. Integrations built on
emeans-core (emeans-langchain, ...) call ``collect_env`` with their own package name, so that their
version and source commit are recorded next to emeans-core's.

Privacy rules: environment variables are read from an explicit allowlist only; usernames,
home directories and the hostname are replaced in every field; the host is identified only by
the alias you choose (``--alias`` or ``EMEANS_HOST_ALIAS``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import getpass
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ENV_ALLOWLIST: tuple[str, ...] = (
    "HSA_OVERRIDE_GFX_VERSION",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
)
"""The only environment variables a manifest may contain."""

PACKAGES: tuple[str, ...] = (
    "emeans-core",
    "emeans-rocm",
    "faiss-cpu",
    "faiss-gpu",
    "numpy",
    "scikit-learn",
    "torch",
    "triton",
    "pytorch-triton-rocm",
)


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _run(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _os_release() -> str | None:
    text = _read("/etc/os-release")
    if not text:
        return None
    fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    name = fields.get("PRETTY_NAME") or fields.get("NAME", "")
    return name.strip('"') or None


def _virtualization() -> str:
    version = (_read("/proc/version") or "").lower()
    if "microsoft" in version or "wsl" in version:
        return "wsl"
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return "container"
    cgroup = _read("/proc/1/cgroup") or ""
    if any(word in cgroup for word in ("docker", "kubepods", "containerd", "libpod", "lxc")):
        return "container"
    return "bare-metal-or-vm"


def _cpu() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine(), "logical_cores": os.cpu_count()}
    text = _read("/proc/cpuinfo") or ""
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    info["model"] = model.group(1).strip() if model else (platform.processor() or None)
    cores = set(re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", text))
    info["physical_cores"] = len(cores) or None
    mem = re.search(r"^MemTotal:\s*(\d+) kB", _read("/proc/meminfo") or "", re.MULTILINE)
    info["ram_gib"] = round(int(mem.group(1)) / 2**20, 1) if mem else None
    info["governor"] = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    info["platform_profile"] = _read("/sys/firmware/acpi/platform_profile")
    return info


def _gpu() -> dict[str, Any]:
    """GPU facts through torch when it is installed (imports torch)."""
    gpu: dict[str, Any] = {"available": False}
    if importlib.util.find_spec("torch") is None:
        gpu["reason"] = "torch not installed"
        return gpu
    if "torch" not in sys.modules and importlib.util.find_spec("faiss") is not None:
        # before torch: torch first slows faiss CPU fits (two OpenMP runtimes); a broken faiss is not
        # a torch problem, and is reported where faiss is used
        with contextlib.suppress(Exception):
            import faiss  # noqa: F401
    try:
        import torch
    except Exception as error:  # broken install
        gpu["reason"] = f"torch import failed: {type(error).__name__}"
        return gpu
    gpu["torch_hip"] = getattr(torch.version, "hip", None)
    gpu["torch_cuda"] = getattr(torch.version, "cuda", None)
    try:
        if not torch.cuda.is_available():
            gpu["reason"] = "torch sees no GPU"
            return gpu
        props = torch.cuda.get_device_properties(0)
        count = torch.cuda.device_count()
    except Exception as error:  # a GPU that torch sees but cannot start: the manifest is what a report needs then
        # Not its message, which can quote the application's source: manifests are pasted into public issues.
        gpu["reason"] = f"torch could not start the GPU: {type(error).__name__}"
        return gpu
    gpu.update(
        available=True,
        count=count,
        name=props.name,
        vram_gib=round(props.total_memory / 2**30, 2),
        gfx_target=getattr(props, "gcnArchName", None),
    )
    if gpu["torch_hip"]:
        gpu["rocm_version"] = _read("/opt/rocm/.info/version")
        gpu["amdgpu_driver"] = _read("/sys/module/amdgpu/version") or _kernel_driver()
    else:
        gpu["nvidia_driver"] = _run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
    return gpu


def _kernel_driver() -> str | None:
    return "in-kernel amdgpu" if os.path.exists("/sys/module/amdgpu") else None


def _direct_url(dist: str) -> dict[str, Any] | None:
    try:
        text = importlib.metadata.distribution(dist).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _packages(extra: Sequence[str] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in (*PACKAGES, *extra):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    rocm = _direct_url("emeans-rocm")
    if rocm and isinstance(rocm.get("vcs_info"), dict):
        out["emeans-rocm_git_sha"] = rocm["vcs_info"].get("commit_id")
    return out


def _blas() -> dict[str, Any] | None:
    import numpy as np

    try:
        config = np.show_config(mode="dicts")
    except TypeError:  # numpy < 1.26
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            np.show_config()
        return {"text": buffer.getvalue()[:2000]}
    deps = (config or {}).get("Build Dependencies", {})
    blas = deps.get("blas", {})
    lapack = deps.get("lapack", {})
    return {
        "blas": blas.get("name"),
        "blas_version": blas.get("version"),
        "lapack": lapack.get("name"),
        "openblas_config": blas.get("openblas configuration"),
    }


def git_sha(dist: str, module_file: str | os.PathLike[str]) -> str | None:
    """Source commit of distribution ``dist``, whose module ``module_file`` sits at ``<root>/src/<package>/``.

    Only a source checkout of that project counts: an installed copy may sit inside another
    (possibly private) repository, whose commit must not be reported. Otherwise the commit an
    installation from git recorded, if any.
    """
    root = Path(module_file).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    if (root / ".git").exists() and pyproject.exists():
        try:
            ours = f'name = "{dist}"' in pyproject.read_text(encoding="utf-8")
        except OSError:
            ours = False
        if ours:
            return _run("git", "-C", str(root), "rev-parse", "HEAD")
    data = _direct_url(dist)
    if data and isinstance(data.get("vcs_info"), dict):
        commit = data["vcs_info"].get("commit_id")
        return str(commit) if commit else None
    return None


def _env_allowlisted() -> dict[str, str]:
    return {name: os.environ[name] for name in ENV_ALLOWLIST if name in os.environ}


def _secrets_to_strip() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    home = str(Path.home())
    if home and home != "/":
        pairs.append((home, "~"))
    with contextlib.suppress(Exception):
        user = getpass.getuser()
        if user and len(user) > 1:
            pairs.append((user, "<user>"))
    with contextlib.suppress(Exception):
        for host in {socket.gethostname(), socket.getfqdn(), platform.node()}:
            if host and host not in ("localhost", "localhost.localdomain"):
                pairs.append((host, "<host>"))
    # longest first so that /home/user is replaced before user
    return sorted(pairs, key=lambda pair: -len(pair[0]))


def sanitize(value: Any, pairs: list[tuple[str, str]] | None = None) -> Any:
    """Replace home directory, username and hostname in every string of ``value``."""
    pairs = _secrets_to_strip() if pairs is None else pairs
    if isinstance(value, str):
        for secret, placeholder in pairs:
            value = value.replace(secret, placeholder)
        return value
    if isinstance(value, dict):
        return {sanitize(k, pairs): sanitize(v, pairs) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v, pairs) for v in value]
    return value


def collect_env(
    alias: str | None = None,
    *,
    include_gpu: bool = True,
    project: str | None = None,
    project_file: str | os.PathLike[str] | None = None,
    extra_packages: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the sanitised platform manifest.

    Args:
        alias: Name that identifies the host in results (default: ``EMEANS_HOST_ALIAS`` or ``"unnamed"``).
        include_gpu: Query torch for GPU facts (imports torch when it is installed).
        project: Distribution name of the integration calling this (e.g. ``"emeans-langchain"``):
            its version goes into ``packages`` and its source commit into ``<project>_git_sha``
            (dashes as underscores).
        project_file: A module of ``project`` at ``<root>/src/<package>/``, to find its source checkout.
        extra_packages: Further distributions whose versions are recorded (e.g. the framework).
    """
    if (project is None) != (project_file is None):
        msg = "project and project_file go together"
        raise ValueError(msg)
    alias = alias or os.environ.get("EMEANS_HOST_ALIAS") or "unnamed"
    manifest: dict[str, Any] = {
        "host_alias": alias,
        "timestamp_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": {
            "system": platform.system(),
            "kernel": platform.release(),
            "distro": _os_release(),
            "virtualization": _virtualization(),
        },
        "cpu": _cpu(),
        "gpu": _gpu() if include_gpu else {"available": None, "reason": "not queried"},
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "packages": _packages((*([project] if project else []), *extra_packages)),
        "blas": _blas(),
        "emeans_core_git_sha": git_sha("emeans-core", __file__),
        "env": _env_allowlisted(),
    }
    if project is not None and project_file is not None:
        manifest[f"{project.replace('-', '_')}_git_sha"] = git_sha(project, project_file)
    cleaned: dict[str, Any] = sanitize(manifest)
    return cleaned


def main(argv: list[str] | None = None, *, prog: str = "python -m emeans_core.env", **project: Any) -> int:
    """Command line: print the manifest as JSON. ``project`` is passed to ``collect_env``."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    parser.add_argument("--alias", help="host alias shown instead of the hostname")
    parser.add_argument("--no-gpu", action="store_true", help="do not import torch")
    args = parser.parse_args(argv)
    json.dump(collect_env(args.alias, include_gpu=not args.no_gpu, **project), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

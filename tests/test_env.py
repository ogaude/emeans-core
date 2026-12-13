from __future__ import annotations

import importlib.machinery
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from emeans_core import env


def test_secrets_and_identity_never_appear(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = "sk-FAKE-SECRET-4f9c2b7e"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("MY_PASSWORD", secret)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    fake_home = tmp_path / "home" / "alice-private"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(env.getpass, "getuser", lambda: "alice-private")
    monkeypatch.setattr(env.socket, "gethostname", lambda: "alice-laptop.example.lan")
    monkeypatch.setattr(env.socket, "getfqdn", lambda: "alice-laptop.example.lan")
    monkeypatch.setattr(env.platform, "node", lambda: "alice-laptop.example.lan")
    # An allowlisted variable that happens to contain a home path is still scrubbed.
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", f"{fake_home}/cache")

    manifest = env.collect_env("rig-a", include_gpu=False)
    text = json.dumps(manifest)
    assert secret not in text
    assert "OPENAI_API_KEY" not in text and "MY_PASSWORD" not in text
    assert "alice-private" not in text and "alice-laptop" not in text
    assert manifest["env"] == {"OMP_NUM_THREADS": "4", "PYTORCH_HIP_ALLOC_CONF": "~/cache"}
    assert manifest["host_alias"] == "rig-a"


def test_manifest_fields() -> None:
    manifest = env.collect_env(include_gpu=False)
    for key in ("os", "cpu", "gpu", "python", "packages", "blas", "timestamp_utc", "emeans_core_git_sha"):
        assert key in manifest
    assert manifest["host_alias"]
    assert "emeans-core" in manifest["packages"] and "numpy" in manifest["packages"]
    assert manifest["os"]["virtualization"] in ("wsl", "container", "bare-metal-or-vm")


def test_sanitize_nested() -> None:
    pairs = [("/home/bob", "~"), ("bob", "<user>")]
    assert env.sanitize({"a": ["/home/bob/x", {"bob": 1}]}, pairs) == {"a": ["~/x", {"<user>": 1}]}


def test_cli_prints_json() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "emeans_core.env", "--alias", "ci", "--no-gpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout)["host_alias"] == "ci"


def test_git_sha_not_taken_from_an_unrelated_parent_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outer = tmp_path / "private-project"
    pkg = outer / ".venv" / "lib" / "site-packages" / "emeans_core"
    pkg.mkdir(parents=True)
    (outer / ".git").mkdir()
    called = []
    monkeypatch.setattr(env, "_run", lambda *cmd: called.append(cmd) or "deadbeef")
    monkeypatch.setattr(env, "_direct_url", lambda dist: None)
    assert env.git_sha("emeans-core", pkg / "env.py") is None
    assert called == []


def test_git_sha_from_the_project_own_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "emeans-x"
    (root / "src" / "emeans_x").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "emeans-x"\n', encoding="utf-8")
    monkeypatch.setattr(env, "_run", lambda *cmd: "cafe" if cmd[:3] == ("git", "-C", str(root)) else None)
    assert env.git_sha("emeans-x", root / "src" / "emeans_x" / "env.py") == "cafe"
    assert env.git_sha("emeans-other", root / "src" / "emeans_x" / "env.py") is None  # not this project


def test_project_fields_for_an_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "git_sha", lambda dist, module_file: f"sha-of-{dist}")
    manifest = env.collect_env(
        include_gpu=False, project="emeans-core", project_file=env.__file__, extra_packages=("numpy",)
    )
    assert manifest["emeans_core_git_sha"] == "sha-of-emeans-core"
    manifest = env.collect_env(include_gpu=False, project="pytest", project_file=env.__file__)
    assert manifest["pytest_git_sha"] == "sha-of-pytest"
    assert "pytest" in manifest["packages"]
    with pytest.raises(ValueError, match="go together"):
        env.collect_env(include_gpu=False, project="pytest")


def test_broken_faiss_is_not_reported_as_a_torch_failure() -> None:
    code = """
import importlib.abc, importlib.machinery, json, sys
class Broken(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "faiss":
            return importlib.machinery.ModuleSpec(name, self)
    def create_module(self, spec):
        raise OSError("libfaiss.so: cannot open shared object file")
    def exec_module(self, module):
        pass
sys.meta_path.insert(0, Broken())
from emeans_core import env
print(json.dumps(env._gpu()))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    gpu = json.loads(out.stdout.strip().splitlines()[-1])
    assert not str(gpu.get("reason", "")).startswith("torch import failed")


@pytest.mark.parametrize("broken", ["is_available", "get_device_properties", "device_count"])
def test_the_manifest_survives_a_gpu_that_does_not_start(monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError('HIP error\n  File "/srv/secret-project/run.py", line 11, in secret_step')

    cuda = types.SimpleNamespace(
        is_available=lambda: True, get_device_properties=lambda index: None, device_count=lambda: 1
    )
    setattr(cuda, broken, fail)
    torch = types.ModuleType("torch")
    torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    torch.cuda, torch.version = cuda, types.SimpleNamespace(hip="10.1", cuda=None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    manifest = env.collect_env()
    gpu = manifest["gpu"]
    assert gpu["available"] is False
    assert gpu["reason"] == "torch could not start the GPU: RuntimeError"
    assert "secret" not in json.dumps(manifest)  # torch's messages can quote the application's source
    assert gpu["torch_hip"] == "10.1"

"""The transport adapter, exercised against a fake Jarvis client."""

from __future__ import annotations

import os
import stat

import pytest

from vsptrainagents.transport import JarvisTransport, TransportError


class FakeClient:
    token = "jl_token"

    def __init__(self, active=True) -> None:
        self.active = active
        self.commands: list[str] = []
        self.uploads: list[tuple[str, str, int]] = []
        self.downloads: list[tuple[str, str]] = []

    def get_active_instance(self):
        if not self.active:
            return None
        return {"machine_id": "42", "status": "Running", "host": "1.2.3.4", "gpu_type": "A30"}

    def list_instances(self):
        return [{"machine_id": "42", "status": "Running"}]

    def exec(self, command, instance_id=None, workdir="/home", stream=True):
        self.commands.append(command)
        if "nvidia-smi" in command:
            return 0, "NVIDIA A30, 24 GiB\n"
        if "df -h" in command:
            return 0, "12% used, 40G free\n"
        if "test -e" in command:
            return 0, "yes\n"
        return 0, ""

    def sync_up(self, local_path, remote_path="/home", instance_id=None):
        self.uploads.append((str(local_path), remote_path, stat.S_IMODE(os.stat(local_path).st_mode)))
        return True

    def sync_down(self, remote_path, local_path, instance_id=None):
        self.downloads.append((remote_path, local_path))
        return True

    def spawn(self, command, log_path="/tmp/log", instance_id=None, workdir="/home"):
        self.commands.append(f"spawn {command}")
        return 0, ""

    def pause(self, machine_id=None):
        return True

    def resume(self, machine_id=None, gpu_type=None):
        return True

    def destroy(self, machine_id=None):
        return True

    def create_instance(self, **kwargs):
        return {"machine_id": "43", "host": "5.6.7.8"}

    def register_instance(self, **kwargs):
        return kwargs


def test_require_instance_fails_with_a_readable_message() -> None:
    transport = JarvisTransport(client=FakeClient(active=False))

    with pytest.raises(TransportError, match="no active JarvisLabs instance"):
        transport.require_instance()


def test_ensure_dir_quotes_the_path() -> None:
    client = FakeClient()
    transport = JarvisTransport(client=client)

    transport.ensure_dir("/home/vsp train")

    assert client.commands[-1] == "mkdir -p '/home/vsp train'"


def test_ensure_dir_retries_while_the_instance_boots() -> None:
    client = FakeClient()
    attempts = {"count": 0}

    def flaky_exec(command, instance_id=None, workdir="/home", stream=True):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return 255, "ssh: connect to host 1.2.3.4 port 22: Connection timed out"
        return 0, ""

    client.exec = flaky_exec
    transport = JarvisTransport(client=client)

    transport.ensure_dir("/home/vsp_train/run", attempts=5, delay=0)

    assert attempts["count"] == 3


def test_ensure_dir_gives_up_after_transient_failures() -> None:
    client = FakeClient()
    client.exec = lambda *_a, **_k: (255, "ssh: connect timed out")
    transport = JarvisTransport(client=client)

    with pytest.raises(TransportError, match="could not create"):
        transport.ensure_dir("/home/vsp_train/run", attempts=3, delay=0)


def test_upload_text_uses_a_private_temporary_file_and_removes_it() -> None:
    client = FakeClient()
    transport = JarvisTransport(client=client)

    remote = transport.upload_text("hf_secret", "/home/run/.hf_token")

    assert remote == "/home/run/.hf_token"
    uploaded_path, remote_path, mode = client.uploads[-1]
    assert remote_path == "/home/run/.hf_token"
    assert mode == 0o600
    assert not os.path.exists(uploaded_path)
    assert any("chmod 600" in command for command in client.commands)


def test_tail_and_exists_are_plain_remote_checks() -> None:
    client = FakeClient()
    transport = JarvisTransport(client=client)

    assert transport.tail("/home/log") == ""
    assert transport.exists("/home/log") is True
    assert any("tail -n 40" in command for command in client.commands)


def test_wait_for_file_returns_immediately_when_present() -> None:
    transport = JarvisTransport(client=FakeClient())

    assert transport.wait_for_file("/home/train.exit", timeout=1, interval=1) is True


def test_download_forwards_to_the_client(tmp_path) -> None:
    client = FakeClient()
    transport = JarvisTransport(client=client)

    assert transport.download("/home/out", tmp_path / "out") is True
    assert client.downloads[-1][0] == "/home/out"


def test_doctor_reports_the_live_gpu() -> None:
    transport = JarvisTransport(client=FakeClient())

    rows = transport.doctor_rows()

    details = {name: (status, detail) for name, status, detail in rows}
    assert details["api token"][0] == "ok"
    assert details["ssh transport"][1] == "NVIDIA A30, 24 GiB"
    assert details["disk /home"][0] == "ok"


def test_doctor_without_an_instance_is_a_warning() -> None:
    transport = JarvisTransport(client=FakeClient(active=False))

    rows = transport.doctor_rows()

    assert any(status == "warn" and name == "active instance" for name, status, _ in rows)

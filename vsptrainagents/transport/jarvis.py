"""Thin adapter over the vendored JarvisLabs harness.

Only this module imports ``vendor.jarvis_harness``.  Commands and trainers talk
to :class:`JarvisTransport`, which keeps the transport swappable and testable
with a fake client.
"""

from __future__ import annotations

import base64
import posixpath
import shlex
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vsptrainagents import security


class TransportError(RuntimeError):
    """Raised when no instance is available or a remote command fails."""


def _client_factory() -> Any:
    from vendor.jarvis_harness import JarvisLabsClient

    return JarvisLabsClient()


class JarvisTransport:
    """Remote operations used by the training commands."""

    def __init__(self, client: Any | None = None, factory: Callable[[], Any] | None = None) -> None:
        self._factory = factory or _client_factory
        self._client = client
        self._cwd_cache: dict[str, str] = {}

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._factory()
        return self._client

    def active_instance(self) -> dict[str, Any] | None:
        instance = self.client.get_active_instance()
        if not instance:
            return None
        return instance

    def require_instance(self) -> dict[str, Any]:
        instance = self.active_instance()
        if not instance:
            raise TransportError(
                "no active JarvisLabs instance: adopt one with "
                "`vsptrainagents gpu adopt <IP>` or let `train --backend jarvis` create one"
            )
        return instance

    def list_instances(self) -> list[dict[str, Any]]:
        return list(self.client.list_instances())

    def _saved_records(self) -> dict[str, Any]:
        loader = getattr(self.client, "_load_saved_instances", None)
        if loader is None:
            return {}
        try:
            data = loader()
        except Exception:  # noqa: BLE001 - credentials are best-effort
            return {}
        return data if isinstance(data, dict) else {}

    def _jupyter_record(self, instance_id: str | None = None) -> dict[str, Any] | None:
        """Return a saved record with Jupyter credentials, if one exists."""
        saved = self._saved_records()
        candidates: list[Any] = []
        if instance_id:
            candidates.append(saved.get(str(instance_id)))
        active_id = saved.get("active_id")
        if active_id:
            candidates.append(saved.get(str(active_id)))
        candidates.extend(saved.values())
        for record in candidates:
            if isinstance(record, dict) and record.get("jupyter_url") and record.get("password"):
                return record
        return None

    def _rest_hints(self) -> dict[str, dict[str, Any]]:
        """Current per-instance REST fields (notably the Jupyter password).

        The SDK instance objects carry no password attribute and the
        vendor's REST mapping drops it, but ``/users/fetch`` returns it —
        and it rotates whenever resume allocates a new machine.
        """
        token = getattr(self.client, "token", None)
        if not token:
            return {}
        try:
            import requests

            response = requests.get(
                "https://backendn.jarvislabs.net/users/fetch",
                headers={"Authorization": f"Bearer {token}"},
                timeout=15,
            )
            if not response.ok:
                return {}
            hints: dict[str, dict[str, Any]] = {}
            for inst in response.json().get("instances", []) or []:
                if isinstance(inst, dict) and inst.get("machine_id"):
                    hints[str(inst["machine_id"])] = inst
            return hints
        except Exception:  # noqa: BLE001 - hints are best-effort
            return {}

    def _refresh_credentials(self) -> None:
        """Re-register the running instance so Jupyter creds survive resume.

        Resume reallocates the machine_id (and rotates the Jupyter
        password), and the vendor's list pruning then deletes the saved
        record under the old id — credentials included. Re-register the
        running instance, preferring the REST API's current password and
        falling back to the last saved one.
        """
        register = getattr(self.client, "register_instance", None)
        if register is None:
            return
        saved_password = ""
        for record in self._saved_records().values():
            if isinstance(record, dict) and record.get("password"):
                saved_password = str(record["password"])
        try:
            instances = self.client.list_instances()
        except Exception:  # noqa: BLE001 - best-effort refresh
            return
        hints = self._rest_hints()
        for inst in instances or []:
            if not isinstance(inst, dict):
                continue
            if str(inst.get("status", "")).lower() != "running":
                continue
            if not inst.get("host"):
                continue
            hint = hints.get(str(inst.get("machine_id", "")), {})
            jupyter_url = inst.get("jupyter_url") or hint.get("url")
            if not jupyter_url:
                continue
            try:
                register(
                    host=inst["host"],
                    machine_id=inst.get("machine_id"),
                    name=inst.get("name", "gpu-instance"),
                    user=inst.get("user", "root"),
                    port=int(inst.get("port", 22) or 22),
                    gpu_type=inst.get("gpu_type", "Unknown"),
                    status="Running",
                    jupyter_url=jupyter_url,
                    password=inst.get("password") or hint.get("password") or saved_password,
                )
            except Exception:  # noqa: BLE001 - best-effort refresh
                pass
            return

    def create(self, gpu: str, name: str = "trainer", hdd: int = 50) -> dict[str, Any]:
        result = self.client.create_instance(gpu_type=gpu, name=name, hdd=hdd, template="pytorch")
        self._refresh_credentials()
        return result

    def pause(self, machine_id: str | None = None) -> bool:
        return self.client.pause(machine_id)

    def resume(self, machine_id: str | None = None, gpu: str | None = None) -> bool:
        resumed = self.client.resume(machine_id, gpu_type=gpu)
        if resumed:
            self._refresh_credentials()
        return resumed

    def destroy(self, machine_id: str | None = None) -> bool:
        return self.client.destroy(machine_id)

    def run(
        self,
        command: str,
        *,
        workdir: str = "/home",
        stream: bool = False,
        instance_id: str | None = None,
    ) -> tuple[int, str]:
        # Prefer Jupyter HTTPS when credentials are saved: SSH (port 22) is
        # unreachable from some networks, and the vendor's own fallback is
        # gated on the SDK record, which never carries a password.
        if self._jupyter_record(instance_id) is not None:
            full_command = f"cd {shlex.quote(workdir)} && {command}"
            for attempt in range(2):
                try:
                    return self.client.exec_jupyter(
                        full_command, instance_id=instance_id, stream=stream
                    )
                except Exception as exc:  # noqa: BLE001 - one retry, then SSH
                    if attempt == 0:
                        continue
                    print(
                        f"[vsptrainagents] Jupyter transport failed ({type(exc).__name__}); "
                        "falling back to SSH",
                        file=sys.stderr,
                    )
        return self.client.exec(
            command,
            instance_id=instance_id,
            workdir=workdir,
            stream=stream,
        )

    def ensure_dir(
        self,
        remote_path: str,
        instance_id: str | None = None,
        *,
        attempts: int = 12,
        delay: float = 10.0,
    ) -> None:
        """Create a remote directory, waiting out instance boot if needed.

        A freshly created/resumed instance accepts no SSH for the first
        minute or two, so transient connection failures are retried with a
        delay; other failures (bad path, auth) fail immediately.
        """
        command = f"mkdir -p {shlex.quote(remote_path)}"
        transient = ("ssh", "connect", "timed out", "timeout", "refused", "unreachable")
        last_out = ""
        for attempt in range(attempts):
            code, out = self.run(command, stream=False, instance_id=instance_id)
            if code == 0:
                return
            last_out = out
            if not any(word in out.lower() for word in transient):
                break
            if attempt + 1 < attempts:
                time.sleep(delay)
        raise TransportError(f"could not create {remote_path}: {last_out.strip()}")

    def upload(self, local_path: str | Path, remote_path: str, instance_id: str | None = None) -> bool:
        if self._jupyter_record(instance_id) is not None:
            try:
                if self._upload_via_jupyter(Path(local_path), remote_path, instance_id):
                    return True
            except Exception:  # noqa: BLE001 - fall through to sync_up
                pass
        return bool(self.client.sync_up(str(local_path), remote_path=remote_path, instance_id=instance_id))

    def _kernel_cwd(self, instance_id: str | None = None) -> str:
        key = str(instance_id or "")
        if key not in self._cwd_cache:
            code, out = self.run("pwd", stream=False, instance_id=instance_id)
            cwd = out.strip().splitlines()[-1] if code == 0 and out.strip() else ""
            self._cwd_cache[key] = cwd if cwd.startswith("/") else ""
        return self._cwd_cache[key]

    def _upload_via_jupyter(
        self, local_path: Path, remote_path: str, instance_id: str | None = None
    ) -> bool:
        """Upload via the Jupyter contents API; fall back to exec chunks.

        Contents PUTs avoid spawning a kernel per file/chunk, which is both
        faster and far less fragile during job staging.
        """
        if local_path.is_dir():
            ok = True
            for path in sorted(p for p in local_path.rglob("*") if p.is_file()):
                relative = path.relative_to(local_path).as_posix()
                ok = self._upload_via_jupyter(
                    path, f"{remote_path.rstrip('/')}/{relative}", instance_id
                ) and ok
            return ok
        if not local_path.is_file():
            return False
        record = self._jupyter_record(instance_id)
        cwd = self._kernel_cwd(instance_id)
        remote = remote_path.rstrip("/")
        if record is not None and cwd and remote.startswith(cwd.rstrip("/") + "/"):
            relative = remote[len(cwd.rstrip("/")) :].lstrip("/")
            try:
                text = local_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                text = None
            if text is not None:
                session, base_url, xsrf = self._jupyter_session(record)
                response = session.put(
                    f"{base_url}/api/contents/{relative}",
                    json={"content": text, "format": "text", "type": "file"},
                    headers={"X-XSRFToken": xsrf},
                    timeout=300,
                )
                if response.status_code in (200, 201):
                    return True
        return self._upload_via_exec(local_path, remote_path, instance_id)

    def _upload_via_exec(
        self, local_path: Path, remote_path: str, instance_id: str | None = None
    ) -> bool:
        """Upload one file as base64 chunks over the exec channel."""
        if not local_path.is_file():
            return False
        parent = posixpath.dirname(remote_path)
        if parent:
            self.ensure_dir(parent, instance_id=instance_id)
        encoded = base64.b64encode(local_path.read_bytes()).decode()
        chunks = [encoded[i : i + 120_000] for i in range(0, len(encoded), 120_000)] or [""]
        script = "import base64,sys; open(sys.argv[2], sys.argv[1]+'b').write(base64.b64decode(sys.argv[3]))"
        for index, chunk in enumerate(chunks):
            argv = ["python3", "-c", script, "w" if index == 0 else "a", remote_path, chunk]
            code, _out = self.run(shlex.join(argv), stream=False, instance_id=instance_id)
            if code != 0:
                return False
        return True

    def download(self, remote_path: str, local_path: str | Path, instance_id: str | None = None) -> bool:
        if self._jupyter_record(instance_id) is not None:
            try:
                if self._download_via_jupyter(remote_path, Path(local_path), instance_id):
                    return True
            except Exception:  # noqa: BLE001 - fall through to sync_down
                pass
        return bool(self.client.sync_down(remote_path, str(local_path), instance_id=instance_id))

    def _jupyter_session(self, record: dict[str, Any]) -> tuple[Any, str, str]:
        import requests

        base_url = str(record["jupyter_url"]).rstrip("/").replace("/lab", "")
        session = requests.Session()
        session.get(f"{base_url}/login", timeout=30)
        xsrf = session.cookies.get("_xsrf", "")
        session.post(
            f"{base_url}/login",
            data={"password": record["password"], "_xsrf": xsrf},
            timeout=30,
        )
        return session, base_url, session.cookies.get("_xsrf", "")

    def _download_via_jupyter(
        self, remote_path: str, local_path: Path, instance_id: str | None = None
    ) -> bool:
        """Download a file or tree via the Jupyter contents API (HTTPS)."""
        record = self._jupyter_record(instance_id)
        if record is None:
            return False
        session, base_url, xsrf = self._jupyter_session(record)
        headers = {"X-XSRFToken": xsrf}

        _code, cwd_out = self.run("pwd", stream=False, instance_id=instance_id)
        cwd = cwd_out.strip().splitlines()[-1] if cwd_out.strip() else ""
        remote = remote_path.rstrip("/")
        candidates: list[str] = []
        if cwd and (remote == cwd or remote.startswith(cwd.rstrip("/") + "/")):
            candidates.append(remote[len(cwd.rstrip("/")) :].lstrip("/"))
        candidates.append(remote.lstrip("/"))
        parts = remote.strip("/").split("/")
        if len(parts) > 2 and parts[0] == "home":
            candidates.append("/".join(parts[2:]))

        destination = local_path / Path(remote).name if local_path.is_dir() else local_path

        def fetch(relative: str, dest: Path) -> bool:
            response = session.get(
                f"{base_url}/api/contents/{relative}", headers=headers, timeout=300
            )
            if response.status_code != 200:
                return False
            payload = response.json()
            if payload.get("type") == "directory":
                dest.mkdir(parents=True, exist_ok=True)
                ok = True
                for entry in payload.get("content") or []:
                    ok = fetch(entry["path"], dest / entry["name"]) and ok
                return ok
            content = payload.get("content") or ""
            data = base64.b64decode(content) if payload.get("format") == "base64" else content.encode()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True

        return any(fetch(rel, destination) for rel in dict.fromkeys(candidates) if rel)

    def upload_text(
        self,
        content: str,
        remote_path: str,
        *,
        mode: int = 0o600,
        instance_id: str | None = None,
    ) -> str:
        """Upload a secret without ever putting it on a command line."""
        handle = tempfile.NamedTemporaryFile(prefix="vsptrain-", suffix=".secret", delete=False)
        handle.close()
        local = Path(handle.name)
        try:
            security.write_private_file(local, content, mode=mode)
            self.ensure_dir(posixpath.dirname(remote_path) or ".", instance_id=instance_id)
            if not self.upload(local, remote_path, instance_id=instance_id):
                raise TransportError(f"failed to upload secret to {remote_path}")
            self.run(
                f"chmod {mode:o} {shlex.quote(remote_path)}",
                stream=False,
                instance_id=instance_id,
            )
        finally:
            local.unlink(missing_ok=True)
        return remote_path

    def remove(self, remote_path: str, instance_id: str | None = None) -> None:
        self.run(f"rm -f {shlex.quote(remote_path)}", stream=False, instance_id=instance_id)

    def spawn(
        self,
        command: str,
        *,
        log_path: str,
        workdir: str,
        instance_id: str | None = None,
    ) -> tuple[int, str]:
        spawn_jupyter = getattr(self.client, "spawn_jupyter", None)
        if spawn_jupyter is not None and self._jupyter_record(instance_id) is not None:
            try:
                return spawn_jupyter(
                    command,
                    log_path=log_path,
                    instance_id=instance_id,
                    workdir=workdir,
                )
            except Exception:  # noqa: BLE001 - fall through to SSH spawn
                pass
        return self.client.spawn(
            command,
            log_path=log_path,
            instance_id=instance_id,
            workdir=workdir,
        )

    def tail(self, remote_path: str, lines: int = 40, instance_id: str | None = None) -> str:
        code, out = self.run(
            f"tail -n {int(lines)} {shlex.quote(remote_path)} 2>/dev/null || true",
            stream=False,
            instance_id=instance_id,
        )
        return out if code == 0 else ""

    def exists(self, remote_path: str, instance_id: str | None = None) -> bool:
        code, out = self.run(
            f"test -e {shlex.quote(remote_path)} && echo yes || echo no",
            stream=False,
            instance_id=instance_id,
        )
        return code == 0 and "yes" in out

    def read_text(self, remote_path: str, instance_id: str | None = None) -> str:
        code, out = self.run(
            f"cat {shlex.quote(remote_path)}", stream=False, instance_id=instance_id
        )
        return out.strip() if code == 0 else ""

    def wait_for_file(
        self,
        remote_path: str,
        *,
        timeout: int = 7200,
        interval: int = 10,
        instance_id: str | None = None,
    ) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.exists(remote_path, instance_id=instance_id):
                return True
            time.sleep(interval)
        return False

    def doctor_rows(self) -> list[tuple[str, str, str]]:
        """Pre-flight rows: token, binaries, instance, GPU and disk."""
        import shutil as _shutil

        rows: list[tuple[str, str, str]] = []
        token = getattr(self.client, "token", None)
        rows.append(
            ("api token", "ok", f"found (len {len(token)})")
            if token
            else ("api token", "fail", "none — set JARVIS_LABS_API_TOKEN or run `jl setup`")
        )
        for binary in ("ssh", "scp", "curl", "jl"):
            found = _shutil.which(binary)
            rows.append((f"bin:{binary}", "ok" if found else "warn", found or "not on PATH"))

        instance = self.active_instance()
        if not instance:
            rows.append(("active instance", "warn", "none — `gpu create` or `gpu adopt`"))
            return rows

        machine_id = str(instance.get("machine_id"))
        status = str(instance.get("status", "Unknown"))
        rows.append(
            (
                "active instance",
                "ok" if status.lower() == "running" else "warn",
                f"{machine_id} {instance.get('gpu_type', 'GPU')} [{status}] {instance.get('host')}",
            )
        )
        if status.lower() != "running":
            return rows

        code, out = self.run(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1",
            instance_id=machine_id,
        )
        gpu = out.strip().splitlines()[0] if out.strip() else "no response"
        rows.append(("ssh transport", "ok" if code == 0 else "fail", gpu))
        _, disk = self.run(
            "df -h /home | tail -1 | awk '{print $5\" used, \"$4\" free\"}'",
            instance_id=machine_id,
        )
        rows.append(("disk /home", "ok", disk.strip() or "unknown"))
        return rows

"""Jupyter HTTPS file-transfer helpers for :class:`JarvisTransport`.

Extracted from ``jarvis.py`` to keep that module under the size ratchet.
The mixin relies on ``run()``, ``ensure_dir()`` and ``_jupyter_record()``
provided by the subclass, plus a ``_cwd_cache`` dict it initializes.
"""

from __future__ import annotations

import base64
import posixpath
import shlex
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def iter_base64_json_content(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Yield decoded bytes from a streamed contents-API JSON response.

    Large binary files arrive as one huge ``"content": "<base64>"`` string;
    loading the whole JSON document would need ~1.3x the file size in RAM
    before decoding. This scans the stream for the content value and
    decodes base64 blocks as they arrive.
    """
    started = False
    tail = ""
    buffer = ""
    for chunk in chunks:
        text = chunk.decode("utf-8", errors="ignore")
        if not started:
            haystack = tail + text
            marker = haystack.find('"content"')
            if marker == -1:
                tail = haystack[-32:]
                continue
            colon = haystack.find(":", marker)
            start = haystack.find('"', colon + 1) if colon != -1 else -1
            if start == -1:
                tail = haystack[marker:]
                continue
            text = haystack[start + 1 :]
            started = True
            tail = ""
        end = text.find('"')
        final = end != -1
        if final:
            text = text[:end]
        buffer += "".join(char for char in text if char.isalnum() or char in "+/=")
        while len(buffer) >= 8192:
            yield base64.b64decode(buffer[:8192])
            buffer = buffer[8192:]
        if final:
            break
    if buffer:
        yield base64.b64decode(buffer + "=" * (-len(buffer) % 4))


class JupyterTransfer:
    """Contents-API upload/download and exec-chunk upload for JarvisTransport."""

    _cwd_cache: dict[str, str]

    def run(self, command: str, **kwargs: Any) -> tuple[int, str]:  # pragma: no cover
        raise NotImplementedError

    def ensure_dir(self, remote_path: str, instance_id: str | None = None) -> None:  # pragma: no cover
        raise NotImplementedError

    def _jupyter_record(self, instance_id: str | None = None) -> dict[str, Any] | None:  # pragma: no cover
        raise NotImplementedError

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
            # Mirror `scp -r`: the directory itself lands inside remote_path.
            base = f"{remote_path.rstrip('/')}/{local_path.name}"
            ok = True
            for path in sorted(p for p in local_path.rglob("*") if p.is_file()):
                relative = path.relative_to(local_path).as_posix()
                ok = self._upload_via_jupyter(path, f"{base}/{relative}", instance_id) and ok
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

        def fetch(relative: str, dest: Path, size: int | None = None) -> bool:
            url = f"{base_url}/api/contents/{relative}"
            if size is not None and size > 8_000_000:
                # Stream-decode instead of loading the whole JSON document.
                streamed = session.get(url, headers=headers, timeout=900, stream=True)
                if streamed.status_code != 200:
                    return False
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as handle:
                    for piece in iter_base64_json_content(streamed.iter_content(65_536)):
                        handle.write(piece)
                return dest.exists()
            response = session.get(url, headers=headers, timeout=300)
            if response.status_code != 200:
                return False
            payload = response.json()
            if payload.get("type") == "directory":
                dest.mkdir(parents=True, exist_ok=True)
                ok = True
                for entry in payload.get("content") or []:
                    ok = fetch(entry["path"], dest / entry["name"], entry.get("size")) and ok
                return ok
            content = payload.get("content") or ""
            data = base64.b64decode(content) if payload.get("format") == "base64" else content.encode()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True

        return any(fetch(rel, destination) for rel in dict.fromkeys(candidates) if rel)

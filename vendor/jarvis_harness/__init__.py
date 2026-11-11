"""Vendored JarvisLabs Cloud GPU harness.

Third-party transport code, frozen by sha256 in ``quality/budgets.json``.
Upstream: the ``vspagent`` project. Do not edit in place: re-copy it and update
the hashes in the same commit.
"""

from vendor.jarvis_harness.client import JarvisLabsClient
from vendor.jarvis_harness.tunnel import (
    list_active_tunnels,
    start_ssh_tunnel,
    stop_ssh_tunnel,
)

__all__ = [
    "JarvisLabsClient",
    "start_ssh_tunnel",
    "stop_ssh_tunnel",
    "list_active_tunnels",
]

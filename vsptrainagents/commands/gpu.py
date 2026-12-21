"""``vsptrainagents gpu`` commands (JarvisLabs lifecycle and remote shell)."""

from __future__ import annotations

import argparse
import os

from vsptrainagents import security
from vsptrainagents.commands.common import error, info, print_rows, success
from vsptrainagents.transport import JarvisTransport


def cmd_list(args: argparse.Namespace) -> int:
    transport = JarvisTransport()
    instances = transport.list_instances()
    if not instances:
        info("No JarvisLabs instances found.")
        return 0
    active = transport.active_instance()
    active_id = active.get("machine_id") if active else None
    for instance in instances:
        marker = " (ACTIVE)" if instance.get("machine_id") == active_id else ""
        print(
            f"- {instance.get('machine_id')} [{instance.get('name')}]: "
            f"{instance.get('status')} | {instance.get('gpu_type')} | "
            f"{instance.get('host')}{marker}"
        )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    instance = JarvisTransport().active_instance()
    if not instance:
        error("No active JarvisLabs instance.")
        return 1
    for key in ("machine_id", "name", "host", "port", "gpu_type", "status", "ssh_command"):
        print(f"{key:12} {instance.get(key, 'N/A')}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    rows = JarvisTransport().doctor_rows()
    print("\nJarvisLabs harness diagnostics:\n")
    failures = print_rows(rows)
    print()
    if failures:
        error(f"{failures} check(s) failed — fix these before provisioning a GPU.")
        return 1
    success("All critical checks passed.")
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    try:
        gpu = security.validate_gpu(args.gpu)
    except ValueError as exc:
        error(str(exc))
        return 1
    info(f"Provisioning {gpu} instance '{args.name}'...")
    try:
        instance = JarvisTransport().create(gpu, name=args.name, hdd=args.hdd)
    except Exception as exc:  # noqa: BLE001 - report the provider's message
        error(security.redact_secrets(str(exc)))
        return 1
    success(f"Instance created: {instance.get('machine_id')} ({instance.get('host')})")
    return 0


def cmd_adopt(args: argparse.Namespace) -> int:
    try:
        gpu = security.validate_gpu(args.gpu)
    except ValueError as exc:
        error(str(exc))
        return 1
    transport = JarvisTransport()
    instance = transport.client.register_instance(
        host=args.host,
        machine_id=args.id,
        name=args.name,
        gpu_type=gpu,
        port=args.port,
        jupyter_url=args.jupyter_url,
        password=args.password or os.getenv("JARVIS_JUPYTER_PASSWORD", ""),
        set_active=True,
    )
    success(f"Adopted '{instance['machine_id']}' ({args.host}) as the active GPU.")
    return 0


def _lifecycle(args: argparse.Namespace, action: str) -> int:
    transport = JarvisTransport()
    try:
        if action == "pause":
            transport.pause(args.id)
        elif action == "resume":
            transport.resume(args.id, gpu=args.gpu)
        else:
            if not args.yes and input(f"Permanently destroy {args.id or 'the active instance'}? [y/N]: ").lower() not in ("y", "yes"):
                info("Cancelled.")
                return 0
            transport.destroy(args.id)
    except Exception as exc:  # noqa: BLE001 - report the provider's message
        error(security.redact_secrets(str(exc)))
        return 1
    past_tense = {"pause": "paused", "resume": "resumed", "destroy": "destroyed"}[action]
    success(f"Instance {past_tense}.")
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    code, output = JarvisTransport().run(args.code, workdir=args.workdir, stream=True)
    if code != 0:
        error(f"remote command exited with {code}")
        return code
    success("Remote command completed with exit code 0.")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    transport = JarvisTransport()
    ok = (
        transport.upload(args.src, args.dest)
        if args.direction == "up"
        else transport.download(args.src, args.dest)
    )
    if not ok:
        error("sync failed")
        return 1
    success("Sync completed.")
    return 0


def cmd_ssh(args: argparse.Namespace) -> int:
    transport = JarvisTransport()
    instance = transport.active_instance()
    if not instance:
        error("No active instance.")
        return 1
    print(instance.get("ssh_command", f"ssh root@{instance.get('host')}"))
    if not args.print_only:
        transport.client.interactive_ssh(instance_id=args.id)
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("gpu", help="JarvisLabs GPU lifecycle and remote shell")
    gpu = parser.add_subparsers(dest="gpu_command")

    gpu.add_parser("list", help="List instances").set_defaults(func=cmd_list)
    gpu.add_parser("status", help="Show the active instance").set_defaults(func=cmd_status)
    gpu.add_parser("doctor", help="Pre-flight health check").set_defaults(func=cmd_doctor)

    create = gpu.add_parser("create", help="Provision a new instance")
    create.add_argument("--gpu", default="A30")
    create.add_argument("--name", default="trainer")
    create.add_argument("--hdd", type=int, default=50)
    create.set_defaults(func=cmd_create)

    adopt = gpu.add_parser("adopt", help="Adopt an existing instance by host/IP")
    adopt.add_argument("host")
    adopt.add_argument("--id")
    adopt.add_argument("--name", default="adopted-gpu")
    adopt.add_argument("--gpu", default="A30")
    adopt.add_argument("-p", "--port", type=int, default=22)
    adopt.add_argument(
        "--jupyter-url",
        help="Jupyter URL from the dashboard; enables the HTTPS transport",
    )
    adopt.add_argument(
        "--password",
        help="Jupyter password (prefer the JARVIS_JUPYTER_PASSWORD env var)",
    )
    adopt.set_defaults(func=cmd_adopt)

    pause = gpu.add_parser("pause", help="Pause an instance to stop billing")
    pause.add_argument("id", nargs="?")
    pause.set_defaults(func=lambda args: _lifecycle(args, "pause"))

    resume = gpu.add_parser("resume", help="Resume a paused instance")
    resume.add_argument("id", nargs="?")
    resume.add_argument("--gpu")
    resume.set_defaults(func=lambda args: _lifecycle(args, "resume"))

    destroy = gpu.add_parser("destroy", help="Permanently destroy an instance")
    destroy.add_argument("id", nargs="?")
    destroy.add_argument("-y", "--yes", action="store_true")
    destroy.set_defaults(func=lambda args: _lifecycle(args, "destroy"))

    execute = gpu.add_parser("exec", help="Run a shell command on the GPU")
    execute.add_argument("-c", "--code", required=True)
    execute.add_argument("--workdir", default="/home")
    execute.set_defaults(func=cmd_exec)

    sync = gpu.add_parser("sync", help="Upload or download files")
    sync.add_argument("direction", choices=["up", "down"])
    sync.add_argument("src")
    sync.add_argument("dest")
    sync.set_defaults(func=cmd_sync)

    ssh = gpu.add_parser("ssh", help="Print or open an interactive SSH session")
    ssh.add_argument("--print-only", action="store_true")
    ssh.add_argument("--id")
    ssh.set_defaults(func=cmd_ssh)

    parser.set_defaults(func=lambda _args: parser.print_help() or 0)

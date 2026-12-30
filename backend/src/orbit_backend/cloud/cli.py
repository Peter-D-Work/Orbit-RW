"""Local ``orbit-cloud`` CLI (up/status/pull/down) for Compshare GPU instances."""

from __future__ import annotations

import argparse
from pathlib import Path

from orbit_backend.cloud import ops


def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid port: {value!r}") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port out of range: {port}")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbit-cloud",
        description="Deploy the ORBIT workbench to a rented Compshare (优云智算) GPU instance.",
    )
    parser.add_argument(
        "--home",
        type=Path,
        default=None,
        help="local state directory (default: $ORBIT_CLOUD_HOME or ~/.orbit-cloud)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="deploy (or reconnect to) the cloud workbench and open a tunnel")
    up.add_argument("ssh_command", help='SSH login command from the console, e.g. "ssh -p 23 root@1.2.3.4"')
    up.add_argument("--local-port", type=_port, default=8190, help="local tunnel port (default: 8190)")
    up.add_argument("--remote-port", type=_port, default=8090, help="cloud backend port on 127.0.0.1 (default: 8090)")
    up.add_argument("--no-tunnel", action="store_true", help="deploy without starting the local ssh tunnel")
    up.add_argument(
        "--use-system-disk",
        action="store_true",
        help=(
            "if no usable data disk is attached, explicitly opt in to the instance system disk "
            "(/root/orbit-rw); data there is lost when the instance is recycled (7 days after shutdown) or released"
        ),
    )
    up.add_argument("--repo-root", type=Path, default=None, help="local ORBIT checkout to upload (default: auto)")

    status = sub.add_parser("status", help="show workbench, training, disk and unpulled results")
    status.add_argument("--instance", default=None, help="instance id (default: current)")

    pull = sub.add_parser("pull", help="pull checkpoints and records into a new local directory")
    pull.add_argument("--instance", default=None, help="instance id (default: current)")
    pull.add_argument("--dest", type=Path, default=None, help="new local directory (must not exist)")

    down = sub.add_parser(
        "down", help="pull results and request shutdown (exit 3 requires manual console shutdown)",
        description="Pull results and request shutdown. Without systemd, stop the workbench and "
        "exit 3. Shut down the instance in the Compshare console to stop compute billing.",
    )
    down.add_argument("--instance", default=None, help="instance id (default: current)")
    down.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    forget = sub.add_parser(
        "forget-host", help="forget the pinned SSH host key (next up re-confirms it)"
    )
    forget.add_argument("ssh_command", help='SSH login command, e.g. "ssh -p 23 root@1.2.3.4"')

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    home = args.home.expanduser().resolve() if args.home is not None else None
    if args.command == "up":
        return ops.cmd_up(
            args.ssh_command,
            home=home,
            repo_root=args.repo_root,
            local_port=args.local_port,
            remote_port=args.remote_port,
            use_tunnel=not args.no_tunnel,
            use_system_disk=args.use_system_disk,
        )
    if args.command == "status":
        return ops.cmd_status(instance_id=args.instance, home=home)
    if args.command == "pull":
        return ops.cmd_pull(instance_id=args.instance, dest=args.dest, home=home)
    if args.command == "down":
        return ops.cmd_down(instance_id=args.instance, yes=args.yes, home=home)
    if args.command == "forget-host":
        return ops.cmd_forget_host(args.ssh_command, home=home)
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

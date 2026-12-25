"""Runs a model across two Macs (docs/server.md, "A model across Macs") from a
third, over SSH:

    two_macs.py start NAME    stop what runs and start the model NAME
    two_macs.py stop
    two_macs.py status
    two_macs.py log [stage]

~/.splash/two-macs.json names the Macs and the models:

    {
      "ssh": ["ssh"],
      "install": "~/splash",
      "head": {"host": "me@192.168.1.10", "http": "192.168.1.10:8000"},
      "stage": {"host": "me@192.168.1.11", "http": "192.168.1.11:8001",
                "bridge": "10.55.0.2:9330"},
      "models": {"qwen": ["--model", "owner/repo", "--max-context", "1M"]}
    }

"install" is the Splash directory on both Macs, "bridge" the stage's address on
the Thunderbolt bridge, and a model's list the options both Macs start with. Use
["sshpass", "-e", "ssh"] as "ssh" for a password in $SSHPASS.

Each Mac's server runs in an SSH session this Mac holds, and ends with it: macOS
refuses the bridge to a program an SSH session left behind.
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CONFIG = Path.home() / ".splash/two-macs.json"
LOGS = Path.home() / "Library/Logs/Splash"
START_SECONDS = 900
RUNTIME = "Library/Application Support/Splash/runtime"  # install/paths.py's


def get(address, path, seconds=5):
    """A server's JSON answer, or None while it gives none."""
    try:
        with urllib.request.urlopen(
            f"http://{address}{path}", timeout=seconds
        ) as reply:
            return json.load(reply)
    except (OSError, ValueError, urllib.error.URLError):
        return None


class Macs:
    def __init__(self, config):
        self.ssh = [*config.get("ssh", ["ssh"]), "-o", "ConnectTimeout=8"]
        self.install = config["install"]
        self.macs = {role: config[role] for role in ("head", "stage")}
        self.models = config["models"]

    def log(self, role):
        return LOGS / f"two-macs-{role}.log"

    def command(self, role, options):
        """The shell command that serves on the Mac of `role`."""
        port = self.macs[role]["http"].rpartition(":")[2]
        bridge = self.macs["stage"]["bridge"]
        place = (
            ["stage", f"--stage-port={bridge.rpartition(':')[2]}"]
            if role == "stage"
            else ["serve", "--host=0.0.0.0", f"--split={bridge}"]
        )
        # The shell expands a leading ~ or $HOME alone.
        home = next(
            (h for h in ("~", "$HOME") if f"{self.install}/".startswith(f"{h}/")), ""
        )
        rest = shlex.quote(self.install[len(home) :]) if self.install != home else ""
        place_of = ('"$HOME"' if home else "") + rest
        return (
            f"cd {place_of} && exec caffeinate -s python/bin/python3 -s -u "
            f"install/launcher.py {shlex.join([*place, f'--port={port}', *options])}"
        )

    def remote(self, role, command, **options):
        return subprocess.run(
            [*self.ssh, self.macs[role]["host"], command], check=False, **options
        )

    def stop(self):
        for role in ("head", "stage"):
            port = self.macs[role]["http"].rpartition(":")[2]
            # The server holds its port's lock from its start on, before it
            # listens, but where it was started without the launcher; its
            # engine ends with it.
            self.remote(
                role,
                f'for pid in $({{ lsof -t "$HOME/{RUNTIME}/serve-{port}.lock"; '
                f"lsof -nP -tiTCP:{port} -sTCP:LISTEN; }} 2>/dev/null | sort -u); do "
                "ps -o command= -p $pid | grep -qE 'server\\.server|launcher\\.py' || "
                "continue; kill $pid; for i in $(seq 60); do kill -0 $pid 2>/dev/null || "
                "break; sleep 0.5; done; kill -9 $pid 2>/dev/null; done; true",
            )

    def start(self, name, force):
        options = self.models[name]
        status = get(self.macs["head"]["http"], "/status")
        if status and status.get("active_requests") and not force:
            sys.exit("requests are running (--force ends them)")
        if not status and get(self.macs["head"]["http"], "/health") and not force:
            sys.exit("the head does not say whether requests run (--force ends them)")
        self.stop()
        LOGS.mkdir(parents=True, exist_ok=True)
        sessions = {}
        for role in ("stage", "head"):
            with self.log(role).open("wb") as log:
                sessions[role] = subprocess.Popen(
                    [
                        *self.ssh,
                        "-tt",
                        self.macs[role]["host"],
                        self.command(role, options),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        deadline = time.monotonic() + START_SECONDS
        while time.monotonic() < deadline:
            if get(self.macs["head"]["http"], "/health"):
                print(f"{name} answers at http://{self.macs['head']['http']}")
                return
            for role, session in sessions.items():
                if session.poll() is not None:
                    self.stop()
                    sys.exit(f"the {role} ended:\n{self.tail(role, 8)}")
            time.sleep(1)
        self.stop()
        sys.exit(f"no answer after {START_SECONDS} s:\n{self.tail('head', 8)}")

    def tail(self, role, lines):
        text = (
            self.log(role).read_text(errors="replace")
            if self.log(role).exists()
            else ""
        )
        return "\n".join(text.splitlines()[-lines:])

    def status(self):
        for role, mac in self.macs.items():
            status = get(mac["http"], "/status")
            if not status:
                print(f"{role:5} {mac['host']}: down")
                continue
            # A resident target (NemoChonk) has no memory plan.
            plan, metrics = status.get("memory_plan") or {}, status["metrics"]
            tokens = plan.get("budget", {}).get(
                "kv_capacity_tokens", status["maximum_context_tokens"]
            )
            name = plan.get("model", {}).get("model_name", "resident model")
            print(
                f"{role:5} {mac['host']}: {name}, "
                f"{'ready' if status['ready'] else 'starting'}, "
                f"{status['thermal_state']} temperature, "
                f"{tokens // 1024}K tokens of KV"
                + (
                    f", {len(status['active_requests'])} requests, "
                    f"{metrics['decode_tokens_per_second']:.0f} tok/s"
                    if role == "head"
                    else ""
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("name")
    start.add_argument("--force", action="store_true")
    commands.add_parser("stop")
    commands.add_parser("status")
    commands.add_parser("log").add_argument(
        "role", nargs="?", choices=("head", "stage"), default="head"
    )
    args = parser.parse_args()
    macs = Macs(json.loads(args.config.expanduser().read_text()))
    if args.command == "start":
        if args.name not in macs.models:
            parser.error(f"no model {args.name}: {', '.join(macs.models)}")
        macs.start(args.name, args.force)
    elif args.command == "stop":
        macs.stop()
    elif args.command == "status":
        macs.status()
    else:
        print(macs.tail(args.role, 40))


if __name__ == "__main__":
    main()

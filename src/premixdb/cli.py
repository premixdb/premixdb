"""Terminal CLI and interactive IPython shell (`premixdb shell`)."""

from __future__ import annotations

import argparse
import json
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from importlib.resources import files
from pathlib import Path
from pprint import pprint
from threading import current_thread, main_thread
from types import FrameType
from typing import cast

import premixdb as p

_DEMO_SPEECHES = (9, 13, 15, 16, 17, 22, 23, 5385)


def _demo_sources() -> list[p.Source]:
    blocks = (
        files("premixdb")
        .joinpath("data/tiny_shakespeare.txt")
        .read_text(encoding="utf-8")
        .split("\n\n")
    )
    return [p.Source(f"speech/{i:04d}", blocks[i] + "\n\n") for i in _DEMO_SPEECHES]


def _benchmark_sources() -> list[p.Source]:
    text = files("premixdb").joinpath("data/benchmark.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [p.Source(str(row["id"]), str(row["text"])) for row in rows]


def _shell_banner(db: p.PremixDB) -> str:
    if not db._read_only:
        try:
            db.Corpus("benchmark")
        except ValueError:
            db.Corpus("benchmark", _benchmark_sources())
        try:
            db.Corpus("demo")
        except ValueError:
            db.Corpus("demo", _demo_sources())
        return "premixdb: db is open; p is premixdb. Try db.Corpus('demo').preview()."
    return "premixdb: db is open (read-only); p is premixdb. Try db.Corpus.list()."


@contextmanager
def _shell_exit_signals() -> Iterator[None]:
    if current_thread() is not main_thread():
        yield
        return
    previous: dict[
        int, signal.Handlers | int | Callable[[int, FrameType | None], object] | None
    ] = {}
    stopping: int | None = None

    def stop(signum: int, frame: FrameType | None) -> None:
        del frame
        nonlocal stopping
        stopping = signum
        raise SystemExit(128 + signum)

    try:
        for name in ("SIGTERM", "SIGHUP"):
            if (signum := getattr(signal, name, None)) is not None:
                previous[signum] = signal.signal(signum, stop)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if stopping is not None:
        raise SystemExit(128 + stopping)


def _interact(namespace: dict[str, object], *, banner: str, history: Path) -> None:
    from IPython.core.completer import CompletionContext, IPCompleter, Matcher
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from traitlets import Bool
    from traitlets.config import Config, Configurable

    class _PublicCompleter(IPCompleter):
        use_jedi = Bool(False).tag(config=True)

        @property
        def matchers(self) -> list[Matcher]:
            return [
                matcher
                for matcher in super().matchers
                if not getattr(matcher, "__name__", "").startswith("magic")
            ]

        def global_matches(self, text: str, context: CompletionContext | None = None) -> list[str]:
            return [
                name
                for name in super().global_matches(text, context=context)
                if not name.startswith(("_", "%"))
            ]

        def _attr_matches(
            self,
            text: str,
            include_prefix: bool = True,
            context: CompletionContext | None = None,
        ) -> tuple[list[str], str]:
            matches, fragment = super()._attr_matches(
                text, include_prefix=include_prefix, context=context
            )
            return [
                name for name in matches if not name.rsplit(".", 1)[-1].startswith("_")
            ], fragment

    class _Shell(TerminalInteractiveShell):
        def init_completer(self) -> None:
            super().init_completer()
            previous = self.Completer
            self.Completer = _PublicCompleter(
                shell=self,
                namespace=self.user_ns,
                global_namespace=self.user_global_ns,
                parent=self,
            )
            self.Completer.custom_completers = previous.custom_completers
            configurables = cast(list[Configurable], self.configurables)
            configurables.remove(previous)
            configurables.append(self.Completer)

    history.parent.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.InteractiveShell.enable_tip = False
    config.TerminalInteractiveShell.confirm_exit = False
    config.TerminalInteractiveShell.colors = "linux"
    config.TerminalInteractiveShell.true_color = True
    config.HistoryManager.hist_file = str(history.with_name(history.name + ".sqlite3"))
    ipython_dir = history.parent / ".ipython"
    ipython_dir.mkdir(exist_ok=True)
    shell = _Shell.instance(config=config, user_ns=namespace, ipython_dir=str(ipython_dir))
    try:
        shell.show_banner(banner + "\n" if banner else "")
        shell.mainloop()
    finally:
        shell._atexit_once()
        _Shell.clear_instance()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="premixdb",
        description="Explore local data from Python or the terminal.",
    )
    parser.add_argument("--storage", help="local database directory")
    parser.add_argument("--read-only", action="store_true", help="disable compute and writes")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("shell", help="open a shell with db and p already available")
    corpora = commands.add_parser("corpora", help="list published corpus names and snapshot IDs")
    profile = commands.add_parser("profile", help="read a published resource's statistics")
    profile.add_argument("kind", choices=("snapshot", "query", "dataset"))
    profile.add_argument("id", help="published resource ID")
    preview = commands.add_parser("preview", help="browse published documents or packed sequences")
    preview.add_argument("kind", choices=("snapshot", "query", "dataset"))
    preview.add_argument("id", help="published resource ID")
    preview.add_argument("--limit", type=int, default=3)
    preview.add_argument("--offset", type=int, default=0)
    preview.add_argument("--max-characters", type=int, default=1024)
    for command in (corpora, profile, preview):
        command.add_argument("--json", action="store_true", help="emit JSON for scripts")
    return parser


def _display(value: object, json_output: bool) -> None:
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if json_output:
        print(json.dumps(value, ensure_ascii=False, indent=2))
    else:
        pprint(value, sort_dicts=False)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        with p.PremixDB(
            storage=args.storage,
            read_only=True if args.read_only or args.command != "shell" else False,
        ) as db:
            if args.command == "shell":
                with _shell_exit_signals():
                    _interact(
                        {"db": db, "p": p},
                        banner=_shell_banner(db),
                        history=Path(db._storage) / ".shell_history",
                    )
            elif args.command == "corpora":
                _display(list(db.Corpus.list()), args.json)
            else:
                resource = getattr(db, "_" + args.kind)(args.id)
                if args.command == "profile":
                    _display(resource.profile(), args.json)
                else:
                    _display(
                        resource.preview(
                            limit=args.limit,
                            offset=args.offset,
                            max_characters=args.max_characters,
                        ),
                        args.json,
                    )
    except (ValueError, KeyError, OSError, p.ExecutionError, NotImplementedError) as exc:
        parser.exit(1, f"premixdb: {exc}\n")
    return 0

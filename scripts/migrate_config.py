#!/usr/bin/env python3
"""Move one Hermes home's config.yaml from the ``custom:litellm`` route to the ``litellm`` provider plugin.

Usage: migrate_config.py HOME [--apply] [--no-overrides]
  HOME is "root" (~/.hermes), a profile name under ~/.hermes/profiles/, or a directory path.

Without --apply it prints a unified diff and changes nothing. With --apply it:
  1. backs up config.yaml (config.yaml.bak-litellm-provider-YYYYMMDD, or ...-YYYYMMDD-migrate when that name is
     taken; never overwrites a backup),
  2. renames every string value that is exactly "custom:litellm" to "litellm",
  3. copies each ``custom_providers`` litellm ``models.<m>.context_length`` to
     ``model_overrides.litellm.<m>.context_window`` (an existing override is kept). With --no-overrides the
     values are dropped instead and the plugin's live catalog supplies the context size,
  4. deletes the litellm ``custom_providers`` entry (and the key when the list becomes empty),
  5. writes the file only if it did not change since it was read.

The file is edited with a ruamel.yaml round trip, so comments stay. The tool refuses when ruamel cannot reproduce
the unchanged file byte for byte, so the diff shows only the migration. Run it with ``hermes-runtime-python``.
"""

from __future__ import annotations

import argparse
import difflib
import io
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

OLD = "custom:litellm"
NEW = "litellm"
ENTRY_NAME = "litellm"
BACKUP_PREFIX = "config.yaml.bak-litellm-provider-"
# (mapping, sequence, offset) layouts tried for a lossless round trip; the first is PyYAML's default dump style.
LAYOUTS = ((2, 2, 0), (2, 4, 2), (4, 4, 2), (4, 6, 4), (4, 4, 0))

Node = CommentedMap | CommentedSeq | str | int | float | bool | None


class MigrationError(Exception):
    """The config cannot be migrated safely; nothing was written."""


@dataclass(frozen=True)
class Migration:
    path: Path
    mtime_ns: int
    old_text: str
    new_text: str
    renamed: tuple[str, ...]
    overrides_added: tuple[tuple[str, int], ...]
    overrides_kept: tuple[str, ...]
    overrides_dropped: tuple[tuple[str, int], ...]
    entry_removed: bool

    @property
    def changed(self) -> bool:
        return self.new_text != self.old_text

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.old_text.splitlines(keepends=True),
                self.new_text.splitlines(keepends=True),
                fromfile=f"{self.path} (current)",
                tofile=f"{self.path} (migrated)",
            )
        )


def home_dir(name: str, hermes_root: Path | None = None) -> Path:
    root = hermes_root or Path(os.environ.get("HERMES_ROOT", Path.home() / ".hermes"))
    if name == "root":
        return root
    if "/" in name:
        return Path(name).expanduser()
    return root / "profiles" / name


def _yaml(layout: tuple[int, int, int]) -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    mapping, sequence, offset = layout
    y.indent(mapping=mapping, sequence=sequence, offset=offset)
    return y


def _dump(y: YAML, doc: Node) -> str:
    buf = io.StringIO()
    y.dump(doc, buf)
    return buf.getvalue()


def _load_lossless(text: str) -> tuple[YAML, CommentedMap]:
    """Load with the first layout that dumps the unchanged document back byte for byte."""
    for layout in LAYOUTS:
        y = _yaml(layout)
        doc = y.load(text)
        if not isinstance(doc, CommentedMap):
            raise MigrationError("config.yaml is not a mapping")
        if _dump(y, doc) == text:
            return y, doc
    raise MigrationError("ruamel.yaml cannot round-trip this file without reformatting it; migrate it by hand")


def _rename(node: Node, path: str, found: list[str]) -> None:
    """Rename exact ``custom:litellm`` string values in place (ruamel keeps comments only on in-place edits)."""
    if isinstance(node, CommentedMap):
        for key in list(node):
            value = node[key]
            if value == OLD:
                node[key] = NEW
                found.append(f"{path}.{key}")
            else:
                _rename(value, f"{path}.{key}", found)
    elif isinstance(node, CommentedSeq):
        for i, value in enumerate(node):
            if value == OLD:
                node[i] = NEW
                found.append(f"{path}[{i}]")
            else:
                _rename(value, f"{path}[{i}]", found)


def _litellm_entries(doc: CommentedMap) -> list[CommentedMap]:
    providers = doc.get("custom_providers")
    if not isinstance(providers, CommentedSeq):
        return []
    return [e for e in providers if isinstance(e, CommentedMap) and e.get("name") == ENTRY_NAME]


def _context_lengths(entries: list[CommentedMap]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for entry in entries:
        models = entry.get("models")
        if not isinstance(models, CommentedMap):
            continue
        for model, spec in models.items():
            if isinstance(spec, CommentedMap) and isinstance(spec.get("context_length"), int):
                lengths[str(model)] = spec["context_length"]
    return lengths


def _add_overrides(doc: CommentedMap, lengths: dict[str, int]) -> tuple[list[tuple[str, int]], list[str]]:
    added: list[tuple[str, int]] = []
    kept: list[str] = []
    if not lengths:
        return added, kept
    if not isinstance(doc.get("model_overrides"), CommentedMap):
        doc["model_overrides"] = CommentedMap()
    overrides = doc["model_overrides"]
    if not isinstance(overrides.get(NEW), CommentedMap):
        overrides[NEW] = CommentedMap()
    section = overrides[NEW]
    for model, length in lengths.items():
        current = section.get(model)
        if isinstance(current, CommentedMap) and "context_window" in current:
            kept.append(model)
            continue
        if not isinstance(current, CommentedMap):
            section[model] = CommentedMap()
        section[model]["context_window"] = length
        added.append((model, length))
    return added, kept


def _remove_entries(doc: CommentedMap, entries: list[CommentedMap]) -> bool:
    if not entries:
        return False
    providers = doc["custom_providers"]
    for entry in entries:
        providers.remove(entry)
    if not providers:
        del doc["custom_providers"]
    return True


def _check_result(new_text: str) -> None:
    if OLD in new_text:
        raise MigrationError(f"'{OLD}' is still present (inside a longer string?); migrate it by hand")
    try:
        data = yaml.safe_load(new_text)
    except yaml.YAMLError as exc:
        raise MigrationError(f"migrated YAML does not parse: {exc}") from exc
    if not isinstance(data, dict):
        raise MigrationError("migrated YAML is not a mapping")
    leftover = [e for e in data.get("custom_providers") or [] if isinstance(e, dict) and e.get("name") == ENTRY_NAME]
    if leftover:
        raise MigrationError("custom_providers still has a litellm entry")


def plan(path: Path, *, copy_overrides: bool = True) -> Migration:
    """Read ``path`` and work out the migrated text. Writes nothing."""
    mtime_ns = path.stat().st_mtime_ns
    old_text = path.read_text()
    y, doc = _load_lossless(old_text)
    renamed: list[str] = []
    _rename(doc, "", renamed)
    entries = _litellm_entries(doc)
    lengths = _context_lengths(entries)
    added, kept = _add_overrides(doc, lengths) if copy_overrides else ([], [])
    dropped = [] if copy_overrides else list(lengths.items())
    removed = _remove_entries(doc, entries)
    new_text = _dump(y, doc) if (renamed or added or removed) else old_text
    _check_result(new_text)
    return Migration(
        path=path,
        mtime_ns=mtime_ns,
        old_text=old_text,
        new_text=new_text,
        renamed=tuple(renamed),
        overrides_added=tuple(added),
        overrides_kept=tuple(kept),
        overrides_dropped=tuple(dropped),
        entry_removed=removed,
    )


def backup_path(path: Path, today: date) -> Path:
    base = path.with_name(f"{BACKUP_PREFIX}{today:%Y%m%d}")
    if not base.exists():
        return base
    second = path.with_name(f"{BACKUP_PREFIX}{today:%Y%m%d}-migrate")
    if not second.exists():
        return second
    raise MigrationError(f"both {base.name} and {second.name} exist; move one away first")


def apply(migration: Migration, today: date) -> Path:
    """Back up, then write the migrated text atomically. Refuses if the file changed since ``plan``."""
    path = migration.path
    if path.stat().st_mtime_ns != migration.mtime_ns or path.read_text() != migration.old_text:
        raise MigrationError(f"{path} changed after it was read; run the migration again")
    backup = backup_path(path, today)
    shutil.copy2(path, backup)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".config.yaml.migrate-")
    try:
        with os.fdopen(fd, "w") as tmp:
            tmp.write(migration.new_text)
        shutil.copymode(path, tmp_name)
        if path.stat().st_mtime_ns != migration.mtime_ns:
            raise MigrationError(f"{path} changed during the migration; nothing written")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return backup


def summary(migration: Migration) -> str:
    lines = [f"renamed {len(migration.renamed)} '{OLD}' value(s)"]
    lines += [f"  {p}" for p in migration.renamed]
    lines += [f"model_overrides.{NEW}.{m}.context_window = {n}" for m, n in migration.overrides_added]
    lines += [f"model_overrides.{NEW}.{m}: existing context_window kept" for m in migration.overrides_kept]
    lines += [f"dropped context_length {m}={n} (the plugin supplies it)" for m, n in migration.overrides_dropped]
    lines.append("custom_providers litellm entry removed" if migration.entry_removed else "no litellm custom_providers")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("home", help='"root", a profile name, or a directory')
    parser.add_argument("--apply", action="store_true", help="write the change (default: show the diff only)")
    parser.add_argument("--no-overrides", action="store_true", help="drop stored context lengths, do not pin them")
    args = parser.parse_args(argv)
    path = home_dir(args.home) / "config.yaml"
    try:
        migration = plan(path, copy_overrides=not args.no_overrides)
        if not migration.changed:
            print(f"[migrate] {path}: already migrated, nothing to do")
            return 0
        print(summary(migration))
        if not args.apply:
            print(migration.diff(), end="")
            print("[migrate] dry run: nothing written (use --apply)")
            return 0
        backup = apply(migration, date.today())
    except (MigrationError, OSError) as exc:
        print(f"[migrate] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[migrate] backup: {backup}")
    print(f"[migrate] written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Committed checkpoint inventory. Also used by the launcher before importing torch."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import warnings


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish(path, write):
    """A partial write must never appear at the final filename."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "wb") as out:
            write(out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def filenames(step, world):
    names = [f"model_{step:06d}.pt", f"meta_{step:06d}.json"]
    return names + [f"{kind}_{step:06d}_rank{rank}.pt"
                    for rank in range(world) for kind in ("optim", "resume")]


def marker(directory, step):
    return Path(directory) / f"complete_{step:06d}.json"


def steps(directory):
    return sorted((int(m[1]) for p in Path(directory).glob("complete_*.json")
                   if (m := re.fullmatch(r"complete_(\d{6,})\.json", p.name))), reverse=True)


def verify_checkpoint(directory, step, world, run_id, *, checksums=True):
    directory = Path(directory)
    record = json.loads(marker(directory, step).read_text())
    if (not isinstance(record, dict) or record.get("version") != 1
            or record.get("step") != step or record.get("world") != world
            or type(record.get("paused")) is not bool
            or record.get("run_id") != run_id or not isinstance(record.get("files"), dict)
            or set(record["files"]) != set(filenames(step, world))):
        raise ValueError(f"Incompatible checkpoint marker for step {step}")
    for name, expected in record["files"].items():
        path = directory / name
        if not path.is_file() or not path.stat().st_size or (checksums and digest(path) != expected):
            raise ValueError(f"Missing or corrupt checkpoint file: {path}")
    return record


def latest_checkpoint(directory, world, run_id):
    for step in steps(directory):
        try:
            return verify_checkpoint(directory, step, world, run_id)
        except (ValueError, OSError) as error:
            warnings.warn(f"Skipping step {step}: {error}")
    raise ValueError("No complete checkpoint matching this run and GPU count")


def commit(directory, step, world, run_id, paused, keep_last, milestone_every):
    """Rank zero only, after all writers have finished. Prune only our own committed sets."""
    directory = Path(directory)
    record = dict(version=1, step=step, world=world, run_id=run_id, paused=paused,
                  files={name: digest(directory / name) for name in filenames(step, world)})
    publish(marker(directory, step), lambda f: f.write(json.dumps(record).encode()))
    # Make the new names durable before retiring any previous checkpoint.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if not keep_last:
        return
    kept = 0
    for old in steps(directory):
        if old > step:
            continue
        try:
            # Do not let a damaged predecessor displace the last good fallback.
            verify_checkpoint(directory, old, world, run_id, checksums=(old != step and kept < keep_last))
        except (ValueError, OSError):
            continue
        kept += 1
        if kept <= keep_last or (milestone_every and old % milestone_every == 0):
            continue
        marker(directory, old).unlink()
        for name in filenames(old, world):
            (directory / name).unlink(missing_ok=True)

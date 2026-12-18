"""The ``experiment`` commands (ADR 0039): collect a frozen protocol's data, show progress."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeforge.cli_profile import _calibrations, _fingerprint

if TYPE_CHECKING:
    from edgeforge.research.collect import CollectionProtocol, NotOffered, Planned


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``experiment collect`` and ``experiment status``."""
    experiment = commands.add_parser("experiment", help="Run frozen research protocols.")
    actions = experiment.add_subparsers(dest="experiment_command", metavar="ACTION")
    collect = actions.add_parser(
        "collect",
        help="Measure a frozen protocol's configurations on this device.",
        description=(
            "Measure every configuration of a frozen protocol that this device's backends "
            "offer, in the protocol's fixed random order, recording each attempt against "
            "the protocol and its file hash with the conditions of every repeat. Noisy "
            "variants are measured again; failures are tried once more; low memory makes "
            "it wait rather than stop. Run the same command again to resume. Exit status "
            "1 if a variant failed or was not run."
        ),
    )
    collect.add_argument("protocol", help="Protocol id, e.g. P2-H1.")
    collect.add_argument("--device-name", required=True, help="This device's name in the protocol.")
    collect.add_argument("--db", default=None, help="Database URL or SQLite file path.")
    collect.add_argument("--store", type=Path, default=None, help="Local artifact store.")
    collect.add_argument(
        "--calibration",
        action="append",
        default=[],
        metavar="MODEL=DIR",
        help="Calibration set for a model's INT8 configurations; needed for each.",
    )
    collect.add_argument(
        "--reduce-range", action="store_true", help="Quantize with 7-bit weights (no VNNI)."
    )
    collect.add_argument(
        "--protocol-file",
        type=Path,
        default=None,
        help="The protocol file (default: found in the repository around this folder).",
    )
    collect.add_argument("--timeout", type=float, default=600.0, help="Seconds per repeat.")
    collect.add_argument("--memory-mb", type=int, default=4096, help="MiB per repeat.")
    collect.add_argument(
        "--max-wait-min",
        type=float,
        default=None,
        help="Longest wait for free memory before stopping (default: the protocol's).",
    )
    collect.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where FP16/INT8 copies are kept (default: <store>/../profile-variants).",
    )
    collect.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    collect.add_argument("--home", type=Path, default=None, help="Agent state directory.")
    collect.add_argument("--out", type=Path, default=None, help="Write the plan and outcomes.")
    collect.add_argument(
        "--dry-run", action="store_true", help="Print the planned order and run nothing."
    )

    status = actions.add_parser("status", help="Show a protocol's collection progress.")
    status.add_argument("protocol", help="Protocol id, e.g. P2-H1.")
    status.add_argument("--db", required=True, help="Database URL or SQLite file path.")
    status.add_argument("--device-name", default=None, help="Only this device.")


def _load(
    args: argparse.Namespace,
) -> tuple[CollectionProtocol, str, list[Planned], list[NotOffered]]:
    """The protocol, its file hash, and this device's plan (raises on any problem)."""
    from edgeforge.backends import installed_backends  # noqa: PLC0415
    from edgeforge.profile import ProfileError, zoo_model  # noqa: PLC0415
    from edgeforge.research.collect import (  # noqa: PLC0415
        CollectionError,
        find_protocol_file,
        missing_calibration,
        plan_collection,
        resolve_protocol,
        verify_protocol_file,
    )
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    protocol = resolve_protocol(args.protocol)
    if args.device_name not in protocol.devices:
        msg = (
            f"{protocol.id} defines devices {', '.join(protocol.devices)}, not {args.device_name!r}"
        )
        raise CollectionError(msg)
    path = args.protocol_file or find_protocol_file(protocol, Path.cwd())
    digest = verify_protocol_file(protocol, path)
    calibrations = _calibrations(args.calibration)
    unknown = sorted(set(calibrations) - set(protocol.models))
    if unknown:
        msg = f"--calibration for models not in {protocol.id}: {', '.join(unknown)}"
        raise CollectionError(msg)
    if args.max_wait_min is not None:
        if args.max_wait_min < 0:
            msg = "--max-wait-min must not be negative"
            raise ValueError(msg)
        protocol = dataclasses.replace(protocol, max_wait_s=args.max_wait_min * 60.0)
    cache = args.cache_dir or default_cache_dir()
    try:
        models = {m: zoo_model(m, cache, calibrations.get(m)) for m in protocol.models}
    except ProfileError as exc:
        raise CollectionError(str(exc)) from exc
    backends = {b.name: b for b in installed_backends()}
    planned, skipped = plan_collection(protocol, models, backends)
    lacking = missing_calibration(planned)
    if lacking:
        msg = (
            f"INT8 configurations need a calibration set: --calibration MODEL=DIR for "
            f"{', '.join(lacking)} (edgeforge data calibration)"
        )
        if not args.dry_run:
            raise CollectionError(msg)
        print(f"warning: {msg}", file=sys.stderr)
    return protocol, digest, planned, skipped


def _plan_json(planned: list[Planned], skipped: list[NotOffered]) -> dict[str, Any]:
    from edgeforge.research.collect import label  # noqa: PLC0415

    return {
        "planned": [
            {"order": n, "configuration": p.label, "configuration_key": p.configuration.key}
            for n, p in enumerate(planned, start=1)
        ],
        "not_offered": [
            {
                "configuration": label(s.configuration),
                "configuration_key": s.configuration.key,
                "reason": s.reason,
            }
            for s in skipped
        ],
    }


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def collect(args: argparse.Namespace) -> int:
    """``edgeforge experiment collect``."""
    from edgeforge.backends import BackendError  # noqa: PLC0415
    from edgeforge.research.collect import CollectionError, label  # noqa: PLC0415

    try:
        protocol, digest, planned, skipped = _load(args)
    except (CollectionError, BackendError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    header = {
        "protocol": protocol.id,
        "protocol_hash": digest,
        "device_name": args.device_name,
        **_plan_json(planned, skipped),
    }
    print(
        f"{protocol.id} on {args.device_name}: {len(planned)} configurations planned, "
        f"{len(skipped)} not offered by this device"
    )
    if args.dry_run:
        for number, item in enumerate(planned, start=1):
            print(f"{number:3d}. {item.label}")
        for missing in skipped:
            print(f"  not offered: {label(missing.configuration)}: {missing.reason}")
        if args.out is not None:
            _write(args.out, header)
        return 0
    if args.db is None or args.store is None:
        print("error: --db and --store are needed (or use --dry-run)", file=sys.stderr)
        return 1
    if not planned:
        print("error: this device offers none of the protocol's configurations", file=sys.stderr)
        return 1
    return _run(args, protocol, digest, planned, header)


def _run(
    args: argparse.Namespace,
    protocol: CollectionProtocol,
    digest: str,
    planned: list[Planned],
    header: dict[str, Any],
) -> int:
    from edgeforge.db.devices import DeviceRegistry  # noqa: PLC0415
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.experiments import ExperimentStore  # noqa: PLC0415
    from edgeforge.db.migrate import upgrade  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.profile import Variants  # noqa: PLC0415
    from edgeforge.research.collect import (  # noqa: PLC0415
        CollectionError,
        Collector,
        VariantStatus,
        check_consistency,
    )
    from edgeforge.runner import Limits  # noqa: PLC0415
    from edgeforge.storage.local import LocalArtifactStore  # noqa: PLC0415

    fingerprint = _fingerprint(args.home)
    if fingerprint is None:
        return 1
    try:
        engine = make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
        upgrade(engine)
        experiments = ExperimentStore(engine)
        versions = {p.backend.name: p.backend.version() for p in planned}
        stored = experiments.attempts(protocol.id)
        versions.update(
            {a.backend: None for a in stored if a.backend not in versions}
        )  # a backend measured before but no longer offered counts as not installed
        check_consistency(protocol, args.device_name, fingerprint.fingerprint_id, versions, stored)
        device_id = DeviceRegistry(engine).register(fingerprint, name=fingerprint.hostname)
        store = LocalArtifactStore(args.store)
        limits = Limits(timeout_s=args.timeout, memory_bytes=args.memory_mb * 1024 * 1024)
    except (CollectionError, OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    collector = Collector(
        protocol=protocol,
        protocol_hash=digest,
        device_name=args.device_name,
        fingerprint=fingerprint,
        device_id=device_id,
        results=ResultStore(engine),
        experiments=experiments,
        store=store,
        variants=Variants(
            args.work_dir or args.store.resolve().parent / "profile-variants",
            reduce_range=args.reduce_range,
        ),
        limits=limits,
        log=lambda message: print(f"  {message}", flush=True),
    )
    outcomes = []
    for number, outcome in enumerate(collector.run(planned), start=1):
        outcomes.append(outcome)
        detail = f": {outcome.detail}" if outcome.detail else ""
        print(
            f"[{number}/{len(planned)}] {outcome.label} {outcome.status.value}{detail}",
            flush=True,
        )
    counts = Counter(o.status for o in outcomes)
    print(", ".join(f"{counts[s]} {s.value}" for s in VariantStatus if counts[s]))
    if args.out is not None:
        _write(
            args.out,
            {
                **header,
                "device_id": str(device_id),
                "fingerprint_id": fingerprint.fingerprint_id,
                "outcomes": [o.to_json() for o in outcomes],
            },
        )
    unfinished = counts[VariantStatus.FAILED] + counts[VariantStatus.NOT_RUN]
    return 0 if unfinished == 0 else 1


def status(args: argparse.Namespace) -> int:
    """``edgeforge experiment status``."""
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.experiments import ExperimentStore  # noqa: PLC0415
    from edgeforge.research.attempts import Attempt  # noqa: PLC0415
    from edgeforge.research.collect import CollectionError, pending, resolve_protocol  # noqa: PLC0415

    try:
        protocol = resolve_protocol(args.protocol)
        engine = make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
        attempts = ExperimentStore(engine).attempts(protocol.id, args.device_name)
    except (CollectionError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    grouped: dict[str, dict[str, list[Attempt]]] = {}
    for attempt in attempts:
        device = grouped.setdefault(attempt.device_name, {})
        device.setdefault(attempt.configuration_key, []).append(attempt)
    if not grouped:
        print(f"no {protocol.id} attempts recorded")
        return 0
    for device_name, variants in sorted(grouped.items()):
        settled = noisy = gave_up = waiting = 0
        for history in variants.values():
            state = pending(history, protocol.max_attempts)
            if state.settled:
                settled += 1
                noisy += any(a.used and a.noisy for a in history)
            elif state.gave_up:
                gave_up += 1
            else:
                waiting += 1
        print(
            f"{device_name}: {settled} variants settled ({noisy} flagged noisy), "
            f"{gave_up} failed twice, {waiting} unfinished"
        )
    return 0

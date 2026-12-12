"""Command-line interface for demo, O(N) bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from rosin_disprop.http_api import create_http_server
from rosin_disprop.rosin_verify.service import RosinVerifyService, generate_sample_charges
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute full rosin disproportionation demo pipeline and return JSON diagnostics."""
    store = VatCheckpointService(db_path=db_path)
    try:
        verifier = RosinVerifyService(store)
        records = generate_sample_charges(24, seed=1702, include_fault_and_outlier=True)
        submission = verifier.submit_batch(
            records,
            idempotency_key="demo-batch-001",
            micro_batch_size=4,
            group_by_vat=True,
            extra_padding_per_shard=1,
        )
        replay = verifier.replay_five_modes(records[:18], micro_batch_size=5)
        reconcile = verifier.reconcile_ledger()
        return {
            "mode": "demo",
            "active_rule_version": submission.rule_version,
            "checkpoint_revision": submission.checkpoint_revision,
            "active_count": submission.active_count,
            "fault_sensor_hits": submission.fault_sensor_hits,
            "quarantined_count": submission.quarantined_count,
            "max_yield_deviation": round(submission.max_yield_deviation, 6),
            "batch_drift": replay.max_grad_drift,
            "canonical_digest": submission.canonical_digest,
            "reconcile_ok": reconcile.balanced,
            "reconcile": reconcile.to_dict(),
        }
    finally:
        store.close()


def run_bench(items: int, batch_size: int) -> dict[str, object]:
    """Run O(N) linear throughput and tracemalloc memory scaling benchmark."""
    store = VatCheckpointService(":memory:")
    try:
        verifier = RosinVerifyService(store)
        report = verifier.run_benchmark(items=items, batch_size=batch_size)
        return {"mode": "bench", **report.to_dict()}
    finally:
        store.close()


def run_fault_replay() -> dict[str, object]:
    """Run five-mode equivalence replay and version-rollback dirty-batch isolation."""
    store = VatCheckpointService(":memory:")
    try:
        verifier = RosinVerifyService(store)
        five_mode = verifier.replay_five_modes(
            generate_sample_charges(27, seed=2026),
            micro_batch_size=5,
        )
        rollback = verifier.replay_version_rollback()
        return {
            "mode": "fault-replay",
            **five_mode.to_dict(),
            "version_isolation_passed": (
                rollback.stale_batch_rejected and rollback.checkpoint_revision_unchanged
            ),
            "active_version_after_rollback": rollback.active_version_after_rollback,
            "rejection_error": rollback.rejection_error,
        }
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rosin_disprop",
        description="Rosin disproportionation batch-invariant micro-batch gradient CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run full domain batch alignment demo")
    demo_cmd.add_argument("--db-path", default=":memory:")

    bench_cmd = sub.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    bench_cmd.add_argument("--items", type=int, default=1000)
    bench_cmd.add_argument("--batch-size", type=int, default=32)

    sub.add_parser("fault-replay", help="Replay 5-mode equivalence and version rollback")

    serve_cmd = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_cmd.add_argument("--host", default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=18601)
    serve_cmd.add_argument(
        "--db-path",
        default=os.environ.get("ROSIN_DB_PATH", ":memory:"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items, args.batch_size), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        server, store = create_http_server(args.host, args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            store.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

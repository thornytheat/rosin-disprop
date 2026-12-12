"""Integration tests for CLI commands, direct HTTP router dispatch, and real-port smoke."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from rosin_disprop.cli import main as cli_main
from rosin_disprop.http_api import RosinApiRouter, create_http_server
from rosin_disprop.rosin_verify.service import RosinVerifyService, generate_sample_charges
from rosin_disprop.vat_checkpoint.contracts import RuleVersionSpec
from rosin_disprop.vat_checkpoint.service import VatCheckpointService


def _records_payload(count: int = 6) -> list[dict[str, object]]:
    recs = generate_sample_charges(count, seed=7102)
    return [
        {
            "batch_ticket": r.batch_ticket,
            "vat_code": r.vat_code,
            "assay_ts": r.assay_ts,
            "acid_number": r.acid_number,
            "softening_c": r.softening_c,
            "pd_carbon_pct": r.pd_carbon_pct,
            "abietic_ratio": r.abietic_ratio,
            "stirrer_rpm": r.stirrer_rpm,
            "dehydro_yield": r.dehydro_yield,
            "sample_weight": r.sample_weight,
        }
        for r in recs
    ]


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_structured_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["active_rule_version"], "rule-v1")
        self.assertTrue(payload["reconcile_ok"])
        self.assertGreaterEqual(payload["quarantined_count"], 1)

    def test_cli_bench_outputs_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "300", "--batch-size", "32"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["items"], 300)
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)
        self.assertIn("tracemalloc_peak_kb", payload)

    def test_cli_fault_replay_confirms_five_mode_and_rollback_isolation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_modes_aligned"])
        self.assertTrue(payload["version_isolation_passed"])
        self.assertLessEqual(payload["max_grad_drift"], 1e-12)

    def test_direct_http_router_submit_checkpoints_rollback_reconcile(self) -> None:
        store = VatCheckpointService(":memory:")
        try:
            verifier = RosinVerifyService(store)
            router = RosinApiRouter(verifier)

            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertIn("POST /api/vats/submit", routes["routes"])

            body = json.dumps(
                {
                    "idempotency_key": "http-batch-001",
                    "records": _records_payload(6),
                    "micro_batch_size": 3,
                }
            ).encode("utf-8")
            code, sub = router.dispatch("POST", "/api/vats/submit", body)
            self.assertEqual(code, 200)
            self.assertEqual(sub["checkpoint_revision"], 1)

            code, ckpt = router.dispatch("GET", "/api/vats/checkpoints")
            self.assertEqual(code, 200)
            self.assertEqual(ckpt["checkpoint"]["revision"], 1)

            store.register_rule(RuleVersionSpec(version_id="rule-v2", acid_scale_factor=1.2))
            rb_body = json.dumps({"target_version": "rule-v1"}).encode("utf-8")
            code, rb = router.dispatch("POST", "/api/vats/rules/rollback", rb_body)
            self.assertEqual(code, 200)
            self.assertEqual(rb["rolled_back_to"], "rule-v1")

            code, rec = router.dispatch("GET", "/api/vats/reconcile")
            self.assertEqual(code, 200)
            self.assertTrue(rec["balanced"])
        finally:
            store.close()

    def test_direct_http_router_rejects_bad_requests_and_stale_rule(self) -> None:
        store = VatCheckpointService(":memory:")
        try:
            router = RosinApiRouter(RosinVerifyService(store))
            code, _ = router.dispatch("POST", "/api/vats/submit", b"{}")
            self.assertEqual(code, 400)

            store.register_rule(RuleVersionSpec(version_id="rule-v2"))
            store.rollback_rule("rule-v1")
            stale_body = json.dumps(
                {
                    "idempotency_key": "http-stale-v2",
                    "rule_version": "rule-v2",
                    "records": _records_payload(2),
                }
            ).encode("utf-8")
            code, err = router.dispatch("POST", "/api/vats/submit", stale_body)
            self.assertEqual(code, 409)
            self.assertIn("rolled_back", err["error"])

            code, _ = router.dispatch("GET", "/unknown/path")
            self.assertEqual(code, 404)
        finally:
            store.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        server, store = create_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req_data = json.dumps(
                {
                    "idempotency_key": "live-smoke-001",
                    "records": _records_payload(4),
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/vats/submit",
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(res["checkpoint_revision"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            store.close()


if __name__ == "__main__":
    unittest.main()

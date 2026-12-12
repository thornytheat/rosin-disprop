"""Pure stdlib ThreadingHTTPServer API and dispatch router for rosin_disprop."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from rosin_disprop.kettle_feed.contracts import VatChargeRecord
from rosin_disprop.rosin_verify.service import RosinVerifyService
from rosin_disprop.vat_checkpoint.contracts import (
    OptimisticLockError,
    RuleVersionError,
    RuleVersionSpec,
)
from rosin_disprop.vat_checkpoint.service import VatCheckpointService

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "POST /api/vats/submit",
    "GET /api/vats/checkpoints",
    "POST /api/vats/rules/rollback",
    "GET /api/vats/reconcile",
)


class RosinApiRouter:
    """Stateless HTTP route dispatcher backed by a persistent RosinVerifyService."""

    def __init__(self, verifier: RosinVerifyService) -> None:
        self._verifier = verifier

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            rule = self._verifier.store.get_active_rule()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "rosin_disprop",
                "active_rule_version": rule.version_id,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/vats/checkpoints":
            ckpt = self._verifier.store.load_checkpoint()
            active_rule = self._verifier.store.get_active_rule()
            return HTTPStatus.OK, {
                "checkpoint": ckpt.to_dict(),
                "active_rule": active_rule.to_dict(),
                "commit_count": len(self._verifier.store.list_commits()),
                "quarantine_count": len(self._verifier.store.list_quarantines()),
                "retraction_count": len(self._verifier.store.list_retractions()),
            }

        if verb == "GET" and path == "/api/vats/reconcile":
            report = self._verifier.reconcile_ledger()
            return HTTPStatus.OK, report.to_dict()

        if verb == "POST" and path == "/api/vats/submit":
            return self._handle_submit(body or b"{}")

        if verb == "POST" and path == "/api/vats/rules/rollback":
            return self._handle_rollback(body or b"{}")

        return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}

    def _parse_json(self, body: bytes) -> dict[str, Any]:
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object")
        return payload

    def _handle_submit(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body)
            idem_key = str(payload.get("idempotency_key", "")).strip()
            if not idem_key:
                return HTTPStatus.BAD_REQUEST, {"error": "idempotency_key is required"}
            raw_records = payload.get("records")
            if not isinstance(raw_records, list) or not raw_records:
                return HTTPStatus.BAD_REQUEST, {"error": "records must be a non-empty list"}
            records = [VatChargeRecord.from_dict(item) for item in raw_records]
            rule_ver = payload.get("rule_version")
            mb_size = int(payload.get("micro_batch_size", 4))
            report = self._verifier.submit_batch(
                records,
                idempotency_key=idem_key,
                rule_version=str(rule_ver) if rule_ver is not None else None,
                micro_batch_size=mb_size,
            )
            return HTTPStatus.OK, report.to_dict()
        except (RuleVersionError, OptimisticLockError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    def _handle_rollback(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body)
            target = str(payload.get("target_version", "")).strip()
            if not target:
                return HTTPStatus.BAD_REQUEST, {"error": "target_version is required"}
            if "register_new" in payload and isinstance(payload["register_new"], dict):
                spec_data = payload["register_new"]
                self._verifier.store.register_rule(
                    RuleVersionSpec(
                        version_id=str(spec_data["version_id"]),
                        acid_scale_factor=float(spec_data.get("acid_scale_factor", 1.0)),
                        catalyst_floor=float(spec_data.get("catalyst_floor", 1e-5)),
                        max_grad_norm=float(spec_data.get("max_grad_norm", 2.0)),
                        yield_deviation_limit=float(spec_data.get("yield_deviation_limit", 0.18)),
                    ),
                    activate=False,
                )
            restored = self._verifier.store.rollback_rule(target)
            return HTTPStatus.OK, {
                "rolled_back_to": restored.version_id,
                "active_rule": restored.to_dict(),
            }
        except RuleVersionError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


def create_http_server(
    host: str,
    port: int,
    *,
    db_path: str = ":memory:",
    verifier: RosinVerifyService | None = None,
) -> tuple[ThreadingHTTPServer, VatCheckpointService]:
    """Instantiate a ThreadingHTTPServer bound to the given host and port."""
    if verifier is None:
        store = VatCheckpointService(db_path=db_path)
        verifier = RosinVerifyService(store)
    else:
        store = verifier.store
    router = RosinApiRouter(verifier)

    class RosinRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), RosinRequestHandler)
    return server, store

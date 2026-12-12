"""End-to-end verification, 5-mode equivalence replay, reconciliation, and bench service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from rosin_disprop.acid_arbiter.contracts import DeviationPolicy
from rosin_disprop.acid_arbiter.service import AcidArbiterService
from rosin_disprop.agitator_sum.service import AgitatorSumService
from rosin_disprop.catalyst_step.contracts import StepScheduleConfig
from rosin_disprop.catalyst_step.service import CatalystStepService
from rosin_disprop.kettle_feed.contracts import VatChargeRecord, WindowPolicy
from rosin_disprop.kettle_feed.service import KettleFeedService
from rosin_disprop.resin_scale.service import ResinScaleService
from rosin_disprop.vat_checkpoint.contracts import RuleVersionError, RuleVersionSpec
from rosin_disprop.vat_checkpoint.service import VatCheckpointService

from .contracts import (
    BenchReport,
    EquivalenceModeResult,
    FiveModeReplayReport,
    PipelineSubmissionReport,
    ReconcileReport,
    VersionRollbackReport,
)


def generate_sample_charges(
    count: int, *, seed: int = 1702, base_ts: int = 1_760_000_000,
    include_fault_and_outlier: bool = False,
) -> list[VatChargeRecord]:
    """Generate deterministic rosin disproportionation vat charge records."""
    rng = random.Random(seed)
    vats = ("VAT-A1", "VAT-A2", "VAT-B1", "VAT-B2")
    records: list[VatChargeRecord] = []
    for idx in range(count):
        acid = 162.0 + rng.uniform(-5.5, 6.5)
        soft = 76.0 + rng.uniform(-3.2, 4.0)
        pd_pct = 0.065 + rng.uniform(-0.02, 0.03)
        abietic = 0.34 + rng.uniform(-0.09, 0.11)
        rpm = 155.0 + rng.uniform(-30.0, 35.0)
        base_yield = (
            0.54 + 0.008 * (acid - 166.0) / 5.5 + 0.025 * (pd_pct - 0.065) / 0.02
            - 0.015 * (abietic - 0.34) / 0.1 + rng.uniform(-0.015, 0.015)
        )
        records.append(
            VatChargeRecord(
                batch_ticket=f"VT-{seed}-{idx:05d}",
                vat_code=vats[idx % len(vats)],
                assay_ts=base_ts + idx * 60,
                acid_number=round(acid, 4),
                softening_c=round(soft, 4),
                pd_carbon_pct=round(pd_pct, 5),
                abietic_ratio=round(abietic, 5),
                stirrer_rpm=round(rpm, 2),
                dehydro_yield=round(max(0.25, min(0.85, base_yield)), 5),
                sample_weight=round(rng.uniform(0.75, 2.25), 3),
            )
        )
    if include_fault_and_outlier and count >= 6:
        r0 = records[1]
        records[1] = VatChargeRecord(
            r0.batch_ticket, r0.vat_code, r0.assay_ts, -999.0, r0.softening_c,
            r0.pd_carbon_pct, r0.abietic_ratio, r0.stirrer_rpm, r0.dehydro_yield, r0.sample_weight,
        )
        records.append(
            VatChargeRecord(
                f"VT-{seed}-OUTLIER", "VAT-Z9", base_ts + count * 60,
                174.0, 83.0, 0.09, 0.45, 210.0, 0.05, 1.5,
            )
        )
    return records


class RosinVerifyService:
    """Orchestrates full vat submission, 5-mode equivalence replay, and O(N) benchmarks."""

    def __init__(
        self, checkpoint_store: VatCheckpointService, *,
        schedule: StepScheduleConfig | None = None,
        policy: DeviationPolicy | None = None,
    ) -> None:
        self.store = checkpoint_store
        self.feed = KettleFeedService()
        self.scaler = ResinScaleService()
        self.reducer = AgitatorSumService()
        self.stepper = CatalystStepService(self.reducer, self.store, schedule=schedule)
        self.arbiter = AcidArbiterService(self.stepper, self.store, policy=policy)

    def submit_batch(
        self, records: Sequence[VatChargeRecord], *, idempotency_key: str,
        rule_version: str | None = None, micro_batch_size: int = 4,
        window: WindowPolicy | None = None, group_by_vat: bool = True,
        extra_padding_per_shard: int = 1,
    ) -> PipelineSubmissionReport:
        active_rule = (
            self.store.assert_rule_active(rule_version)
            if rule_version is not None
            else self.store.get_active_rule()
        )
        ckpt = self.store.load_checkpoint()
        shards = self.feed.shard_batches(
            records, shard_count=4, micro_batch_size=micro_batch_size, window=window,
            pad_to_multiple=True, extra_padding_per_shard=extra_padding_per_shard,
            group_by_vat=group_by_vat,
        )
        dropped = shards[0].dropped_out_of_window if shards else 0
        shard_reductions = []
        fault_hits = 0
        for shard in shards:
            scaled_reports = self.scaler.scale_many(shard.micro_batches, rule=active_rule)
            fault_hits += sum(r.fault_sensor_hits for r in scaled_reports)
            merged = self.reducer.reduce_and_merge(
                scaled_reports, ckpt.weights, merged_shard_id=shard.shard_id
            )
            shard_reductions.append(merged.merged_reduction)
        verdict = self.arbiter.arbitrate_and_commit(shard_reductions, idempotency_key=idempotency_key)
        step = verdict.step_result
        latest = self.store.load_checkpoint()
        return PipelineSubmissionReport(
            idempotency_key=idempotency_key, rule_version=active_rule.version_id,
            checkpoint_revision=latest.revision, active_count=step.active_count if step else 0,
            dropped_out_of_window=dropped, fault_sensor_hits=fault_hits,
            quarantined_count=len(verdict.quarantined_notices),
            max_yield_deviation=verdict.max_yield_deviation,
            canonical_digest=step.canonical_digest if step else "empty",
            was_duplicate=step.was_duplicate if step else False,
            updated_weights=latest.weights,
        )

    def replay_five_modes(
        self, records: Sequence[VatChargeRecord] | None = None, *, micro_batch_size: int = 5,
    ) -> FiveModeReplayReport:
        dataset = list(records) if records is not None else generate_sample_charges(23, seed=1702)
        rule = self.store.get_active_rule()
        ckpt = self.store.load_checkpoint()

        def run_mode(name: str, mbs: tuple) -> EquivalenceModeResult:
            scaled = self.scaler.scale_many(mbs, rule=rule)
            partials = [self.reducer.reduce_scaled_batch(rep, ckpt.weights) for rep in scaled]
            preview = self.stepper.preview_step(ckpt.weights, partials, step_index=ckpt.step_index, rule=rule)
            return EquivalenceModeResult(
                name, preview.active_count, preview.total_active_weight,
                preview.canonical_digest, preview.mean_gradient, preview.updated_weights,
            )

        single_mbs, _ = self.feed.frame_single_items(dataset)
        micro_mbs, _ = self.feed.frame_batches(dataset, micro_batch_size=micro_batch_size)
        full_mbs, _ = self.feed.frame_batches(dataset, micro_batch_size=max(1, len(dataset)))
        shuffled = list(dataset)
        random.Random(9091).shuffle(shuffled)
        shuf_mbs, _ = self.feed.frame_batches(shuffled, micro_batch_size=4)
        shards = self.feed.shard_batches(
            shuffled, shard_count=4, micro_batch_size=3, pad_to_multiple=True, extra_padding_per_shard=2
        )
        sharded_mbs = tuple(mb for shard in shards for mb in shard.micro_batches)
        modes = (
            run_mode("single_item", single_mbs),
            run_mode("micro_batch", micro_mbs),
            run_mode("full_batch", full_mbs),
            run_mode("shuffled", shuf_mbs),
            run_mode("sharded_padded", sharded_mbs),
        )
        ref = modes[0]
        max_grad = max(abs(a - b) for m in modes[1:] for a, b in zip(ref.mean_gradient, m.mean_gradient))
        max_wt = max(abs(a - b) for m in modes[1:] for a, b in zip(ref.updated_weights, m.updated_weights))
        digest_ok = all(m.canonical_digest == ref.canonical_digest for m in modes[1:])
        return FiveModeReplayReport(
            digest_ok and max_grad <= 1e-12 and max_wt <= 1e-12, max_grad, max_wt, digest_ok, modes
        )

    def replay_version_rollback(self) -> VersionRollbackReport:
        iso_store = VatCheckpointService(":memory:")
        try:
            iso = RosinVerifyService(iso_store)
            iso.submit_batch(generate_sample_charges(8, seed=3101), idempotency_key="iso-v1-001", rule_version="rule-v1")
            v2_spec = RuleVersionSpec("rule-v2", acid_scale_factor=1.25, catalyst_floor=1e-4, max_grad_norm=1.5, yield_deviation_limit=0.16)
            iso_store.register_rule(v2_spec, activate=True)
            stale_mbs, _ = iso.feed.frame_batches(generate_sample_charges(6, seed=3102), micro_batch_size=3)
            stale_reds = [
                iso.reducer.reduce_scaled_batch(rep, iso_store.load_checkpoint().weights)
                for rep in iso.scaler.scale_many(stale_mbs, rule=v2_spec)
            ]
            iso_store.rollback_rule("rule-v1")
            rev_before = iso_store.load_checkpoint().revision
            rejected, err_msg = False, ""
            try:
                iso.arbiter.arbitrate_and_commit(stale_reds, idempotency_key="stale-v2-dirty")
            except RuleVersionError as exc:
                rejected, err_msg = True, str(exc)
            return VersionRollbackReport(
                iso_store.get_active_rule().version_id,
                rejected,
                rev_before == iso_store.load_checkpoint().revision,
                err_msg,
            )
        finally:
            iso_store.close()

    def reconcile_ledger(self, checkpoint_id: str = "primary") -> ReconcileReport:
        ckpt = self.store.load_checkpoint(checkpoint_id)
        commits = self.store.list_commits()
        retractions = self.store.list_retractions()
        quarantines = self.store.list_quarantines()
        net = max(0.0, sum(c.active_weight for c in commits) - sum(r.delta_weight for r in retractions))
        diff = abs(ckpt.total_active_weight - net)
        return ReconcileReport(
            diff <= 1e-9, ckpt.total_active_weight, net, diff,
            len(commits), len(retractions), len(quarantines),
        )

    def run_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchReport:
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        rule = self.store.get_active_rule()
        weights = self.store.load_checkpoint().weights

        def run_pass(n_items: int) -> tuple[float, list[float]]:
            records = generate_sample_charges(n_items, seed=4200 + n_items)
            mbs, _ = self.feed.frame_batches(records, micro_batch_size=batch_size, pad_to_multiple=True)
            latencies: list[float] = []
            t0 = time.perf_counter()
            partials = []
            for mb in mbs:
                b0 = time.perf_counter()
                partials.append(self.reducer.reduce_scaled_batch(self.scaler.scale_micro_batch(mb, rule=rule), weights))
                latencies.append((time.perf_counter() - b0) * 1000.0)
            self.stepper.preview_step(weights, partials, step_index=0, rule=rule)
            return (time.perf_counter() - t0) * 1000.0, latencies

        half_n = max(batch_size, items // 2)
        half_ms, _ = run_pass(half_n)
        full_ms, batch_latencies = run_pass(items)

        tracemalloc.start()
        try:
            run_pass(items)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(batch_latencies)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
        throughput = items / max(full_ms / 1000.0, 1e-6)
        linear_ratio = (full_ms / max(half_ms, 1e-3)) / max(items / max(half_n, 1), 1e-6)
        return BenchReport(
            items, batch_size, full_ms, throughput, p95_ms, peak_bytes / 1024.0, linear_ratio
        )

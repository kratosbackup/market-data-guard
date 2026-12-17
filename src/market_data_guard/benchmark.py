from __future__ import annotations

from dataclasses import dataclass
import time

from .causal import build_causal_features
from .reconcile import generate_synthetic_otc_scenario, reconcile_otc_desk
from .synthetic import generate_synthetic_bars
from .validator import validate_bars


@dataclass(frozen=True)
class BenchmarkMetric:
    stage: str
    items: int
    elapsed_ms: float
    throughput_per_sec: float
    us_per_item: float

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "items": self.items,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "throughput_per_sec": round(self.throughput_per_sec, 1),
            "us_per_item": round(self.us_per_item, 3),
        }


def run_benchmark(*, num_bars: int = 20_000, num_otc_fills: int = 5_000, seed: int = 7) -> list[BenchmarkMetric]:
    """Run deterministic pure-stdlib throughput & latency benchmarks across core pipeline stages."""
    bars = generate_synthetic_bars("crypto_24x7", num_bars=num_bars, seed=seed, inject_faults=False)
    as_of, quotes, fills, settlements = generate_synthetic_otc_scenario(
        num_fills=num_otc_fills, seed=seed, inject_faults=False
    )

    metrics: list[BenchmarkMetric] = []

    t0 = time.perf_counter_ns()
    rep = validate_bars(bars, "crypto_24x7", bar_seconds=60)
    t1 = time.perf_counter_ns()
    assert rep.ok
    el_ms = (t1 - t0) / 1_000_000.0
    metrics.append(
        BenchmarkMetric(
            stage="validate_bars (crypto_24x7)",
            items=num_bars,
            elapsed_ms=el_ms,
            throughput_per_sec=num_bars / (el_ms / 1000.0),
            us_per_item=(el_ms * 1000.0) / num_bars,
        )
    )

    t0 = time.perf_counter_ns()
    rows = build_causal_features(bars, "crypto_24x7", window=20, forward_horizon=5)
    t1 = time.perf_counter_ns()
    assert len(rows) == num_bars
    el_ms = (t1 - t0) / 1_000_000.0
    metrics.append(
        BenchmarkMetric(
            stage="build_causal_features (w=20, h=5)",
            items=num_bars,
            elapsed_ms=el_ms,
            throughput_per_sec=num_bars / (el_ms / 1000.0),
            us_per_item=(el_ms * 1000.0) / num_bars,
        )
    )

    t0 = time.perf_counter_ns()
    otc_rep = reconcile_otc_desk(quotes, fills, settlements, as_of=as_of)
    t1 = time.perf_counter_ns()
    assert otc_rep.ok
    el_ms = (t1 - t0) / 1_000_000.0
    metrics.append(
        BenchmarkMetric(
            stage="reconcile_otc_desk (T+0 blotter+ledger)",
            items=num_otc_fills,
            elapsed_ms=el_ms,
            throughput_per_sec=num_otc_fills / (el_ms / 1000.0),
            us_per_item=(el_ms * 1000.0) / num_otc_fills,
        )
    )

    return metrics

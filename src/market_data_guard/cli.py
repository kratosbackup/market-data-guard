from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from .benchmark import run_benchmark
from .causal import audit_causal_invariance, build_causal_features
from .models import Bar
from .reconcile import generate_synthetic_otc_scenario, reconcile_otc_desk
from .sessions import VENUES
from .synthetic import generate_synthetic_bars
from .validator import validate_bars


class CsvLoadError(ValueError):
    """Sanitized CSV parsing error carrying line/field diagnostics without raw path leaks."""

    def __init__(self, code: str, message: str, *, line: int | None = None, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.line = line
        self.field = field

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": False,
            "error": {
                "code": self.code,
                "line": self.line,
                "field": self.field,
                "message": self.message,
            },
        }


def load_bars_from_csv(path: Path, *, default_symbol: str = "CSV") -> list[Bar]:
    """Load OHLCV bars from a CSV file with ISO-8601 timezone-aware timestamps."""
    bars: list[Bar] = []
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise CsvLoadError("FILE_UNREADABLE", f"Cannot open input CSV: {exc.strerror or 'I/O error'}.") from None

    with handle:
        reader = csv.DictReader(handle)
        required = ("timestamp", "open", "high", "low", "close", "volume")
        if reader.fieldnames is None or not set(required).issubset(set(reader.fieldnames)):
            missing = sorted(set(required) - set(reader.fieldnames or []))
            raise CsvLoadError(
                "MISSING_COLUMNS",
                f"CSV missing required column(s): {', '.join(missing)}.",
                line=1,
            )

        for line_no, row in enumerate(reader, start=2):
            raw_ts = row.get("timestamp")
            if raw_ts is None or not raw_ts.strip():
                raise CsvLoadError(
                    "INVALID_TIMESTAMP",
                    "Missing timestamp value.",
                    line=line_no,
                    field="timestamp",
                )
            ts_text = raw_ts.strip()
            if ts_text.endswith("Z"):
                ts_text = ts_text[:-1] + "+00:00"
            try:
                ts = datetime.fromisoformat(ts_text)
            except ValueError:
                raise CsvLoadError(
                    "INVALID_TIMESTAMP",
                    "Malformed ISO-8601 timestamp.",
                    line=line_no,
                    field="timestamp",
                ) from None

            nums: dict[str, float] = {}
            for col in ("open", "high", "low", "close", "volume"):
                raw_val = row.get(col)
                if raw_val is None or not raw_val.strip():
                    raise CsvLoadError(
                        "MISSING_VALUE",
                        f"Missing numeric value for {col!r}.",
                        line=line_no,
                        field=col,
                    )
                try:
                    nums[col] = float(raw_val)
                except ValueError:
                    raise CsvLoadError(
                        "INVALID_NUMBER",
                        f"Non-numeric value in field {col!r}.",
                        line=line_no,
                        field=col,
                    ) from None

            bars.append(
                Bar(
                    timestamp=ts,
                    open=nums["open"],
                    high=nums["high"],
                    low=nums["low"],
                    close=nums["close"],
                    volume=nums["volume"],
                    symbol=(row.get("symbol") or default_symbol).strip(),
                )
            )
    return bars


def _run_demo(venue: str, window: int, horizon: int, as_json: bool) -> int:
    clean_bars = generate_synthetic_bars(venue, num_bars=90, seed=7, inject_faults=False)
    faulty_bars = generate_synthetic_bars(venue, num_bars=90, seed=7, inject_faults=True)

    clean_report = validate_bars(clean_bars, venue)
    faulty_report = validate_bars(faulty_bars, venue)
    features = build_causal_features(clean_bars, venue, window=window, forward_horizon=horizon)

    # Verify our built-in rolling_zscore passes future-perturbation & prefix-truncation checks
    causal_check = audit_causal_invariance(
        clean_bars,
        lambda seq: [r.rolling_zscore for r in build_causal_features(seq, venue, window=window, forward_horizon=horizon)],
    )

    # Demonstrate catching a classic leaky feature (global mean normalization)
    def leaky_global_zscore(seq):
        closes = [b.close for b in seq]
        mean = sum(closes) / len(closes)
        return [c - mean for c in closes]

    leak_catch = audit_causal_invariance(clean_bars, leaky_global_zscore)

    payload = {
        "venue": venue,
        "clean_stream": clean_report.to_dict(),
        "fault_injected_stream": faulty_report.to_dict(),
        "causal_feature_summary": {
            "rows": len(features),
            "segments": len({r.segment_id for r in features}),
            "non_null_zscores": sum(1 for r in features if r.rolling_zscore is not None),
            "non_null_forward_returns": sum(1 for r in features if r.forward_return is not None),
        },
        "causal_invariance_audit": {
            "built_in_rolling_zscore_passed": causal_check.passed,
            "checked_cutoffs": causal_check.checked_cutoffs,
            "detail": causal_check.detail,
        },
        "lookahead_trap_detection": {
            "leaky_global_mean_caught": not leak_catch.passed,
            "checked_cutoffs": leak_catch.checked_cutoffs,
            "detail": leak_catch.detail,
        },
    }

    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== market-data-guard demo ({venue}) ===")
        print(
            f"[clean]  bars={clean_report.total_bars} valid={clean_report.valid_bars} "
            f"segments={clean_report.segment_count} ok={clean_report.ok}"
        )
        print(
            f"[faulty] bars={faulty_report.total_bars} valid={faulty_report.valid_bars} "
            f"segments={faulty_report.segment_count} ok={faulty_report.ok} "
            f"issues={faulty_report.counts_by_code()}"
        )
        print(
            f"[causal] rows={len(features)} segments={payload['causal_feature_summary']['segments']} "
            f"zscores={payload['causal_feature_summary']['non_null_zscores']} "
            f"fwd_labels={payload['causal_feature_summary']['non_null_forward_returns']}"
        )
        print(f"[audit]  built-in rolling z-score causal={causal_check.passed} ({causal_check.detail})")
        print(f"[trap]   leaky global mean caught={not leak_catch.passed} ({leak_catch.detail})")
    return 0


def _run_check(csv_path: Path, venue: str, bar_seconds: int, as_json: bool) -> int:
    try:
        bars = load_bars_from_csv(csv_path)
    except CsvLoadError as err:
        if as_json:
            print(json.dumps(err.to_dict(), indent=2))
        else:
            loc = f" line={err.line}" if err.line is not None else ""
            fld = f" field={err.field}" if err.field is not None else ""
            print(f"[ERROR] {err.code}{loc}{fld}: {err.message}", file=sys.stderr)
        return 2

    report = validate_bars(bars, venue, bar_seconds=bar_seconds)
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"venue={report.venue} bars={report.total_bars} valid={report.valid_bars} "
            f"segments={report.segment_count} ok={report.ok}"
        )
        for item in report.issues:
            print(f"  [{item.severity.upper()}] #{item.index} {item.timestamp} {item.code}: {item.message}")
    return 0 if report.ok else 1


def _run_otc_demo(num_fills: int, as_json: bool) -> int:
    as_of_c, q_c, f_c, s_c = generate_synthetic_otc_scenario(num_fills=num_fills, seed=11, inject_faults=False)
    as_of_f, q_f, f_f, s_f = generate_synthetic_otc_scenario(num_fills=num_fills, seed=11, inject_faults=True)
    clean_rep = reconcile_otc_desk(q_c, f_c, s_c, as_of=as_of_c)
    fault_rep = reconcile_otc_desk(q_f, f_f, s_f, as_of=as_of_f)
    payload = {
        "clean_otc_desk": clean_rep.to_dict(),
        "fault_injected_otc_desk": fault_rep.to_dict(),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print("=== market-data-guard OTC & Multi-Venue Reconciliation Demo ===")
        print(
            f"[clean]  quotes={clean_rep.quotes_checked} fills={clean_rep.fills_checked} "
            f"settlements={clean_rep.settlements_checked} ok={clean_rep.ok}"
        )
        print(
            f"[faulty] quotes={fault_rep.quotes_checked} fills={fault_rep.fills_checked} "
            f"settlements={fault_rep.settlements_checked} ok={fault_rep.ok} "
            f"issues={fault_rep.counts_by_code()}"
        )
        for item in fault_rep.issues:
            print(f"  [{item.severity.upper()}] {item.code} ({item.reference}): {item.message}")
    return 0


def _run_bench(num_bars: int, num_fills: int, as_json: bool) -> int:
    metrics = run_benchmark(num_bars=num_bars, num_otc_fills=num_fills)
    if as_json:
        print(json.dumps({"benchmarks": [m.to_dict() for m in metrics]}, indent=2))
    else:
        print(f"=== market-data-guard pure-stdlib benchmark (bars={num_bars:,}, otc_fills={num_fills:,}) ===")
        for m in metrics:
            print(
                f"  {m.stage:<40} | {m.elapsed_ms:7.2f} ms | "
                f"{m.throughput_per_sec:10,.0f} items/s | {m.us_per_item:6.2f} us/item"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mdg",
        description="Exchange-session alignment, OHLCV integrity validation, look-ahead prevention, and OTC reconciliation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run an offline deterministic multi-venue validation & causality demo.")
    demo_p.add_argument("--venue", choices=sorted(VENUES), default="hk_equity")
    demo_p.add_argument("--window", type=int, default=5)
    demo_p.add_argument("--horizon", type=int, default=3)
    demo_p.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    otc_p = sub.add_parser("otc-demo", help="Run an offline multi-venue crypto quote & OTC settlement reconciliation demo.")
    otc_p.add_argument("--fills", type=int, default=12)
    otc_p.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    bench_p = sub.add_parser("bench", help="Run deterministic throughput & latency benchmarks.")
    bench_p.add_argument("--bars", type=int, default=20_000)
    bench_p.add_argument("--fills", type=int, default=5_000)
    bench_p.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    chk_p = sub.add_parser("check", help="Validate an OHLCV CSV file against venue session & integrity rules.")
    chk_p.add_argument("csv_path", type=Path)
    chk_p.add_argument("--venue", choices=sorted(VENUES), default="hk_equity")
    chk_p.add_argument("--bar-seconds", type=int, default=60)
    chk_p.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _run_demo(args.venue, args.window, args.horizon, args.json)
    if args.command == "otc-demo":
        return _run_otc_demo(args.fills, args.json)
    if args.command == "bench":
        return _run_bench(args.bars, args.fills, args.json)
    if args.command == "check":
        return _run_check(args.csv_path, args.venue, args.bar_seconds, args.json)
    return 2


if __name__ == "__main__":
    sys.exit(main())

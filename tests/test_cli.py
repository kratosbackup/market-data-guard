import json
from pathlib import Path

from market_data_guard.cli import main


def test_cli_demo_json_hk_equity(capsys):
    rc = main(["demo", "--venue", "hk_equity", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["venue"] == "hk_equity"
    assert payload["clean_stream"]["ok"] is True
    assert payload["clean_stream"]["segment_count"] == 2
    assert payload["fault_injected_stream"]["ok"] is False
    assert payload["causal_invariance_audit"]["built_in_rolling_zscore_passed"] is True
    assert payload["lookahead_trap_detection"]["leaky_global_mean_caught"] is True
    assert payload["lookahead_trap_detection"]["checked_cutoffs"] == 1


def test_cli_demo_human_output(capsys):
    rc = main(["demo", "--venue", "us_equity"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "market-data-guard demo (us_equity)" in out
    assert "built-in rolling z-score causal=True" in out
    assert "leaky global mean caught=True" in out


def test_cli_check_csv_clean_corrupted_empty_and_malformed(tmp_path: Path, capsys):
    clean_csv = tmp_path / "clean.csv"
    clean_csv.write_text(
        "timestamp,open,high,low,close,volume,symbol\n"
        "2026-06-01T09:30:00+08:00,100.0,101.0,99.5,100.5,1200,0700.HK\n"
        "2026-06-01T09:31:00+08:00,100.5,101.2,100.0,101.0,1500,0700.HK\n",
        encoding="utf-8",
    )
    assert main(["check", str(clean_csv), "--venue", "hk_equity", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True
    assert data["segment_count"] == 1

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-06-01T09:30:00+08:00,100.0,99.0,99.5,100.5,1200\n",
        encoding="utf-8",
    )
    assert main(["check", str(bad_csv), "--venue", "hk_equity", "--json"]) == 1
    bad_data = json.loads(capsys.readouterr().out)
    assert bad_data["ok"] is False
    assert bad_data["counts_by_code"]["OHLC_ENVELOPE_VIOLATION"] == 1

    # Header-only empty CSV must fail with EMPTY_INPUT
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")
    assert main(["check", str(empty_csv), "--venue", "hk_equity", "--json"]) == 1
    empty_data = json.loads(capsys.readouterr().out)
    assert empty_data["ok"] is False
    assert empty_data["counts_by_code"]["EMPTY_INPUT"] == 1

    # Malformed numeric row returns sanitized JSON error (no traceback / local path)
    malformed_csv = tmp_path / "malformed.csv"
    malformed_csv.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-06-01T09:30:00+08:00,100.0,NOT_A_NUM,99.5,100.5,1200\n",
        encoding="utf-8",
    )
    assert main(["check", str(malformed_csv), "--venue", "hk_equity", "--json"]) == 2
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    mal_data = json.loads(out)
    assert mal_data["ok"] is False
    assert mal_data["error"]["code"] == "INVALID_NUMBER"
    assert mal_data["error"]["line"] == 2
    assert mal_data["error"]["field"] == "high"

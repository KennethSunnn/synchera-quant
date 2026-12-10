# -*- coding: utf-8 -*-
"""
Zero-dependency SHA-256 hash-chain ledger for tamper-evident forward quant tracking.

Each JSONL line binds:
    hash = SHA-256(prev_hash + canonical_json(body))

Any post-hoc modification, deletion, or reordering of historical trading days
immediately breaks the downstream chain and reports the exact offending line.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

GENESIS_HASH = "GENESIS"


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    count: int
    first_date: str
    last_date: str
    tip_hash: str
    max_drawdown: float
    error_line: Optional[int] = None
    error_reason: str = ""


def compute_record_hash(prev_hash: str, body: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest binding prev_hash and sorted JSON body."""
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = f"{prev_hash}{canonical}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _calc_max_drawdown(navs: List[float]) -> float:
    peak = 0.0
    mdd = 0.0
    for val in navs:
        if val > peak:
            peak = val
        if peak > 0:
            dd = (peak - val) / peak
            if dd > mdd:
                mdd = dd
    return round(mdd, 6)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read non-empty JSONL lines from a ledger file."""
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {idx}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {idx}: record must be a JSON object")
        records.append(obj)
    return records


def verify_records(records: List[Dict[str, Any]]) -> VerificationResult:
    """Verify hash linkage, digest integrity, and strictly increasing dates."""
    if not records:
        return VerificationResult(
            ok=True,
            count=0,
            first_date="",
            last_date="",
            tip_hash=GENESIS_HASH,
            max_drawdown=0.0,
        )

    expected_prev = GENESIS_HASH
    prev_date = ""
    navs: List[float] = []

    for line_no, rec in enumerate(records, start=1):
        prev_h = rec.get("prev_hash")
        rec_h = rec.get("hash")
        body = rec.get("body")

        if not isinstance(body, dict):
            return VerificationResult(
                ok=False,
                count=line_no - 1,
                first_date=str(records[0].get("body", {}).get("date", "")),
                last_date=prev_date,
                tip_hash=expected_prev,
                max_drawdown=_calc_max_drawdown(navs),
                error_line=line_no,
                error_reason="missing or non-dict 'body'",
            )

        if prev_h != expected_prev:
            return VerificationResult(
                ok=False,
                count=line_no - 1,
                first_date=str(records[0].get("body", {}).get("date", "")),
                last_date=prev_date,
                tip_hash=expected_prev,
                max_drawdown=_calc_max_drawdown(navs),
                error_line=line_no,
                error_reason=f"broken chain link: expected prev_hash={expected_prev[:12]}..., got {str(prev_h)[:12]}...",
            )

        recomputed = compute_record_hash(expected_prev, body)
        if rec_h != recomputed:
            return VerificationResult(
                ok=False,
                count=line_no - 1,
                first_date=str(records[0].get("body", {}).get("date", "")),
                last_date=prev_date,
                tip_hash=expected_prev,
                max_drawdown=_calc_max_drawdown(navs),
                error_line=line_no,
                error_reason=f"digest mismatch (record tampered): expected {recomputed[:12]}..., got {str(rec_h)[:12]}...",
            )

        cur_date = str(body.get("date") or "").strip()
        if not cur_date:
            return VerificationResult(
                ok=False,
                count=line_no - 1,
                first_date=str(records[0].get("body", {}).get("date", "")),
                last_date=prev_date,
                tip_hash=expected_prev,
                max_drawdown=_calc_max_drawdown(navs),
                error_line=line_no,
                error_reason="missing 'body.date'",
            )
        if prev_date and cur_date <= prev_date:
            return VerificationResult(
                ok=False,
                count=line_no - 1,
                first_date=str(records[0].get("body", {}).get("date", "")),
                last_date=prev_date,
                tip_hash=expected_prev,
                max_drawdown=_calc_max_drawdown(navs),
                error_line=line_no,
                error_reason=f"non-monotonic date: {cur_date} <= {prev_date}",
            )

        nav_val = body.get("nav")
        if isinstance(nav_val, (int, float)) and nav_val > 0:
            navs.append(float(nav_val))

        prev_date = cur_date
        expected_prev = recomputed

    return VerificationResult(
        ok=True,
        count=len(records),
        first_date=str(records[0]["body"]["date"]),
        last_date=prev_date,
        tip_hash=expected_prev,
        max_drawdown=_calc_max_drawdown(navs),
    )


def verify_ledger(path: Path) -> VerificationResult:
    """Load and verify a JSONL forward ledger file on disk."""
    if not path.is_file():
        return VerificationResult(
            ok=False,
            count=0,
            first_date="",
            last_date="",
            tip_hash=GENESIS_HASH,
            max_drawdown=0.0,
            error_line=0,
            error_reason=f"ledger file not found: {path}",
        )
    try:
        records = load_jsonl(path)
    except ValueError as exc:
        return VerificationResult(
            ok=False,
            count=0,
            first_date="",
            last_date="",
            tip_hash=GENESIS_HASH,
            max_drawdown=0.0,
            error_line=0,
            error_reason=str(exc),
        )
    return verify_records(records)


def append_record(
    path: Path,
    *,
    date: str,
    nav: float,
    daily_return: float,
    regime: str = "neutral",
    note: str = "",
    recorded_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate existing chain and append one immutable forward record."""
    existing = load_jsonl(path) if path.is_file() else []
    check = verify_records(existing)
    if not check.ok:
        raise ValueError(f"Cannot append to corrupted ledger (line {check.error_line}: {check.error_reason})")
    if check.last_date and date <= check.last_date:
        raise ValueError(f"Date must be strictly newer than last_date ({date} <= {check.last_date})")

    body: Dict[str, Any] = {
        "date": date,
        "nav": round(float(nav), 6),
        "daily_return": round(float(daily_return), 6),
        "regime": str(regime).strip() or "neutral",
        "recorded_at_utc": recorded_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if note:
        body["note"] = str(note).strip()

    prev_hash = check.tip_hash
    digest = compute_record_hash(prev_hash, body)
    record = {"prev_hash": prev_hash, "body": body, "hash": digest}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return record


def _cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ledger_verifier.hash_chain",
        description="SynchEra zero-dependency SHA-256 forward ledger verifier.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="Verify integrity of a JSONL forward ledger.")
    p_verify.add_argument("ledger", type=Path, help="Path to JSONL ledger file.")

    p_append = sub.add_parser("append", help="Append a new daily record to a ledger.")
    p_append.add_argument("ledger", type=Path, help="Path to JSONL ledger file.")
    p_append.add_argument("--date", required=True, help="Trading date (YYYY-MM-DD).")
    p_append.add_argument("--nav", required=True, type=float, help="Normalized NAV (e.g. 1.0245).")
    p_append.add_argument("--daily-return", required=True, type=float, help="Daily return decimal (e.g. 0.0082).")
    p_append.add_argument("--regime", default="neutral", help="Market regime label (trend/rotation/defense/neutral).")
    p_append.add_argument("--note", default="", help="Optional public note.")

    p_demo = sub.add_parser("tamper-demo", help="Simulate a 0.01%% historical edit and verify detection.")
    p_demo.add_argument("ledger", type=Path, help="Path to a valid JSONL ledger file.")

    args = parser.parse_args(argv)

    if args.cmd == "verify":
        res = verify_ledger(args.ledger)
        if res.ok:
            print(
                f"[OK] Verified {res.count} records | {res.first_date} -> {res.last_date} "
                f"| mdd={res.max_drawdown * 100:.2f}% | tip={res.tip_hash[:16]}..."
            )
            return 0
        print(f"[FAIL] Verification failed at line {res.error_line}: {res.error_reason}", file=sys.stderr)
        return 1

    if args.cmd == "append":
        rec = append_record(
            args.ledger,
            date=args.date,
            nav=args.nav,
            daily_return=args.daily_return,
            regime=args.regime,
            note=args.note,
        )
        print(f"[APPENDED] {args.date} | nav={rec['body']['nav']} | hash={rec['hash'][:16]}...")
        return 0

    if args.cmd == "tamper-demo":
        records = load_jsonl(args.ledger)
        orig = verify_records(records)
        if not orig.ok or len(records) < 2:
            print("[ERR] Need a valid ledger with at least 2 records for tamper demo.", file=sys.stderr)
            return 2
        tampered = copy.deepcopy(records)
        target_idx = len(tampered) // 2
        old_ret = float(tampered[target_idx]["body"].get("daily_return", 0.0))
        tampered[target_idx]["body"]["daily_return"] = round(old_ret + 0.0001, 6)
        check = verify_records(tampered)
        print(
            f"[DEMO] Modified line {target_idx + 1} daily_return by +0.01% "
            f"({old_ret} -> {tampered[target_idx]['body']['daily_return']})"
        )
        print(f"[CAUGHT] ok={check.ok} | line={check.error_line} | reason={check.error_reason}")
        return 0 if not check.ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

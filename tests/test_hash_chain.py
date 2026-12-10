# -*- coding: utf-8 -*-
"""Unit tests for SynchEra zero-dependency SHA-256 forward ledger verifier."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from ledger_verifier.hash_chain import (
    append_record,
    load_jsonl,
    verify_ledger,
    verify_records,
)


class TestHashChainVerifier(unittest.TestCase):
    def test_sample_ledger_verifies_cleanly(self):
        sample = Path(__file__).resolve().parents[1] / "examples" / "sample_forward_ledger.jsonl"
        res = verify_ledger(sample)
        self.assertTrue(res.ok, res.error_reason)
        self.assertEqual(res.count, 5)
        self.assertEqual(res.first_date, "2026-12-02")
        self.assertEqual(res.last_date, "2026-12-08")
        self.assertGreaterEqual(res.max_drawdown, 0.0)

    def test_append_and_detect_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"
            append_record(p, date="2026-12-01", nav=1.0000, daily_return=0.0000, regime="neutral")
            append_record(p, date="2026-12-02", nav=1.0120, daily_return=0.0120, regime="trend")
            append_record(p, date="2026-12-03", nav=1.0050, daily_return=-0.0069, regime="rotation")

            ok_res = verify_ledger(p)
            self.assertTrue(ok_res.ok)
            self.assertEqual(ok_res.count, 3)

            records = load_jsonl(p)

            # 1. Silently editing a historical return must fail at that exact line
            mod = copy.deepcopy(records)
            mod[1]["body"]["daily_return"] = 0.0121
            r_mod = verify_records(mod)
            self.assertFalse(r_mod.ok)
            self.assertEqual(r_mod.error_line, 2)
            self.assertIn("tampered", r_mod.error_reason)

            # 2. Deleting a losing day in the middle must break downstream linkage
            deleted = [records[0], records[2]]
            r_del = verify_records(deleted)
            self.assertFalse(r_del.ok)
            self.assertEqual(r_del.error_line, 2)
            self.assertIn("broken chain", r_del.error_reason)

            # 3. Duplicate or backwards date must be rejected on append
            with self.assertRaises(ValueError):
                append_record(p, date="2026-12-03", nav=1.01, daily_return=0.005)

            # 4. Corrupted JSON line must fail cleanly
            p.write_text(p.read_text(encoding="utf-8") + "{not valid json\n", encoding="utf-8")
            r_bad_json = verify_ledger(p)
            self.assertFalse(r_bad_json.ok)
            self.assertIn("invalid JSON", r_bad_json.error_reason)


if __name__ == "__main__":
    unittest.main()

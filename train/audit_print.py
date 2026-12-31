"""Pretty-print Hive audit traces so a human can read the decision path.

Usage:
  python train/audit_print.py path/to/trace.jsonl
  python train/audit_print.py path/to/trace.jsonl --query-id math-test-primo-0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRAIN = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN))

from audit_trace import pretty_print, read_jsonl, validate_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Pretty-print Hive audit JSONL traces")
    ap.add_argument("path", help="JSONL file with one trace record per query")
    ap.add_argument("--query-id", help="print only this query_id")
    ap.add_argument(
        "--check",
        action="store_true",
        help="validate schema and exit 1 if any record is invalid",
    )
    args = ap.parse_args()
    records = read_jsonl(args.path)
    if args.query_id:
        records = [r for r in records if r.get("query_id") == args.query_id]
        if not records:
            raise SystemExit(f"no record with query_id={args.query_id}")
    bad = 0
    for i, rec in enumerate(records):
        errs = validate_record(rec)
        if errs:
            bad += 1
            print(f"# invalid record {i}: {', '.join(errs)}", file=sys.stderr)
        print(pretty_print(rec))
        if i + 1 < len(records):
            print("\n" + ("-" * 72) + "\n")
    if args.check and bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

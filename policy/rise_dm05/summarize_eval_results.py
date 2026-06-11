#!/usr/bin/env python3
"""Summarize per-task success rates from a batch eval log directory.

Each completed task has <task>/_result.txt written by eval_policy.py:
  Timestamp: ...
  Instruction Type: ...
  <success_rate>

Usage:
  python summarize_eval_results.py /path/to/eval_result/_rise_dm05_all/20260610_021025
  python summarize_eval_results.py /path/to/eval_dir -o SUCCESS_RATES_partial.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def parse_result_file(path: Path) -> tuple[str | None, float | None]:
    """Return (instruction_type, success_rate) from _result.txt."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None, None

    instruction_type = None
    for line in text.splitlines():
        if line.startswith("Instruction Type:"):
            instruction_type = line.split(":", 1)[1].strip()

    # Success rate is the last non-empty line (matches eval_all_tasks.sh).
    last_line = next(
        (line.strip() for line in reversed(text.splitlines()) if line.strip()),
        "",
    )
    try:
        success_rate = float(last_line)
    except ValueError:
        success_rate = None

    return instruction_type, success_rate


def summarize(eval_dir: Path, output_path: Path) -> int:
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Eval directory not found: {eval_dir}")

    rows: list[tuple[str, float, str | None]] = []
    for task_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        result_file = task_dir / "_result.txt"
        if not result_file.is_file():
            continue
        instruction_type, rate = parse_result_file(result_file)
        if rate is None:
            continue
        rows.append((task_dir.name, rate, instruction_type))

    lines = [
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Eval dir: {eval_dir}",
        f"Completed tasks: {len(rows)}",
        "",
        f"{'Task':<40} {'Success Rate':>12}",
        "-" * 54,
    ]
    for task, rate, _ in rows:
        lines.append(f"{task:<40} {rate:>12.2f}")

    if rows:
        avg = sum(rate for _, rate, _ in rows) / len(rows)
        lines.extend(["", f"{'Average (completed)':<40} {avg:>12.2f}"])
    else:
        lines.append("")
        lines.append("No completed tasks found.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} task(s) to {output_path}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "eval_dir",
        type=Path,
        help="Batch eval log directory (e.g. eval_result/_rise_dm05_all/<timestamp>)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output txt path (default: <eval_dir>/SUCCESS_RATES_partial.txt)",
    )
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else eval_dir / "SUCCESS_RATES_partial.txt"
    )
    summarize(eval_dir, output_path)


if __name__ == "__main__":
    main()

"""Gate table from gate.sh runs: python3 summary.py runs/gate/*"""

import json
import sys
from pathlib import Path

GATE = 16.7  # req/s at concurrency 16: 85% of Gemma 3 4B's 19.58 on stock vLLM

print(
    "| run | req/s C1 | C8 | C16 | C64 | p50 ms C1 | p50 ms C16 | gate |\n|---|---|---|---|---|---|---|---|"
)
for run in map(Path, sys.argv[1:]):
    m = {
        c: json.loads(f.read_text())
        for c in (1, 8, 16, 64)
        if (f := run / f"CON{c}/profile_export_aiperf.json").exists()
    }
    rps = {
        c: m[c]["request_throughput"]["avg"] if c in m else float("nan")
        for c in (1, 8, 16, 64)
    }
    p50 = {
        c: m[c]["request_latency"]["p50"] if c in m else float("nan") for c in (1, 16)
    }
    print(
        f"| {run.name} | {rps[1]:.2f} | {rps[8]:.2f} | {rps[16]:.2f} | {rps[64]:.2f} | {p50[1]:.0f} | {p50[16]:.0f} | "
        f"{'pass' if rps[16] >= GATE else 'fail'} |"
    )

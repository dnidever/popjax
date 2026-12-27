#!/usr/bin/env python
"""Markdown tables for docs/isochrone_representation.md from results JSON."""
import json
import sys

PH = ["lowMS", "upMS", "TO", "SGB", "lowRGB", "upRGB", "tip"]
BINS = ["8.0-8.9", "8.9-9.35 (RGB transition)", "9.35-10.2 (old)"]


def table(r, split, metric, methods, scale=1000.0, unit="mmag"):
    out = [f"| method | log age | " + " | ".join(PH) + " |", "|---|---|" + "---|" * len(PH)]
    for m in methods:
        v = r["splits"][split]["methods"].get(m)
        if v is None:
            continue
        for b in BINS:
            bv = v["bynode"][metric].get(b)
            if bv is None:
                continue
            cells = [f"{bv[g]['median']*scale:.0f} / {bv[g]['p90']*scale:.0f}" if scale != 100 else
                     f"{bv[g]['median']*scale:.1f} / {bv[g]['p90']*scale:.1f}" for g in PH]
            out.append(f"| {m} | {b.split(' ')[0]} (n={bv['TO']['n']}) | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    for src in sys.argv[1:]:
        r = json.load(open(f"docs/results/{src}_results.json"))
        for split in ["A", "B"]:
            for metric, scale in [("color", 1000), ("perp", 1000), ("mag", 1000), ("dmini_rel", 100)]:
                print(f"\n#### {src} split {split}: {metric} (median / 90th pct over isochrones of the per-isochrone worst; "
                      + ("mmag" if scale == 1000 else "%") + ")\n")
                print(table(r, split, metric, ["grid_linear", "grid_cubic", "mlp_c0", "mlp_c1", "mlp_c2"], scale))

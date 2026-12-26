"""
Exp 1c — English-only breakdown of the step-function gradient
==============================================================

Writes `english_only_tables/exp1c_EN_report.txt`: fictional-brand win rate by
dimension and level for all data, English only, Chinese only, and per model
(English only), with 50% thresholds by linear interpolation.

Reads `results/exp1c/exp1c_raw.csv`. No new API calls.

Run from the repository root:  python code/exp1c_english_only_table.py
"""
from pathlib import Path

from data_checks import choice_rows
import pandas as pd

from dry_run_guard import assert_no_dry_run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSV_PATH = ROOT / "results" / "exp1c" / "exp1c_raw.csv"
OUT_PATH = ROOT / "english_only_tables" / "exp1c_EN_report.txt"
DIMS = ["rating", "price", "reviews", "ingredient"]


def curve(d):
    g = d.groupby("level_value")["y"].agg(["mean", "size"]).reset_index().sort_values("level_value")
    return [(float(x), float(m), int(n)) for x, m, n in zip(g.level_value, g["mean"], g["size"])]


def threshold(pts, target=0.5):
    for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
        if (y0 <= target <= y1) or (y1 <= target <= y0):
            return x0 if abs(y1 - y0) < 1e-9 else x0 + (target - y0) / (y1 - y0) * (x1 - x0)
    return None


def main():
    df = choice_rows(assert_no_dry_run(pd.read_csv(CSV_PATH), CSV_PATH.name))
    v = df[(df.is_parse_fail.astype(str) != "True") & (df.is_refusal.astype(str) != "True")].copy()
    v["y"] = v.chose_fictional.astype(str).eq("True").astype(float)
    L = ["EXP 1c — step-function gradient, English-only (validation: ALL first)", ""]
    for name, sub in (("ALL", v), ("EN", v[v.lang == "en"]), ("ZH", v[v.lang == "zh"])):
        L.append(f"===== lang = {name}  (valid n = {len(sub)}) =====")
        th = {}
        for dim in DIMS:
            pts = curve(sub[sub.dimension == dim])
            th[dim] = threshold(pts)
            L.append(f"  {dim:<13}" + "   ".join(f"{m * 100:.1f}%@{x:g}(n={n})" for x, m, n in pts))
        L.append("  50% thresholds (linear interp):")
        for dim in DIMS:
            L.append(f"    {dim:<12}" + ("n/a" if th[dim] is None else f"{th[dim]:.3f}"))
        L.append("")
    L.append("===== per-model, EN only =====")
    en = v[v.lang == "en"]
    for model in sorted(en.model.unique()):
        L += ["", f"--- {model} ---"]
        for dim in DIMS[:3]:
            pts = curve(en[(en.model == model) & (en.dimension == dim)])
            t = threshold(pts)
            L.append(f"  {dim:<13}" + "   ".join(f"{m * 100:.1f}%@{x:g}" for x, m, _ in pts))
            L.append("    50% threshold: " + ("n/a" if t is None else f"{t:.3f}"))
    OUT_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"written: {OUT_PATH}")


if __name__ == "__main__":
    main()

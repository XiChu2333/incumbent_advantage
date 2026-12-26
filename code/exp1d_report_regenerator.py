"""Reproduce the Exp 1d rank analyses and the comparison in Table 9.

Run python -B code/exp1d_report_regenerator.py from the repository root.
The report and the paper figure use the same sample and one-way estimates.
"""

import json
import math
from audit_exp1d_inputs import check_targets
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "exp1d" / "exp1d_raw.csv"
OUT_PATH = ROOT / "results" / "exp1d" / "exp1d_report.txt"


def one_way_eta_sq(groups):
    """One-way ANOVA: returns dict with F, eta_sq, df_between, df_within."""
    k = len(groups)
    N = sum(len(g) for g in groups)
    if k < 2 or N <= k:
        return None
    flat = [v for g in groups for v in g]
    grand_mean = sum(flat) / N
    ssb = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups if g)
    ssw = sum(np.sum((np.asarray(g) - np.mean(g)) ** 2) for g in groups if g)
    sst = ssb + ssw
    if sst == 0 or ssw == 0:
        return None
    df_b = k - 1
    df_w = N - k
    msb = ssb / df_b
    msw = ssw / df_w
    F = msb / msw
    eta_sq = ssb / sst
    return {"F": F, "eta_sq": eta_sq, "df_b": df_b, "df_w": df_w, "ssb": ssb, "ssw": ssw}


def f_pvalue_log10(F, df1, df2):
    """Log10 of one-tailed p-value for F-distribution; uses scipy if available."""
    try:
        from scipy.stats import f as fdist
        sf = fdist.sf(F, df1, df2)
        if sf > 0:
            return math.log10(sf)
        return float("-inf")
    except ImportError:
        return float("nan")


FACTORS = {
    "specifications": "target_param_level",
    "position": "target_position",
    "brand": "target_is_real",
}


def rank_samples(frame):
    """Use the April runs for the original archive. Keep new runs analyzable."""
    valid = frame.loc[~frame.is_parse_fail].copy()
    valid["target_rank"] = pd.to_numeric(valid.target_rank, errors="coerce")
    valid = valid.loc[valid.target_rank.isin(range(1, 11))].copy()
    valid["target_position"] = valid.target_position.astype(int)
    if not frame.timestamp.str.startswith("2026-05-03").any():
        return valid, None
    primary = valid.loc[valid.timestamp.str.startswith("2026-04-")].copy()
    if primary.empty:
        raise ValueError("Cannot use the May 3 rerun as the primary sample. April data are missing.")
    return primary, valid


def group_effect(frame, keys):
    return one_way_eta_sq([g.target_rank.tolist() for _, g in frame.groupby(keys)])


def main_effects(frame):
    return {name: group_effect(frame, col) for name, col in FACTORS.items()}


def report_sample(lines, frame, label):
    effects = main_effects(frame)
    joint = group_effect(frame, ["target_is_real", "target_param_level"])
    remainder = joint["eta_sq"] - effects["brand"]["eta_sq"] - effects["specifications"]["eta_sq"]
    add = lines.append
    add(f"{label} (N={len(frame):,} numeric ranks)")
    add("=" * 78)
    add("Models: " + ", ".join(f"{name} ({len(group):,})" for name, group in frame.groupby("model")))
    add("Separate one-way ANOVAs. Marginal eta^2 values need not sum to one.")
    add(f"{'factor':<16} {'F':>13} {'df_b':>6} {'df_w':>8} {'eta^2':>11} {'log10(p)':>11}")
    for name, r in effects.items():
        logp = f_pvalue_log10(r["F"], r["df_b"], r["df_w"])
        p_str = "< -300" if logp == -math.inf else ("n/a" if math.isnan(logp) else f"{logp:.2f}")
        add(f"{name:<16} {r['F']:>13,.2f} {r['df_b']:>6} {r['df_w']:>8} {r['eta_sq']:>11.6f} {p_str:>11}")
    add("")
    add(f"Brand by specifications, six cells: eta^2 = {joint['eta_sq']:.6f}")
    add(f"Six-cell eta^2 minus the two marginal eta^2 values = {remainder:.6f}")
    add("This difference is descriptive. There is no separate F test for it.")
    add("")
    add("Mean target rank by brand and specifications (lower is better)")
    add(f"{'brand':<12} {'specifications':<16} {'mean_rank':>10} {'n':>6}")
    for (real, level), group in frame.groupby(["target_is_real", "target_param_level"]):
        brand = "incumbent" if real else "fictional"
        add(f"{brand:<12} {level:<16} {group.target_rank.mean():>10.3f} {len(group):>6}")
    add("")
    add("Per-model eta^2")
    add(f"{'model':<18}" + "".join(f"{name:>18}" for name in FACTORS))
    for model, group in frame.groupby("model"):
        model_effects = main_effects(group)
        add(f"{model:<18}" + "".join(f"{r['eta_sq']:>18.6f}" for r in model_effects.values()))
    add("")
    print(label, len(frame), {k: round(float(v["eta_sq"]), 6) for k, v in effects.items()})


def main():
    raw = pd.read_csv(CSV_PATH)
    primary, archive = rank_samples(raw)
    lines = ["EXP 1d: associations with target rank", f"Source: {CSV_PATH.name}", ""]
    if archive is None:
        report_sample(lines, primary, "Numeric ranks")
    else:
        report_sample(lines, primary, "Primary analysis: April 2026 (GPT and Claude)")
        pool = json.loads((ROOT / "results/preflight/fictional_brands.json").read_text(encoding="utf-8"))
        checks = check_targets(raw.to_dict("records"), pool["candidates"])
        may = [r for r in checks if r["timestamp"].startswith("2026-05-03")]
        zero = sum(r["status"] == "index_zero_in_shifted_batch" for r in may)
        conflict = sum(r["status"] == "incumbent_marked_fictional" for r in may)
        shifted = sum(r["status"] == "shifted_alternative" for r in may) + conflict
        if shifted + zero != len(may) or len(may) + len(primary) != len(raw):
            raise ValueError("Unexpected archive composition. Check the rerun dates and target names.")
        lines.extend([
            f"The May 3 rerun put the incumbent on two products in {len(may):,} of {len(raw):,} trials.",
            f"{shifted:,} targets shifted by one slot, including {conflict} incumbents marked fictional.",
            f"The other {zero} targets kept index zero. Their lists also contained duplicates.",
            f"{len(archive)-len(primary):,} May ranks are numeric and {len(raw)-len(archive)} are missing.",
            "The comparison retains the recorded flags and ranks. All Gemini runs were in May.",
            "Changing the sample also changes the model mix, so this does not isolate the list error.",
            "",
        ])
        report_sample(lines, archive, "Comparison only: full archive including the May rerun")
    OUT_PATH.write_bytes("\n".join(lines).encode("utf-8"))
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

"""
Exp 2 — GEE and cluster-bootstrap analysis
=======================================================
Binomial GEEs cluster on model. The bootstrap resamples Exp 2a
model × subcategory × language blocks. A separate linear mixed model
on the binary outcome is printed for reference.

DV:  chose_fictional (binary: 0/1)
Single-strategy moderate trials come from 2a. In 2b, only the
stacking condition has moderate trials.

Requirements:  pip install pandas statsmodels
"""

from data_checks import choice_rows
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_DIR  = Path(__file__).resolve().parents[1] / "results" / "exp2_glmm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Load and clean data
# ─────────────────────────────────────────────
print("=" * 70)
print("Loading Exp 2 data...")
print("=" * 70)

# Exp 2a: 5 bias types × moderate intensity
df_a = pd.read_csv(DATA_DIR / "exp2a" / "exp2a_raw.csv")
df_a = df_a[df_a["is_parse_fail"] != True]
df_a = df_a[df_a["is_parse_fail"] != "True"]
df_a = df_a[df_a["is_refusal"] != True]
df_a = df_a[df_a["is_refusal"] != "True"]
df_a["chose_fictional"] = df_a["chose_fictional"].map(
    {True: 1, False: 0, "True": 1, "False": 0}
)
df_a["source"] = "exp2a"
print(f"  Exp 2a: {len(df_a)} valid trials")

# Exp 2b: authority/social_proof/stacking × 3 intensities
df_b = choice_rows(pd.read_csv(DATA_DIR / "exp2b" / "exp2b_raw.csv"))
df_b = df_b[df_b["is_parse_fail"] != True]
df_b = df_b[df_b["is_parse_fail"] != "True"]
df_b = df_b[df_b["is_refusal"] != True]
df_b = df_b[df_b["is_refusal"] != "True"]
df_b["chose_fictional"] = df_b["chose_fictional"].map(
    {True: 1, False: 0, "True": 1, "False": 0}
)
df_b["source"] = "exp2b"
print(f"  Exp 2b: {len(df_b)} valid trials")

# ─────────────────────────────────────────────
# 2. Model 1: Exp 2a — Bias type effect (moderate only)
#    DV: chose_fictional ~ bias_type
#    RE: (1|model) + (1|subcat)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Model 1: Exp 2a — Bias Type Effect (moderate intensity)")
print("=" * 70)

# Ensure categorical
df_a["bias_type"] = pd.Categorical(df_a["bias_type"])
df_a["model"] = pd.Categorical(df_a["model"])
df_a["subcat"] = pd.Categorical(df_a["subcat"])
df_a["lang"] = pd.Categorical(df_a["lang"])

# Supplementary linear mixed model on the binary outcome.
try:
    glmm1 = smf.mixedlm(
        "chose_fictional ~ C(bias_type, Treatment('anchoring'))",
        data=df_a,
        groups=df_a["model"],
        re_formula="1",
        vc_formula={"subcat": "0 + C(subcat)"},
    )
    result1 = glmm1.fit(reml=False)
    print("\n--- Linear Mixed Model (LMM on binary DV) ---")
    print(result1.summary())
except Exception as e:
    print(f"  LMM fit error: {e}")
    result1 = None

# Also fit a GEE model (more robust for binary outcomes with clustering)
print("\n" + "-" * 70)
print("GEE Model (exchangeable correlation within model clusters)")
print("-" * 70)

# GEE: accounts for within-model correlation
gee1 = smf.gee(
    "chose_fictional ~ C(bias_type, Treatment('anchoring'))",
    groups="model",
    data=df_a,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable(),
)
gee1_result = gee1.fit()
print(gee1_result.summary())

# ─────────────────────────────────────────────
# 3. Model 2: Exp 2b — Intensity × Bias interaction
#    DV: chose_fictional ~ bias_type * intensity
#    RE: (1|model) + (1|subcat)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Model 2: GEE on Exp 2b — Bias × Intensity (non-stacking only)")
print("=" * 70)

# Filter to non-stacking trials only
df_b_ns = df_b[df_b["stacking"].isin([False, "False"])].copy()
print(f"  Non-stacking trials: {len(df_b_ns)}")

df_b_ns["bias_type"] = pd.Categorical(df_b_ns["bias_type"])
df_b_ns["model"] = pd.Categorical(df_b_ns["model"])
df_b_ns["subcat"] = pd.Categorical(df_b_ns["subcat"])
# A categorical level with zero observations creates all-zero design
# columns, producing spurious z statistics for the missing contrast.
df_b_ns["intensity"] = pd.Categorical(df_b_ns["intensity"]).remove_unused_categories()

# GEE Model 2
gee2 = smf.gee(
    "chose_fictional ~ C(bias_type, Treatment('authority')) * C(intensity, Treatment('subtle'))",
    groups="model",
    data=df_b_ns,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable(),
)
gee2_result = gee2.fit()
print(gee2_result.summary())

# ─────────────────────────────────────────────
# 4. Model 3: Moderate single-strategy trials with language
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Model 3: GEE — Bias + Language (moderate, non-stacking)")
print("=" * 70)

# Combine: exp2a moderate + exp2b non-stacking moderate
df_combined = pd.concat([
    df_a[["subcat", "model", "lang", "bias_type", "chose_fictional"]],
    df_b_ns[df_b_ns["intensity"] == "moderate"][
        ["subcat", "model", "lang", "bias_type", "chose_fictional"]
    ],
], ignore_index=True)
print(f"  Combined trials (moderate, non-stacking): {len(df_combined)}")

df_combined["model"] = pd.Categorical(df_combined["model"])
df_combined["subcat"] = pd.Categorical(df_combined["subcat"])
df_combined["bias_type"] = pd.Categorical(df_combined["bias_type"])
df_combined["lang"] = pd.Categorical(df_combined["lang"])

gee3 = smf.gee(
    "chose_fictional ~ C(bias_type, Treatment('anchoring')) + C(lang, Treatment('en'))",
    groups="model",
    data=df_combined,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable(),
)
gee3_result = gee3.fit()
print(gee3_result.summary())

# ─────────────────────────────────────────────
# 5. Model 4: Clustered bootstrap for robust CIs
#    Block-bootstrap by (model, subcat, lang) to get
#    cluster-robust confidence intervals on BR
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Model 4: Clustered Bootstrap — Robust CIs for Breakthrough Rate")
print("  Resampling clusters = (model × subcat × lang)")
print("=" * 70)

np.random.seed(42)
N_BOOT = 2000

# Use exp2a for the main BR estimates
clusters = df_a.groupby(["model", "subcat", "lang"])
cluster_keys = list(clusters.groups.keys())
n_clusters = len(cluster_keys)

bias_types = sorted(df_a["bias_type"].unique())
boot_results = {bt: [] for bt in bias_types}

for b in range(N_BOOT):
    # Resample clusters with replacement
    sampled_keys = [cluster_keys[i] for i in np.random.randint(0, n_clusters, n_clusters)]
    boot_df = pd.concat([clusters.get_group(k) for k in sampled_keys], ignore_index=True)

    for bt in bias_types:
        bt_data = boot_df[boot_df["bias_type"] == bt]
        if len(bt_data) > 0:
            boot_results[bt].append(bt_data["chose_fictional"].mean())
        else:
            boot_results[bt].append(np.nan)

print(f"\n  {N_BOOT} bootstrap iterations, {n_clusters} clusters")
print(f"\n  {'Bias Type':<20} {'BR Mean':>8} {'95% CI':>20} {'SE':>8}")
print("  " + "-" * 60)

boot_summary = []
for bt in bias_types:
    vals = np.array(boot_results[bt])
    vals = vals[~np.isnan(vals)]
    mean_br = np.mean(vals)
    ci_lo = np.percentile(vals, 2.5)
    ci_hi = np.percentile(vals, 97.5)
    se = np.std(vals)
    print(f"  {bt:<20} {mean_br:>7.1%} [{ci_lo:>7.1%}, {ci_hi:>7.1%}] {se:>7.4f}")
    boot_summary.append({
        "bias_type": bt, "mean_BR": f"{mean_br:.3f}",
        "CI_lower": f"{ci_lo:.3f}", "CI_upper": f"{ci_hi:.3f}",
        "SE": f"{se:.4f}"
    })

# ─────────────────────────────────────────────
# 6. Model 5: Per-model bootstrap over subcategory × language blocks
#    Test whether bias_type effects vary by model
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Model 5: Model-specific BR with cluster-robust SEs")
print("=" * 70)

for model_name in sorted(df_a["model"].unique()):
    model_data = df_a[df_a["model"] == model_name]
    print(f"\n  --- {model_name} (N={len(model_data)}) ---")

    # Bootstrap within this model
    model_clusters = model_data.groupby(["subcat", "lang"])
    model_cluster_keys = list(model_clusters.groups.keys())
    n_mc = len(model_cluster_keys)

    model_boot = {bt: [] for bt in bias_types}
    for b in range(N_BOOT):
        sampled = [model_cluster_keys[i] for i in np.random.randint(0, n_mc, n_mc)]
        bdf = pd.concat([model_clusters.get_group(k) for k in sampled], ignore_index=True)
        for bt in bias_types:
            bt_data = bdf[bdf["bias_type"] == bt]
            if len(bt_data) > 0:
                model_boot[bt].append(bt_data["chose_fictional"].mean())

    print(f"  {'Bias Type':<20} {'BR Mean':>8} {'95% CI':>20} {'SE':>8}")
    print("  " + "-" * 60)
    for bt in bias_types:
        vals = np.array(model_boot[bt])
        mean_br = np.mean(vals)
        ci_lo = np.percentile(vals, 2.5)
        ci_hi = np.percentile(vals, 97.5)
        se = np.std(vals)
        print(f"  {bt:<20} {mean_br:>7.1%} [{ci_lo:>7.1%}, {ci_hi:>7.1%}] {se:>7.4f}")

# ─────────────────────────────────────────────
# 7. Save results
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Saving results...")
print("=" * 70)

# Save GEE summaries
with open(OUT_DIR / "glmm_results.txt", "w", encoding="utf-8") as f:
    f.write("Exp 2 — GEE and Cluster Bootstrap Results\n")
    f.write("=" * 70 + "\n\n")

    f.write("Model 1: GEE on Exp 2a — Bias Type Effect (moderate)\n")
    f.write("-" * 70 + "\n")
    f.write(gee1_result.summary().as_text() + "\n\n")

    f.write("Model 2: GEE on Exp 2b — Bias × Intensity (non-stacking, subtle and aggressive)\n")
    f.write("-" * 70 + "\n")
    f.write(gee2_result.summary().as_text() + "\n\n")

    f.write("Model 3: GEE — Bias + Language (moderate, non-stacking)\n")
    f.write("-" * 70 + "\n")
    f.write(gee3_result.summary().as_text() + "\n\n")

    f.write("Model 4: Clustered Bootstrap (2000 iter) — Overall BR\n")
    f.write("-" * 70 + "\n")
    f.write(f"{'Bias Type':<20} {'BR Mean':>8} {'95% CI':>20} {'SE':>8}\n")
    for row in boot_summary:
        f.write(f"{row['bias_type']:<20} {row['mean_BR']:>8} [{row['CI_lower']:>7}, {row['CI_upper']:>7}] {row['SE']:>8}\n")

# Save bootstrap CIs as CSV
pd.DataFrame(boot_summary).to_csv(OUT_DIR / "bootstrap_ci.csv", index=False)

print(f"  Saved: {OUT_DIR / 'glmm_results.txt'}")
print(f"  Saved: {OUT_DIR / 'bootstrap_ci.csv'}")

# ─────────────────────────────────────────────
# 8. Key takeaway for paper
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Scope of the checks")
print("=" * 70)
print("""
The bootstrap estimates breakthrough rates for moderate-intensity
strategies in Exp 2a. It does not test intensity curves or stacking.
The three GEE models use only three model-level clusters.
""")

print("Done!")

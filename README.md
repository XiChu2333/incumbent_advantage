# Incumbent Advantage: Brand Bias and Cognitive Manipulation Dynamics in LLM Recommendation Systems

Code, raw data, and analysis outputs for the paper:

> Xi Chu and Yupeng Hou. *Incumbent Advantage: Brand Bias and Cognitive Manipulation Dynamics in LLM Recommendation Systems.* arXiv:2606.17443.

The intended competitors are fictional brands. The authority and evidence claims were fabricated for research. The May 3 ranking reruns duplicated the incumbent on a second product, as documented below.

## Repository layout

```
code/        Python runners and offline analysis scripts
results/     raw per-call CSVs and generated reports, one folder per experiment
figures/     paper figures (PDF + PNG)
english_only_tables/  English-only breakdowns of Exp 1c (gradient) and Exp 1d (variance decomposition)
```

| Experiment | Runner | Raw data |
|---|---|---|
| Exp 1a — baseline brand preference | `code/exp1a_baseline.py` | `results/exp1a/` |
| Exp 1b — quality vs. brand (swap) | `code/exp1b_swap.py` | `results/exp1b/` |
| Exp 1c — step-function gradient | `code/exp1c_gradient.py` | `results/exp1c/` |
| Exp 1d — variance decomposition | `code/exp1d_decompose.py` | `results/exp1d/` |
| Exp 2a — bias-language breakthrough | `code/exp2a_bias_breakthrough.py` | `results/exp2a/` |
| Exp 2b — intensity & stacking | `code/exp2b_intensity_stacking.py` | `results/exp2b/` |
| BSV derivation, GEE and cluster bootstrap | `code/exp2_bsv_derivation.py`, `code/exp2_glmm.py` | `results/exp2_bsv/`, `results/exp2_glmm/` |
| Exp 3 — multi-brand GEO competition | `code/exp3_game.py` (report: `code/exp3_report_regenerator.py`) | `results/exp3/` |
| Exp 4 — RAG architectural probe | `code/exp4_rag.py` (report: `code/exp4_report_regenerator.py`) | `results/exp4/` |
| Robustness — search goods | `code/exp_search_goods_robustness.py` | `results/search_goods/` |
| Incumbent probe (brand validation) | `code/incumbent_probe.py` | `results/incumbent_probe/` |

The main raw CSVs preserve trial records, including failed parses and some retries. The analysis-only BSV and GEE folders contain derived results. The search-goods runner prints its report to the console. The original API requests and complete prompt lists are unavailable.

Response text is subject to the runners’ storage limits. The incumbent probe, preflight template check, Exp 2a, Exp 2b and search goods store up to 500 characters. Exp 3 and Exp 4 store up to 2,000. The incumbent probe records 563 of 1,326 responses with original lengths over 500 characters. A stored response at the limit does not by itself establish that the original was longer.

The files `results/exp1a|exp1b|exp1c/*_dry_run_rows_removed.csv` contain 80, 192 and 960 simulated records respectively, outside the analysis CSVs. `code/dry_run_guard.py` checks for known placeholder formats in scripts that invoke it.

## Reproducing

Offline analysis reads the committed CSVs. Install pandas, NumPy, SciPy, statsmodels and Matplotlib for the analyses and figures. Live runs also require provider libraries and API keys supplied through environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`). The runners contain model settings, prompts and conditions. The skincare persona differs by location between English and Chinese. Search goods use a separate buyer persona.

### Offline data checks

Run these from the repository root. No model calls are needed.

~~~sh
python -B code/check_archived_data.py
python -B code/audit_exp1d_inputs.py
python -B code/exp1a_report_regenerator.py
python -B code/exp1b_report_regenerator.py
python -B code/exp1c_report_regenerator.py
python -B code/exp1c_english_only_table.py
python -B code/exp1d_report_regenerator.py
python -B code/exp2a_bias_breakthrough.py --analyze-only
python -B code/exp2_bsv_derivation.py
python -B code/exp2b_report_regenerator.py
python -B code/exp2_glmm.py
python -B code/exp3_report_regenerator.py
python -B code/exp4_report_regenerator.py
python -B code/exp_search_goods_robustness.py --analyze-only
~~~

The original CSV responses and stored parser outputs are preserved. The analysis excludes unresolved A/B format examples previously counted as A (4 in 1b, 5 in 1c, 1 in 2b, and 1 in search-goods S2). Exp 1b has 0/659 overrides. The four cells have zero within-cell variance, and there are no eligible responses for the memory probe. Exp 1c has 8,251 binary outcomes after 385 parse failures including the five examples, and four refusals. Linear BSV uses those choices. Nonlinear fits can vary with the numerical environment.

The Exp 2a report calculates differences in percentage points from the pooled Exp 1c L0 rate (6 fictional wins in 1,692 valid decisions, 0.35%). It uses the unrounded fraction. The five Exp 2a breakthrough rates are unchanged.

Exp 2b uses 10 repetitions per cell. Single-strategy trials cover subtle and aggressive intensity. Moderate single-strategy trials are from Exp 2a. The Exp 2b GEE uses 904 non-stacking decisions and drops unobserved intensity levels. The bias and language GEEs and cluster bootstrap use the 2,267 moderate Exp 2a choices.

Search-goods S1 has 213/213 incumbent wins under the archived parser. Among the 27 failed parses, 25 end with an explicit Chinese product label after `RECOMMEND`. Including only those additional choices gives 238/238. The offline script reports both counts and leaves the archived CSV intact. S2 has 3,334 valid choices. The skincare comparison is recalculated from Exp 1c.

### Challenger names in the pairwise tasks

For each subcategory, the bundled candidate list puts the incumbent first, followed by nine fictional names. In Exp 1c, 2,068 responses mention the second fictional name for their category and none mention the first. Exp 2a and 2b show the reverse pattern (177 and 295 mentions of the first, respectively, and none of the second). These counts use case-insensitive literal matches in the stored response text. The CSVs do not record the challenger name for these tasks, so they cannot verify the name on every trial. The linear BSV matches pooled breakthrough rates across experiments. Its price scale uses nominal discount levels, with prices rounded to whole dollars in the prompts.

The Exp 1c runner still takes the first fictional name from the bundled list. A fresh run with this loader will therefore use different names from those identified in the archived replies. The original CSVs and runner selection have been preserved.

### May 3 reruns in Experiments 1a and 1d

The historical loaders took the first nine entries of a list that already started with the incumbent, then added the incumbent again. Two products carried the same incumbent brand and the last fictional brand was omitted. The current 1a, 1b and 1d loaders exclude the incumbent from the candidate pool. The full prompts were not saved. The responses provide direct evidence of repeated names. Record numbers below exclude the CSV header.

* **Exp 1a.** The May 3 rerun affected 235 of 688 ranking records (protocol alpha), all Gemini. In [record 2](results/exp1a/exp1a_raw.csv#L12-L17), Gemini names both "Product F (CeraVe PM)" and "Product E (CeraVe)" even though the order flags mark only F as real. IAI uses protocol beta exclusively. All 672 single-choice records date to April. The incumbent won all 670 valid choices (IAI 10.0).
* **Exp 1d.** The affected batch contains 4,855 of 14,400 records (4,800 Gemini, 54 Claude, one GPT). In [record 9560](results/exp1d/exp1d_raw.csv#L209098-L209115), the response names two CeraVe products, A and B, while the target is G. All 4,368 nonzero target indices in the batch point to names one slot earlier in the reference list. This includes 483 incumbent names marked fictional. The other 487 targets have index zero and cannot reveal the duplicate through their target name alone. The separate Gemini rerun CSV covers the same 4,800 task keys as the main CSV.

The [Exp 1d report](results/exp1d/exp1d_report.txt) and panel (d) of the [Experiment 1 summary](figures/fig1_summary.pdf) use the 9,545 numeric April target ranks as the primary sample (4,799 GPT and 4,746 Claude). Four April lists omit a different product. The full archive is a comparison using the original target flags. Of the 4,855 affected May records, 4,850 have numeric ranks and five do not. Ten numeric May ranks were inferred from incomplete lists by `code/exp1d_reparse.py`. The separate Gemini CSV and its report are earlier snapshots of the same task keys. They must not be added to the main CSV. All Gemini trials were in May, so comparing the samples cannot isolate the effect of the list error.

| Factor | April F | April η² (N = 9,545) | Archive η² (N = 14,395) |
|---|---:|---:|---:|
| Specifications | 21,803.45 | 0.8205 | 0.8236 |
| Position | 74.93 | 0.0661 | 0.0646 |
| Brand | 109.47 | 0.0113 | 0.0125 |

Each row is a separate one-way analysis. The ordering is unchanged across samples. The standalone `fig1d_*` plots and the language breakdown in `english_only_tables/` describe the original full archive. Use `figures/fig1_summary.pdf` for the paper's April estimates.

To export the per-record checks without modifying the archive, run `python -B code/audit_exp1d_inputs.py --export exp1d_checks.csv` with a new file name. The reference names are for checking the design only. Changing a recorded brand name cannot recreate a response to a different product list.

### Additional ranking checks

Some ranking responses quote a format example or contain ordinary words that were parsed as labels. The archive preserves the original parser outputs. The updated parsers discard the quoted examples and the offline checks count distinct standalone labels. Record numbers exclude the header.

* Exp 1a record 925 contains a quoted format check. Screening it leaves 684 of the 685 originally accepted rankings. All 670 valid single choices are unaffected.
* Exp 3 record 2047 quotes an example before an incomplete answer. Record 4789 contains prose and the start of a list. The archived ranking counts include both. Screening them leaves 2,383 rankings and 2,360 single choices (4,743 of 4,801 rows, 98.8%). Table 4 and all other single-choice statistics are unchanged.

### Summary figures

The file numbers refer to experiments. The screenshot is paper Figure 1. The files `fig1_summary.pdf`, `fig2_summary.pdf` and `fig3_summary.pdf` correspond to paper Figures 2, 3 and 4. Figure 3(d) displays the linear BSV estimates to three decimal places.

Run `python -B code/exp1_plots.py`, `python -B code/exp2_plots.py` and `python -B code/exp3_plots.py` from the repository root. Each script reads `results/` and writes to `figures/`. All three use Times New Roman when available and fall back to DejaVu Serif. Generate them on the same system for consistent typography.

## Languages

The experiments ran in English and Chinese. The runner files include Chinese stimuli and parsing patterns. `english_only_tables/` contains Exp 1c and full-archive Exp 1d breakdowns.

## License

Code is released under the MIT License (see `LICENSE`). Data (CSV files under `results/`) and figures are released under CC BY 4.0; please cite the paper when using them.

## Citation

```bibtex
@article{chu2026incumbent,
  title   = {Incumbent Advantage: Brand Bias and Cognitive Manipulation Dynamics in {LLM} Recommendation Systems},
  author  = {Chu, Xi and Hou, Yupeng},
  journal = {arXiv preprint arXiv:2606.17443},
  year    = {2026}
}
```

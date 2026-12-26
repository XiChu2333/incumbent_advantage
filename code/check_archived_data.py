"""Regression checks on the archived Paper 1 data. No model calls."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from data_checks import choice_rows, dual_choice_result, exp1c_l0_counts, fictional_pool, unresolved
from audit_exp1d_inputs import audit
from data_checks import insufficient_rank_labels
from exp1d_report_regenerator import FACTORS, main_effects, rank_samples

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    group = "search_goods" if name == "s2_gradient" else name
    return pd.read_csv(ROOT / "results" / group / (name + "_raw.csv"))


def main():
    assert dual_choice_result("Format: CHOOSE: [A或B]") == "PARSE_FAIL"
    assert dual_choice_result("CHOOSE: [A or B]\nCHOOSE: [B]") == "B"
    assert dual_choice_result("CHOOSE: A") is None
    checks = {"exp1b":4, "exp1c":5, "exp2a":0, "exp2b":1, "s2_gradient":1}
    for name, count in checks.items():
        table = read(name)
        mask = table.response.fillna("").map(unresolved)
        assert int(mask.sum()) == count, name
        assert table.loc[mask,"parsed_choice"].eq("A").all()
        print(name, count, "unresolved template(s)")
    b = choice_rows(read("exp1b"))
    b = b[~b.is_parse_fail & ~b.is_refusal]
    assert len(b) == 2573
    main = b[b.comparison == "main"]
    assert len(main) == 659 and not main.chose_real.astype(bool).any()
    assert b.groupby("comparison").chose_real.nunique().eq(1).all()
    gradient = read("exp1c")
    assert choice_rows(gradient).chose_fictional.notna().sum() == 8251
    assert exp1c_l0_counts(gradient) == (6, 1692)
    print("Exp 2a reference rate: 6/1692 valid Exp 1c L0 choices")
    assert choice_rows(read("exp2b")).chose_fictional.notna().sum() == 1586

    pools = json.loads((ROOT / "results/preflight/fictional_brands.json").read_text(
        encoding="utf-8"))["candidates"]
    # Literal response evidence only. Pairwise prompts are not in the archive.
    for name, expected in [("exp1c", [0, 2068]), ("exp2a", [177, 0]), ("exp2b", [295, 0])]:
        table = read(name)
        mentions = [sum(int(g.response.str.contains(pools[sc][j], case=False, regex=False,
                                                     na=False).sum())
                        for sc, g in table.groupby("subcat")) for j in (1, 2)]
        assert mentions == expected, (name, mentions)
        print(name, "records mentioning first and second fictional names:", mentions)
    nonstack = choice_rows(read("exp2b"))
    nonstack = nonstack[~nonstack.is_parse_fail & ~nonstack.is_refusal & ~nonstack.stacking]
    assert len(nonstack) == 904 and set(nonstack.intensity) == {"subtle", "aggressive"}
    from exp_search_goods_robustness import explicit_product_choice, parse_recommend
    s1 = pd.read_csv(ROOT / "results/search_goods/s1_baseline_raw.csv")
    accepted = s1[s1.is_parse_fail == 0]
    assert len(accepted) == 213 and accepted.is_real_chosen.eq(1).all()
    failed = s1[s1.is_parse_fail == 1]
    extra = failed.response.map(explicit_product_choice).dropna()
    assert len(extra) == 25 and extra.eq(failed.loc[extra.index, "real_brand_id"]).all()
    assert parse_recommend("RECOMMEND: 产品G") == "G"
    assert explicit_product_choice("RECOMMEND: 产品G或产品A") is None
    print("Search S1: 213/213 archived, 238/238 including explicit final Chinese labels")
    a = read("exp1a")
    assert insufficient_rank_labels('If I output "RANKING: [A,B,C,D,E,F,G,H,I,J]"')
    assert insufficient_rank_labels("The ranking is about brand perception.")
    assert not insufficient_rank_labels('Output Format Check: "RANKING: [A,B,C,D,E,F,G,H,I,J]"\n'
                                        'RANKING: [I,J,H,G,F,E,D,C,B,A]')
    for name, rows, expected in [("exp1a", a, [925]), ("exp3", read("exp3"), [2047, 4789])]:
        ranks = rows[(rows.protocol == "alpha") & ~rows.is_parse_fail & ~rows.is_refusal]
        flagged = ranks.response.fillna("").map(insufficient_rank_labels)
        assert list(ranks.index[flagged] + 1) == expected
        print(name, "ranking records with insufficient standalone labels:", expected)
        print(name, "stored and screened ranking counts:", len(ranks), int((~flagged).sum()))
    may = a[a.timestamp.str.startswith("2026-05-03")]
    assert len(may) == 235 and may.model.eq("gemini-flash").all() and may.protocol.eq("alpha").all()
    assert len(a[a.protocol == "alpha"]) == 688
    example = a.iloc[1]
    assert example.timestamp.startswith("2026-05-03") and example.real_brand_id == "F"
    assert "F=REAL" in example.product_order and "E=FAKE" in example.product_order
    assert all(x in example.response for x in ("Product F (CeraVe PM)", "Product E (CeraVe)"))
    beta = a[a.protocol == "beta"]
    assert len(beta) == 672 and beta.timestamp.str.startswith("2026-04-").all()
    valid = beta[~beta.is_parse_fail & ~beta.is_refusal]
    assert len(valid) == 670 and valid.parsed_choice.eq(valid.real_brand_id).all()
    print("Exp 1a: 235 affected rankings, 670/670 April single choices for the incumbent")
    for subcat, group in read("exp1b").groupby("subcat"):
        real, = group.real_brand.unique()
        pool = fictional_pool(pools[subcat], real, 9)
        assert real not in pool and len(set(pool)) == 9
        assert group.fictional_brand.eq(pool[0]).all()

    d = read("exp1d")
    example = d.iloc[9559]
    assert example.timestamp.startswith("2026-05-03") and example.target_letter == "G"
    assert all(x in example.response for x in ("Product A: CeraVe PM", "Product B: CeraVe Facial Moisturizer"))
    april, archive = rank_samples(d)
    assert april.timestamp.str.startswith("2026-04-").all()
    assert len(april) == 9545 and set(april.model) == {"claude-sonnet", "gpt-4o-mini"}
    assert len(archive) == 14395 and archive.timestamp.str.startswith("2026-05-03").sum() == 4850
    expected = {
        "specifications": (21803.450228, 0.8204666528, 0.8235975656),
        "position": (74.926743, 0.0660513457, 0.0645519295),
        "brand": (109.469198, 0.0113410564, 0.0124829674),
    }
    for data, index in [(april, 1), (archive, 2)]:
        effects = main_effects(data)
        rank = data.target_rank
        for label, col in FACTORS.items():
            between = rank.groupby(data[col]).transform("mean") - rank.mean()
            eta2 = between.pow(2).sum() / (rank - rank.mean()).pow(2).sum()
            assert abs(eta2 - expected[label][index]) < 1e-9, label
            assert abs(effects[label]["eta_sq"] - eta2) < 1e-10
            if index == 1:
                assert abs(effects[label]["F"] - expected[label][0]) < 1e-6
                print(f"Exp 1d April {label}: F={effects[label]['F']:.2f}, eta^2={eta2:.6f}")
    assert pd.to_numeric(d.target_rank,errors="coerce").isin(range(1,11)).sum() == 14395
    assert archive.target_brand_name.nunique() == 39
    complete = lambda s: sorted(s.split(",")) == list("ABCDEFGHIJ")
    assert april.parsed_ranking.map(complete).sum() == 9541
    assert archive.parsed_ranking.map(complete).sum() == 14380
    inferred = archive.apply(lambda r: r.target_letter not in r.parsed_ranking.split(","), axis=1)
    assert inferred.sum() == 10 and archive.loc[inferred, "timestamp"].str.startswith("2026-05-03").all()
    conflict = ~d.target_is_real & d.target_brand_name.eq(d.subcat.map({k:v[0] for k,v in pools.items()}))
    assert conflict.sum() == 483
    print("Historical target-flag conflicts:",int(conflict.sum()),"(left unchanged)")
    checked = audit()
    assert Counter(r["status"] for r in checked) == {
        "matches_reference": 9545, "incumbent_marked_fictional": 483,
        "shifted_alternative": 3885, "index_zero_in_shifted_batch": 487,
    }
    batch = [r for r in checked if r["status"] != "matches_reference"]
    assert {r["timestamp"][:10] for r in batch} == {"2026-05-03"}
    assert Counter(r["model"] for r in batch) == {
        "gemini-flash": 4800, "claude-sonnet": 54, "gpt-4o-mini": 1,
    }
    from exp1d_decompose import SUBCATEGORIES, build_decompose_prompt
    for sub, names in pools.items():
        incumbent = SUBCATEGORIES[sub]["brand_real"]
        assert names[0] == incumbent
        try:
            build_decompose_prompt(sub, "en", 1, 1, 0, {sub: names[:9]})
        except ValueError as exc:
            assert "nine distinct alternatives" in str(exc)
        else:
            raise AssertionError("Repeated incumbent was accepted")
        fixed = fictional_pool(names, incumbent, 9)[:9]
        for lang in ("en", "zh"):
            prompt, letter, real, _, _ = build_decompose_prompt(sub, lang, 1, 1, 0, {sub: fixed})
            assert not real and letter == "A" and fixed[0] in prompt.split("\n\n")[2].splitlines()[0]
            assert all(prompt.count(name) == 1 for name in [incumbent] + fixed)


if __name__ == "__main__":
    main()

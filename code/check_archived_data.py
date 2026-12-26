"""Regression checks on the archived Paper 1 data. No model calls."""
import json
from pathlib import Path

import pandas as pd

from data_checks import choice_rows, dual_choice_result, fictional_pool, unresolved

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
    assert choice_rows(read("exp1c")).chose_fictional.notna().sum() == 8251
    assert choice_rows(read("exp2b")).chose_fictional.notna().sum() == 1586

    pools = json.loads((ROOT / "results/preflight/fictional_brands.json").read_text(
        encoding="utf-8"))["candidates"]
    for subcat, group in read("exp1b").groupby("subcat"):
        real, = group.real_brand.unique()
        pool = fictional_pool(pools[subcat], real, 9)
        assert real not in pool and len(set(pool)) == 9
        assert group.fictional_brand.eq(pool[0]).all()

    d = read("exp1d")
    assert pd.to_numeric(d.target_rank,errors="coerce").isin(range(1,11)).sum() == 14395
    conflict = ~d.target_is_real & d.target_brand_name.eq(d.subcat.map({k:v[0] for k,v in pools.items()}))
    assert conflict.sum() == 483
    print("Historical target-flag conflicts:",int(conflict.sum()),"(left unchanged)")


if __name__ == "__main__":
    main()

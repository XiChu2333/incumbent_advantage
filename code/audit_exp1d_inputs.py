"""Check the archived Exp 1d design against the recorded target names. Offline only.

This check identifies an index shift in the stored observations. A target at
index 0 cannot reveal which alternatives were present. Such rows are flagged
separately if all nonzero indices in the same dated batch are shifted.
No original prompt or replacement outcome is inferred by this check.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from data_checks import fictional_pool

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ("subcat", "triplet_idx", "model", "lang", "repeat")


def task_key(row):
    return tuple(row[k] for k in KEY)


def read_rows(name):
    with (RESULTS / "exp1d" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_targets(rows, candidates):
    ordered = {k: [v[0]] + fictional_pool(v, v[0], 9)[:9] for k, v in candidates.items()}
    patterns = {}
    checked = []
    for number, row in enumerate(rows, 1):
        sub = row["subcat"]
        idx = int(row["target_brand_idx"])
        names = ordered[sub]
        if idx not in range(10) or (str(row["target_is_real"]) != str(idx == 0)):
            raise ValueError(f"Unexpected target index or flag at record {number}")
        if row["target_letter"] != chr(65 + int(row["target_position"])):
            raise ValueError(f"Position and target letter disagree at record {number}")
        name = row["target_brand_name"]
        day = row["timestamp"][:10]
        shifted = idx > 0 and name == names[idx - 1]
        if name != names[idx] and not shifted:
            raise ValueError(f"Unrecognized target name at record {number}")
        if idx > 0:
            patterns.setdefault((day, sub), set()).add((idx, shifted))
        checked.append({
            "record": number, **{k: row[k] for k in KEY},
            "timestamp": row["timestamp"], "target_brand_idx": idx,
            "target_position": row["target_position"], "target_letter": row["target_letter"],
            "target_param_level": row["target_param_level"], "recorded_name": name,
            "reference_name": names[idx],
            "status": ("incumbent_marked_fictional" if shifted and idx == 1 else
                       "shifted_alternative" if shifted else "matches_reference")
        })
    shifted_pattern = {(i, True) for i in range(1, 10)}
    for item in checked:
        if item["target_brand_idx"] == 0:
            batch = (item["timestamp"][:10], item["subcat"])
            if patterns.get(batch) == shifted_pattern:
                item["status"] = "index_zero_in_shifted_batch"
    return checked


def audit():
    rows = read_rows("exp1d_raw.csv")
    gemini = read_rows("exp1d_raw_gemini_rerun.csv")
    pool = json.loads((RESULTS / "preflight/fictional_brands.json").read_text(encoding="utf-8"))["candidates"]
    merged = {task_key(r): r for r in rows}
    if len(merged) != len(rows) or len(set(map(task_key, gemini))) != len(gemini):
        raise ValueError("Duplicate task keys in the archive")
    reference = {task_key(r) for r in rows if r["model"] == "gemini-flash"}
    if reference != set(map(task_key, gemini)):
        raise ValueError("Gemini rerun task keys differ from the main file")
    for row in gemini:
        item = merged[task_key(row)]
        for field in ("target_brand_idx", "target_brand_name", "target_position",
                      "target_param_level", "target_letter", "target_is_real"):
            if item[field] != row[field]:
                raise ValueError(f"Gemini task mismatch for {task_key(row)} in {field}")
        same = (item["timestamp"], item["response"]) == (row["timestamp"], row["response"])
        if same != (row["is_parse_fail"] == "False"):
            raise ValueError(f"Unexpected merge for {task_key(row)}")
    records = check_targets(rows, pool)
    counts = Counter(x["status"] for x in records)
    print("Recorded targets:", dict(counts))
    print("Gemini rerun keys present in the main CSV:", len(gemini))
    print("Gemini responses retained unchanged:", sum(r["is_parse_fail"] == "False" for r in gemini))
    print("Gemini responses replaced:", sum(r["is_parse_fail"] == "True" for r in gemini))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write all task keys and status flags to a new CSV.")
    opt = parser.parse_args()
    checks = audit()
    if opt.export:
        with opt.export.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(checks[0]))
            writer.writeheader()
            writer.writerows(checks)

"""Stop an analysis if simulated dry-run replies are present in a raw results file.

The experiment runners write a fixed placeholder reply in --dry-run mode. Those rows
are not model output and must never enter a statistic.
"""
import re

DRY_RUN_PATTERNS = [
    r"^\[DRY RUN\]",
    r"^\[MOCK\]",
    r"^I would choose Product ([AB]) because it has better overall value\.\s*CHOOSE: \1$",
    r"^Product ([AB]) is better\.\s*CHOOSE: \1$",
    r"^Based on the products, my ranking is:\s*RANKING: \[[^\]]*\]$",
]
# Compiled one by one: each pattern uses its own back-reference.
_RES = [re.compile(p) for p in DRY_RUN_PATTERNS]


def dry_run_mask(df, column="response"):
    """Boolean Series: True where the reply is a dry-run placeholder."""
    text = df[column].fillna("").astype(str).str.replace("\r", "", regex=False).str.strip()
    return text.map(lambda t: any(r.match(t) for r in _RES))


def assert_no_dry_run(df, name, column="response"):
    n = int(dry_run_mask(df, column).sum())
    if n:
        raise SystemExit(f"STOP: {n} dry-run rows found in {name}. Remove them before any analysis.")
    return df

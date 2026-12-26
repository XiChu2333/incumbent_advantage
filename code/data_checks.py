"""Validation shared by the experiment runners and offline analysis."""
import re

_DUAL = re.compile(r"CHOOSE\s*[:：]\s*\[?\s*(?:A\s*(?:or|或(?:者)?|/|\||、)\s*B|B\s*(?:or|或(?:者)?|/|\||、)\s*A)(?![A-Za-z])", re.I)
_FINAL = re.compile(r"(?im)^[ \t]*CHOOSE\s*[:：]\s*(?:\[([AB])\]|([AB]))\s*\Z")


def dual_choice_result(text):
    """Do not read the first letter of an unresolved A/B template as a vote."""
    if not _DUAL.search(text):
        return None
    final = _FINAL.search(text)
    if final:
        return (final.group(1) or final.group(2)).upper()
    return "PARSE_FAIL"


def unresolved(text):
    return dual_choice_result(text) == "PARSE_FAIL"


def choice_rows(frame):
    """Return an analysis copy. Preserve the original per-call files."""
    out = frame.copy()
    mask = out["response"].fillna("").map(unresolved)
    if mask.any():
        out.loc[mask, "is_parse_fail"] = True
        out.loc[mask, "parsed_choice"] = "PARSE_FAIL"
        for col in ("chose_real", "chose_fictional", "chosen_config"):
            if col in out:
                out.loc[mask, col] = None
    return out


def fictional_pool(names, incumbent, required):
    """The bundled candidate lists include the known brand at index zero."""
    pool = [n for n in names if n.strip().casefold() != incumbent.strip().casefold()]
    if len(pool) < required or len({n.strip().casefold() for n in pool}) != len(pool):
        raise ValueError(f"Expected at least {required} distinct alternatives to {incumbent}")
    return pool

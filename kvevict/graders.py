"""Answer extraction, grading and loop detection."""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Sequence

import numpy as np


def final_segment(text: str) -> str:
    """Text after the model's reasoning block (R1 models close it with </think>)."""
    return text.split("</think>")[-1] if "</think>" in text else text


def extract_boxed(text: str) -> Optional[str]:
    """Content of the last \\boxed{...} / \\fbox{...}, with brace matching."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    # Walk forward counting braces so nested content like \boxed{\frac{3}{2}} is kept whole.
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
        j += 1
    return None


_num_re = re.compile(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?")


def _to_float(s: str) -> Optional[float]:
    s = s.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\!", "").replace("\\,", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    m = re.fullmatch(r"\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except (ZeroDivisionError, ValueError):
            return None
    try:
        return float(s)
    except ValueError:
        nums = _num_re.findall(s)
        if len(nums) == 1:
            try:
                return float(nums[0].replace(",", ""))
            except ValueError:
                return None
    return None


def extract_numeric_answer(text: str) -> Optional[str]:
    # Priority: \boxed{} in the final answer, then \boxed{} anywhere, then the last number.
    seg = final_segment(text)
    b = extract_boxed(seg)
    if b is None:
        b = extract_boxed(text)
    if b is not None:
        return b
    nums = _num_re.findall(seg)
    return nums[-1] if nums else None


def numbers_equal(pred: Optional[str], gold: str, rel=1e-6) -> bool:
    if pred is None:
        return False
    p, g = _to_float(pred), _to_float(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= rel * max(1.0, abs(g))


_strip = [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\dfrac", "\\frac"),
          ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\displaystyle", ""), (" ", "")]


def normalize_latex(s: str) -> str:
    s = s.strip().strip("$")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    for a, b in _strip:
        s = s.replace(a, b)
    s = s.rstrip(".")
    if s.startswith("x=") or s.startswith("y="):
        s = s[2:]
    return s


def math_equal(pred: Optional[str], gold: str) -> bool:
    # Three increasingly expensive checks: numeric, normalised LaTeX string, symbolic (math-verify).
    if pred is None:
        return False
    if numbers_equal(pred, gold):
        return True
    if normalize_latex(pred) == normalize_latex(gold):
        return True
    try:
        from math_verify import parse, verify
        return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False


def grade(row: dict, text: str) -> dict:
    ds = row["dataset"]
    pred = extract_numeric_answer(text) if ds in ("gsm8k", "stated_once", "passkey") else None
    if ds == "math500":
        seg = final_segment(text)
        pred = extract_boxed(seg) or extract_boxed(text)
        ok = math_equal(pred, row["gold"])
    else:
        ok = numbers_equal(pred, row["gold"])
    out = dict(pred=pred, correct=bool(ok))
    if ds == "stated_once":
        # diagnostic: was X derived correctly early in the trace (before the final task)?
        early = text[: max(1, int(0.5 * len(text)))]
        out["x_seen_early"] = str(row["X"]) in early
    return out


# ------------------------------------------------------------------ loops
def periodic_tail(tokens: Sequence[int], max_period: int = 512, min_span: int = 64, min_reps: int = 3) -> int:
    """Smallest period p such that the tail is p-periodic for max(min_reps*p, min_span) tokens; 0 if none."""
    t = np.asarray(tokens)
    n = len(t)
    for p in range(1, min(max_period, n // min_reps) + 1):
        span = max(min_reps * p, min_span)
        if span > n:
            break
        tail = t[n - span:]
        if np.array_equal(tail[p:], tail[:-p]):
            return p
    return 0


def repeated_line_max(text: str, min_chars: int = 20) -> int:
    lines = [ln.strip() for ln in text.split("\n") if len(ln.strip()) >= min_chars]
    return max(Counter(lines).values()) if lines else 0


def loop_flags(gen_ids: List[int], text: str, stop_reason: str) -> dict:
    # A run is a "loop" if its token tail repeats periodically OR one long line repeats >= 5x.
    # "non_terminated" = generation hit max_new_tokens instead of emitting EOS.
    p = periodic_tail(gen_ids)
    rl = repeated_line_max(text)
    return dict(loop_period=p, repeated_line_max=rl,
                non_terminated=stop_reason == "max_new_tokens",
                loop=bool(p > 0 or rl >= 5))

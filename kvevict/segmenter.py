"""Heuristic reasoning-step segmenter (report section 6, step 3).

Boundaries: after a token containing a newline; before a discourse marker
("Wait", "Step", "Therefore", ...); after a sentence end once the step has
min_period_len tokens; after display-math ends. A maximum-length fallback split
is used only if no boundary appears, and every fallback split is counted.
Segments are NOT called atomic until precision/recall/F1 against manual
annotation passes (see boundary_prf).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

MARKERS = ("Wait", "Step", "Therefore", "So", "Thus", "Hence", "Now", "Next", "Then",
           "Alternatively", "Hmm", "But", "First", "Second", "Finally", "Let", "Okay", "Hold")
_marker_re = re.compile(r"^\s*(%s)\b" % "|".join(MARKERS))
_sent_end_re = re.compile(r"[.!?]\s*$")
_math_end_re = re.compile(r"(\\\]|\$\$)\s*$")


@dataclass
class SegmenterCfg:
    max_len: int = 48          # fallback split (report: 16-64, tune)
    min_len: int = 4           # do not cut a step shorter than this at soft boundaries
    min_period_len: int = 12   # sentence end counts as boundary only after this many tokens


class Segmenter:
    def __init__(self, tok_str: Callable[[int], str], cfg: SegmenterCfg = SegmenterCfg()):
        self.tok_str = tok_str
        self.cfg = cfg

    def boundary_after(self, texts: Sequence[str], i: int, cur_len: int) -> bool:
        """True if a reasoning step ends right after token i (cur_len = tokens in current step)."""
        t = texts[i]
        if "\n" in t:                          # rule 1: a newline always closes a step
            return True
        if _math_end_re.search(t):             # rule 2: end of display math  \]  or  $$
            return True
        # rule 3: sentence end, but only for steps long enough (avoids "e.g." / "3.5" splits)
        if cur_len >= self.cfg.min_period_len and _sent_end_re.search(t):
            return True
        # rule 4: the NEXT token starts a discourse marker ("Wait", "So", "Therefore", ...)
        if i + 1 < len(texts) and cur_len >= self.cfg.min_len and _marker_re.match(texts[i + 1]):
            return True
        return False

    def segment(self, ids: Sequence[int], offset: int) -> Tuple[List[Tuple[int, int]], int, int]:
        """Segment a run of token ids starting at logical position `offset`.

        Returns (completed_steps [(start, end_exclusive)], carry_start, n_fallback).
        The trailing unfinished segment is NOT returned as a step (carry-over).
        The last token's boundary_after look-ahead for markers is unknown, so a
        marker-based boundary after the final token is never declared.
        """
        texts = [self.tok_str(t) for t in ids]
        steps, start, n_fb = [], 0, 0
        n = len(texts)
        for i in range(n):
            cur = i - start + 1                # length of the step currently being built
            if self.boundary_after(texts, i, cur):
                steps.append((offset + start, offset + i + 1))   # close step [start, i]
                start = i + 1
            elif cur >= self.cfg.max_len:      # no natural boundary: forced split, counted
                steps.append((offset + start, offset + i + 1))
                start = i + 1
                n_fb += 1
        # Tokens after the last boundary are an unfinished step ("carry"); they stay
        # in the protected buffer until a later boundary completes them.
        return steps, offset + start, n_fb


def boundary_prf(pred_bounds: Sequence[int], gold_bounds: Sequence[int], tol: int = 1):
    """Boundary precision/recall/F1 with +-tol token tolerance (greedy matching)."""
    gold = sorted(gold_bounds)
    used = [False] * len(gold)                 # each gold boundary may be matched once
    tp = 0
    for p in sorted(pred_bounds):
        for j, g in enumerate(gold):
            if not used[j] and abs(p - g) <= tol:   # predicted within +-tol tokens = true positive
                used[j] = True
                tp += 1
                break
    prec = tp / max(1, len(pred_bounds))
    rec = tp / max(1, len(gold))
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return dict(precision=prec, recall=rec, f1=f1, tp=tp, n_pred=len(pred_bounds), n_gold=len(gold))

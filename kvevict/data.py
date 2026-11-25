"""Benchmarks: GSM8K, MATH-500, stated-once diagnostic set (11.3b), passkey sanity check."""
from __future__ import annotations

import random
from typing import Dict, List

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def build_prompt_ids(tokenizer, question: str) -> List[int]:
    """R1-Distill usage: no system prompt, instructions in the user turn."""
    msgs = [{"role": "user", "content": question + SUFFIX}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return list(ids)


def load_gsm8k(split="test", n=None, seed=0) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    # GSM8K answers end with "#### <number>"; keep only that number (commas removed).
    rows = [dict(problem_id=f"gsm8k-{split}-{i}", dataset="gsm8k", question=r["question"],
                 gold=r["answer"].split("####")[-1].strip().replace(",", ""))
            for i, r in enumerate(ds)]
    if n is not None and n < len(rows):
        rows = random.Random(seed).sample(rows, n)   # seeded subsample -> same 200 problems every run
    return rows


def load_math500(n=None, seed=0) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [dict(problem_id=f"math500-{r['unique_id']}", dataset="math500", question=r["problem"],
                 gold=r["answer"], level=r.get("level"), subject=r.get("subject"))
            for r in ds]
    if n is not None and n < len(rows):
        rows = random.Random(seed).sample(rows, n)
    return rows


# ------------------------------------------------------------------ stated-once (11.3b)
DELAYS = {"short": 1, "medium": 3, "long": 6}


def _mod_chain(rng, iters):
    """Build a short modular-arithmetic chain; returns (instruction text, final value X).

    The chain is easy to follow but tedious to redo, so a model that loses X from
    its cache must either fail or spend many extra tokens re-deriving it.
    """
    x0, a, c, mod = rng.randint(2, 40), rng.randint(2, 9), rng.randint(1, 30), 97
    x = x0
    for _ in range(iters):
        x = (a * x + c) % mod
    text = (f"start with {x0}; then {iters} times in a row replace the current number n by "
            f"({a} * n + {c}) mod {mod}")
    return text, x


def make_stated_once(n_per_cell: int = 5, seed: int = 0, iters: int = 4) -> List[Dict]:
    """Delayed derived-value dependencies, 2 x 3 x 2 x 2 design.

    info_type : 'derived' (X computed by a mod-arithmetic chain, NOT in the prompt) or
                'stated' (X written in the prompt: control where prompt pinning protects it)
    delay     : short/medium/long = 1/3/6 distractor tasks between X and its use
    dependency: distractors independent, or each uses the previous task's result
    repetition: 'once' (X used only at the end) or 'repeated' (a middle task also uses X)
    The final answer is X + d. The chain is costly to recompute, so a lost X shows up
    as an error or as length inflation (re-derivation), both of which we log.
    """
    rng = random.Random(seed)
    out = []
    for info in ("derived", "stated"):
        for delay, nd in DELAYS.items():
            for dep in ("independent", "dependent"):
                for rep in ("once", "repeated"):
                    for j in range(n_per_cell):
                        chain, X = _mod_chain(rng, iters)
                        lines = []
                        if info == "derived":
                            lines.append(f"Task 1: Compute the number X as follows: {chain}. The final number is X.")
                        else:
                            lines.append(f"Task 1: The number X is {X}. Remember it.")
                        prev = None
                        mid = (nd + 1) // 2
                        for t in range(nd):
                            u, v, w = rng.randint(11, 99), rng.randint(3, 19), rng.randint(5, 200)
                            if rep == "repeated" and t == mid - 1:
                                lines.append(f"Task {t + 2}: Compute X * {v} + {w}.")
                                prev = None
                                continue
                            if dep == "dependent" and prev is not None:
                                lines.append(f"Task {t + 2}: Take the result of Task {t + 1}, multiply it by {v} and add {w}.")
                            else:
                                lines.append(f"Task {t + 2}: Compute {u} * {v} + {w}.")
                            prev = True
                        d = rng.randint(100, 900)
                        lines.append(f"Final task: Compute X + {d}, where X is the number from Task 1.")
                        q = ("Solve the tasks below in order and show your work for each one. "
                             "Your final answer must be only the result of the final task.\n\n" + "\n".join(lines))
                        out.append(dict(problem_id=f"so-{info}-{delay}-{dep}-{rep}-{j}", dataset="stated_once",
                                        question=q, gold=str(X + d), X=X, info_type=info, delay=delay,
                                        dependency=dep, repetition=rep))
    return out


def make_passkey(n: int = 20, seed: int = 0, filler_sentences: int = 60) -> List[Dict]:
    """Short retrieval sanity check: the fact IS in the prompt, so pinning should protect it."""
    rng = random.Random(seed)
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    rows = []
    for i in range(n):
        key = rng.randint(10000, 99999)
        pos = rng.randint(0, filler_sentences)
        parts = [filler] * filler_sentences
        parts.insert(pos, f"The pass key is {key}. Remember it. {key} is the pass key. ")
        q = "There is a pass key hidden in the following text. Find it.\n" + "".join(parts) + "\nWhat is the pass key?"
        rows.append(dict(problem_id=f"passkey-{i}", dataset="passkey", question=q, gold=str(key)))
    return rows

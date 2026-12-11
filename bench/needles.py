"""Deterministic multi-needle-in-a-haystack generator + recall grader.

Haystack is synthetic, seeded prose (no external corpus), so prompts are
byte-identical across runs and machines. Needles are "<name>'s access code is
<7 digits>." facts inserted at evenly spread depths. Prompt length is targeted
in *real tokenizer tokens* (the full chat-templated prompt is re-tokenized and
reported exactly).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

_SUBJ = [
    "The committee",
    "A small team",
    "The river authority",
    "Our auditor",
    "The night shift",
    "A visiting engineer",
    "The archive office",
    "The harbor master",
    "A local farmer",
    "The museum curator",
    "The weather station",
    "A junior analyst",
    "The bakery owner",
    "The rail operator",
    "A graduate student",
    "The city council",
]
_VERB = [
    "reviewed",
    "postponed",
    "documented",
    "inspected",
    "approved",
    "questioned",
    "repainted",
    "measured",
    "catalogued",
    "rescheduled",
    "summarized",
    "replaced",
    "translated",
    "audited",
    "photographed",
    "rebuilt",
]
_OBJ = [
    "the north bridge",
    "the quarterly report",
    "an old lighthouse",
    "the irrigation plan",
    "a shipment of tiles",
    "the spring schedule",
    "the parking survey",
    "a broken clock",
    "the library roof",
    "the tide tables",
    "a set of maps",
    "the budget draft",
    "the orchard fence",
    "a batch of letters",
    "the signal cables",
    "the ferry timetable",
]
_TAIL = [
    "before the rain started",
    "after a long debate",
    "without much fuss",
    "for the third time this year",
    "while the market was closed",
    "under bright lights",
    "with help from volunteers",
    "late on a Tuesday",
    "as the fog lifted",
    "despite the cold wind",
    "in under an hour",
    "following the new guidelines",
]
NAMES = [
    "Marigold",
    "Thaddeus",
    "Ophelia",
    "Bartholomew",
    "Wilhelmina",
    "Cornelius",
    "Philippa",
    "Ignatius",
    "Rosalind",
    "Leopold",
    "Henrietta",
    "Ambrose",
]


def _sentence(rng: random.Random) -> str:
    return f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_TAIL)}."


def _paragraph(rng: random.Random) -> str:
    return " ".join(_sentence(rng) for _ in range(rng.randint(4, 7)))


@dataclass
class NeedleCase:
    target_tokens: int
    prompt_text: str
    needles: dict[str, str]
    depths: list[float]
    question: str
    meta: dict = field(default_factory=dict)


QUESTION = (
    "Above is a long document. Hidden in it are several sentences of the form "
    '"<Name>\'s access code is <number>." List every access code you found as '
    "lines of the form `Name: number`, and nothing else."
)


def make_case(
    tokenizer_count,
    target_tokens: int,
    n_needles: int = 4,
    seed: int = 1234,
    overhead_tokens: int = 64,
) -> NeedleCase:
    """tokenizer_count(text)->int counts tokens of the *full user message*."""
    if not 1 <= n_needles <= len(NAMES) or target_tokens < 1:
        raise ValueError(f"positive context and 1 to {len(NAMES)} needles required")
    rng = random.Random(seed * 1_000_003 + target_tokens)
    names = rng.sample(NAMES, n_needles)
    needles = {n: f"{rng.randint(1_000_000, 9_999_999)}" for n in names}
    depths = [(i + 1) / (n_needles + 1) for i in range(n_needles)]

    # Build paragraphs with per-paragraph token counts until we cover the budget.
    budget = target_tokens - overhead_tokens - tokenizer_count(QUESTION)
    paras, counts, total = [], [], 0
    while total < budget:
        p = _paragraph(rng)
        c = tokenizer_count(p + "\n\n")
        paras.append(p)
        counts.append(c)
        total += c

    def assemble(k: int) -> str:
        body = paras[:k]
        # insert needles at depth positions (paragraph granularity)
        for name, d in sorted(zip(names, depths, strict=True), key=lambda x: -x[1]):
            pos = max(1, min(len(body) - 1, round(d * len(body))))
            body.insert(pos, f"{name}'s access code is {needles[name]}.")
        return "\n\n".join(body) + "\n\n" + QUESTION

    # Trim paragraphs from the end until the real count fits the target.
    k = len(paras)
    text = assemble(k)
    while k > 2 and tokenizer_count(text) > target_tokens - overhead_tokens:
        excess = tokenizer_count(text) - (target_tokens - overhead_tokens)
        avg = max(1, total // len(paras))
        k -= max(1, excess // avg)
        text = assemble(k)
    return NeedleCase(
        target_tokens, text, needles, depths, QUESTION, meta={"seed": seed, "n_paragraphs": k}
    )


def grade(case: NeedleCase, output: str) -> dict:
    if not case.needles:
        raise ValueError("cannot grade an empty needle set")
    found = {}
    for name, code in case.needles.items():
        pair = rf"\b{re.escape(name)}(?:['’]s access code is|\s*:)\s*{code}\b"
        found[name] = bool(re.search(pair, output, re.IGNORECASE))
    hits = sum(found.values())
    # false positives: 7-digit numbers that are not needles
    nums = set(re.findall(r"\b\d{7}\b", output))
    fp = sorted(nums - set(case.needles.values()))
    return {
        "recall": hits / len(case.needles),
        "hits": hits,
        "n": len(case.needles),
        "found": found,
        "false_positives": fp,
    }

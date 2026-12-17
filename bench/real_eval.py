"""Blind document ingestion and strict visible short answers on mixed prose and code."""

import argparse
import json
import random
import re
import time
from pathlib import Path

from bench import telemetry as tm
from bench.adapters import InklingKVAdapter
from bench.document import split_chat
from bench.io_utils import sha256_tokens
from bench.real_corpus import HASHES, background
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock

SEEDS = (27183, 55217, 70439, 11681, 83903)
DEPTHS = (0.02, 0.217, 0.448, 0.548, 0.768, 0.976)
SITES = [
    "Redwood",
    "Cobalt",
    "Alpine",
    "Orchid",
    "Falcon",
    "Juniper",
    "Willow",
    "Indigo",
    "Birch",
    "Maple",
    "Copper",
    "Lotus",
]
TEAMS = [
    "Cedar",
    "Aspen",
    "Coral",
    "Atlas",
    "Pearl",
    "Bronze",
    "Flint",
    "Jade",
    "Laurel",
    "Iris",
    "Finch",
    "Mist",
]
FORMATS = {
    "bf16": (None, None, 64),
    "8": (8, 8, 64),
    "4": (4, 4, 32),
    "k8v4": (8, 4, 32),
    "k4v8": (4, 8, 32),
}
BUDGET = 64


class DocumentAdapter(InklingKVAdapter):
    """Keep mixed-width sessions isolated from symmetric snapshots and reference SDPA."""

    def __init__(self, format_name):
        k, v, group = FORMATS[format_name]
        super().__init__(
            DEFAULT_MODEL,
            revision=DEFAULT_REVISION,
            kv_bits=k,
            kv_group_size=group,
            attention="sampled",
        )
        self.value_bits = v

    def _make_cache(self):
        if self.value_bits == self.kv_bits:
            return super()._make_cache()
        if self.attention != "sampled":
            raise ValueError("mixed precision requires sampled attention in this probe")
        from mlx_vlm.models.cache import CacheList

        from inkling_kv import GlobalQuantizedKVCache

        caches = super()._make_cache()
        for i, entry in enumerate(caches):
            kv, conv = entry.caches
            if isinstance(kv, GlobalQuantizedKVCache):
                caches[i] = CacheList(
                    GlobalQuantizedKVCache(
                        kv.capacity, kv.group_size, bits=kv.bits, value_bits=self.value_bits
                    ),
                    conv,
                )
        return caches

    def _snapshot_identity(self, prompt_sha256=None):
        if self.value_bits != self.kv_bits:
            raise ValueError("asymmetric KV is in-memory only")
        return super()._snapshot_identity(prompt_sha256)


def tasks(seed):
    rng = random.Random(seed)
    sites = rng.sample(SITES, 6)
    teams = rng.sample(TEAMS, 6)
    codes = rng.sample(range(100000, 1000000), 6)
    records, questions = [], []
    for i, (site, team, code) in enumerate(zip(sites, teams, codes, strict=True)):
        depth = DEPTHS[i] + rng.uniform(-0.01, 0.01)
        remote = (
            DEPTHS[(i + 3) % 6]
            + (0.023 if (i + 3) % 6 < 3 else -0.023)
            + rng.uniform(-0.005, 0.005)
        )
        records.extend(
            [
                (depth, f"The {site} depot's inventory number is {code}."),
                (remote, f"Team {team} is assigned to the {site} depot."),
            ]
        )
        questions.extend(
            [
                ("lookup", [depth], f"What is the inventory number of the {site} depot?", code),
                (
                    "join",
                    [remote, depth],
                    f"What is the inventory number of the depot assigned to Team {team}?",
                    code,
                ),
            ]
        )
    for i in range(3):
        j = i + 3
        a, b = rng.sample([sites[i], sites[j]], 2)
        questions.append(
            (
                "maximum",
                [questions[i * 2][1][0], questions[j * 2][1][0]],
                f"Which inventory number is larger, the one at the {a} depot "
                f"or the one at the {b} depot? Give the larger number.",
                max(codes[i], codes[j]),
            )
        )
    rng.shuffle(questions)
    return sorted(records), questions


def make_case(adapter, folder, target, seed):
    intro, question = split_chat(adapter, "Use the following collection as reference material.")
    records, questions = tasks(seed)
    queries = []
    for kind, depths, q, answer in questions:
        suffix = question(
            "\n\n" + q + " Reply with only the six digits, without explanation.", direct=True
        )
        suffix += adapter.tokenizer.encode("Answer:", add_special_tokens=False)
        queries.append(
            dict(kind=kind, depths=depths, question=q, answer=str(answer), suffix=suffix)
        )
    n = target - max(len(q["suffix"]) for q in queries) - BUDGET
    inserts = [
        (int(n * d), adapter.tokenizer.encode("\n\n" + text + "\n\n", add_special_tokens=False))
        for d, text in records
    ]
    filler = background(folder, n - len(intro) - sum(len(t) for _, t in inserts), seed)
    doc = intro.copy()
    cursor = 0
    for pos, ids in inserts:
        count = pos - len(doc)
        if count <= 0:
            raise ValueError("records overlap")
        doc.extend(filler[cursor : cursor + count])
        cursor += count
        doc.extend(ids)
    doc.extend(filler[cursor:])
    if len(doc) != n or any(doc[i : i + len(t)] != t for i, t in inserts):
        raise ValueError("lost document entry")
    return doc, queries, records


def score(text, answer, ended):
    """A single visible number. Reject reasoning, extra guesses and truncation."""
    text = text.removesuffix("<|end_message|>")
    if not ended or not re.fullmatch(r"\s*[0-9]{3},?[0-9]{3}\.?\s*", text):
        return False
    return text.strip().removesuffix(".").replace(",", "") == answer


def decimal_vocabulary(tokenizer):
    """No document or label inputs. All million six-digit strings are possible."""
    encode = tokenizer.encode
    triples = [f"{i:03d}" for i in range(1000)]
    parts = [encode(text, add_special_tokens=False) for text in triples]
    space = encode(" ", add_special_tokens=False)
    if (
        len(space) != 1
        or any(len(row) != 1 for row in parts)
        or len({row[0] for row in parts}) != 1000
    ):
        raise ValueError("expected Mini decimal vocabulary")
    if any(tokenizer.decode(row) != s for s, row in zip(triples, parts, strict=True)):
        raise ValueError("decimal tokens must roundtrip")
    return space[0], [row[0] for row in parts]


def decimal_answer(adapter, space, allowed):
    """Continue the visible 'Answer:' prefix with a space and two greedy triples."""
    import mlx.core as mx

    current = mx.array([[space]], dtype=mx.int32)
    outputs = []
    for _ in range(2):
        scores = adapter._step_logits(current)[0, -1]
        current = allowed[mx.argmax(scores[allowed])].reshape(1, 1)
        outputs.append(current)
    mx.eval(outputs, [entry.state for entry in adapter.cache])
    ids = [int(row.item()) for row in outputs]
    return adapter.tokenizer.decode(ids, skip_special_tokens=False), ids


def run_case(adapter, folder, target, seed):
    import mlx.core as mx

    start = time.perf_counter()
    doc, queries, records = make_case(adapter, folder, target, seed)
    report: dict = dict(
        target=target,
        seed=seed,
        document_tokens=len(doc),
        records=records,
        prompt_sha256=sha256_tokens(doc),
        prepare_s=time.perf_counter() - start,
    )
    space, triples = decimal_vocabulary(adapter.tokenizer)
    allowed = mx.array(triples, dtype=mx.int32)
    mx.eval(allowed)
    tm.mlx_reset_peak()
    snap = tm.Snapshot()
    with adapter.document(doc, progress=True) as build:
        report.update(build=build, prefill_telemetry=snap.finish(), cache=adapter.kv_nbytes())
        print(
            f"    {build['ready_s']:.2f}s ready, {len(queries)} independent questions", flush=True
        )
        for q in queries:
            start = time.perf_counter()
            pre = adapter.prefill(doc + q["suffix"])
            wall = time.perf_counter() - start
            if pre["reused_tokens"] != len(doc):
                raise RuntimeError("document not restored")
            start = time.perf_counter()
            number, ids = decimal_answer(adapter, space, allowed)
            decimal_s = time.perf_counter() - start
            # Rewind independently before measuring unconstrained generation.
            again = adapter.prefill(doc + q["suffix"])
            if again["first_token"] != pre["first_token"]:
                raise RuntimeError("replay diverged before decoding")
            out = adapter.decode(BUDGET, stop_at_eos=True)
            eos = out["eos_index"]
            text = adapter.tokenizer.decode(out["tokens"][:eos], skip_special_tokens=False)
            q.update(
                output=text,
                free_hit=score(text, q["answer"], eos is not None),
                number=number,
                number_tokens=ids,
                decimal_s=decimal_s,
                hit=number == q["answer"],
                decode=out,
                question_wall_s=wall,
                prefill=pre,
            )
    report.update(questions=queries, telemetry=snap.finish())
    report["hits"] = {
        kind: sum(q["hit"] for q in queries if q["kind"] == kind)
        for kind in ("lookup", "join", "maximum")
    }
    report["free_hits"] = {
        kind: sum(q["free_hit"] for q in queries if q["kind"] == kind)
        for kind in ("lookup", "join", "maximum")
    }
    print(report["hits"], report["telemetry"]["vm"]["swapouts"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=Path("results/raw/real/corpus"))
    p.add_argument(
        "--context", type=int, choices=(8192, 131072, 262144, 524288, 1048576), required=True
    )
    p.add_argument("--format", choices=FORMATS, required=True)
    p.add_argument("--schedule", choices=("full", "uniform"), default="full")
    p.add_argument("--terminal-kv", action="store_true")
    p.add_argument("--correction", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    if args.correction and args.schedule != "uniform":
        p.error("KV correction requires the uniform schedule")
    seeds = args.seeds or list(SEEDS[: 3 if args.context == 1048576 else 5])
    if len(set(seeds)) != len(seeds):
        p.error("duplicate seed")
    args.out.mkdir(parents=True, exist_ok=True)
    with GpuLock():
        if args.schedule == "full":
            adapter = DocumentAdapter(args.format)
        else:
            if args.format != "4":
                p.error("experimental schedules require plain 4-bit")
            from bench.real_schedule import UniformAdapter

            adapter = UniformAdapter(args.correction)
        if args.terminal_kv and (args.schedule != "full" or args.format != "4"):
            p.error("terminal KV requires the full 4-bit schedule")
        adapter.terminal_kv = args.terminal_kv
        try:
            header = dict(
                **tm.git_info(),
                machine=tm.machine_info(),
                model=DEFAULT_MODEL,
                revision=DEFAULT_REVISION,
                format=args.format,
                schedule=args.schedule,
                terminal_kv=args.terminal_kv,
                correction_sha256=getattr(getattr(adapter, "correction", None), "sha256", None),
                group=adapter.kv_group_size,
                key_bits=adapter.kv_bits,
                value_bits=adapter.value_bits,
                budget=BUDGET,
                protocol="decimal-and-free-v1",
                corpus=HASHES,
                seeds=seeds,
                attention=adapter.attention,
            )
            adapter.load()
            adapter.generate(adapter.encode_chat("Hello"), 8)
            adapter.reset()
            for seed in seeds:
                path = args.out / f"{args.context}-{args.format}-{seed}.json"
                if path.exists():
                    raise FileExistsError(path)
                print(f"{args.format} {args.context} seed {seed}", flush=True)
                row = run_case(adapter, args.corpus, args.context, seed)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(**header, **row), allow_nan=False) + "\n")
                tmp.replace(path)
                adapter.reset()
        finally:
            adapter.close()


if __name__ == "__main__":
    main()

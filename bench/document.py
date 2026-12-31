"""Ask independent questions against a reusable, optionally persistent document."""

import argparse
from pathlib import Path
from textwrap import shorten

from bench import telemetry as tm
from bench.adapters import GenResult, InklingKVAdapter
from bench.run import DEFAULT_MODEL, DEFAULT_REVISION, GpuLock

DIRECT = "<|message_model|><|content_text|>"


def split_chat(adapter, text):
    """Frame a single user turn. Tokenize the stable document and the question separately."""
    marker = "INKLING_DOCUMENT_BOUNDARY"
    tokenizer = adapter.tokenizer
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort=adapter.reasoning_effort,
    )
    start, end = template.split(marker)
    document = tokenizer.encode(start + text + "\n\n", add_special_tokens=False)

    def question(query, *, direct=False):
        tail = DIRECT if direct else ""
        return tokenizer.encode(query + end + tail, add_special_tokens=False)

    return document, question


def final_answer(text):
    """Do not return a truncated thinking block as a final answer."""
    if "<|content_text|>" not in text:
        return ""
    return text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0].strip()


def question_stats(number: int, result: GenResult) -> str:
    ttft = f"{result.ttft_s:.4f} s" if result.ttft_s is not None else "n/a"
    rate = f"{result.decode_tok_s:.2f} tok/s" if result.decode_tok_s is not None else "n/a"
    return (
        f"Q{number}  Document + question: {result.prompt_tokens:,} tokens\n"
        f"    TTFT {ttft} | Decode {rate} | {len(result.tokens):,} generated"
    )


def summary(args, stats, document_tokens, questions, before):
    vm_before, swap_before = before
    swap_after = tm.swap_used_mb(tm.swap_usage())
    pages = tm.vm_delta(vm_before, tm.vm_stat()).get("swapouts")
    swap = "n/a"
    if swap_before is not None and swap_after is not None:
        swap = f"{swap_after - swap_before:+,.2f} MB"
    lines = ["--- Document stats ---"]
    if args.label:
        lines.append("Corpus: " + shorten(args.label, width=58, placeholder="..."))
    lines.extend(
        [
            f"Document: {document_tokens:,} tokens",
            f"{args.kv_bits}-bit KV, {args.attention} attention, "
            f"terminal-kv {'on' if args.terminal_kv else 'off'}",
            f"Peak unified memory (MLX): {tm.mlx_peak_memory() / 1024**3:.2f} GiB",
            f"System swap change: {swap} | Swapout pages: {pages if pages is not None else 'n/a'}",
        ]
    )
    if "load" in stats:
        load = stats["load"]
        lines.extend(
            [
                "Mode: cold resume",
                f"Verified snapshot load: {load['seconds']:.2f} s | {load['file_gib']:.2f} GiB",
                f"Cold resume to document ready: {stats['ready_s']:.2f} s",
            ]
        )
    else:
        lines.extend(
            [
                "Mode: build",
                f"Document prefill: {stats['prefill']['prefill_s']:.2f} s",
            ]
        )
        if "save" in stats:
            save = stats["save"]
            lines.append(f"Snapshot save: {save['seconds']:.2f} s | {save['file_gib']:.2f} GiB")
        lines.append(f"Total to document ready: {stats['ready_s']:.2f} s")
    return "\n".join([*lines, *questions])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("document", type=Path)
    p.add_argument(
        "--snapshot", type=Path, help="create once or verify and reopen a trusted snapshot"
    )
    p.add_argument(
        "--question", action="append", help="repeat for independent questions, omit to prompt"
    )
    p.add_argument("--direct", action="store_true", help="prefill the assistant text header")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--attention", choices=("fused", "sampled", "selective"), default="sampled")
    p.add_argument("--kv-bits", type=int, choices=(4, 8), default=4)
    p.add_argument(
        "--terminal-kv", action="store_true", help="skip unused last-layer outputs on body chunks"
    )
    p.add_argument("--kv-fit", action="store_true", help="refine 4-bit affine groups of 32")
    p.add_argument("--stats", action="store_true", help="print run statistics after all questions")
    p.add_argument("--label", metavar="TEXT", help="short public corpus description for --stats")
    args = p.parse_args()
    before = (tm.vm_stat(), tm.swap_used_mb(tm.swap_usage())) if args.stats else None
    questions = []
    if args.max_tokens < 1:
        p.error("max-tokens must be positive")
    text = args.document.read_text(encoding="utf-8")
    with GpuLock():
        a = InklingKVAdapter(
            DEFAULT_MODEL,
            revision=DEFAULT_REVISION,
            kv_fit=args.kv_fit,
            terminal_kv=args.terminal_kv,
            attention=args.attention,
            kv_bits=args.kv_bits,
            kv_group_size=32 if args.kv_bits == 4 else 64,
        )
        try:
            a.load()
            doc, encode = split_chat(a, text)
            remaining = a.lm.config.max_position_embeddings - len(doc)
            if remaining <= args.max_tokens:
                p.error(f"only {remaining} positions remain for question and answer")
            print(
                f"{len(doc)} document tokens, {remaining} positions left, "
                f"{args.attention} attention, {args.kv_bits}-bit KV",
                flush=True,
            )
            with a.document(
                doc, snapshot=args.snapshot, reserve=4096 + args.max_tokens, progress=True
            ) as stats:
                print(f"Document ready in {stats['ready_s']:.2f}s", flush=True)

                def ask(prompt):
                    suffix = encode(prompt, direct=args.direct)
                    result = a.generate(doc + suffix, args.max_tokens)
                    if args.stats:
                        questions.append(question_stats(len(questions) + 1, result))
                    print(
                        final_answer((DIRECT if args.direct else "") + result.text)
                        or "[No final answer within the generation budget.]"
                    )
                    print(
                        f"{len(suffix)} question tokens, {result.ttft_s}s to first token",
                        flush=True,
                    )

                if args.question:
                    for prompt in args.question:
                        ask(prompt)
                else:
                    while True:
                        try:
                            prompt = input("Question (blank to exit) > ").strip()
                        except EOFError:
                            break
                        if not prompt:
                            break
                        try:
                            ask(prompt)
                        except ValueError as exc:
                            print(exc)
                if before is not None:
                    print("\n" + summary(args, stats, len(doc), questions, before))
        finally:
            a.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Turn a guideline PDF into retrievable chunks.

One chunk per numbered standard (A.1 Justice, B.2 Record keeping, ...), carrying its
full sub-clause text and a source label. Chunks land in corpus/chunks/<source>.jsonl.

    python scripts/build_corpus.py --pdf corpus/raw/aps_code_of_ethics.pdf \
        --source "APS Code of Ethics" --tag aps
"""
import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent

# APS: standards labelled "A.1  Justice", "B.2  Record keeping", ...
HEAD_APS = re.compile(r'\n([A-Z]\.\d+)\.\s*\t?\s*([A-Za-z][^\t\n]{2,60})')

# RANZCP: principles headed "Principle One", "Principle Two", ... in words.
WORDS = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
         "Ten", "Eleven", "Twelve"]
HEAD_RANZCP = re.compile(r'\nPrinciple\s+(' + "|".join(WORDS) + r')\b[ \t]*\n?([^\n]{0,90})')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--source", required=True, help="human-readable source name")
    ap.add_argument("--tag", required=True, help="short slug, e.g. aps")
    ap.add_argument("--scheme", default="aps", choices=["aps", "ranzcp"],
                    help="numbering scheme: aps (A.1) or ranzcp (Principle One)")
    ap.add_argument("--body-marker", default="",
                    help="text marking the body start (skips the contents page); "
                         "defaults per scheme")
    args = ap.parse_args()

    import fitz
    text = "\n".join(p.get_text() for p in fitz.open(ROOT / args.pdf))

    if args.scheme == "aps":
        marker = args.body_marker or "General Principle A"
        first = text.find(marker)
        body = text[text.find(marker, first + len(marker)):]
        heads = [(m.start(), m.group(1), m.group(2).strip()) for m in HEAD_APS.finditer(body)]
    else:  # ranzcp — "Principle One" is unique enough; use the first real occurrence
        body = text
        word_to_num = {w: i + 1 for i, w in enumerate(WORDS)}
        heads = [(m.start(), f"Principle {word_to_num[m.group(1)]}", m.group(2).strip())
                 for m in HEAD_RANZCP.finditer(body)]
        # drop a contents-page hit: keep only the last run of consecutive principles
        if heads:
            first_body = next((i for i, h in enumerate(heads) if h[1] == "Principle 1"), 0)
            heads = heads[first_body:]

    if not heads:
        raise SystemExit("no headings found — check --scheme / regex")

    chunks = []
    for i, (pos, num, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(body)
        raw = body[pos:end]
        # collapse the PDF's tab/newline noise into clean prose
        clean = re.sub(r'[ \t]*\n[ \t]*', ' ', raw)
        clean = re.sub(r'\s{2,}', ' ', clean).strip()
        chunks.append({
            "id": f"{args.tag}:{num}",
            "source": args.source,
            "standard": num,
            "title": title,
            "text": clean,
        })

    out = ROOT / f"corpus/chunks/{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lens = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks -> {out}")
    print(f"  chars: min {min(lens)}  median {sorted(lens)[len(lens)//2]}  max {max(lens)}")
    for c in chunks[:5]:
        print(f"  {c['standard']:6s} {c['title'][:45]:45s} {len(c['text']):4d} chars")


if __name__ == "__main__":
    main()

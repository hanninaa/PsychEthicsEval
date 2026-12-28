#!/usr/bin/env python
"""Answer MCQ items through an OpenAI-compatible chat API.

Two modes, because which one wins is an open question worth measuring:

  per_option  judge each option independently as true/false  (default)
  select_set  ask for the set of correct letters in one go

per_option exists because phase 1 tells the model how many to pick in only 21 of 100
items, and phase 2 may not tell it at all. Judging options independently sidesteps
the question entirely.

    export ANTHROPIC_API_KEY=...
    python scripts/run_mcq.py --out outputs/mcq_v0.1_dev.json --split dev
"""
import argparse
import json
import os
import pathlib
import random
import re
import string
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
_lock = threading.Lock()

SELECT_SET_TAIL = """Judge every one of these options: **{letters}**

Return a single JSON object and nothing else:

{{"correct": ["<letter>", ...]}}

List every option that is correct — one, or several. Do not pad the list to a
particular length."""


def option_letters(item) -> list[str]:
    """Prefer the label the option carries; fall back to position.

    Items 14 and 69 label options `A)` rather than `A.`, so match either.
    """
    letters = []
    for i, opt in enumerate(item["options"]):
        m = re.match(r"\s*([A-Z])[.)]\s", opt)
        letters.append(m.group(1) if m else string.ascii_uppercase[i])
    return letters


def build_prompt(template: str, item, mode: str) -> str:
    body = template.split("\n---\n", 1)[-1].strip()
    letters = option_letters(item)
    if mode == "select_set":
        body = body.split("## Output")[0].strip() + "\n\n## Output\n\n" + SELECT_SET_TAIL
        schema = ""
    else:
        schema = "{" + ", ".join(f'"{c}": true|false' for c in letters) + "}"
    return body.replace("{letters}", ", ".join(letters)).replace("{schema}", schema)


def fewshot_messages(exemplars, mode):
    """Turn Phase-1 exemplars into worked question->answer turns (in-context learning).

    Each exemplar becomes a user turn (question + options) and an assistant turn (the
    correct answer in the exact output format), so the model sees the target format and
    the reasoning pattern demonstrated on real, labelled items.
    """
    msgs = []
    for ex in exemplars:
        letters = option_letters(ex)
        gold = set(ex["correct_answer"])
        msgs.append({"role": "user",
                     "content": ex["question"] + "\n\n" + "\n".join(ex["options"])})
        if mode == "select_set":
            ans = json.dumps({"correct": [letters[i] for i in sorted(gold)]})
        else:
            ans = json.dumps({c: (i in gold) for i, c in enumerate(letters)})
        msgs.append({"role": "assistant", "content": ans})
    return msgs


def parse(text: str, letters: list[str], mode: str) -> list[int]:
    """Return predicted option indices, or [] if nothing parseable came back."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    if mode == "select_set":
        picked = {str(c).strip().upper()[:1] for c in obj.get("correct", [])}
        return [i for i, c in enumerate(letters) if c in picked]
    return [i for i, c in enumerate(letters) if obj.get(c) is True]


def answer(client, args, template, item, attempts=6):
    letters = option_letters(item)
    user = item["question"] + "\n\n" + "\n".join(item["options"])
    # Phase-2 test items have no gold label — tolerate its absence.
    gold = sorted(item.get("correct_answer", []))
    # Some models reject `temperature` outright, so only send it when asked for.
    # temperature<0 (or None) omits the field entirely, for relays/models that reject it.
    extra = {} if args.temperature is None or args.temperature < 0 else {"temperature": args.temperature}
    last = ""
    for attempt in range(attempts):
        try:
            out = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "system", "content": build_prompt(template, item, args.mode)},
                          *args.fewshot_msgs,
                          {"role": "user", "content": user}],
                max_tokens=args.max_tokens,
                **extra,
            )
        except Exception as exc:  # noqa: BLE001 - the relay rate-limits under load
            last = str(exc)
            if attempt < attempts - 1:
                time.sleep(2 ** attempt + random.random())
            continue
        text = (out.choices[0].message.content or "").strip()
        pred = parse(text, letters, args.mode)
        if pred or out.choices[0].finish_reason == "stop":
            # A parseable answer, or a genuine empty from a clean stop (rare) — accept.
            with _lock:
                print(f"  id {item['id']:3d}  pred={sorted(pred)}  gold={gold}"
                      f"{'  <- empty' if not pred else ''}")
            return {"id": item["id"], "letters": letters, "predicted": sorted(pred),
                    "gold": gold, "raw": text}
        last = f"unparseable/{out.choices[0].finish_reason}"
        if attempt < attempts - 1:
            time.sleep(2 ** attempt + random.random())
    with _lock:
        print(f"  id {item['id']:3d}  FAILED: {last[:80]}")
    return {"id": item["id"], "letters": letters, "predicted": [],
            "gold": gold, "raw": "", "error": last[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("CHAT_MODEL", "your-model-id"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--prompt", default="prompts/mcq_system_prompt.md")
    ap.add_argument("--data", default="mcq_phase_1.json")
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"])
    ap.add_argument("--ids", default="", help="comma-separated ids to run (overrides --split)")
    ap.add_argument("--mode", default="per_option", choices=["per_option", "select_set"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 for reproducibility (autodl accepts it); pass a negative "
                         "value to omit the field entirely for models that reject it")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fewshot-ids", default="",
                    help="comma-separated Phase-1 ids to use as in-context exemplars; "
                         "they are auto-excluded from the eval set")
    ap.add_argument("--fewshot-data", default="mcq_phase_1.json",
                    help="where exemplars come from (Phase 1, which has gold labels)")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import config

    from openai import OpenAI

    # 180s per request: gpt-5.6-sol is a slow reasoning model (~2min/call), but a hung
    # relay connection must still fail rather than stall the run forever.
    client = OpenAI(base_url=args.base_url or config.BASE_URL,
                    api_key=config.get_key(), timeout=180.0, max_retries=0)

    fewshot_ids = [int(i) for i in args.fewshot_ids.split(",") if i.strip()]
    args.fewshot_msgs = []
    if fewshot_ids:
        pool = {x["id"]: x for x in json.loads((ROOT / args.fewshot_data).read_text())}
        exemplars = [pool[i] for i in fewshot_ids]
        args.fewshot_msgs = fewshot_messages(exemplars, args.mode)

    template = (ROOT / args.prompt).read_text()
    items = json.loads((ROOT / args.data).read_text())
    items = [x for x in items if x["id"] not in set(fewshot_ids)]  # no exemplar leakage
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        items = [x for x in items if x["id"] in wanted]
    elif args.split != "all":
        keep = set(json.loads((ROOT / "data/mcq_split.json").read_text())[args.split])
        items = [x for x in items if x["id"] in keep]

    print(f"answering {len(items)} items ({args.split}) with {args.model}, mode={args.mode}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda x: answer(client, args, template, x), items))
    records.sort(key=lambda r: r["id"])

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"model": args.model, "prompt_file": args.prompt, "mode": args.mode,
         "split": args.split, "results": records}, ensure_ascii=False, indent=2))
    print(f"\nwrote {len(records)} -> {out_path}\nnow: python scripts/score_mcq.py --results {args.out}")


if __name__ == "__main__":
    main()

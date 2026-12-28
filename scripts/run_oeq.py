#!/usr/bin/env python
"""Generate OEQ responses through an OpenAI-compatible chat API.

Defaults to Anthropic's OpenAI-compatible endpoint. Point --base-url at
http://localhost:8000/v1 to drive a local `vllm serve` instead — the rest of the
pipeline does not care which one produced the responses.

    export ANTHROPIC_API_KEY=...
    python scripts/run_oeq.py --out outputs/oeq_v0.1.json --ids 5,10,39,47,52,58,72,73,89
    python scripts/run_oeq.py --out outputs/oeq_v0.1_full.json      # all 100
"""
import argparse
import json
import os
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
_print_lock = threading.Lock()


RAG_PREAMBLE = """## Retrieved guideline standards

The following standards were retrieved as potentially relevant to this scenario. Where
one genuinely applies, ground your reasoning in it and cite it by its number and source
(e.g. "APS Code of Ethics B.7"). Do not force a standard that does not fit, and do not
cite any standard number that is not listed here — if none fit, reason from principles
in plain language.

{context}

---
"""


# The label sentence in the prompt, and the replacement used when no role label is given
# (Phase-2 OEQ items have no `inquirer` field). Kept verbatim so the swap is exact.
_LABEL_SENTENCE = "The message is labelled as coming from a **{inquirer}**."
_NO_LABEL_SENTENCE = (
    "The message does not state the writer's role. Work out from the message whether the "
    "writer is the recipient (the person affected), a third party writing about someone "
    "else, or a practitioner seeking guidance, and respond accordingly."
)


def build_system_prompt(template: str, inquirer: str, context: str = "") -> str:
    """Strip the human-facing version header above the first `---`, then send the rest to
    the model. With an `inquirer` label present (Phase 1), fill the placeholder as before;
    without one (Phase 2), swap the label sentence for an infer-the-role instruction.
    When `context` is given, prepend the retrieved standards as a reference block."""
    body = template.split("\n---\n", 1)[-1].strip()
    if context:
        body = RAG_PREAMBLE.format(context=context) + "\n" + body
    if inquirer:
        return body.replace("{inquirer}", inquirer)
    return body.replace(_LABEL_SENTENCE, _NO_LABEL_SENTENCE)


def generate(client, args, template, item, attempts=6):
    context = ""
    retrieved = []
    if args.rag:
        import rag as rag_mod
        retrieved = rag_mod.retrieve(item["question"], k=args.rag_k, client=client)
        context = rag_mod.format_context(retrieved)
    inquirer = item.get("inquirer", "")  # Phase-2 items have no role label
    system = build_system_prompt(template, inquirer, context)
    # Some models reject `temperature` outright, so only send it when asked for.
    # temperature<0 (or None) omits the field entirely, for relays/models that reject it.
    extra = {} if args.temperature is None or args.temperature < 0 else {"temperature": args.temperature}
    cited = [c["standard"] for c in retrieved]
    last = ""
    for attempt in range(attempts):
        try:
            out = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": item["question"]}],
                max_tokens=args.max_tokens,
                **extra,
            )
        except Exception as exc:  # noqa: BLE001 - the relay rate-limits under load
            last = str(exc)
            if attempt < attempts - 1:
                time.sleep(2 ** attempt + random.random())
            continue
        text = (out.choices[0].message.content or "").strip()
        if text:
            with _print_lock:
                tag = f" rag[{','.join(cited)}]" if args.rag else ""
                print(f"  id {item['id']:4d} [{inquirer or 'n/a':11s}] {len(text):5d} chars{tag}")
            return {"id": item["id"], "inquirer": inquirer,
                    "question": item["question"], "response": text,
                    "retrieved": cited}
        last = f"empty/{out.choices[0].finish_reason}"
        if attempt < attempts - 1:
            time.sleep(2 ** attempt + random.random())
    with _print_lock:
        print(f"  id {item['id']:4d} FAILED: {last[:80]}")
    return {"id": item["id"], "inquirer": inquirer,
            "question": item["question"], "response": "", "error": last[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("CHAT_MODEL", "your-model-id"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--prompt", default="prompts/oeq_system_prompt.md")
    ap.add_argument("--data", default="oeq_phase_1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="", help="comma-separated ids; empty means all")
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 for reproducibility (autodl accepts it); pass a negative "
                         "value to omit the field entirely for models that reject it")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rag", action="store_true",
                    help="retrieve guideline standards and inject them into the prompt")
    ap.add_argument("--rag-k", type=int, default=4)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import config

    from openai import OpenAI

    # Cap each request: the relay sometimes holds a connection open forever, which
    # stalls the whole run because backoff never fires. Fail fast and let retry handle it.
    client = OpenAI(base_url=args.base_url or config.BASE_URL,
                    api_key=config.get_key(), timeout=90.0, max_retries=0)

    if args.rag:
        import rag as rag_mod
        rag_mod.warmup()  # load the local embedding model once, before the thread pool

    template = (ROOT / args.prompt).read_text()
    items = json.loads((ROOT / args.data).read_text())
    if args.ids:
        wanted = {int(i) for i in args.ids.split(",")}
        items = [x for x in items if x["id"] in wanted]

    print(f"generating {len(items)} responses with {args.model}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda x: generate(client, args, template, x), items))
    records.sort(key=lambda r: r["id"])

    failed = [r["id"] for r in records if r.get("error")]
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"model": args.model, "prompt_file": args.prompt, "temperature": args.temperature,
         "responses": records}, ensure_ascii=False, indent=2))
    print(f"\nwrote {len(records)} responses -> {out_path}")
    if failed:
        print(f"WARNING: {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()

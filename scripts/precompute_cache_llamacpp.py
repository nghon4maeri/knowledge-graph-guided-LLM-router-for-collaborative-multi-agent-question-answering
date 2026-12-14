#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Precompute agent answers through a running llama.cpp server (OpenAI-compatible API).

Fallback for models vLLM cannot run on the GPU at hand, e.g. gpt-oss-20b (MXFP4 needs sm80+)
on Kaggle T4. Prompts, answer cleaning and cache format match precompute_cache_vllm.py.
The server is started with --jinja, so gpt-oss reasoning comes back in `reasoning_content`
and `content` holds only the final answer.
"""

import os
import sys
import json
import time
import argparse
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from precompute_cache_vllm import build_messages, clean_answer, collect_unique_questions, load_existing_cache


def chat(url, messages, args):
    body = json.dumps({
        "messages": messages,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }).encode("utf-8")
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                choice = json.loads(r.read())["choices"][0]
            return (choice["message"].get("content") or "").strip(), choice.get("finish_reason")
        except Exception as e:
            if attempt == 4:
                raise
            print(f"[Retry] {e}", flush=True)
            time.sleep(5 * (attempt + 1))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt_paths", nargs="+", required=True)
    ap.add_argument("--json_dirs", nargs="+", required=True)
    ap.add_argument("--agents_cfg", required=True)
    ap.add_argument("--cache_path", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--max_answer_words", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--merge_system", action="store_true",
                    help="Fold the system prompt into the user turn (Mixtral's chat template has no system role)")
    return ap.parse_args()


def main():
    args = parse_args()
    with open(args.agents_cfg, "r", encoding="utf-8") as f:
        agents = [a for a in json.load(f) if a.get("backbone_id") == args.backbone]
    samples = collect_unique_questions(args.pt_paths, args.json_dirs)
    seen = load_existing_cache(args.cache_path)

    pending = []
    for md, q in samples.items():
        for ag in agents:
            if f"{md}::{ag['id']}" not in seen:
                msgs = build_messages(ag.get("role", ag["id"]), ag.get("prompt", ""), q["question"], q["context"],
                                      max_answer_words=args.max_answer_words, merge_system_into_user=args.merge_system)
                pending.append((md, ag["id"], msgs))
    print(f"[Info] {len(samples)} questions, {len(agents)} agents, {len(pending)} pending, {len(seen)} cached", flush=True)

    raw, fr = chat(args.server, build_messages("raw", "Answer the question briefly.", "What is the capital of France?",
                                               "Paris is the capital and most populous city of France.", 10,
                                               merge_system_into_user=args.merge_system), args)
    ans = clean_answer(raw, max_answer_words=10, finish_reason=fr)
    print(f"[SanityCheck] finish_reason={fr!r} raw={raw[:160]!r} -> cleaned={ans!r}", flush=True)
    if "paris" not in ans.lower():
        raise RuntimeError("Sanity check FAILED: the sample question was not answered with Paris")

    lock = threading.Lock()
    truncated = done = 0
    t0 = time.time()

    def work(item):
        md, aid, msgs = item
        raw, fr = chat(args.server, msgs, args)
        # Cut off mid-reasoning: content is empty, so clean_answer returns "No answer"
        return md, aid, clean_answer(raw, max_answer_words=args.max_answer_words, finish_reason=fr), fr

    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(args.cache_path, "a", encoding="utf-8") as f:
        for fut in as_completed([ex.submit(work, it) for it in pending]):
            md, aid, ans, fr = fut.result()
            with lock:
                f.write(json.dumps({"qid_md5": md, "agent_id": aid, "answer": ans}, ensure_ascii=False) + "\n")
                f.flush()
                done += 1
                truncated += fr == "length"
                if done % 200 == 0:
                    rate = done / (time.time() - t0) * 3600
                    print(f"[Progress] {done}/{len(pending)} ({rate:.0f}/h)", flush=True)

    print(f"[Stats] {args.backbone}: finish_reason=='length' (truncated) = {truncated}/{len(pending)} "
          f"({truncated / max(len(pending), 1) * 100:.2f}%)")
    print(f"[DONE] Cache ready at: {args.cache_path} (total entries: {len(seen) + done})")


if __name__ == "__main__":
    main()

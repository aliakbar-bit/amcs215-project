"""Forced end of thinking: cut a baseline sample after B tokens, insert </think>, and let the model answer.

Samples that already closed their thinking within B tokens are kept unchanged. The others reuse the first B
tokens of the saved generation, so the comparison with the source run is paired and cheap. The total
(prefix + inserted text + new tokens) stays below 16,384.

    python experiments/force_think.py --source baseline/math500.jsonl.gz --budgets 4096 --cues boxed --outdir runs/force
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))
from generate import INSTRUCTION, MODEL, STOP_TOKEN_IDS  # noqa: E402
from score import grade, read_jsonl, summary  # noqa: E402

TOTAL, ANSWER_CAP = 16384, 1024
CUES = {
    "plain": "\n</think>\n\n",
    "boxed": "\n\nI have spent enough time thinking. I will state my best answer now.\n</think>\n\n"
             "The final answer is $\\boxed{",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="generations from starter/generate.py with default settings")
    p.add_argument("--budgets", type=int, nargs="+", required=True, help="thinking budgets B in tokens")
    p.add_argument("--cues", nargs="+", choices=CUES, required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--limit", type=int, help="only the first N samples (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    source = read_jsonl(args.source)[: args.limit]
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
    llm = LLM(model=MODEL, dtype=dtype, seed=args.seed, max_model_len=TOTAL + 2048, language_model_only=True)
    tok = llm.get_tokenizer()
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    prompts = [encode(tok.apply_chat_template(
        [{"role": "user", "content": f"{r['problem']}\n{INSTRUCTION}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)) for r in source]
    responses = [encode(r["response"]) for r in source]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    for budget in args.budgets:
        for name in args.cues:
            cue = encode(CUES[name])
            assert budget + len(cue) < TOTAL
            todo, inputs, params = [], [], []
            for i, ids in enumerate(responses):
                prefix = ids[:budget]
                text = tok.decode(prefix)
                if "</think>" in text:  # closed in time: the source sample already is the result
                    continue
                todo.append((i, text, len(prefix)))
                inputs.append({"prompt_token_ids": prompts[i] + prefix + cue})
                params.append(SamplingParams(
                    max_tokens=min(ANSWER_CAP, TOTAL - len(prefix) - len(cue)), temperature=1.0, top_p=0.95,
                    top_k=20, presence_penalty=1.5, stop_token_ids=STOP_TOKEN_IDS, seed=args.seed + i))
            records = [dict(r) for r in source]
            for (i, text, n), res in zip(todo, llm.generate(inputs, params) if inputs else []):
                s = res.outputs[0]
                response = text + CUES[name] + s.text
                pred, correct = grade(response, source[i]["answer"])
                records[i].update(response=response, num_tokens=n + len(cue) + len(s.token_ids),
                                  finish_reason=s.finish_reason, pred=pred, correct=correct, forced=True)
            path = out / f"{name}_{budget}.jsonl"
            with open(path, "w") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{path}: forced {len(todo)} of {len(source)}", flush=True)
            print(summary(records, source), flush=True)


if __name__ == "__main__":
    main()

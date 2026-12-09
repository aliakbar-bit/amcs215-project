"""Loop analysis of the saved baseline generations (no GPU or model needed).

    python analysis/analyze_baseline.py        # run from the project root; needs matplotlib

Token positions are estimated as (character position / response length) * num_tokens.
Answer matching is by normalized string, not math-verify, so "correct" candidates are a lower bound.
"""
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("analysis/out")
NGRAM, WINDOW, STEP = 8, 400, 100  # words
MAX_PERIOD = 300                   # words, for verbatim cycles


def repetition_onset(words, threshold):
    """Index of the first word window in which >= threshold of the 8-grams already occurred earlier."""
    seen, old = set(), []
    for i in range(len(words) - NGRAM + 1):
        g = tuple(words[i:i + NGRAM])
        old.append(g in seen)
        seen.add(g)
    count = [0]
    for o in old:
        count.append(count[-1] + o)
    for s in range(0, len(old) - WINDOW + 1, STEP):
        if (count[s + WINDOW] - count[s]) / WINDOW >= threshold:
            return s
    return None


def verbatim_cycle(words):
    """(period, start index) of an exact cycle at the end of the text, or None.
    The last word is skipped because the budget can cut it in half."""
    w = words[:-1]
    n = len(w)
    for p in range(1, MAX_PERIOD + 1):
        i = n - 1
        while i - p >= 0 and w[i] == w[i - p]:
            i -= 1
        if n - 1 - i >= max(2 * p, 100):  # at least 3 copies and 100 repeated words
            return p, i + 1 - p
    return None


def boxed(text):
    """All (position, content) of \\boxed{...} with balanced braces."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for j in range(m.end(), min(len(text), m.end() + 400)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                content = text[m.end():j]
                if content.strip(" .…"):
                    out.append((m.start(), content))
                break
    return out


def norm(s):
    s = re.sub(r"\\(left|right)(?![a-zA-Z])|\\[,;!: ]|\\\$|\$", "", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\text\s*\{[^{}]*\}", "", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    return "".join(s.split()).rstrip(".")


def contains(body, s):
    """Substring match that does not cut a number in half."""
    return re.search((r"(?<![\d.])" if s[0].isdigit() else "") + re.escape(s)
                     + (r"(?!\d|\.\d)" if s[-1].isdigit() else ""), body) is not None


def analyze(r):
    text = r["response"]
    thinking = text.split("</think>", 1)[0]
    spans = [m for m in re.finditer(r"\S+", thinking)]
    words = [m.group() for m in spans]
    per_char = r["num_tokens"] / max(len(text), 1)

    def tok(word_index):
        return None if word_index is None else spans[word_index].start() * per_char

    cyc = verbatim_cycle(words) if r["finish_reason"] == "length" else None
    cands = boxed(thinking)
    gold = norm(r["answer"])
    first_ok = next((p for p, c in cands if norm(c) == gold), None)
    wait = [0] * 10
    for m in re.finditer(r"\bWait\b", thinking):
        wait[min(9, int(10 * m.start() / max(len(thinking), 1)))] += 1
    return dict(
        id=r["id"], sample=r["sample"], subject=r["subject"], level=r["level"],
        unfinished=r["finish_reason"] == "length", correct=r["correct"], tokens=r["num_tokens"],
        onset={t: tok(repetition_onset(words, t)) for t in (0.3, 0.5, 0.7)},
        period=cyc[0] if cyc else None, cycle_start=tok(cyc[1]) if cyc else None,
        n_boxed=len(cands),
        first_boxed=cands[0][0] * per_char if cands else None,
        first_boxed_ok=bool(cands) and norm(cands[0][1]) == gold,
        last_boxed_ok=bool(cands) and norm(cands[-1][1]) == gold,
        major_boxed_ok=bool(cands) and Counter(norm(c) for _, c in cands).most_common(1)[0][0] == gold,
        first_ok=None if first_ok is None else first_ok * per_char,
        wait_per_1k=[1000 * w / (len(thinking) * per_char / 10) for w in wait],
    )


def pct(num, den):
    return f"{100 * num / den:.1f}%" if den else "-"


def mean_se(rows, key):
    """Mean over problems (the two samples averaged first) and its standard error."""
    g = defaultdict(list)
    for r in rows:
        g[r["id"]].append(float(key(r)))
    v = [mean(x) for x in g.values()]
    return f"{100 * mean(v):.1f}% ± {100 * stdev(v) / math.sqrt(len(v)):.1f}"


def quartiles(v):
    v = sorted(v)
    return " / ".join(f"{v[int(q * (len(v) - 1))]:,.0f}" for q in (0.25, 0.5, 0.75)) if v else "-"


def main():
    with gzip.open("baseline/math500.jsonl.gz", "rt") as f:
        raw = [json.loads(line) for line in f]
    rows = [analyze(r) for r in raw]
    U = [r for r in rows if r["unfinished"]]
    F = [r for r in rows if not r["unfinished"]]
    L = []
    p = L.append
    p("# Baseline loop analysis (MATH-500, 2 samples per problem)\n")
    p(f"Samples: {len(rows)}; unfinished {len(U)}, finished {len(F)}.")
    p(f"Unfinished: {mean_se(rows, lambda r: r['unfinished'])}; accuracy: {mean_se(rows, lambda r: r['correct'])}.\n")

    p("## 1. Verbatim cycles at the end of unfinished samples\n")
    C = [r for r in U if r["period"]]
    p(f"Exact word cycle (period <= {MAX_PERIOD} words): {len(C)} of {len(U)} ({pct(len(C), len(U))}).")
    p(f"Cycle start, token quartiles: {quartiles([r['cycle_start'] for r in C])}.")
    p(f"Period in words, quartiles: {quartiles([r['period'] for r in C])}.\n")

    p(f"## 2. Onset of repeated phrasing\n\nFirst {WINDOW}-word window where at least the given share of "
      f"{NGRAM}-grams already appeared earlier. Finished samples serve as a control.\n")
    p("| threshold | unfinished detected | onset tokens (q25 / median / q75) | finished detected |\n|---|---|---|---|")
    for t in (0.3, 0.5, 0.7):
        du = [r["onset"][t] for r in U if r["onset"][t] is not None]
        df = sum(r["onset"][t] is not None for r in F)
        p(f"| {t} | {pct(len(du), len(U))} | {quartiles(du)} | {pct(df, len(F))} |")

    p("\n## 3. Candidate answers inside unfinished thinking (string match, lower bound)\n")
    B = [r for r in U if r["n_boxed"]]
    p(f"- Wrote at least one \\boxed{{}}: {len(B)} of {len(U)} ({pct(len(B), len(U))})")
    p(f"- First box position, token quartiles: {quartiles([r['first_boxed'] for r in B])}")
    p(f"- Boxes per sample that has one, quartiles: {quartiles([r['n_boxed'] for r in B])}")
    for name, k in (("First", "first_boxed_ok"), ("Last", "last_boxed_ok"), ("Most frequent", "major_boxed_ok")):
        n = sum(r[k] for r in U)
        p(f"- {name} box is correct: {n} ({pct(n, len(U))} of unfinished; {pct(n, len(B))} of those with a box)")
    ok = [r["first_ok"] for r in U if r["first_ok"] is not None]
    p(f"- Correct answer boxed at least once: {len(ok)} ({pct(len(ok), len(U))}); first time at tokens {quartiles(ok)}")

    p("\n### Estimated accuracy if an unfinished sample were given its boxed candidate\n")
    p("This reuses existing text. It is not a real rerun, and samples without a box count as wrong.\n")
    p("| answer taken from | accuracy ± SE |\n|---|---|")
    p(f"| baseline | {mean_se(rows, lambda r: r['correct'])} |")
    for name, k in (("first box", "first_boxed_ok"), ("last box", "last_boxed_ok"), ("most frequent box", "major_boxed_ok")):
        p(f"| {name} | {mean_se(rows, lambda r: r[k] if r['unfinished'] else r['correct'])} |")

    p("\n### Does the reference answer show up anywhere in the thinking?\n")
    p("Only answers of 3+ characters that are not in the problem text. Control: another problem's answer "
      "(same subject, closest length), which measures matches by chance.\n")
    p("| group | samples tested | own answer appears | control appears | first appearance, token quartiles |\n|---|---|---|---|---|")
    for name, want in (("unfinished", True), ("finished", False)):
        n, hit, ctl, pos = 0, 0, 0, []
        for r, a in zip(raw, rows):
            if a["unfinished"] != want:
                continue
            gold, prob = norm(r["answer"]), norm(r["problem"])
            others = sorted({norm(o["answer"]) for o in raw if o["subject"] == r["subject"]})
            others = [o for o in others if len(o) >= 3 and o != gold and len(o) == min(
                (len(x) for x in others if len(x) >= 3 and x != gold), key=lambda m: abs(m - len(gold)))]
            if len(gold) < 3 or gold in prob or not others:
                continue
            think = r["response"].split("</think>", 1)[0]
            body = norm(think)
            other = others[random.Random(r["id"]).randrange(len(others))]
            n += 1
            ctl += contains(body, other)
            if contains(body, gold):
                hit += 1
                pos.append(a["tokens"] * body.find(gold) / len(body))
        p(f"| {name} | {n} | {pct(hit, n)} | {pct(ctl, n)} | {quartiles(pos)} |")

    p("\n## 4. Budget dependence (samples that had finished within B tokens)\n")
    p("| B | finished | accuracy |\n|---|---|---|")
    for b in (1024, 2048, 4096, 8192, 12288, 16384):
        done = lambda r: not r["unfinished"] and r["tokens"] <= b
        p(f"| {b} | {pct(sum(map(done, rows)), len(rows))} | {pct(sum(r['correct'] and done(r) for r in rows), len(rows))} |")

    for key, title in (("level", "level"), ("subject", "subject")):
        p(f"\n## 5. By {title}\n\n| {title} | samples | unfinished | accuracy | verbatim cycle (of unfinished) |\n|---|---|---|---|---|")
        for v in sorted({r[key] for r in rows}):
            s = [r for r in rows if r[key] == v]
            su = [r for r in s if r["unfinished"]]
            p(f"| {v} | {len(s)} | {pct(len(su), len(s))} | {pct(sum(r['correct'] for r in s), len(s))} "
              f"| {pct(sum(bool(r['period']) for r in su), len(su))} |")

    p("\n## 6. Do both samples of a problem behave alike?\n")
    pairs = defaultdict(int)
    for r in rows:
        pairs[r["id"]] += not r["unfinished"]
    c = Counter(pairs.values())
    q = len(F) / len(rows)
    n = len(pairs)
    p("| finished samples of 2 | problems | expected if independent |\n|---|---|---|")
    for k, e in ((0, (1 - q) ** 2), (1, 2 * q * (1 - q)), (2, q * q)):
        p(f"| {k} | {c[k]} | {n * e:.1f} |")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text("\n".join(L) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].hist([r["tokens"] for r in F], bins=20, range=(0, 16384))
    ax[0].set(title=f"Length of the {len(F)} finished samples", xlabel="generated tokens", ylabel="samples")
    for vals, label in (([r["first_boxed"] for r in B], "first boxed answer"),
                        ([r["onset"][0.5] for r in U if r["onset"][0.5] is not None], "repetition onset (0.5)"),
                        ([r["cycle_start"] for r in C], "verbatim cycle start")):
        ax[1].plot(sorted(vals), [(i + 1) / len(U) for i in range(len(vals))], label=label)
    ax[1].set(title="Unfinished samples: event reached by token t", xlabel="token t", ylabel="fraction", ylim=(0, 1))
    ax[1].legend(fontsize=8)
    for s, label in ((U, "unfinished"), (F, "finished")):
        ax[2].plot(range(5, 100, 10), [mean(r["wait_per_1k"][i] for r in s) for i in range(10)], "o-", label=label)
    ax[2].set(title='"Wait" frequency', xlabel="position in thinking (%)", ylabel="per 1,000 tokens")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "loops.png", dpi=150)
    print("\n".join(L))
    print("median boxes", median(r["n_boxed"] for r in U))


if __name__ == "__main__":
    main()

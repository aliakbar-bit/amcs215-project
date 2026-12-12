"""Offline analysis of the baseline's non-terminating generations (needs only the baseline file, no GPU).

    python analyze_baseline.py --baseline baseline/math500.jsonl.gz --out report/loops

Writes in --out:  loop_results.json (all numbers), loop_numbers.tex (LaTeX macros used by loops.tex),
                  loop_analysis.pdf / .png (figure).
Needs numpy and matplotlib. Grading uses the `correct` field stored in the baseline file (no math_verify needed).
All random choices use fixed seeds.
"""
import argparse
import collections
import gzip
import json
import random
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUDGET = 16384
WINDOW = 1000  # words, for the "Wait" density
CUE = re.compile(r"answer|boxed|final|result|solution")


# ---------------------------------------------------------------- helpers
def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def thinking(r):
    return r["response"].split("</think>")[0]


def unfinished(r):
    return r["finish_reason"] == "length"


def mean_se(values):
    v = np.asarray(list(values), float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def per_problem(records, fn):
    """Average fn over the k samples of each problem first (as score.py does), then return {id: value}."""
    g = collections.defaultdict(list)
    for r in records:
        g[r["id"]].append(float(fn(r)))
    return {k: float(np.mean(v)) for k, v in g.items()}


def tokens_in_thinking(r):
    """Estimated number of generated tokens spent in the thinking part (characters scaled to tokens)."""
    return r["num_tokens"] * len(thinking(r)) / max(len(r["response"]), 1)


# ---------------------------------------------------------------- "Wait" density
def wait_curve(r):
    """Number of words starting with 'Wait' in a sliding window of WINDOW words, as a function of token position."""
    words = thinking(r).split()
    if len(words) < WINDOW:
        return None
    flag = np.array([w.startswith("Wait") for w in words], float)
    c = np.cumsum(np.insert(flag, 0, 0))
    density = c[WINDOW:] - c[:-WINDOW]  # per WINDOW words (= per 1000 words)
    tokpos = np.arange(WINDOW, len(words) + 1) / len(words) * tokens_in_thinking(r)
    return tokpos, density


# ---------------------------------------------------------------- "correct answer stated" detector
def norm(s):
    s = s.lower()
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    for a in [r"\left", r"\right", r"\!", r"\,", r"\;", r"\ ", r"\displaystyle", "$", r"^\circ", r"^{\circ}", r"\%", "%", r"\text{", " "]:
        s = s.replace(a, "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s.strip(".")


def first_statement(r, gold):
    """Estimated token position of the first line that uses conclusion language ('answer', 'boxed', 'final', 'result',
    'solution') and contains `gold`; None if there is none. Conservative: conclusions without such words are missed."""
    g = norm(gold)
    if not g:
        return None
    pat = re.compile(r"(?<![\w.\\^_])" + re.escape(g) + r"(?!\w|\.\d)")
    off = 0
    for line in thinking(r).split("\n"):
        if CUE.search(line.lower()) and pat.search(norm(line)):
            return off / len(r["response"]) * r["num_tokens"]
        off += len(line) + 1
    return None


def verbatim_tail(r, n=6, window=500):
    """Share of the last `window` word-6-grams of the thinking that already occurred earlier."""
    w = thinking(r).split()
    seen, rep = set(), []
    for i in range(len(w) - n + 1):
        g = tuple(w[i : i + n])
        rep.append(g in seen)
        seen.add(g)
    return float(np.mean(rep[-window:])) if len(rep) >= window else float("nan")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", default="report/loops")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    R = read_jsonl(args.baseline)
    fin = [r for r in R if not unfinished(r)]
    unf = [r for r in R if unfinished(r)]
    res, M = {}, {}  # results, LaTeX macros

    # ---- 1. reproduce the baseline numbers
    acc, acc_se = mean_se(per_problem(R, lambda r: r["correct"]).values())
    res["baseline"] = dict(samples=len(R), problems=len({r["id"] for r in R}), accuracy=acc, accuracy_se=acc_se,
                           unfinished=len(unf) / len(R), accuracy_finished=float(np.mean([r["correct"] for r in fin])),
                           n_finished=len(fin), mean_tokens=float(np.mean([r["num_tokens"] for r in R])),
                           finished_wrong=int(sum(not r["correct"] for r in fin)),
                           closed_thinking_but_unfinished=int(sum("</think>" in r["response"] for r in unf)),
                           median_tokens_finished=float(np.median([r["num_tokens"] for r in fin])))
    b = res["baseline"]
    M.update(accBase=f"{100*acc:.1f}", accBaseSE=f"{100*acc_se:.1f}", unfPct=f"{100*b['unfinished']:.1f}",
             finAccPct=f"{100*b['accuracy_finished']:.1f}", nFin=str(len(fin)), nUnf=str(len(unf)),
             meanTok=f"{b['mean_tokens']:,.0f}".replace(",", "\\,"), nSamples=str(len(R)),
             nClosed=str(b["closed_thinking_but_unfinished"]), medFinTok=f"{b['median_tokens_finished']:,.0f}".replace(",", "\\,"),
             nFinWrong=str(b["finished_wrong"]))

    # ---- 2. which problems loop: by level and subject
    def finished_rate(group):
        return mean_se(per_problem(group, lambda r: not unfinished(r)).values())

    by_level, by_subject = {}, {}
    for lv in range(1, 6):
        g = [r for r in R if r["level"] == lv]
        m, se = finished_rate(g)
        by_level[lv] = dict(finished=m, se=se, n_problems=len({r["id"] for r in g}))
    for sj in sorted({r["subject"] for r in R}):
        g = [r for r in R if r["subject"] == sj]
        m, se = finished_rate(g)
        by_subject[sj] = dict(finished=m, se=se, n_problems=len({r["id"] for r in g}))
    res["finished_by_level"], res["finished_by_subject"] = by_level, by_subject
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
    for lv in (1, 5):
        M[f"finLevel{words[lv]}"] = f"{100*by_level[lv]['finished']:.1f}"
    for sj, name in [("algebra", "Algebra"), ("prealgebra", "Prealgebra"), ("number_theory", "NumberTheory"),
                     ("counting_and_probability", "Counting"), ("intermediate_algebra", "IntAlgebra")]:
        M[f"fin{name}"] = f"{100*by_subject[sj]['finished']:.1f}"

    # clustering inside problems (are some problems loop-prone beyond their level?)
    byp = collections.defaultdict(list)
    for r in R:
        byp[r["id"]].append(r)
    exp_both = exp_none = 0.0
    for lv in range(1, 6):
        ps = [p for p, v in byp.items() if v[0]["level"] == lv]
        pu = np.mean([unfinished(x) for p in ps for x in byp[p]])
        exp_both += len(ps) * pu**2
        exp_none += len(ps) * (1 - pu) ** 2
    obs_both = sum(all(unfinished(x) for x in v) for v in byp.values())
    obs_none = sum(not any(unfinished(x) for x in v) for v in byp.values())
    res["clustering"] = dict(both_unfinished_obs=obs_both, both_unfinished_exp=exp_both,
                             both_finished_obs=obs_none, both_finished_exp=exp_none)
    M.update(bothUnfObs=str(obs_both), bothUnfExp=f"{exp_both:.0f}", bothFinObs=str(obs_none), bothFinExp=f"{exp_none:.0f}")

    # problems with an Asymptote diagram: stratified (by level) permutation test on the number of finished samples
    probs = {}
    for p, v in byp.items():
        probs[p] = dict(level=v[0]["level"], asy="[asy]" in v[0]["problem"], fin=sum(not unfinished(x) for x in v))
    ids = sorted(probs)
    obs = sum(probs[p]["fin"] for p in ids if probs[p]["asy"])
    rng = np.random.default_rng(0)
    perm = []
    for _ in range(10000):
        t = 0
        for lv in range(1, 6):
            lp = [p for p in ids if probs[p]["level"] == lv]
            flags = np.array([probs[p]["asy"] for p in lp])
            rng.shuffle(flags)
            t += sum(probs[p]["fin"] for p, f in zip(lp, flags) if f)
        perm.append(t)
    perm = np.array(perm)
    n_asy_samples = sum(len(byp[p]) for p in ids if probs[p]["asy"])
    res["asymptote"] = dict(problems=sum(probs[p]["asy"] for p in ids), samples=n_asy_samples, finished=int(obs),
                            expected_finished=float(perm.mean()), p_value=float(np.mean(perm <= obs)))
    M.update(asyProblems=str(res["asymptote"]["problems"]), asySamples=str(n_asy_samples), asyFin=str(int(obs)),
             asyExp=f"{perm.mean():.1f}", asyP=f"{max(res['asymptote']['p_value'], 1e-4):.4f}")

    # ---- 3. dependence on the budget. A sample that ended within B tokens is unchanged by a smaller budget B; samples that
    # used all 16,384 tokens are counted wrong for B < 16,384 (this can undercount by about one sample).
    grid_B = list(range(1024, BUDGET + 1, 1024))
    budget = []
    for B in grid_B:
        a, se = mean_se(per_problem(R, lambda r, B=B: r["correct"] and r["num_tokens"] <= B).values())
        f = float(np.mean([(not unfinished(r)) and r["num_tokens"] <= B for r in R]))
        budget.append(dict(budget=B, accuracy=a, se=se, finished=f))
    res["budget_curve"] = budget
    for B, name in [(4096, "FourK"), (8192, "EightK"), (12288, "TwelveK"), (16384, "SixteenK")]:
        M[f"accAt{name}"] = f"{100*next(x['accuracy'] for x in budget if x['budget'] == B):.1f}"

    # ---- 4. what the loop looks like: "Wait" density, verbatim endings
    def wait_rate(group, lo, hi):
        vals = []
        for r in group:
            t = thinking(r)
            seg = t[int(len(t) * lo) : int(len(t) * hi)]
            vals.append(1000 * seg.count("Wait") / max(len(seg.split()), 1))
        return float(np.mean(vals))

    res["wait_per_1000_words"] = {
        grp: {f"{lo}-{hi}": wait_rate(g, lo, hi) for lo, hi in [(0, 0.2), (0.4, 0.6), (0.8, 1.0)]}
        for grp, g in [("finished", fin), ("unfinished", unf)]
    }
    M.update(waitFinFirst=f"{res['wait_per_1000_words']['finished']['0-0.2']:.0f}",
             waitUnfFirst=f"{res['wait_per_1000_words']['unfinished']['0-0.2']:.0f}",
             waitFinLast=f"{res['wait_per_1000_words']['finished']['0.8-1.0']:.0f}",
             waitUnfLast=f"{res['wait_per_1000_words']['unfinished']['0.8-1.0']:.0f}")

    fin_low, unf_low = [r for r in fin if r["level"] <= 3], [r for r in unf if r["level"] <= 3]
    res["wait_per_1000_words_levels123_last_fifth"] = dict(finished=wait_rate(fin_low, 0.8, 1.0), unfinished=wait_rate(unf_low, 0.8, 1.0),
                                                            n_finished=len(fin_low), n_unfinished=len(unf_low))
    M.update(waitFinLastLow=f"{res['wait_per_1000_words_levels123_last_fifth']['finished']:.0f}",
             waitUnfLastLow=f"{res['wait_per_1000_words_levels123_last_fifth']['unfinished']:.0f}")

    vt = np.array([verbatim_tail(r) for r in unf])
    res["verbatim_ending"] = dict(share=float(np.nanmean(vt > 0.5)), n=int(np.nansum(vt > 0.5)))
    M.update(verbPct=f"{100*res['verbatim_ending']['share']:.0f}", verbN=str(res["verbatim_ending"]["n"]))

    # "Wait burst" onset: first window with >= theta 'Wait' per 1000 words. theta* = smallest multiple of 5 that
    # at most 5% of the *finished* samples ever reach (so the false-alarm rate on normal reasoning is about 5%).
    curves_f = [c for c in (wait_curve(r) for r in fin) if c is not None]
    max_f = np.array([c[1].max() for c in curves_f])
    theta = next(t for t in range(10, 200, 5) if np.mean(max_f >= t) <= 0.05)

    def burst(group, th):
        crossed, onsets, total = 0, {}, 0
        for r in group:
            c = wait_curve(r)
            if c is None:
                continue
            total += 1
            idx = np.where(c[1] >= th)[0]
            if len(idx):
                crossed += 1
                onsets[id(r)] = float(c[0][idx[0]])
        return crossed, total, onsets

    cf, tf, _ = burst(fin, theta)
    cu, tu, onset = burst(unf, theta)
    ons = np.array(list(onset.values()))
    res["wait_burst"] = dict(theta=theta, finished_crossing=cf / tf, unfinished_crossing=cu / tu,
                             onset_tokens_p10_p50_p90=np.percentile(ons, [10, 50, 90]).tolist())
    M.update(thetaStar=str(theta), burstFinPct=f"{100*cf/tf:.1f}", burstUnfPct=f"{100*cu/tu:.0f}",
             burstOnsetMed=f"{np.median(ons):,.0f}".replace(",", "\\,"))
    sens = {}
    for tag, th in [("Low", theta - 5), ("High", theta + 15)]:
        cf2, tf2, _ = burst(fin, th)
        cu2, tu2, on2 = burst(unf, th)
        sens[tag] = dict(theta=th, finished_crossing=cf2 / tf2, unfinished_crossing=cu2 / tu2,
                         onset_median=float(np.median(list(on2.values()))))
        M.update({f"theta{tag}": str(th), f"burstFinPct{tag}": f"{100*cf2/tf2:.0f}",
                  f"burstUnfPct{tag}": f"{100*cu2/tu2:.0f}",
                  f"burstOnsetMed{tag}": f"{np.median(list(on2.values())):,.0f}".replace(",", "\\,")})
    res["wait_burst_sensitivity"] = sens

    # ---- 5. does the model state the right answer before it gets stuck?
    uniq = {}
    for r in R:
        uniq.setdefault(r["id"], r)
    golds = {lv: [uniq[p]["answer"] for p in sorted(uniq) if uniq[p]["level"] == lv] for lv in range(1, 6)}
    crng = random.Random(0)

    def control_gold(r):
        return crng.choice([g for g in golds[r["level"]] if g != r["answer"]])

    def detect(group):
        true = [first_statement(r, r["answer"]) for r in group]
        ctl = [first_statement(r, control_gold(r)) for r in group]
        return true, ctl

    true_u, ctl_u = detect(unf)
    true_f, ctl_f = detect([r for r in fin if r["correct"]])
    _, ctl_f_all = detect(fin)
    rate = lambda x: float(np.mean([v is not None for v in x]))  # noqa: E731
    stmt = [v for v in true_u if v is not None]
    low = [i for i, r in enumerate(unf) if r["level"] <= 2]
    both = [(true_u[i], onset.get(id(unf[i]))) for i in range(len(unf)) if true_u[i] is not None]
    before = [s < o for s, o in both if o is not None]
    res["answer_stated"] = dict(
        unfinished_true=rate(true_u), unfinished_control=rate(ctl_u),
        unfinished_true_level12=float(np.mean([true_u[i] is not None for i in low])),
        unfinished_control_level12=float(np.mean([ctl_u[i] is not None for i in low])),
        finished_correct_recall=rate(true_f), finished_control=rate(ctl_f_all),
        first_statement_tokens_p10_p25_p50_p75_p90=np.percentile(stmt, [10, 25, 50, 75, 90]).tolist(),
        share_with_burst=float(np.mean([o is not None for _, o in both])),
        statement_before_burst=float(np.mean(before)) if before else float("nan"),
        net_points_if_stopped_at_first_statement=100 * (rate(true_u) - rate(ctl_u)) * len(unf) / len(R))
    a = res["answer_stated"]
    M.update(stmtUnf=f"{100*a['unfinished_true']:.1f}", stmtCtl=f"{100*a['unfinished_control']:.1f}",
             stmtLow=f"{100*a['unfinished_true_level12']:.0f}", stmtLowCtl=f"{100*a['unfinished_control_level12']:.0f}",
             stmtRecall=f"{100*a['finished_correct_recall']:.0f}", stmtFinCtl=f"{100*a['finished_control']:.0f}",
             stmtMed=f"{np.median(stmt):,.0f}".replace(",", "\\,"), stmtLeft=f"{100*(1-np.median(stmt)/BUDGET):.0f}",
             stmtNet=f"{a['net_points_if_stopped_at_first_statement']:.0f}",
             stmtBefore=f"{100*a['statement_before_burst']:.0f}")

    (out / "loop_results.json").write_text(json.dumps(res, indent=2))
    (out / "loop_numbers.tex").write_text(
        "% generated by analyze_baseline.py -- do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))

    # ---- figure
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 6, hspace=0.62, wspace=1.6)
    blue, orange = "#3b6fb6", "#e08a2c"

    ax = fig.add_subplot(gs[0, 0:2])
    ax.bar([str(l) for l in by_level], [100 * v["finished"] for v in by_level.values()],
           yerr=[100 * v["se"] for v in by_level.values()], color=blue, capsize=2)
    ax.set(xlabel="difficulty level", ylabel="samples that finish (%)", title="(a) by level")

    ax = fig.add_subplot(gs[0, 2:4])
    names = list(by_subject)
    short = {"counting_and_probability": "count.&prob.", "intermediate_algebra": "interm. alg.",
             "number_theory": "number th.", "precalculus": "precalc."}
    ax.barh([short.get(n, n) for n in names], [100 * by_subject[n]["finished"] for n in names],
            xerr=[100 * by_subject[n]["se"] for n in names], color=blue, capsize=2)
    ax.set(xlabel="samples that finish (%)", title="(b) by subject")
    ax.tick_params(axis="y", labelsize=6)

    ax = fig.add_subplot(gs[0, 4:6])
    xs = [x["budget"] / 1000 for x in budget]
    ax.errorbar(xs, [100 * x["accuracy"] for x in budget], yerr=[100 * x["se"] for x in budget], color=blue, capsize=1.5,
                label="accuracy")
    ax.plot(xs, [100 * x["finished"] for x in budget], color=orange, ls="--", label="finished")
    ax.set(xlabel="token budget (thousands)", ylabel="%", title="(c) vs. budget")
    ax.legend(fontsize=6, frameon=False)

    ax = fig.add_subplot(gs[1, 0:3])
    grid = np.arange(1000, 16001, 500)

    def on_grid(group):
        rows = []
        for r in group:
            c = wait_curve(r)
            row = np.full(len(grid), np.nan)
            if c is not None:
                for i, g in enumerate(grid):
                    if c[0][0] <= g <= c[0][-1]:
                        row[i] = c[1][np.searchsorted(c[0], g)]
            rows.append(row)
        return np.array(rows)

    for grp, col, lab in [(fin, blue, "finished"), (unf, orange, "unfinished")]:
        arr = on_grid(grp)
        ok = (~np.isnan(arr)).sum(0) >= 10
        med = np.nanmedian(arr, 0)
        q1, q3 = np.nanpercentile(arr, [25, 75], axis=0)
        ax.plot(grid[ok] / 1000, med[ok], color=col, label=f"{lab} (median)")
        ax.fill_between(grid[ok] / 1000, q1[ok], q3[ok], color=col, alpha=0.2)
    ax.axhline(theta, color="gray", ls=":", lw=1)
    ax.text(2.1, theta + 1.5, rf"$\theta^*={theta}$", fontsize=6, color="gray")
    ax.set(xlabel="token position (thousands)", ylabel='"Wait" per 1000 words', title='(d) "Wait" density along the generation')
    ax.legend(fontsize=6, frameon=False, loc="lower right")

    ax = fig.add_subplot(gs[1, 3:6])
    ax.hist(np.array(stmt) / 1000, bins=np.arange(0, 16.5, 1), color=orange)
    ax.axvline(np.median(stmt) / 1000, color="k", ls=":", lw=1)
    ax.set(xlabel="token position of first correct-answer statement (thousands)", ylabel="unfinished samples",
           title=f"(e) correct answer stated ({len(stmt)} of {len(unf)} unfinished)")
    ax.xaxis.label.set_size(6.5)
    for a_ in fig.axes:
        a_.tick_params(labelsize=7)
        a_.title.set_fontsize(8)
        a_.xaxis.label.set_fontsize(7)
        a_.yaxis.label.set_fontsize(7)
    fig.savefig(out / "loop_analysis.pdf", bbox_inches="tight")
    fig.savefig(out / "loop_analysis.png", dpi=170, bbox_inches="tight")

    print(json.dumps(res, indent=1)[:6000])
    print("\nwrote", out)


if __name__ == "__main__":
    main()

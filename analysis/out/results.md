# Baseline loop analysis (MATH-500, 2 samples per problem)

Samples: 1000; unfinished 907, finished 93.
Unfinished: 90.7% ± 1.1; accuracy: 9.1% ± 1.1.

## 1. Verbatim cycles at the end of unfinished samples

Exact word cycle (period <= 300 words): 82 of 907 (9.0%).
Cycle start, token quartiles: 11,160 / 12,818 / 14,321.
Period in words, quartiles: 1 / 2 / 8.

## 2. Onset of repeated phrasing

First 400-word window where at least the given share of 8-grams already appeared earlier. Finished samples serve as a control.

| threshold | unfinished detected | onset tokens (q25 / median / q75) | finished detected |
|---|---|---|---|
| 0.3 | 12.9% | 8,855 / 11,793 / 13,677 | 1.1% |
| 0.5 | 9.6% | 9,607 / 12,351 / 13,911 | 0.0% |
| 0.7 | 8.6% | 9,730 / 12,110 / 13,646 | 0.0% |

## 3. Candidate answers inside unfinished thinking (string match, lower bound)

- Wrote at least one \boxed{}: 5 of 907 (0.6%)
- First box position, token quartiles: 1,461 / 4,930 / 7,355
- Boxes per sample that has one, quartiles: 1 / 2 / 3
- First box is correct: 2 (0.2% of unfinished; 40.0% of those with a box)
- Last box is correct: 2 (0.2% of unfinished; 40.0% of those with a box)
- Most frequent box is correct: 2 (0.2% of unfinished; 40.0% of those with a box)
- Correct answer boxed at least once: 3 (0.3%); first time at tokens 4,930 / 7,362 / 7,362

### Estimated accuracy if an unfinished sample were given its boxed candidate

This reuses existing text. It is not a real rerun, and samples without a box count as wrong.

| answer taken from | accuracy ± SE |
|---|---|
| baseline | 9.1% ± 1.1 |
| first box | 9.2% ± 1.1 |
| last box | 9.2% ± 1.1 |
| most frequent box | 9.2% ± 1.1 |

### Does the reference answer show up anywhere in the thinking?

Only answers of 3+ characters that are not in the problem text. Control: another problem's answer (same subject, closest length), which measures matches by chance.

| group | samples tested | own answer appears | control appears | first appearance, token quartiles |
|---|---|---|---|---|
| unfinished | 438 | 36.1% | 3.2% | 1,357 / 2,729 / 5,612 |
| finished | 40 | 95.0% | 0.0% | 490 / 734 / 1,056 |

## 4. Budget dependence (samples that had finished within B tokens)

| B | finished | accuracy |
|---|---|---|
| 1024 | 0.2% | 0.2% |
| 2048 | 0.4% | 0.4% |
| 4096 | 1.6% | 1.5% |
| 8192 | 3.9% | 3.8% |
| 12288 | 6.1% | 6.0% |
| 16384 | 9.3% | 9.0% |

## 5. By level

| level | samples | unfinished | accuracy | verbatim cycle (of unfinished) |
|---|---|---|---|---|
| 1 | 86 | 69.8% | 30.2% | 15.0% |
| 2 | 180 | 82.2% | 17.8% | 12.8% |
| 3 | 210 | 88.1% | 11.0% | 8.6% |
| 4 | 256 | 96.5% | 3.5% | 6.1% |
| 5 | 268 | 99.6% | 0.4% | 8.6% |

## 5. By subject

| subject | samples | unfinished | accuracy | verbatim cycle (of unfinished) |
|---|---|---|---|---|
| algebra | 248 | 80.6% | 18.5% | 8.0% |
| counting_and_probability | 76 | 98.7% | 1.3% | 12.0% |
| geometry | 82 | 95.1% | 4.9% | 7.7% |
| intermediate_algebra | 194 | 98.5% | 1.5% | 5.8% |
| number_theory | 124 | 99.2% | 0.8% | 16.3% |
| prealgebra | 164 | 81.7% | 18.3% | 10.4% |
| precalculus | 112 | 94.6% | 5.4% | 5.7% |

## 6. Do both samples of a problem behave alike?

| finished samples of 2 | problems | expected if independent |
|---|---|---|
| 0 | 434 | 411.3 |
| 1 | 39 | 84.4 |
| 2 | 27 | 4.3 |

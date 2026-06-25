"""NORELK MVP-0 extra — "evidence vs faith" tradeoff.

Reuses mvp0's Bayesian machinery. On a RANDOM world (rituals do nothing), how much
HADD bias is needed to sustain god-belief (>0.5) as evidence (T steps) grows?

Per run the log Bayes factor BF = log P(D|M1) - log P(D|M0) is fixed; god_belief =
sigmoid(log(HADD) + BF). So the per-run critical HADD (god_belief crosses 0.5) is
exp(-BF). More data -> Occam penalises M1 harder -> BF more negative -> higher
critical HADD. i.e. the more you observe, the stronger the bias must be to keep faith.
"""
from __future__ import annotations
import sys
from math import log, exp

import numpy as np

import config
import mvp0

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def log_bayes_factor(q_true: np.ndarray, T: int, rng: np.random.Generator) -> float:
    R = len(q_true)
    rituals = rng.integers(0, R, size=T)
    outcomes = (rng.random(T) < q_true[rituals]).astype(np.int64)
    n = T
    g = int(outcomes.sum())
    log_ml_M0 = mvp0._ml_bernoulli(g, n)
    lk = np.empty(R)
    for k in range(R):
        m = rituals == k
        nh = int(m.sum()); gh = int(outcomes[m].sum())
        lk[k] = mvp0._ml_bernoulli(gh, nh) + mvp0._ml_bernoulli(g - gh, n - nh)
    log_ml_M1 = mvp0._logsumexp(lk + log(1.0 / R))
    return log_ml_M1 - log_ml_M0


def main():
    R = 4
    random_world = np.full(R, 0.5)
    Ts = [50, 100, 200, 400, 800, 1600, 3200]
    N = 800

    print(f"NORELK MVP-0 extra | evidence vs faith | R={R}, N={N} agents/T (random world)\n")
    print(f"{'T':>6} | {'mean_BF':>8} | {'crit_HADD(median)':>17} | {'frac M1-fits(BF>0)':>18}")
    crit = []
    for T in Ts:
        rng = np.random.default_rng(7000 + T)
        bfs = np.array([log_bayes_factor(random_world, T, rng) for _ in range(N)])
        crit_hadd = exp(-float(np.median(bfs)))
        crit.append(crit_hadd)
        print(f"{T:>6} | {bfs.mean():>8.3f} | {crit_hadd:>17.2f} | {(bfs > 0).mean():>18.3f}")

    print("\n해석: T(증거)가 커질수록 mean_BF가 더 음수로(= 오컴이 M1을 더 강히 벌함),")
    print("      신앙 유지에 필요한 임계 HADD가 커짐. frac(BF>0)= 편향 없이도 M1이 더 맞는 비율(줄어듦).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 4.5))
        plt.plot(Ts, crit, "o-")
        plt.xscale("log"); plt.yscale("log")
        plt.xlabel("T (evidence: observed steps)")
        plt.ylabel("critical HADD to sustain god-belief (median agent)")
        plt.title("NORELK MVP-0: evidence vs faith — more data needs more bias")
        plt.grid(True, which="both", ls=":", alpha=0.5)
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp0_evidence_vs_faith.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

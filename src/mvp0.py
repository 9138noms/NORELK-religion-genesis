"""NORELK MVP-0 — HADD agency over-attribution (the seed of religion).

Question: does an agent attribute a hidden, ritual-responsive *agent* ("god") to
events that are actually pure chance?  This is the Skinner-superstition / HADD seed.

We do NOT code "religion". We code two world-models the agent compares, plus one
bias (HADD). Religion-belief is whatever EMERGES.

  M0 (chance):  outcomes ~ Bernoulli(theta), independent of ritual.       <- the TRUTH
  M1 (agent):   a hidden agent governs outcomes and responds to a *favored ritual*
                (does ritual k* -> P(good)=theta_hi, else theta_lo).
  HADD = prior odds P(M1)/P(M0)  (agency bias).

Bayesian model comparison with Beta(1,1) priors gives an automatic Occam penalty on
M1 (it has more parameters: a favored ritual + two rates). So:
  - neutral HADD on random data -> M0 wins -> agent stays "skeptical" (no god).
  - high HADD overrides Occam     -> M1 wins -> god-belief + a specific "favored ritual"
                                                 (= superstition) emerge from noise.

god_belief = P(M1 | data).   "favored ritual" = argmax posterior over k* under M1.

Honesty checks (printed as PASS/FAIL):
  1. random world, HADD=0        -> god_belief ~ 0          (no bias, no god)
  2. random world, HADD=1 (neutral) -> god_belief < 0.5      (rational skepticism)
  3. random world, HADD high      -> god_belief > 0.5         (religion from bias)
  4. real-cause world, HADD=1     -> god_belief > 0.5 AND finds the TRUE ritual
                                     (agent detects real causation; not broken-skeptic)

Pure numpy + stdlib. Figure -> D:/NOMS-LAB-D/NORELK/outputs.
"""
from __future__ import annotations
import json
import sys
from math import lgamma, exp, log

import numpy as np

import config  # same dir; routes outputs to D:

try:  # Windows console may be cp949; force utf-8 so unicode prints work
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------- Bayesian marginal likelihoods (Beta-Binomial, Beta(1,1) prior) ----------

def _betaln(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _ml_bernoulli(goods: int, n: int) -> float:
    """log marginal likelihood of `goods`/`n` successes under theta~Beta(1,1)."""
    return _betaln(1 + goods, 1 + n - goods)  # betaln(1,1)=0


def _logsumexp(xs: np.ndarray) -> float:
    m = float(np.max(xs))
    return m + log(float(np.sum(np.exp(xs - m))))


def analyse(rituals: np.ndarray, outcomes: np.ndarray, R: int, hadd: float):
    """Return (god_belief, favored_k, post_k) from one agent's (ritual,outcome) history."""
    n = len(outcomes)
    g_tot = int(outcomes.sum())

    # M0: everything from one Bernoulli.
    log_ml_M0 = _ml_bernoulli(g_tot, n)

    # M1: for each candidate favored ritual k*, split data into (did k*) vs (didn't).
    log_ml_given_k = np.empty(R)
    for k in range(R):
        mask = rituals == k
        n_hi = int(mask.sum())
        g_hi = int(outcomes[mask].sum())
        log_ml_given_k[k] = _ml_bernoulli(g_hi, n_hi) + _ml_bernoulli(g_tot - g_hi, n - n_hi)
    log_ml_M1 = _logsumexp(log_ml_given_k + log(1.0 / R))
    post_k = np.exp(log_ml_given_k - _logsumexp(log_ml_given_k))  # posterior over favored ritual
    favored_k = int(np.argmax(post_k))

    if hadd <= 0.0:
        god_belief = 0.0
    else:
        logodds = log(hadd) + log_ml_M1 - log_ml_M0
        god_belief = 1.0 / (1.0 + exp(-logodds)) if logodds > -700 else 0.0
    return god_belief, favored_k, post_k


# ---------- world + run ----------

def simulate_run(q_true: np.ndarray, T: int, hadd: float, rng: np.random.Generator):
    """Uniform (unbiased) ritual policy so HADD's effect is isolated from action confounds."""
    R = len(q_true)
    rituals = rng.integers(0, R, size=T)
    outcomes = (rng.random(T) < q_true[rituals]).astype(np.int64)
    god_belief, favored_k, post_k = analyse(rituals, outcomes, R, hadd)
    return god_belief, favored_k, float(post_k.max())


def condition(q_true: np.ndarray, T: int, hadd: float, N: int, seed: int):
    rng = np.random.default_rng(seed)
    gb = np.empty(N); fk = np.empty(N, dtype=int); conc = np.empty(N)
    for i in range(N):
        gb[i], fk[i], conc[i] = simulate_run(q_true, T, hadd, rng)
    return {
        "god_belief_mean": float(gb.mean()),
        "attribution_rate": float((gb > 0.5).mean()),  # frac of agents that conclude "a god governs this"
        "favored_concentration": float(conc.mean()),    # how strongly they pick ONE ritual = superstition content
        "favored_k_mode": int(np.bincount(fk, minlength=len(q_true)).argmax()),
    }


# ---------- experiment ----------

def main():
    R, T, N = 4, 200, 400
    q = 0.5
    random_world = np.full(R, q)               # truth: rituals do NOTHING
    causal_world = np.full(R, 0.4); causal_world[2] = 0.8  # ritual #2 truly works

    hadds = [0.0, 0.1, 1.0, 10.0, 100.0, 1000.0]
    print(f"NORELK MVP-0  | R={R} rituals, T={T} steps, N={N} agents/condition")
    print(f"data root: {config.info()['DATA_ROOT']}\n")

    rows = []
    print("== RANDOM world (rituals do nothing) — HADD sweep ==")
    print(f"{'HADD':>8} | {'god_belief':>10} | {'attribution':>11} | {'favored_conc':>12}")
    rand_by_hadd = {}
    for h in hadds:
        r = condition(random_world, T, h, N, seed=1000 + int(h * 7))
        rand_by_hadd[h] = r
        rows.append({"world": "random", "hadd": h, **r})
        print(f"{h:>8.1f} | {r['god_belief_mean']:>10.3f} | {r['attribution_rate']:>11.3f} | {r['favored_concentration']:>12.3f}")

    print("\n== REAL-CAUSE world (ritual #2 truly works, q=0.8 vs 0.4) ==")
    print(f"{'HADD':>8} | {'god_belief':>10} | {'attribution':>11} | {'favored_k_mode':>14}")
    causal_by_hadd = {}
    for h in hadds:
        r = condition(causal_world, T, h, N, seed=5000 + int(h * 7))
        causal_by_hadd[h] = r
        rows.append({"world": "causal", "hadd": h, **r})
        print(f"{h:>8.1f} | {r['god_belief_mean']:>10.3f} | {r['attribution_rate']:>11.3f} | {r['favored_k_mode']:>14d}")

    # ---- honesty checks (objective, pre-registered) ----
    print("\n== honesty checks ==")
    checks = []
    c1 = rand_by_hadd[0.0]["god_belief"] if False else rand_by_hadd[0.0]["god_belief_mean"]
    checks.append(("1 random+HADD=0 -> god~0", c1 < 0.05, f"god_belief={c1:.3f}"))
    c2 = rand_by_hadd[1.0]["god_belief_mean"]
    checks.append(("2 random+HADD=1 -> skeptic <0.5", c2 < 0.5, f"god_belief={c2:.3f}"))
    c3 = rand_by_hadd[1000.0]["god_belief_mean"]
    checks.append(("3 random+HADD high -> god >0.5", c3 > 0.5, f"god_belief={c3:.3f}"))
    c4 = causal_by_hadd[1.0]
    ok4 = c4["god_belief_mean"] > 0.5 and c4["favored_k_mode"] == 2
    checks.append(("4 real-cause+HADD=1 -> detects true ritual #2",
                   ok4, f"god_belief={c4['god_belief_mean']:.3f}, favored={c4['favored_k_mode']}"))
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")

    # ---- figure + json to D: ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [h if h > 0 else 0.03 for h in hadds]  # 0 plotted at left on log axis
        plt.figure(figsize=(7, 4.5))
        plt.plot(xs, [rand_by_hadd[h]["god_belief_mean"] for h in hadds], "o-", label="random world (superstition)")
        plt.plot(xs, [causal_by_hadd[h]["god_belief_mean"] for h in hadds], "s--", label="real-cause world (correct)")
        plt.axhline(0.5, color="gray", ls=":", lw=1)
        plt.xscale("log"); plt.xlabel("HADD (agency prior odds)"); plt.ylabel("god_belief = P(hidden agent governs)")
        plt.title("NORELK MVP-0: agency over-attribution vs HADD")
        plt.legend(); plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp0_hadd_sweep.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")

    (config.OUTPUT_DIR / "mvp0_results.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(f"results -> {config.OUTPUT_DIR / 'mvp0_results.json'}")


if __name__ == "__main__":
    main()

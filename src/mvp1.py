"""NORELK MVP-1 — does private superstition become a SHARED religion?

World is still random (rituals do nothing). A POPULATION of M agents, each running
MVP-0 inference on its own history, plus cultural transmission of BELIEF:

  - conformist transmission (lam, alpha):  agents copy the *favored-ritual belief* that is
        common in the population, disproportionately (freq**alpha, alpha>1 = conformist,
        Boyd & Richerson). This nonlinearity breaks symmetry -> fixation on ONE ritual.
        Linear averaging (DeGroot) would NOT converge to a single ritual; conformity does.
  - testimony:  god-belief is pulled toward the population mean (others believing = evidence).

HADD still gates whether any god-belief exists at all.

We never code "shared religion". Sharing emerges from conformist copying; sacredness from HADD.

Factorial ablation (predicted dissociation):
  lam+ hadd+ -> SHARED + SACRED      = religion              (modal_share high, god high)
  lam+ hadd0 -> SHARED, not sacred   = mere convention/fad   (modal_share high, god 0)
  lam0 hadd+ -> SACRED, not shared   = private superstitions (modal_share low,  god high)
  lam0 hadd0 -> nothing
"""
from __future__ import annotations
import sys

import numpy as np

import config
import mvp0

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _sample_rows(p: np.ndarray, rng) -> np.ndarray:
    return (rng.random((p.shape[0], 1)) < p.cumsum(axis=1)).argmax(axis=1)


def run_population(q_true, M, T, lam, hadd, alpha, reinfer_every, eps, rng, record=False):
    R = len(q_true)
    hist_r = np.zeros((M, T), dtype=int)
    hist_o = np.zeros((M, T), dtype=int)
    god = np.zeros(M)
    # favored-ritual belief (the shared cultural unit); seed with tiny noise to break ties.
    b = np.full((M, R), 1.0 / R) + 0.01 * rng.random((M, R))
    b /= b.sum(axis=1, keepdims=True)
    ts = {"share": [], "god": [], "ent": []}

    for t in range(T):
        p = (1 - eps) * b + eps / R
        choice = _sample_rows(p, rng)
        outcome = (rng.random(M) < q_true[choice]).astype(int)
        hist_r[:, t] = choice; hist_o[:, t] = outcome

        if (t + 1) % reinfer_every == 0 or t == T - 1:
            pk_own = np.empty((M, R)); gb_own = np.empty(M)
            for i in range(M):
                gb, _fk, pk = mvp0.analyse(hist_r[i, :t + 1], hist_o[i, :t + 1], R, hadd)
                gb_own[i] = gb; pk_own[i] = pk
            # conformist social signal from the population's current favored rituals
            fav = b.argmax(axis=1)
            freq = np.bincount(fav, minlength=R).astype(float) / M
            conf = freq ** alpha
            conf = conf / conf.sum() if conf.sum() > 0 else np.full(R, 1.0 / R)
            # update belief: blend own (noisy) inference with conformist copy
            b = (1 - lam) * pk_own + lam * conf[None, :]
            b /= b.sum(axis=1, keepdims=True)
            # sacredness: own god-belief pulled toward population testimony
            god = (1 - lam) * gb_own + lam * gb_own.mean()

        if record:
            fav = b.argmax(axis=1)
            cnt = np.bincount(fav, minlength=R)
            pr = cnt / M; prn = pr[pr > 0]
            ts["share"].append(cnt.max() / M)
            ts["god"].append(float(god.mean()))
            ts["ent"].append(float(-(prn * np.log(prn)).sum() / np.log(R)))

    fav = b.argmax(axis=1)
    cnt = np.bincount(fav, minlength=R)
    pr = cnt / M; prn = pr[pr > 0]
    return {
        "modal_share": float(cnt.max() / M),
        "mean_god": float(god.mean()),
        "ritual_entropy": float(-(prn * np.log(prn)).sum() / np.log(R)),
        "ts": ts,
    }


def condition(q_true, M, T, lam, hadd, alpha, reinfer_every, eps, n_seeds, seed0):
    ms, mg, me = [], [], []
    rep_ts = None
    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + s)
        r = run_population(q_true, M, T, lam, hadd, alpha, reinfer_every, eps, rng, record=(s == 0))
        ms.append(r["modal_share"]); mg.append(r["mean_god"]); me.append(r["ritual_entropy"])
        if s == 0:
            rep_ts = r["ts"]
    return {"modal_share": float(np.mean(ms)), "mean_god": float(np.mean(mg)),
            "ritual_entropy": float(np.mean(me)), "ts": rep_ts}


def main():
    R, M, T = 4, 60, 300
    reinfer_every, eps, n_seeds = 15, 0.05, 8
    LAM, HADD, ALPHA = 0.6, 50.0, 3.0
    q = np.full(R, 0.5)  # random world: rituals do nothing

    conds = {
        "lam+ hadd+ (religion?)":   (LAM, HADD),
        "lam+ hadd0 (convention)":  (LAM, 0.0),
        "lam0 hadd+ (private)":     (0.0, HADD),
        "lam0 hadd0 (none)":        (0.0, 0.0),
    }
    print(f"NORELK MVP-1 | M={M} agents, T={T}, R={R}, alpha={ALPHA}, {n_seeds} seeds | random world\n")
    print(f"{'condition':>25} | {'modal_share':>11} | {'mean_god':>8} | {'ritual_entropy':>14}")
    res = {}
    for i, (name, (l, h)) in enumerate(conds.items()):
        r = condition(q, M, T, l, h, ALPHA, reinfer_every, eps, n_seeds, seed0=2000 + 100 * i)
        res[name] = r
        print(f"{name:>25} | {r['modal_share']:>11.3f} | {r['mean_god']:>8.3f} | {r['ritual_entropy']:>14.3f}")

    rel = res["lam+ hadd+ (religion?)"]; conv = res["lam+ hadd0 (convention)"]
    priv = res["lam0 hadd+ (private)"]; non = res["lam0 hadd0 (none)"]
    print("\n== honesty checks ==")
    checks = [
        ("1 transmission -> convergence (rel.share > priv.share +0.15)",
         rel["modal_share"] > priv["modal_share"] + 0.15, f"{rel['modal_share']:.2f} vs {priv['modal_share']:.2f}"),
        ("2 religion is sacred (rel.god > 0.5)", rel["mean_god"] > 0.5, f"{rel['mean_god']:.2f}"),
        ("3 no HADD -> not sacred (conv.god ~ 0)", conv["mean_god"] < 0.05, f"{conv['mean_god']:.3f}"),
        ("4 convention shares but god0 -> SHARED != SACRED dissociation",
         conv["modal_share"] > 0.5 and conv["mean_god"] < 0.05, f"share {conv['modal_share']:.2f}, god {conv['mean_god']:.3f}"),
        ("5 private stays sacred-but-split (priv.god>0.5, priv.share<0.55)",
         priv["mean_god"] > 0.5 and priv["modal_share"] < 0.55, f"god {priv['mean_god']:.2f}, share {priv['modal_share']:.2f}"),
        ("6 nothing without either (non.god~0)", non["mean_god"] < 0.05, f"{non['mean_god']:.3f}"),
    ]
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        xs = np.arange(len(rel["ts"]["share"]))
        ax[0].plot(xs, rel["ts"]["share"], label="lam+ (transmission)")
        ax[0].plot(xs, priv["ts"]["share"], label="lam0 (none)")
        ax[0].axhline(0.25, color="gray", ls=":"); ax[0].set_ylim(0, 1.02)
        ax[0].set_title("agreement: modal ritual share"); ax[0].set_xlabel("reinfer step")
        ax[0].set_ylabel("modal_share"); ax[0].legend()
        ax[1].plot(xs, rel["ts"]["god"], label="hadd+ (religion)")
        ax[1].plot(xs, conv["ts"]["god"], label="hadd0 (convention)")
        ax[1].axhline(0.5, color="gray", ls=":"); ax[1].set_ylim(-0.02, 1.02)
        ax[1].set_title("sacredness: mean god-belief"); ax[1].set_xlabel("reinfer step")
        ax[1].set_ylabel("mean_god"); ax[1].legend()
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp1_shared_vs_sacred.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

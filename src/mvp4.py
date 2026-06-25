"""NORELK MVP-4 — corruption -> religious revolution (the Reformation dynamic).

An established religion has an institution that extracts a tithe and is supposed to deliver
sacred + social benefit. Corruption rho in [0,1] = how much the institution siphons / how far
practice drifts from doctrine -> it delivers less -> believer discontent.

Once aggregate discontent crosses a spawn threshold a REFORMER arises (a purified, low-corruption
variant). Discontented believers defect to the reform via conformist cascade (the MVP-1/3 engine)
-> schism / revolution. Believers can also EXIT religion entirely (disillusionment / secularize).

Questions:
  - is there a corruption THRESHOLD (phase transition) past which revolution becomes likely?
  - if the reform is SUPPRESSED (reformers persecuted = high exit cost), does corruption produce
    not reform but EXODUS / collapse? (corruption without an outlet)

Outcomes: orthodox_share / reform_share / exited_share.
  revolution := reform_share > 0.25.   Anchor: Luther — corruption (indulgences) -> reform -> schism.
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

P = dict(
    M=600, T=120,
    disc_scale=2.0, tol_lo=0.2, tol_hi=1.2,   # discontent = rho*disc_scale - tolerance_i
    spawn_thr=0.3, seed_reformers=5,           # a reformer arises when mean discontent crosses this
    w_ref_soc=0.5, w_disc=1.0, beta=2.0,       # defection pull: conformist + own discontent - exit cost
    exit_thr=1.2,                              # disillusioned exit from religion entirely
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def run_reformation(rho, reform_exit_cost, rng, record=False):
    M, T = P["M"], P["T"]
    tol = rng.uniform(P["tol_lo"], P["tol_hi"], M)
    state = np.zeros(M, dtype=int)              # 0 orthodox, 1 reform, -1 exited
    reformer = False
    hist = []
    for t in range(T):
        orth = state == 0
        n_ref = int((state == 1).sum())
        disc = rho * P["disc_scale"] - tol      # per-agent discontent (positive = unhappy)
        if orth.any() and disc[orth].mean() > P["spawn_thr"]:
            if not reformer:                     # reformer arises + seed inner circle
                reformer = True
                seed = np.where(orth)[0]
                seed = seed[rng.permutation(len(seed))[:P["seed_reformers"]]]
                state[seed] = 1
        o = np.where(state == 0)[0]
        if len(o):
            pull = P["w_ref_soc"] * np.log1p(n_ref) + P["w_disc"] * disc[o] - reform_exit_cost
            p_ref = _sigmoid(P["beta"] * pull) if reformer else np.zeros(len(o))
            # only the genuinely discontented (disc>0) ever leave; the content never do
            p_exit = np.where(disc[o] > 0, _sigmoid(P["beta"] * (P["w_disc"] * disc[o] - P["exit_thr"])), 0.0)
            u1 = rng.random(len(o)); u2 = rng.random(len(o))
            to_ref = u1 < p_ref
            to_exit = (~to_ref) & (u2 < p_exit)
            state[o[to_ref]] = 1
            state[o[to_exit]] = -1
        if record:
            hist.append([(state == 0).mean(), (state == 1).mean(), (state == -1).mean()])

    return {"orthodox": float((state == 0).mean()), "reform": float((state == 1).mean()),
            "exited": float((state == -1).mean()), "hist": np.array(hist) if record else None}


def sweep(reform_exit_cost, rhos, n_seeds, seed0):
    out = {}
    for rho in rhos:
        rev, refs, exs, orths = [], [], [], []
        for s in range(n_seeds):
            r = run_reformation(rho, reform_exit_cost, np.random.default_rng(seed0 + int(rho * 100) + s))
            rev.append(r["reform"] > 0.25); refs.append(r["reform"]); exs.append(r["exited"]); orths.append(r["orthodox"])
        out[rho] = {"P_revolution": float(np.mean(rev)), "reform": float(np.mean(refs)),
                    "exited": float(np.mean(exs)), "orthodox": float(np.mean(orths))}
    return out


def main():
    rhos = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    base = sweep(0.5, rhos, 15, 1000)            # reform reachable (low exit cost)
    supp = sweep(2.5, rhos, 15, 4000)            # reform suppressed (reformers persecuted)

    print("NORELK MVP-4 | corruption -> revolution\n")
    print("baseline (reform reachable):")
    print(f"{'rho':>5} | {'P(revolution)':>13} | {'orthodox':>8} | {'reform':>7} | {'exited':>7}")
    for rho in rhos:
        b = base[rho]
        print(f"{rho:>5.1f} | {b['P_revolution']:>13.2f} | {b['orthodox']:>8.2f} | {b['reform']:>7.2f} | {b['exited']:>7.2f}")
    print("\nsuppressed (reformers persecuted):")
    print(f"{'rho':>5} | {'P(revolution)':>13} | {'orthodox':>8} | {'reform':>7} | {'exited':>7}")
    for rho in rhos:
        s = supp[rho]
        print(f"{rho:>5.1f} | {s['P_revolution']:>13.2f} | {s['orthodox']:>8.2f} | {s['reform']:>7.2f} | {s['exited']:>7.2f}")

    print("\n== honesty checks ==")
    checks = [
        ("1 low corruption -> no revolution (rho=0.1 P<0.1)", base[0.1]["P_revolution"] < 0.1, f"{base[0.1]['P_revolution']:.2f}"),
        ("2 high corruption -> revolution (rho=0.8 P>0.6)", base[0.8]["P_revolution"] > 0.6, f"{base[0.8]['P_revolution']:.2f}"),
        ("3 THRESHOLD: jump between rho=0.2 and rho=0.7 (>0.5 rise)",
         base[0.7]["P_revolution"] - base[0.2]["P_revolution"] > 0.5,
         f"{base[0.2]['P_revolution']:.2f} -> {base[0.7]['P_revolution']:.2f}"),
        ("4 suppression shrinks the reform at rho=0.8 (supp reform < base - 0.2)",
         supp[0.8]["reform"] < base[0.8]["reform"] - 0.2,
         f"supp reform {supp[0.8]['reform']:.2f} vs base {base[0.8]['reform']:.2f}"),
        ("5 suppression turns corruption into EXODUS (supp exited > base exited at rho=0.8)",
         supp[0.8]["exited"] > base[0.8]["exited"], f"supp {supp[0.8]['exited']:.2f} vs base {base[0.8]['exited']:.2f}"),
    ]
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")

    traj = run_reformation(0.8, 0.5, np.random.default_rng(7), record=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ax[0].plot(rhos, [base[r]["P_revolution"] for r in rhos], "o-", label="reform reachable")
        ax[0].plot(rhos, [supp[r]["P_revolution"] for r in rhos], "s--", label="reform suppressed")
        ax[0].plot(rhos, [supp[r]["exited"] for r in rhos], "x:", color="firebrick", label="exodus (suppressed)")
        ax[0].set_xlabel("corruption rho"); ax[0].set_ylabel("rate")
        ax[0].set_title("revolution has a corruption THRESHOLD"); ax[0].legend(fontsize=8)
        H = traj["hist"]
        ax[1].plot(H[:, 0], label="orthodox"); ax[1].plot(H[:, 1], label="reform"); ax[1].plot(H[:, 2], label="exited")
        ax[1].set_xlabel("time"); ax[1].set_ylabel("share")
        ax[1].set_title("a revolution (rho=0.8): orthodox falls, reform rises"); ax[1].legend(fontsize=8)
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp4_reformation.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

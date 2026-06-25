"""NORELK MVP-3 — the FOUNDER path (prophet + miracle), vs the folk-HADD path.

User's corrections baked in:
  - founders are NOT "rare random revelations" -> MANY claimants compete; we study what makes
    exactly ONE succeed (a singular founding = winner-take-all among those who join).
  - authority rests on MIRACLE CLAIMS transmitted as TESTIMONY (Hume's discount). Charisma,
    social proof, and MARTYRDOM (a costly sincerity signal) raise the testimony's credibility.

THREE things are measured separately (they are NOT the same axis):
  1. SINGULARITY  = among joiners, does one founder dominate?  (conformist copying -> yes)
  2. SACREDNESS   = belief the founder is divine = HADD + miracle*testimony-trust  (crowd size
                    alone does NOT sacralize -- echoes MVP-1's shared!=sacred)
  3. MOVEMENT SIZE= what fraction of the population joins at all.  Persecution gives a real
                    OUTSIDE OPTION (reject permanently) -> shrinks size; martyrdom restores it.

A founding becomes a RELIGION iff: sizable movement + unified under one founder + sacred.

Conditions:
  baseline           : miracle on, no persecution        -> one founder, sacred -> RELIGION
  no-miracle          : miracle off                       -> following forms, but NOT sacred (a fad)
  persecution         : joining dangerous, no martyrs     -> most reject -> movement collapses
  persecution+martyr  : martyrdom boosts trust+credibility -> rescued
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
    M=600, C=5, T=120, seed_followers=2,
    charisma_lo=0.4, charisma_hi=1.0,
    w_soc=0.6, alpha=4.0, beta=2.0, thr_join=1.3, thr_reject=0.8, join_cap=0.12,  # join/reject/wait, gradual
    base_trust=0.6, hadd=0.0, K_mir=3.0,                            # sacredness
    martyr_mult=2.5, martyr_cred=1.5,                               # martyrdom: trust + credibility
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def run_founding(persecution, martyrdom, mu_scale, rng, record=False):
    M, C, T = P["M"], P["C"], P["T"]
    charisma = rng.uniform(P["charisma_lo"], P["charisma_hi"], C)
    mu = rng.uniform(0.5, 1.0, C) * mu_scale          # miracle-claim strength per founder
    trust = P["base_trust"] * (P["martyr_mult"] if martyrdom else 1.0)
    cred = P["martyr_cred"] if martyrdom else 0.0

    alleg = -np.ones(M, dtype=int)                    # -1 undecided, -2 rejector, >=0 follower
    perm = rng.permutation(M)
    for f in range(C):
        alleg[perm[f * P["seed_followers"]:(f + 1) * P["seed_followers"]]] = f

    hist = []
    for t in range(T):
        adopters = np.bincount(alleg[alleg >= 0], minlength=C).astype(float)
        choice_w = charisma * (adopters + 1.0) ** P["alpha"]   # conformist: crowd compounds
        pr = choice_w / choice_w.sum()
        leader = charisma + P["w_soc"] * np.log1p(adopters)
        V = float(leader.max()) - persecution + cred           # value of joining the lead movement
        p_join = min(float(_sigmoid(P["beta"] * (V - P["thr_join"]))), P["join_cap"])  # gradual
        p_rej = min(float(_sigmoid(P["beta"] * (P["thr_reject"] - V))), 1.0 - p_join)
        und = np.where(alleg == -1)[0]
        if len(und):
            u = rng.random(len(und))
            joiners = und[u < p_join]
            if len(joiners):
                alleg[joiners] = rng.choice(C, size=len(joiners), p=pr)
            alleg[und[(u >= p_join) & (u < p_join + p_rej)]] = -2
        if record:
            hist.append(adopters.copy() / M)

    adopters = np.bincount(alleg[alleg >= 0], minlength=C).astype(float)
    winner = int(np.argmax(adopters))
    total_joined = float((alleg >= 0).mean())
    concentration = float(adopters[winner] / max(1.0, adopters.sum()))  # singularity among joiners
    sacred = float(_sigmoid(P["hadd"] + mu[winner] * trust * P["K_mir"]))
    return {"share": float(adopters[winner] / M), "total_joined": total_joined,
            "concentration": concentration, "sacred": sacred,
            "hist": np.array(hist) if record else None}


def _religion(r):  # founded a religion?  sizable + unified + sacred (minorities count: >0.3)
    return r["total_joined"] > 0.3 and r["concentration"] > 0.6 and r["sacred"] > 0.6


def main():
    base = run_founding(0.0, False, 1.0, np.random.default_rng(11), record=True)
    conds = {
        "baseline (miracle)":        (0.0, False, 1.0),
        "no-miracle":                (0.0, False, 0.0),
        "persecution (no martyrs)":  (2.0, False, 1.0),
        "persecution + martyrdom":   (2.0, True, 1.0),
    }
    print("NORELK MVP-3 | founder + miracle\n")
    print(f"{'condition':>27} | {'joined':>7} | {'concen.':>7} | {'sacred':>7} | {'RELIGION':>8}")
    res = {}
    for name, (pers, mart, mu) in conds.items():
        acc = {"total_joined": [], "concentration": [], "sacred": [], "rel": []}
        for s in range(15):
            r = run_founding(pers, mart, mu, np.random.default_rng(200 + s))
            for k in ("total_joined", "concentration", "sacred"):
                acc[k].append(r[k])
            acc["rel"].append(_religion(r))
        m = {k: float(np.mean(acc[k])) for k in ("total_joined", "concentration", "sacred")}
        m["rel_rate"] = float(np.mean(acc["rel"]))
        res[name] = m
        print(f"{name:>27} | {m['total_joined']:>7.3f} | {m['concentration']:>7.3f} | "
              f"{m['sacred']:>7.3f} | {('YES' if m['rel_rate'] > 0.5 else 'no'):>8}")

    b, nm = res["baseline (miracle)"], res["no-miracle"]
    pp, pm = res["persecution (no martyrs)"], res["persecution + martyrdom"]
    print("\n== honesty checks ==")
    checks = [
        ("1 baseline founds a RELIGION (>half of runs)", b["rel_rate"] > 0.5,
         f"rel_rate {b['rel_rate']:.2f}, joined {b['total_joined']:.2f}, sacred {b['sacred']:.2f}"),
        ("2 SINGULARITY: one founder dominates joiners (concentration>0.6)", b["concentration"] > 0.6, f"{b['concentration']:.2f}"),
        ("3 no-miracle: following but NOT sacred (sacred<0.6, joined>0.3)",
         nm["sacred"] < 0.6 and nm["total_joined"] > 0.3, f"joined {nm['total_joined']:.2f}, sacred {nm['sacred']:.2f}"),
        ("4 persecution SHRINKS the movement (joined < half of baseline)",
         pp["total_joined"] < 0.5 * b["total_joined"], f"{pp['total_joined']:.2f} vs base {b['total_joined']:.2f}"),
        ("5 martyrdom rescues founding (RELIGION again)", pm["rel_rate"] > 0.5,
         f"rel_rate {pm['rel_rate']:.2f}, joined {pm['total_joined']:.2f}, sacred {pm['sacred']:.2f}"),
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
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        H = base["hist"]
        for f in range(P["C"]):
            ax[0].plot(H[:, f], label=f"claimant {f}")
        ax[0].set_title("many claimants -> ONE wins (singular founding)")
        ax[0].set_xlabel("time"); ax[0].set_ylabel("follower share"); ax[0].legend(fontsize=8)
        names = list(res.keys())
        x = np.arange(len(names)); w = 0.27
        ax[1].bar(x - w, [res[n]["total_joined"] for n in names], w, label="movement size")
        ax[1].bar(x, [res[n]["concentration"] for n in names], w, label="singularity")
        ax[1].bar(x + w, [res[n]["sacred"] for n in names], w, label="sacredness")
        ax[1].axhline(0.5, color="gray", ls=":")
        ax[1].set_xticks(x); ax[1].set_xticklabels(["base", "no-mir", "persec", "+martyr"], fontsize=9)
        ax[1].set_ylim(0, 1.05); ax[1].set_title("size / singularity / sacredness"); ax[1].legend(fontsize=8)
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp3_founder_miracle.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

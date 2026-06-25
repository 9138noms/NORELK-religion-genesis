"""NORELK MVP-6 — religion competition & cultural group selection (the strictness optimum).

Religions compete for members. Each has a strictness/cost c (tithe + demands). Strictness
SCREENS free-riders -> members cooperate more -> the group produces more public good. But the
cost is also a drag, and too much deters everyone. So net benefit is an INVERTED-U in strictness
(Iannaccone's "strict churches" + Big-Gods group selection): intermediate strictness wins.

  cooperation_r = moralizing_r * (floor + (1-floor)*min(1, c/c_sat))   # strictness -> commitment
  net_r         = cooperation_r * B  -  c                              # group good shared - cost
Replicator dynamics on population shares: religions with higher net grow (cultural selection).
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

B, FLOOR, C_SAT, BETA, STEPS = 2.0, 0.2, 0.7, 3.0, 200


def cooperation(c, moralizing):
    return moralizing * (FLOOR + (1 - FLOOR) * min(1.0, c / C_SAT))


def net_benefit(c, moralizing):
    return cooperation(c, moralizing) * B - c


def main():
    religions = [
        {"label": "lax c=0.1", "c": 0.1, "mor": 1},
        {"label": "c=0.3", "c": 0.3, "mor": 1},
        {"label": "c=0.5", "c": 0.5, "mor": 1},
        {"label": "c=0.7", "c": 0.7, "mor": 1},
        {"label": "c=0.9", "c": 0.9, "mor": 1},
        {"label": "strict c=1.1", "c": 1.1, "mor": 1},
        {"label": "non-moral c=0.5", "c": 0.5, "mor": 0},
    ]
    nets = np.array([net_benefit(r["c"], r["mor"]) for r in religions])

    # replicator dynamics: share_r *= exp(beta*(net_r - mean)); normalize
    share = np.ones(len(religions)) / len(religions)
    for _ in range(STEPS):
        mean = float((share * nets).sum())
        share = share * np.exp(BETA * (nets - mean))
        share /= share.sum()

    print("NORELK MVP-6 | religion competition (strictness optimum)\n")
    print(f"{'religion':>18} | {'coop':>5} | {'net':>6} | {'final share':>11}")
    for r, n, s in zip(religions, nets, share):
        print(f"{r['label']:>18} | {cooperation(r['c'], r['mor']):>5.2f} | {n:>6.2f} | {s:>11.3f}")

    mor_only = religions[:6]
    nets_mor = nets[:6]
    winner = int(np.argmax(share))
    peak = int(np.argmax(nets_mor))
    cs = [r["c"] for r in mor_only]
    print("\n== honesty checks ==")
    checks = [
        ("1 net is INVERTED-U in strictness (peak interior, not at ends)",
         0 < peak < len(nets_mor) - 1, f"peak at c={cs[peak]}"),
        ("2 winner = intermediate strictness (not laxest, not strictest)",
         religions[winner]["mor"] == 1 and 0.1 < religions[winner]["c"] < 1.1,
         f"winner {religions[winner]['label']}"),
        ("3 moralizing beats equal-cost non-moralizing",
         share[2] > share[6], f"moral c=0.5 {share[2]:.3f} vs non-moral {share[6]:.3f}"),
        ("4 group selection: winner dominates (share>0.5)", share[winner] > 0.5, f"{share[winner]:.3f}"),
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
        ax[0].plot([r["c"] for r in mor_only], nets_mor, "o-")
        ax[0].axvline(cs[peak], color="firebrick", ls="--", label=f"optimum c={cs[peak]}")
        ax[0].set_xlabel("strictness c"); ax[0].set_ylabel("net benefit")
        ax[0].set_title("net benefit is an inverted-U in strictness"); ax[0].legend()
        labels = [r["label"] for r in religions]
        ax[1].bar(range(len(religions)), share, color=["C0"] * 6 + ["firebrick"])
        ax[1].set_xticks(range(len(religions))); ax[1].set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax[1].set_ylabel("final membership share")
        ax[1].set_title("intermediate-strict moralizing religion wins")
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp6_competition.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

"""NORELK MVP-2 — does religion buy cooperation? (Big Gods)

A public-goods social dilemma: cooperating costs you, but the group gains. Materially,
defection always pays better -> cooperation collapses, worse as the group grows (your
share of the pot you fund shrinks like r/N).

Religion enters as a *moralizing watcher*: a believer anticipates divine punishment for
defecting (it angers the watching agent), proportional to god-belief g. This is the
Norenzayan "Big Gods" mechanism. We test its SPECIFICITY and its SCALING with group size.

Bounded-rational choice: cooperate with prob sigmoid(beta * net_advantage), where
  net_advantage = k*(r/N - 1)            # material (negative: cooperating is costly)
                + g * PUNISH * moralizing # divine: defecting feels punished (only if moralizing)

Conditions:
  secular        : g=0
  god-not-moral  : g high, moralizing=0   (a god exists but doesn't care about behaviour)
  moralizing-god : g high, moralizing=1   (the Big God)

Predictions:
  - secular & god-not-moral collapse in LARGE groups; moralizing-god sustains cooperation.
  - the moralizing advantage GROWS with group size N (Big Gods needed for big societies).
  - believers (cooperators) are individually worse off than defectors by k
    -> sets up WHY persistence needs group selection (a later experiment).
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def coop_rate(N, g_mean, moralizing, k, r, punish, beta, rng, reps=200):
    """Mean cooperation rate over `reps` independent groups of size N."""
    rates = np.empty(reps)
    for j in range(reps):
        g = np.clip(rng.normal(g_mean, 0.08, size=N), 0.0, 1.0) if g_mean > 0 else np.zeros(N)
        net_adv = k * (r / N - 1.0) + g * punish * moralizing
        p = _sigmoid(beta * net_adv)
        rates[j] = float((rng.random(N) < p).mean())
    return float(rates.mean())


def main():
    k, r, punish, beta = 1.0, 2.0, 1.5, 4.0
    Ns = [4, 10, 30, 100, 300]
    conds = {
        "secular (g=0)":         (0.0, 0),
        "god-not-moral (g=.9)":  (0.9, 0),
        "moralizing-god (g=.9)": (0.9, 1),
    }
    rng = np.random.default_rng(42)
    print(f"NORELK MVP-2 | public goods: cost k={k}, multiplier r={r}, divine PUNISH={punish}\n")
    print(f"cooperation rate by group size N:")
    header = "  condition".ljust(26) + "".join(f"{('N='+str(n)):>8}" for n in Ns)
    print(header)
    data = {}
    for name, (g, mor) in conds.items():
        row = [coop_rate(N, g, mor, k, r, punish, beta, rng) for N in Ns]
        data[name] = row
        print(name.ljust(26) + "".join(f"{v:>8.3f}" for v in row))

    sec = np.array(data["secular (g=0)"])
    nmo = np.array(data["god-not-moral (g=.9)"])
    mor = np.array(data["moralizing-god (g=.9)"])
    iN = Ns.index(300)  # large group
    print("\n== honesty checks (N=300, large group) ==")
    checks = [
        ("1 secular collapses in big group (<0.3)", sec[iN] < 0.3, f"{sec[iN]:.3f}"),
        ("2 moralizing-god sustains coop (>0.6)", mor[iN] > 0.6, f"{mor[iN]:.3f}"),
        ("3 specificity: god-not-moral ~ secular (not moralizing)",
         abs(nmo[iN] - sec[iN]) < 0.1 and nmo[iN] < 0.3, f"god-not-moral {nmo[iN]:.3f} vs secular {sec[iN]:.3f}"),
        ("4 secular collapses but moralizing holds -> relative advantage grows with N",
         sec[iN] < sec[0] and mor[iN] > 0.6 and
         (mor[iN] / max(sec[iN], 1e-6)) > (mor[0] / max(sec[0], 1e-6)),
         f"secular {sec[0]:.2f}->{sec[iN]:.2f}, moral {mor[0]:.2f}->{mor[iN]:.2f}, "
         f"ratio {mor[0]/max(sec[0],1e-6):.0f}x->{mor[iN]/max(sec[iN],1e-6):.0f}x"),
    ]
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")
    print(f"\nnote: a cooperating believer earns k={k} LESS than a defector each round")
    print(f"      -> religion is individually costly; persistence needs group-level benefit (later MVP).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7.5, 4.6))
        for name, row in data.items():
            plt.plot(Ns, row, "o-", label=name)
        plt.xscale("log"); plt.ylim(-0.02, 1.02)
        plt.axhline(0.5, color="gray", ls=":", lw=1)
        plt.xlabel("group size N (log)"); plt.ylabel("cooperation rate")
        plt.title("NORELK MVP-2: moralizing god sustains cooperation as groups grow")
        plt.legend(); plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp2_big_gods.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

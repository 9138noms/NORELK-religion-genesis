"""NORELK MVP-8 — how a CULT (사이비) emerges: exploitation locked in by exit barriers.

A member's welfare = sacred/social value S - extraction E (tithe, labor, control demanded by the
leader). If E < S they gain; if E > S they are EXPLOITED (welfare < 0).

People leave when discontent (= -welfare) exceeds the EXIT BARRIER X. X = isolation + shunning +
sunk cost + sacred lock-in (a charismatic leader who cuts outside ties and sacralizes loyalty
RAISES X). Content members never leave.

Phase diagram over (extraction E, exit barrier X):
  low E              -> HEALTHY religion (welfare>0, members stay willingly)
  high E, low X      -> COLLAPSE (exploited members walk out)
  high E, high X     -> CULT: high retention DESPITE negative welfare (trapped & exploited)

The cult signature = high retention AND negative member welfare. (A healthy religion also retains,
but its members are better off.)
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

S, BETA, N, T = 1.0, 4.0, 400, 60


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def run_cult(E, X, rng):
    welfare = S - E + rng.normal(0, 0.1, N)   # per-member net (fixed)
    inside = np.ones(N, bool)
    for _ in range(T):
        disc = -welfare
        p_leave = np.where((disc > 0) & inside, _sigmoid(BETA * (disc - X)), 0.0)
        inside &= ~((rng.random(N) < p_leave))
        if not inside.any():
            break
    return float(inside.mean()), float(welfare[inside].mean()) if inside.any() else 0.0


def classify(ret, wel):
    if ret < 0.3:
        return "collapse"
    if wel < -0.05:
        return "CULT"
    return "healthy"


def main():
    Es = [0.4, 0.8, 1.2, 1.6, 2.0]
    Xs = [0.0, 0.5, 1.0, 2.0, 3.0]
    R = np.zeros((len(Es), len(Xs)))
    W = np.zeros((len(Es), len(Xs)))
    label = [[None] * len(Xs) for _ in Es]
    for i, E in enumerate(Es):
        for j, X in enumerate(Xs):
            rets, wels = [], []
            for s in range(10):
                r, w = run_cult(E, X, np.random.default_rng(900 + i * 50 + j * 7 + s))
                rets.append(r); wels.append(w)
            R[i, j] = np.mean(rets); W[i, j] = np.mean(wels); label[i][j] = classify(R[i, j], W[i, j])

    print("NORELK MVP-8 | cult emergence (extraction x exit-barrier phase diagram)\n")
    print("outcome grid (rows = extraction E, cols = exit barrier X):")
    print("        " + "".join(f"X={x:<6}" for x in Xs))
    for i, E in enumerate(Es):
        print(f"  E={E:<4}" + "".join(f"{label[i][j]:<8}" for j in range(len(Xs))))
    print("\nretention / welfare at extremes:")
    print(f"  healthy (E=0.4,X=0.0): ret {R[0,0]:.2f}, welfare {W[0,0]:+.2f}")
    print(f"  collapse(E=2.0,X=0.0): ret {R[4,0]:.2f}, welfare {W[4,0]:+.2f}")
    print(f"  CULT   (E=2.0,X=3.0): ret {R[4,4]:.2f}, welfare {W[4,4]:+.2f}")

    print("\n== honesty checks ==")
    checks = [
        ("1 low extraction -> healthy (E=0.4 ret>0.9, welfare>0)", R[0, 0] > 0.9 and W[0, 0] > 0, f"ret {R[0,0]:.2f}, wel {W[0,0]:+.2f}"),
        ("2 high extraction + low barrier -> collapse (E=2.0,X=0 ret<0.3)", R[4, 0] < 0.3, f"ret {R[4,0]:.2f}"),
        ("3 high extraction + high barrier -> CULT (E=2.0,X=3 ret>0.6 AND welfare<0)",
         R[4, 4] > 0.6 and W[4, 4] < 0, f"ret {R[4,4]:.2f}, wel {W[4,4]:+.2f}"),
        ("4 cult signature: trapped+exploited (cult retention > collapse retention, both exploited)",
         R[4, 4] > R[4, 0] + 0.4, f"cult ret {R[4,4]:.2f} vs collapse ret {R[4,0]:.2f}"),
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
        for a, M, title, cmap in [(ax[0], R, "retention", "viridis"), (ax[1], W, "member welfare", "RdBu")]:
            im = a.imshow(M, origin="lower", aspect="auto", cmap=cmap,
                          vmin=(-1 if title == "member welfare" else 0), vmax=1,
                          extent=[-0.5, len(Xs) - 0.5, -0.5, len(Es) - 0.5])
            a.set_xticks(range(len(Xs))); a.set_xticklabels(Xs)
            a.set_yticks(range(len(Es))); a.set_yticklabels(Es)
            a.set_xlabel("exit barrier X"); a.set_ylabel("extraction E"); a.set_title(title)
            fig.colorbar(im, ax=a, fraction=0.046)
        # mark cult cells
        for i in range(len(Es)):
            for j in range(len(Xs)):
                if label[i][j] == "CULT":
                    ax[0].text(j, i, "CULT", ha="center", va="center", color="red", fontsize=8, fontweight="bold")
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp8_cult.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

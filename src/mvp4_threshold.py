"""NORELK MVP-4 extra — pin down the corruption phase transition.

Fine sweep of rho around the critical region to (a) locate rho* (where P(revolution)=0.5)
and (b) measure how SHARP the transition is (the rho-width from P=0.1 to P=0.9).
Reuses mvp4's machinery.
"""
from __future__ import annotations
import sys

import numpy as np

import config
import mvp4

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _cross(rhos, Ps, level):
    """linear-interpolate the rho where P first reaches `level`."""
    for i in range(1, len(rhos)):
        if Ps[i - 1] < level <= Ps[i]:
            t = (level - Ps[i - 1]) / (Ps[i] - Ps[i - 1] + 1e-12)
            return rhos[i - 1] + t * (rhos[i] - rhos[i - 1])
    return None


def main():
    rhos = [round(0.40 + 0.01 * i, 2) for i in range(21)]  # 0.40 .. 0.60
    res = mvp4.sweep(0.5, rhos, 40, 9000)
    Ps = [res[r]["P_revolution"] for r in rhos]
    refs = [res[r]["reform"] for r in rhos]

    print("NORELK MVP-4 threshold | fine sweep, 40 seeds/rho\n")
    print(f"{'rho':>5} | {'P(revolution)':>13} | {'reform_share':>12}")
    for r, p, rf in zip(rhos, Ps, refs):
        bar = "#" * int(round(p * 30))
        print(f"{r:>5.2f} | {p:>13.2f} | {rf:>12.2f}  {bar}")

    r10, r50, r90 = _cross(rhos, Ps, 0.1), _cross(rhos, Ps, 0.5), _cross(rhos, Ps, 0.9)
    print("\n-- transition geometry --")
    print(f"  critical point rho* (P=0.5): {r50:.3f}" if r50 else "  rho* not in range")
    if r10 and r90:
        print(f"  transition width (P 0.1->0.9): rho {r10:.3f} -> {r90:.3f}  (width {r90 - r10:.3f})")
        print(f"  => outside this ~{r90 - r10:.2f}-wide band, outcome is almost certain (0 or 1).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7.5, 4.6))
        plt.plot(rhos, Ps, "o-", label="P(revolution)")
        if r50:
            plt.axvline(r50, color="firebrick", ls="--", label=f"rho* = {r50:.3f}")
        if r10 and r90:
            plt.axvspan(r10, r90, color="orange", alpha=0.15, label=f"transition band ({r90-r10:.2f} wide)")
        plt.axhline(0.5, color="gray", ls=":", lw=1)
        plt.xlabel("corruption rho"); plt.ylabel("P(revolution)")
        plt.title("NORELK MVP-4: the corruption phase transition (zoomed)")
        plt.legend(); plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp4_threshold.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

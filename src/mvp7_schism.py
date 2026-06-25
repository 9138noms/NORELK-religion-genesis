"""NORELK MVP-7 — when does a religion SCHISM (split into denominations)?

Each believer holds a doctrinal position x in [0,1] (interpretation on some axis). Three forces:
  - bounded-confidence conformity: you move toward the mean of others whose view is within eps of
    yours (you ignore the far-off) -- Hegselmann-Krause opinion dynamics.
  - central AUTHORITY: an orthodoxy x_orth pulls everyone in with strength A.
  - drift: small individual reinterpretation noise.

Strong authority -> one cluster (unity). Weak authority and/or narrow tolerance eps (you only listen
to the like-minded) -> the doctrine distribution FRAGMENTS into >=2 clusters = schism.
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def count_clusters(x, gap=0.06, min_frac=0.05):
    xs = np.sort(x)
    clusters, cur = [], [xs[0]]
    for v in xs[1:]:
        if v - cur[-1] <= gap:
            cur.append(v)
        else:
            clusters.append(cur); cur = [v]
    clusters.append(cur)
    return sum(1 for c in clusters if len(c) >= min_frac * len(x))


def run_schism(A, eps, rng, N=300, T=80, w_conf=0.3, noise=0.01, x_orth=0.5):
    x = rng.random(N)
    for _ in range(T):
        D = np.abs(x[:, None] - x[None, :])
        W = (D < eps).astype(float)
        mean_nbr = (W * x[None, :]).sum(1) / W.sum(1)
        x = x + w_conf * (mean_nbr - x) + A * (x_orth - x) + rng.normal(0, noise, N)
        x = np.clip(x, 0, 1)
    return count_clusters(x)


def sweep(values, fixed, varying, n_seeds, seed0):
    out = {}
    for v in values:
        nc = []
        for s in range(n_seeds):
            kw = {varying: v, **fixed}
            nc.append(run_schism(rng=np.random.default_rng(seed0 + int(v * 1000) + s), **kw))
        out[v] = {"clusters": float(np.mean(nc)), "schism_rate": float(np.mean([c >= 2 for c in nc]))}
    return out


def main():
    As = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
    epss = [0.05, 0.10, 0.15, 0.25, 0.40]

    auth = sweep(As, {"eps": 0.15}, "A", 12, 1000)        # authority sweep (tolerance fixed)
    tol = sweep(epss, {"A": 0.0}, "eps", 12, 5000)        # tolerance sweep (no authority)

    print("NORELK MVP-7 | schism conditions\n")
    print("authority sweep (eps=0.15):")
    print(f"{'A':>6} | {'clusters':>8} | {'schism_rate':>11}")
    for A in As:
        print(f"{A:>6.2f} | {auth[A]['clusters']:>8.2f} | {auth[A]['schism_rate']:>11.2f}")
    print("\ntolerance sweep (A=0, narrow eps = intolerant of differing views):")
    print(f"{'eps':>6} | {'clusters':>8} | {'schism_rate':>11}")
    for e in epss:
        print(f"{e:>6.2f} | {tol[e]['clusters']:>8.2f} | {tol[e]['schism_rate']:>11.2f}")

    print("\n== honesty checks ==")
    checks = [
        ("1 strong authority -> unity (A=0.4 schism_rate<0.2)", auth[0.4]["schism_rate"] < 0.2, f"{auth[0.4]['schism_rate']:.2f}"),
        ("2 weak authority -> schism (A=0 schism_rate>0.6)", auth[0.0]["schism_rate"] > 0.6, f"{auth[0.0]['schism_rate']:.2f}"),
        ("3 authority suppresses schism (A=0 >> A=0.4)",
         auth[0.0]["schism_rate"] - auth[0.4]["schism_rate"] > 0.5,
         f"{auth[0.0]['schism_rate']:.2f} -> {auth[0.4]['schism_rate']:.2f}"),
        ("4 narrow tolerance -> more schism (eps=0.05 > eps=0.40)",
         tol[0.05]["schism_rate"] > tol[0.40]["schism_rate"],
         f"eps0.05 {tol[0.05]['schism_rate']:.2f} vs eps0.40 {tol[0.40]['schism_rate']:.2f}"),
    ]
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")

    traj = np.random.default_rng(3)
    x = traj.random(300)
    snaps = [x.copy()]
    for t in range(80):
        D = np.abs(x[:, None] - x[None, :]); W = (D < 0.15).astype(float)
        x = x + 0.3 * ((W * x[None, :]).sum(1) / W.sum(1) - x) + 0.0 * (0.5 - x) + traj.normal(0, 0.01, 300)
        x = np.clip(x, 0, 1)
        if t in (4, 19, 79):
            snaps.append(x.copy())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ax[0].plot(As, [auth[A]["schism_rate"] for A in As], "o-", label="vs authority A")
        ax[0].plot(epss, [tol[e]["schism_rate"] for e in epss], "s--", label="vs tolerance eps")
        ax[0].set_xlabel("authority A  /  tolerance eps"); ax[0].set_ylabel("schism rate")
        ax[0].set_title("schism: weak authority OR narrow tolerance"); ax[0].legend(fontsize=8)
        for i, sn in enumerate(snaps):
            ax[1].hist(sn, bins=30, range=(0, 1), alpha=0.5, label=f"t={[0,5,20,80][i]}")
        ax[1].set_xlabel("doctrinal position"); ax[1].set_ylabel("count")
        ax[1].set_title("no authority: one belief splits into denominations"); ax[1].legend(fontsize=8)
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp7_schism.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

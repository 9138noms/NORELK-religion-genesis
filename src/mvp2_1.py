"""NORELK MVP-2.1 — religion is not the SOURCE of morality, but its AMPLIFIER.

User correction: humans have innate conscience PRIOR to religion, and it varies per person.
MVP-2 wrongly modelled secular humans as zero-conscience calculators. Fix it.

A cooperator's net incentive now has FOUR parts:
  net = k*(r/N - 1)                # material: cooperating is costly (worse as group grows)
      + m_i * w_consc              # innate conscience (intrinsic, varies per person, FLAT in N)
      + w_rep * min(1, K/N)        # reputation/reciprocity (works only while others can track you;
                                   #                         DECAYS with group size N, capacity K)
      + g_i * PUNISH * moralizing  # a moralizing god = a watcher who never stops seeing (FLAT in N)

So WITHOUT religion: small groups cooperate (conscience + reputation), but as the group grows
reputation fails and only modest conscience remains -> cooperation decays (not to zero).
A moralizing god restores an ever-present watcher -> EXTENDS cooperation to large anonymous groups,
and lifts LOW-conscience people the most. Religion amplifies/extends pre-existing morality.

This matches the actual Big Gods claim (Norenzayan): morality is older than big gods; big gods
are a cultural technology to scale cooperation beyond face-to-face groups.
"""
from __future__ import annotations
import sys

import numpy as np

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

P = dict(k=1.0, r=2.0, beta=4.0, punish=1.5, w_consc=1.5, w_rep=1.2, K=7.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def run(N, g_mean, moralizing, rng, reps=300):
    ms, cs = [], []
    for _ in range(reps):
        m = rng.random(N)  # innate conscience ~ U(0,1), heterogeneous
        g = np.clip(rng.normal(g_mean, 0.08, N), 0, 1) if g_mean > 0 else np.zeros(N)
        net = (P["k"] * (P["r"] / N - 1.0)
               + m * P["w_consc"]
               + P["w_rep"] * min(1.0, P["K"] / N)
               + g * P["punish"] * moralizing)
        p = _sigmoid(P["beta"] * net)
        cs.append((rng.random(N) < p).astype(float)); ms.append(m)
    return float(np.concatenate(cs).mean()), np.concatenate(ms), np.concatenate(cs)


def main():
    Ns = [4, 10, 30, 100, 300]
    rng = np.random.default_rng(7)
    print("NORELK MVP-2.1 | innate conscience + religion-as-amplifier\n")
    print(f"cooperation rate by group size N:")
    print("  condition".ljust(24) + "".join(f"{('N='+str(n)):>8}" for n in Ns))
    sec, mor = [], []
    for N in Ns:
        s, _, _ = run(N, 0.0, 0, rng)
        r, _, _ = run(N, 0.9, 1, rng)
        sec.append(s); mor.append(r)
    print("secular (conscience only)".ljust(24) + "".join(f"{v:>8.3f}" for v in sec))
    print("moralizing-god".ljust(24) + "".join(f"{v:>8.3f}" for v in mor))

    # who does religion help? tertiles of innate conscience at large N
    Nbig = 300
    _, ms_s, cs_s = run(Nbig, 0.0, 0, rng, reps=600)
    _, ms_r, cs_r = run(Nbig, 0.9, 1, rng, reps=600)
    edges = np.quantile(ms_s, [0, 1 / 3, 2 / 3, 1.0])
    print(f"\nlarge group (N={Nbig}) cooperation by innate-conscience tertile:")
    print(f"{'conscience':>12} | {'secular':>8} | {'+religion':>9} | {'lift':>6}")
    lifts = {}
    for lo, hi, lbl in [(edges[0], edges[1], "low"), (edges[1], edges[2], "mid"), (edges[2], edges[3] + 1e-9, "high")]:
        ss = cs_s[(ms_s >= lo) & (ms_s < hi)].mean()
        rr = cs_r[(ms_r >= lo) & (ms_r < hi)].mean()
        lifts[lbl] = rr - ss
        print(f"{lbl:>12} | {ss:>8.3f} | {rr:>9.3f} | {rr - ss:>6.3f}")

    print("\n== honesty checks ==")
    iB = Ns.index(Nbig)
    checks = [
        ("1 small group cooperates WITHOUT religion (secular N=4 > 0.6)", sec[0] > 0.6, f"{sec[0]:.3f}"),
        ("2 secular decays with scale (N=300 < N=4)", sec[iB] < sec[0], f"{sec[0]:.2f}->{sec[iB]:.2f}"),
        ("3 conscience floor: secular N=300 not ~0 (>0.15) -> religion not sole source", sec[iB] > 0.15, f"{sec[iB]:.3f}"),
        ("4 religion EXTENDS coop at scale (mor - sec at N=300 > 0.3)", mor[iB] - sec[iB] > 0.3, f"{mor[iB]-sec[iB]:.3f}"),
        ("5 religion lifts LOW-conscience most (lift_low > lift_high)", lifts["low"] > lifts["high"],
         f"low {lifts['low']:.2f} vs high {lifts['high']:.2f}"),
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
        ax[0].plot(Ns, sec, "o-", label="secular (conscience+reputation)")
        ax[0].plot(Ns, mor, "s-", label="moralizing-god")
        ax[0].set_xscale("log"); ax[0].set_ylim(0, 1.02); ax[0].axhline(0.5, color="gray", ls=":")
        ax[0].set_xlabel("group size N (log)"); ax[0].set_ylabel("cooperation rate")
        ax[0].set_title("religion EXTENDS cooperation to large groups"); ax[0].legend()
        labels = ["low", "mid", "high"]
        x = np.arange(3); w = 0.38
        ax[1].bar(x - w / 2, [cs_s[(ms_s >= edges[i]) & (ms_s < edges[i + 1] + (1e-9 if i == 2 else 0))].mean() for i in range(3)], w, label="secular")
        ax[1].bar(x + w / 2, [cs_r[(ms_r >= edges[i]) & (ms_r < edges[i + 1] + (1e-9 if i == 2 else 0))].mean() for i in range(3)], w, label="+religion")
        ax[1].set_xticks(x); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 1.02)
        ax[1].set_xlabel("innate conscience tertile"); ax[1].set_ylabel("cooperation rate (N=300)")
        ax[1].set_title("religion lifts the LOW-conscience most"); ax[1].legend()
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp2_1_conscience.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

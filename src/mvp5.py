"""NORELK MVP-5 (capstone) — reproduce Christianity / Islam / Buddhism founding.

Feed each religion's real founding CONDITIONS as parameters into the MVP-3 founder engine
and compare emergent structural signatures to history. This is VALIDATION + FALSIFICATION,
not content reproduction (n=3, no fitting -> qualitative directional predictions only).

  Christianity : strong miracle (resurrection), HEAVY persecution, MARTYRDOM -> founds slowly,
                 sacred, via martyr-credibility. (grassroots, persecuted minority -> later state)
  Islam        : strong revelation (agent claim), POLITICAL backing (persecution<0 tailwind),
                 no martyrdom needed -> founds FAST and large.
  Buddhism     : founder by INSIGHT/enlightenment, NON-theistic (NO god-agent, NO moralizing
                 high god); royal patronage (low persecution). miracle/agent-claim mu=0.

★ THE KEY TEST: our 'sacredness' = belief in a hidden AGENT (HADD + miracle). Buddhism has no
such agent. So the model should FAIL to sacralize Buddhism -> it founds a big following but
scores 'not a (theistic) religion'. That mismatch is the honest falsification: our model
captures Abrahamic/agent-based religion, not non-theistic insight religion.
"""
from __future__ import annotations
import sys

import numpy as np

import config
import mvp3

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# (persecution, martyrdom, mu_scale)
RELIGIONS = {
    "Christianity": dict(persecution=2.0, martyrdom=True, mu=1.0,
                         history="founds slowly under persecution; sacred; martyrs"),
    "Islam":        dict(persecution=-0.5, martyrdom=False, mu=1.0,
                         history="founds FAST & large; political backing; sacred"),
    "Buddhism":     dict(persecution=-0.3, martyrdom=False, mu=0.0,
                         history="real religion, but NON-theistic (insight, no god-agent)"),
}


def _time_to_milestone(hist, frac=0.5):
    """steps until the winner reaches an ABSOLUTE population share `frac`
    (lower = faster spread; len(T) if it never gets there = a stunted/persecuted minority)."""
    final = hist[-1]
    w = int(np.argmax(final))
    traj = hist[:, w]
    for t in range(len(traj)):
        if traj[t] >= frac:
            return t
    return len(traj)


def run_religion(cfg, n_seeds, seed0):
    size, sacred, founded, halft = [], [], [], []
    for s in range(n_seeds):
        r = mvp3.run_founding(cfg["persecution"], cfg["martyrdom"], cfg["mu"],
                              np.random.default_rng(seed0 + s), record=True)
        size.append(r["total_joined"]); sacred.append(r["sacred"]); founded.append(mvp3._religion(r))
        halft.append(_time_to_milestone(r["hist"], 0.5))
    return {"size": float(np.mean(size)), "sacred": float(np.mean(sacred)),
            "founded_rate": float(np.mean(founded)), "halftime": float(np.mean(halft))}


def main():
    res = {name: run_religion(cfg, 12, 300 + 50 * i) for i, (name, cfg) in enumerate(RELIGIONS.items())}

    print("NORELK MVP-5 | reproducing 3 religions (validation + falsification)\n")
    print(f"{'religion':>13} | {'movement':>8} | {'sacred':>7} | {'founded?':>8} | {'t→50%pop':>9}")
    for name in RELIGIONS:
        r = res[name]
        print(f"{name:>13} | {r['size']:>8.2f} | {r['sacred']:>7.2f} | "
              f"{('YES' if r['founded_rate'] > 0.5 else 'NO'):>8} | {r['halftime']:>9.1f}")

    chr_, isl, bud = res["Christianity"], res["Islam"], res["Buddhism"]
    print("\n== honesty checks (structural predictions) ==")
    checks = [
        ("1 Christianity founds via martyrdom & is sacred (founded, sacred>0.6)",
         chr_["founded_rate"] > 0.5 and chr_["sacred"] > 0.6, f"founded {chr_['founded_rate']:.2f}, sacred {chr_['sacred']:.2f}"),
        ("2 Islam founds FASTER & larger than Christianity (political backing)",
         isl["halftime"] < chr_["halftime"] and isl["size"] > chr_["size"],
         f"speed {isl['halftime']:.1f} vs {chr_['halftime']:.1f}, size {isl['size']:.2f} vs {chr_['size']:.2f}"),
        ("3 ★ FALSIFICATION: Buddhism gets a following but model can't sacralize it (sacred<0.6 -> NO)",
         bud["size"] > 0.3 and bud["sacred"] < 0.6 and bud["founded_rate"] < 0.5,
         f"size {bud['size']:.2f}, sacred {bud['sacred']:.2f}, founded {bud['founded_rate']:.2f}"),
    ]
    allpass = True
    for name, ok, detail in checks:
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    print(f"\nVERDICT: {'ALL PASS' if allpass else 'SOME FAIL'}")
    print("\ninterpretation: the model reproduces the STRUCTURE of the two Abrahamic (founder+")
    print("  miracle+god) faiths -- martyr-rescued Christianity, fast political Islam -- but is")
    print("  FALSIFIED on Buddhism: our sacredness is agent/god-based, so a non-theistic insight")
    print("  religion reads as 'just a movement'. Gap found = what to add (non-agentic sacred: ")
    print("  an insight/dharma attractor, impersonal karma) for a later mechanism.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        names = list(RELIGIONS.keys()); x = np.arange(len(names)); w = 0.38
        ax[0].bar(x - w / 2, [res[n]["size"] for n in names], w, label="movement size")
        ax[0].bar(x + w / 2, [res[n]["sacred"] for n in names], w, label="sacredness")
        ax[0].axhline(0.6, color="gray", ls=":")
        ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=9); ax[0].set_ylim(0, 1.05)
        ax[0].set_title("Buddhism: big following, but model can't sacralize it"); ax[0].legend(fontsize=8)
        ax[1].bar(x, [res[n]["halftime"] for n in names], color=["C0", "C1", "C2"])
        ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=9)
        ax[1].set_ylabel("time to half spread (lower=faster)")
        ax[1].set_title("Islam fast (political) vs Christianity slow (persecuted)")
        plt.tight_layout()
        fig_path = config.OUTPUT_DIR / "mvp5_three_religions.png"
        plt.savefig(fig_path, dpi=120)
        print(f"\nfigure -> {fig_path}")
    except Exception as e:
        print(f"\n(figure skipped: {e})")


if __name__ == "__main__":
    main()

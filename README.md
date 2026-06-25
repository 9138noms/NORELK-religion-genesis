# NORELK — Religion Genesis

A computational lab that does **not *program* religion**. It gives agents a few low-level
cognitive and social primitives and watches whether religion-like structure — god-attribution,
ritual, shared doctrine, cooperation, founders, revolutions, schisms, cults — **emerges on its
own**, then verifies every claim with objective metrics and control/ablation experiments.

Part of the **NOMS-LAB** experiment series. Exploratory research; reproducible from source.

---

## The discipline (why this isn't cheating)

Coding "religion" directly would be circular. We only ever code these primitives:

1. **uncontrollable events** (random misfortune),
2. **HADD** — a bias to see a *hidden agent* behind randomness (Barrett's hyperactive agency detection),
3. **social imitation** (conformist transmission),
4. **mortality/anxiety** + a heterogeneous, **innate conscience** that exists *before* religion.

If religion appears, it is genuinely emergent. Every headline claim is backed by a **control**
(e.g., switch HADD off → god-belief must vanish) and **pre-registered PASS/FAIL checks**. Every
script prints `ALL PASS`. Metrics are objective numbers, never eyeballed plots.

Three lessons recurred and are baked into the code:
symmetry only breaks under **super-linear (conformist) copying**; a tiny per-step probability
**drains everything over many steps** (watch the trickle); use **absolute**, not relative, metrics.

---

## Experiments & findings

| # | Question | Key finding |
|---|----------|-------------|
| **0** | Do we invent a god for random events? | Only when the **HADD bias overrides Occam's razor**. A rational agent stays skeptical on noise — yet still detects *real* causes (not a broken skeptic). |
| **0+** | Evidence vs faith | The more evidence you pile up, the **stronger the bias must be** to keep a false belief (∝ √T, matching the BIC Occam penalty). |
| **1** | Private superstition → shared religion? | **Two separable ingredients**: conformist transmission makes belief *shared*; HADD makes it *sacred*. Conformity alone = a fad; HADD alone = private superstitions; **both = religion**. |
| **2 / 2.1** | Does religion create morality? | No — morality is **innate and prior** (heterogeneous conscience). A moralizing watcher-god **extends** cooperation to large anonymous groups and lifts the **low-conscience most** (Big Gods). |
| **3** | The founder path (prophet + miracle) | Many claimants compete → **one wins** (singular founding). Charisma + social proof make a *following*; a **miracle claim** (testimony, Hume-discounted) makes it *sacred*; persecution kills it, **martyrdom rescues** it. |
| **4** | Corruption → revolution | A **razor-sharp phase transition** (ρ\*≈0.50, ~2% wide): below it nothing, above it near-certain reform cascade. Mild corruption → quiet exodus; severe → organized revolution. Suppressing reformers diverts people to *leaving entirely*. |
| **5** | Reproduce Christianity / Islam / Buddhism | Reproduces the **structure** of the two Abrahamic faiths (slow martyr-rescued Christianity; fast politically-backed Islam). **Falsified on Buddhism** — our sacredness is agent/god-based, so a non-theistic insight religion reads as "just a movement". A known, honest scope limit. |
| **6** | Religion competition | Net benefit is an **inverted-U in strictness**; **intermediate-strict** moralizing religions win (Iannaccone's strict churches + cultural group selection). |
| **7** | Schism (when does it split?) | **Weak central authority OR narrow interpretive tolerance** fragments doctrine into denominations (bounded-confidence dynamics). Even tiny authority unifies. |
| **8** | Cults (사이비) | Phase diagram of extraction × exit-barrier: low extraction = healthy; high extraction + low barrier = collapse; **high extraction + high barrier = cult** — high retention *despite negative member welfare* (trapped & exploited). |

### Selected figures

The seed of religion (HADD overriding Occam) and shared-vs-sacred:

![HADD](figures/mvp0_hadd_sweep.png)
![shared vs sacred](figures/mvp1_shared_vs_sacred.png)

Religion extends innate morality to large groups; the founder + miracle path:

![Big Gods](figures/mvp2_1_conscience.png)
![founder + miracle](figures/mvp3_founder_miracle.png)

Corruption is a sharp phase transition; the three-religion validation (Buddhism falsifies):

![corruption threshold](figures/mvp4_threshold.png)
![three religions](figures/mvp5_three_religions.png)

Competition, schism, cults:

![competition](figures/mvp6_competition.png)
![schism](figures/mvp7_schism.png)
![cults](figures/mvp8_cult.png)

(All figures in [`figures/`](figures/).)

---

## Run

Python 3.11+, `numpy`, `matplotlib`.

```bash
pip install -r requirements.txt
python src/mvp0.py        # ... through mvp8_cult.py
```

Each script prints a metrics table + `ALL PASS` and writes a figure + JSON. Heavy outputs go to
`D:\NOMS-LAB-D\NORELK` if that drive exists, else to a local `_local_out/` folder (see `src/config.py`).

---

## Honest limitations

- Highly abstract: it models **mechanisms**, not theological content. "Corruption", "sacredness",
  "miracle" are operationalized as scalars.
- The historical comparison (MVP-5) is **n=3, not fitted** → qualitative directional predictions only.
- The **Buddhism falsification is a real scope limit**: sacredness here is agent/god-based, so
  non-theistic, insight/karma-based religion is not captured. (A future mechanism — a non-agentic
  "dharma/insight" attractor — would address it.)

## Grounding

HADD (Barrett) · modes of religiosity (Whitehouse) · Big Gods (Norenzayan) · strict churches
(Iannaccone) · bounded-confidence opinion dynamics (Hegselmann–Krause / Deffuant) · conformist
transmission (Boyd & Richerson) · Hume on miracles.

## License

MIT — see [LICENSE](LICENSE).

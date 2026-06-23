# Memristor Neuromorphic Computing

Hardware-in-the-loop neuromorphic computing with a memristive synaptic device.
This repository couples a **measured memristor** (a solution-processed **SnS₂**
two-terminal device) into the forward pass of a small neural network, and
explores **open-loop** and **closed-loop** schemes for driving the device during
training. It also characterises the device's **synaptic plasticity** —
long-term potentiation / depression (LTP/LTD) and paired-pulse
facilitation / depression (PPF/PPD).

> Work carried out at the National Physical Laboratory (NPL). See
> [Publications](#publications) for the associated papers.

---

## 1. Motivation

Conventional deep learning stores every weight in digital memory and updates it
in software. Neuromorphic hardware instead uses **physical devices** —
memristors — whose **conductance is the synaptic weight**. The promise is
analog, low-energy, in-memory computation.

The question this project asks is narrow and concrete:

> Can a *real, measured* memristor be placed inside a neural network's forward
> pass, and can its operating point be controlled — open-loop or via
> closed-loop feedback — while the rest of the network learns around it?

This is a **proof-of-concept**, deliberately scoped to a **single physical
synapse** so the device's effect can be isolated and reasoned about cleanly.

---

## 2. The device and its synaptic behaviour

The SnS₂ memristor behaves like a biological synapse:

- **LTP / LTD (long-term plasticity).** Under successive **+3 V** write pulses
  the conductance gradually **increases** (potentiation, LTP); under **−3 V**
  pulses it gradually **decreases** (depression, LTD). Conductance is read at a
  small non-perturbing voltage (~0.1–0.3 V). This pulse-number-dependent,
  history-dependent conductance change *is* an analog weight-update rule.
- **PPF / PPD (short-term plasticity).** Paired pulses produce facilitation or
  depression depending on the inter-pulse interval — the device shows
  short-term, timescale-dependent memory, the signature of a dynamic synapse.

Representative extracted values (single device):

| Quantity | Value |
|---|---|
| G_on (90th-percentile LTP) | ≈ 0.785 nS |
| G_off (10th-percentile LTD) | ≈ 0.562 nS |
| On/off ratio | ≈ 1.4× |
| Read margin (no selector) | ≈ 28.4 % |

The LTP/LTD curves are fit to exponential models
`G(n) = 1 − exp(−n/τ)` (potentiation) and `G(n) = exp(−n/τ)` (depression),
and a cycle-by-cycle **non-linearity** factor ν is computed. A simple
**selector** model shows how off-state suppression (factor S) improves the read
margin (e.g. S = 10 → ~93 %).

---

## 3. Network architecture

A small MLP classifier on **8×8 down-sampled MNIST**:

```
input 64  ──►  Linear(64, 32)  ──►  ReLU  ──►  Linear(32, 10)  ──►  logits
                                                   │
                              one synapse here is PHYSICAL (the memristor)
```

`HybridNet` (in `Neuromorphic_Closed_Loop_test_1.ipynb`):

- **One synapse is the memristor.** Its weight is set by the device conductance
  (mapped from voltage via the measured I–V curve, then normalised). That weight
  is **frozen from back-propagation**, while **every other weight trains
  normally**. The software co-adapts *around* the fixed hardware synapse.
- The freeze is done **analytically**: the synapse's contribution is written as
  `out + (G_mem − w)·activation` so its gradient cancels to exactly zero — no
  manual gradient masking, no in-place tensor surgery.

### Conductance ↔ weight mapping
The device I–V sweep (`Voltage`, `Current` CSV) gives conductance `G = I/V` at a
chosen read voltage; `normalize_conductance` maps it to `[0, 1]` to act as the
synaptic weight. `get_voltage_from_conductance` provides the inverse map.

---

## 4. Training schemes

**Open-loop** (`Neuromorphic_Closed_Loop_test_1.ipynb`, cell 2)
The device voltage follows a fixed schedule (e.g. 1.0 → 2.0 V across epochs).
The network trains around whatever conductance that produces.

**Closed-loop** (`Neuromorphic_Closed_Loop_test_1.ipynb`, cell 1)
A `ClosedLoopMemristorController` adjusts the device voltage **based on
validation-accuracy feedback** — a hardware-in-the-loop control law that nudges
the operating point toward a target, with trend-based momentum.

> **Honest scope note.** Because only one synapse out of ~2,400 is physical, the
> network reaches high accuracy largely because back-prop is robust to a single
> frozen weight. The contribution here is the **methodology** (measured device →
> conductance → weight → forward pass → feedback), not a headline accuracy
> number. A planned ablation (freeze the trained software, then sweep device
> voltage and measure the isolated effect) makes the device's contribution
> explicit (planned).

**Energy estimate.** A coarse read/write energy model (`E = V²·G·t`) reports
per-MAC and total training energy. Peripheral constants (ADC/DAC, interconnect,
pulse timings) are **illustrative order-of-magnitude figures**, not measured.

---

## 5. Repository contents

| File | What it is |
|---|---|
| `Neuromorphic_Closed_Loop_test_1.ipynb` | Main notebook: open-loop + closed-loop training of `HybridNet`, plots, confusion matrix, energy estimate |
| `Memresister_classifier.ipynb` | Longer classifier runs / SnS₂ vs CuO comparison (exploratory) |
| `LTP_LTD_SnS2.ipynb` | Device characterisation: LTP/LTD extraction, exponential fits, non-linearity, read-margin & selector analysis |
| `CHANGES.md` | Log of code corrections applied to the notebooks |

---

## 6. Running it

```bash
pip install -r requirements.txt
jupyter lab   # then run Neuromorphic_Closed_Loop_test_1.ipynb top to bottom
```

MNIST downloads automatically. The notebook expects the device I–V file as
`Book1.csv` (columns `Voltage`, `Current`). **If it is absent, the notebook
prints a warning and runs on a clearly-labelled synthetic placeholder I–V curve
so the pipeline executes end-to-end** — replace it with the measured sweep to
reproduce device-specific results.

---

## 7. Data availability

The raw instrument exports (DC I–V sweep and pulsed LTP/LTD measurements) are
**not** included in this repository. The characterisation notebook reproduces
the analysis from those files; the training notebook ships with a synthetic
placeholder so it remains runnable without them. Measured data can be made
available on reasonable request / will be linked here.

---

## Publications

The hardware-in-the-loop architecture and the device characterisation in this
repository were used in the following peer-reviewed papers (work carried out at NPL):

1. Megha Rana, Riya Malik, Mayank Sharma, *et al.*,
   "Resistive Switching and Synapse Properties of Bilayered CuO/MAPbI₃ Films,"
   *ACS Applied Nano Materials*, 2025.
   DOI: [10.1021/acsanm.5c04416](https://doi.org/10.1021/acsanm.5c04416)

2. Megha Rana, *et al.*, Mayank Sharma,
   "Structural Engineering of SnS₂ Nanoflowers for Neuromorphic Applications,"
   *Journal of Materials Science: Materials in Electronics*, 2026.
   DOI: [10.1007/s10854-026-16751-w](https://doi.org/10.1007/s10854-026-16751-w)

## License

Released under the MIT License — see [LICENSE](LICENSE).

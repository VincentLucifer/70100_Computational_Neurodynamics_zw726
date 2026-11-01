# Modular Small-World Izhikevich Networks

**English** | [中文](README.zh.md)

Imperial College London · COMP70100 Computational Neurodynamics · Exercise 4

This repository implements a **modular small-world network of spiking neurons** and shows how **rewiring probability `p`** changes both connectivity and collective dynamics. It is a programming coursework, but the scientific question is the one used in interviews: *how does network structure shape neural dynamics?*

## What this project does

I built 1,000 Izhikevich neurons:

- 800 excitatory neurons in **8 modules of 100**
- 200 inhibitory neurons in a **shared pool**

Each excitatory module starts with 1,000 directed E-to-E synapses. With probability `p`, an E-to-E synapse keeps its source and draws a new excitatory target. That is the Watts–Strogatz-style step, applied to a modular network rather than a ring lattice.

I then simulate 1,000 ms for `p = 0, 0.1, 0.2, 0.3, 0.4, 0.5` and plot, for each `p`:

1. the 800 × 800 E-to-E connectivity matrix
2. an excitatory spike raster
3. module firing rates in 50 ms windows shifted every 20 ms (spikes / module / ms)

The PDF report is vector graphics: a methods README, six result pages, and a short discussion.

## Why the dynamics change

At `p = 0` the modules are disconnected from each other. They compete through the shared inhibitory pool, so **one module tends to burst at a time**. As `p` grows, a fraction of E-to-E edges become long-range. Local recurrence is weaker, excitation spreads across modules, and the isolated bursts shrink. In this run, peak module rate falls from **10.06 to 1.04** spikes/module/ms, while total excitatory spikes fall only from **3,478 to 2,370**. The topology is reorganised; the number of E-to-E edges stays fixed at 8,000.

This is the structure–dynamics point from the course: the same neurons and the same number of synapses can look ordered, mixed, or more homogeneous depending only on where the edges sit.

## Implementation notes an interviewer can ask about

- **Simulator.** The course `IzNetwork` class (Euler step 0.1 ms, delayed spike delivery). Weights `W[i, j]` and delays `D[i, j]` are from neuron `i` to `j`.
- **Heterogeneous neurons.** Regular-spiking excitatory and fast-spiking inhibitory parameters from Izhikevich (2003), as in Exercise 2.
- **Synapses.** E-to-E weight 17 with delays 1–20 ms; E-to-I is focal (four excitatory cells in one module, scale 50); I-to-E and I-to-I are diffuse and fast (1 ms).
- **Input.** Every millisecond, each neuron receives `15 * Poisson(λ = 0.01)` background current, so activity does not die out.
- **Rewiring.** New targets are drawn from all 800 excitatory neurons, excluding self-loops and duplicate pairs. About 1/8 of rewired edges stay inside the original module, so the inter-module fraction is slightly below `p` (9% at `p = 0.1`, matching the lecture slides).
- **Software structure.** Network construction, rewiring, simulation, rate estimation, and PDF export are separate functions with fixed seeds, so the figures are reproducible.

## Modelling note: I-to-I diagonal (not changed in this version)

The inhibitory-to-inhibitory block is filled with `U(-1, 0)`, including the diagonal. After an inhibitory neuron spikes, `IzNetwork` therefore delivers a small negative current back to **the same cell** 1 ms later (an autapse).

I left this as in the current code because the lecture wording is “each [inhibitory neuron] projects to every neuron”, which can be read as all 1,000 cells including itself. A stricter graph convention would zero the diagonal, as already done for E-to-E (no self-loops). The numerical effect is small: 200 autapses out of 40,000 I-to-I weights, each of size at most 1, versus much stronger E-to-I (scale 50) and I-to-E (scale 2) synapses. It is a modelling ambiguity, not the driver of the `p` trend.

## How to run

```bash
python CN_coursework4.py
```

Dependencies: Python 3, NumPy, Matplotlib, and the supplied `iznetwork.py` in the same directory. No other third-party libraries. The script writes vector panels and `numbers.tex` into `overleaf/`. The report is `overleaf/main.tex`.

## Repository layout

| File | Role |
|---|---|
| `CN_coursework4.py` | Full experiment: build, simulate, write the figure panels and `numbers.tex` |
| `overleaf/` | LaTeX report: `main.tex`, `numbers.tex`, and `figures/` |
| `iznetwork.py` | Course Izhikevich network simulator |
| `70100_4_spec.pdf` | Official exercise specification |
| `Material/` | Lecture slides and Exercise 2 notes used to match parameters |
| `README.md` | English overview |
| `README.zh.md` | Chinese overview |

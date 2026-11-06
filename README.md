# Modular small-world networks of Izhikevich neurons

**English** | [中文](README.zh.md)

Imperial College London · COMP70100 Computational Neurodynamics · Exercise 4

Eight modules of spiking neurons share one inhibitory pool. The neurons stay the same, and so does the number of synapses. The only control is the rewiring probability `p`: where the excitatory edges sit. That single change takes the network from sequential, one-module bursts to overlapping activity spread across the network.

The vector report is [`CN_coursework4.pdf`](CN_coursework4.pdf). Its source is [`overleaf/main.tex`](overleaf/main.tex).

## The result

One seeded run of 1,000 ms, from `p = 0` to `p = 0.5`:

| | `p = 0` | `p = 0.5` |
|---|---:|---:|
| Peak module rate (spikes/module/ms) | 10.06 | 1.04 |
| Change in the peak | | −89.7% |
| Excitatory spikes | 3,478 | 2,370 |
| Change in the spike count | | −31.9% |
| E-to-E synapses | 8,000 | 8,000 |
| Synapses between modules | 0% | 44.1% |
| Modularity `Q` | 0.875 | 0.427 |

The peak falls much faster than the total spike count. Rewiring unpacks one short burst; it does not switch the network off. All 8,000 excitatory edges are still there. They have moved.

At `p = 0` the modules fire one after another. They can excite only themselves, and the shared inhibitory pool suppresses the rest. By `p = 0.2` the bursts overlap and still stay distinct. By `p = 0.5` the eight modules participate more evenly, while their rate traces remain separate. Rising and falling together is the lecture's `p = 1` network, which this exercise does not require.

## Agreement with the lecture

Topic 9 quotes an inter-module share and a modularity at four values of `p`. This run lands on those figures. `Q` is Newman's modularity of the eight known modules on the undirected excitatory graph.

| `p` | Share, this run | Lecture | `Q`, this run | Lecture |
|---:|---:|---:|---:|---:|
| 0 | 0% | 0 | 0.875 | 0.88 |
| 0.1 | 9.0% | 9% | 0.781 | 0.78 |
| 0.2 | 17.7% | 17% | 0.691 | 0.70 |
| 0.4 | 35.6% | 35% | 0.511 | 0.52 |

The lecture rate axes run up to about 10, 4, 3 and 1.5 spikes/ms. The peaks here are 10.06, 3.98, 2.92 and 1.26. The spike times differ, because the slides use another random draw. The organisation of the activity is the same.

About one eighth of rewired edges fall back inside the source module, so the share sits slightly below `p`. That is why `p = 0.1` is 9%, not 10%.

## The network

- **1,000 Izhikevich neurons.** 800 excitatory cells in 8 modules of 100, and a separate population of 200 inhibitory cells. The inhibitory cells are simulated. The matrices and rasters show the excitatory population.
- **Directed modular rewiring.** Each module starts with 1,000 one-way excitatory edges and no self-links. With probability `p`, an edge keeps its source and draws a new excitatory target. Duplicate pairs are rejected.
- **Synapses from Topic 9.** E→E weight 17, delay an integer from 1 to 20 ms. E→I is focal: four excitatory cells from one module, scale 50. I→E and I→I cover the whole network and act in 1 ms. The stored weight is the product of the slide's weight and its scaling.
- **Two kinds of cell.** Excitatory cells are heterogeneous regular-spiking neurons. Inhibitory cells are heterogeneous fast-spiking neurons. Parameters are the Exercise 2 set from Izhikevich (2003).
- **Background drive.** Every millisecond, every neuron receives `15 × Poisson(λ = 0.01)`, so a quiet network can be restarted.

## The program

[`CN_coursework4.py`](CN_coursework4.py) is the whole experiment. `run_experiment` draws the initial excitatory edges once, from seed `701004`, and every `p` reuses that list. For each `p` it builds the network, simulates 1,000 ms, and estimates each module's rate in a 50 ms window stepped every 20 ms: 48 samples, in spikes per module per millisecond. `export_report` then writes the three vector panels and `numbers.tex`.

NumPy holds the arrays and every random draw. Matplotlib draws the panels. `IzNetwork`, from the supplied [`iznetwork.py`](iznetwork.py), integrates the neurons with an Euler step of 0.1 ms and delivers spikes after their conduction delay. `W[i, j]` and `D[i, j]` are the weight and the delay from `i` to `j`.

```bash
python CN_coursework4.py
```

A rerun reproduces the figures. Python 3, NumPy and Matplotlib are the only dependencies besides `iznetwork.py`.

## Layout

| Path | What it is |
|---|---|
| `CN_coursework4.py` | Build, simulate, measure `Q`, write the panels and `numbers.tex` |
| `CN_coursework4.pdf` | Compiled report: model, call graph, six result pages, discussion |
| `overleaf/` | Report source, generated numbers, and the vector figures |
| `iznetwork.py` | Course simulator |
| `70100_4_spec.pdf` | Exercise specification |
| `Material/` | Topic 8, Topic 9, and the Exercise 2 parameter notes |

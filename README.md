# Modular small-world networks of Izhikevich neurons

**English** | [中文](README.zh.md)

Imperial College London · COMP70100 Computational Neurodynamics · Exercise 4

Eight modules of spiking neurons share one inhibitory pool. The neurons stay the same, and so does the number of synapses. The only control is the rewiring probability `p`: where the excitatory edges sit. That single change takes the network from sequential, one-module bursts to overlapping activity spread across the network.

The vector report is [`reports/CN_coursework4.pdf`](reports/CN_coursework4.pdf). Its source is [`overleaf/main.tex`](overleaf/main.tex). The [exercise specification](course_materials/70100_4_spec.pdf) and [marking feedback](reports/marking_feedback_zw726.pdf) are also included.

## Marking feedback and known issues

The feedback records **16/20**: creating the networks **7/10**, running the networks **6/7**, and style and correctness **3/3**. It identifies three issues in the implementation:

| Issue | Deduction | Where to review |
|---|---:|---|
| Focal E-to-I connections do not enforce exactly one inhibitory target per excitatory neuron | 2 marks | `build_network`: inhibitory neurons independently select four excitatory inputs, so an excitatory neuron can be selected more than once or never |
| Inhibitory neurons have self-connections | 1 mark | `build_network`: the I-to-I weight block includes its diagonal |
| Poisson background current is not capped at 15 | 1 mark | `simulate`: `15 * Poisson(0.01)` can exceed 15 when the draw is greater than one |

These issues remain in the archived code, report, and results below. This repository organisation update preserves those files; it does not implement corrections or regenerate results. The feedback also notes concern about AI-generated report text under the exercise's “AI not recommended” policy, with no marks deducted for that comment.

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

## Comparison with the lecture

Topic 9 quotes an inter-module share and a modularity at four values of `p`. This run is close to those figures. The comparison describes the archived run; the implementation issues listed above still apply. `Q` is Newman's modularity of the eight known modules on the undirected excitatory graph.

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
python -m pip install numpy matplotlib
python CN_coursework4.py
```

Run these commands from the repository root in your chosen Python environment. A rerun reproduces the figures and overwrites `overleaf/figures/*.pdf` and `overleaf/numbers.tex`; it does not rebuild the report PDF. Python 3, NumPy and Matplotlib are the only dependencies besides `iznetwork.py`.

To rebuild the report, upload the contents of `overleaf/` to Overleaf and select `main.tex` as the main document, or run `pdflatex main.tex` twice from inside `overleaf/` with a LaTeX installation that includes the packages used by `main.tex`. Copy the resulting `main.pdf` to `reports/CN_coursework4.pdf` if replacing the archived report.

## Layout

| Path | What it is |
|---|---|
| `CN_coursework4.py` | Build, simulate, measure `Q`, write the panels and `numbers.tex` |
| `iznetwork.py` | Course simulator |
| [`reports/CN_coursework4.pdf`](reports/CN_coursework4.pdf) | Compiled report: model, call graph, six result pages, discussion |
| [`reports/marking_feedback_zw726.pdf`](reports/marking_feedback_zw726.pdf) | Marking feedback, recorded score, and deductions; originally supplied as `zw726.pdf` |
| [`course_materials/70100_4_spec.pdf`](course_materials/70100_4_spec.pdf) | Exercise specification |
| `course_materials/` | Topic 8, Topic 9, Exercise 2 questions and solutions, and the specification |
| `overleaf/main.tex` | LaTeX report source |
| `overleaf/numbers.tex` | Numbers generated by the experiment |
| `overleaf/figures/` | 18 vector panels: connectivity, raster, and rates for each of six rewiring probabilities |
| `README.md`, `README.zh.md` | English and Chinese project guides |

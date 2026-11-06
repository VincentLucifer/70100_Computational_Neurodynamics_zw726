"""COMP70100 Exercise 4: modular small-world Izhikevich networks.

Dependencies: NumPy, Matplotlib, and the supplied iznetwork.py.
Run from this directory with: python CN_coursework4.py
The script writes vector panels and numbers.tex into overleaf/.
The report itself is overleaf/main.tex.
"""
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from iznetwork import IzNetwork

N_MODULES = 8
MODULE_SIZE = 100
N_EXC = N_MODULES * MODULE_SIZE
# Note that the networks need a separate inhibitory population.
# These 200 cells sit after the 800 excitatory cells and are not members of the eight modules.
N_INH = 200
N_NEURONS = N_EXC + N_INH
EE_PER_MODULE = 1000
RUN_MS = 1000
MAX_DELAY = 20
REWIRING_PROBABILITIES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
# Fixed seed. Every random draw is derived from this value, so a rerun is identical.
BASE_SEED = 701004
EE_CLASS = 1
EI_CLASS = 2
IE_CLASS = 3
II_CLASS = 4


def neuron_parameters(rng):
    """Create Izhikevich parameters for all excitatory and inhibitory neurons.

    Args:
        rng: NumPy random generator used to sample neuron heterogeneity.

    Returns:
        Four length-1000 NumPy arrays (a, b, c, d), with excitatory neurons
        first and inhibitory neurons second.
    """
    re = rng.random(N_EXC)
    ri = rng.random(N_INH)
    a = np.r_[np.full(N_EXC, 0.02), 0.02 + 0.08 * ri]
    b = np.r_[np.full(N_EXC, 0.2), 0.25 - 0.05 * ri]
    c = np.r_[-65 + 15 * re**2, np.full(N_INH, -65.0)]
    d = np.r_[8 - 6 * re**2, np.full(N_INH, 2.0)]
    return a, b, c, d


def initial_ee_edges(rng):
    """Generate the initial directed E-to-E edges within each module.

    Args:
        rng: NumPy random generator used to choose distinct neuron pairs.

    Returns:
        A pair of length-8000 integer arrays: source indices and target indices.
        Edges are unique, have no self-connections, and remain within modules.
    """
    sources = []
    targets = []
    for module in range(N_MODULES):
        offset = module * MODULE_SIZE
        choices = rng.choice(
            MODULE_SIZE * (MODULE_SIZE - 1),
            size=EE_PER_MODULE,
            replace=False,
        )
        source = choices // (MODULE_SIZE - 1)
        target = choices % (MODULE_SIZE - 1)
        target += target >= source
        sources.append(source + offset)
        targets.append(target + offset)
    return np.concatenate(sources), np.concatenate(targets)


def rewire_ee_edges(sources, original_targets, probability, rng):
    """Reassign selected edge targets while preserving sources and edge count.

    Args:
        sources: One-dimensional array of presynaptic neuron indices.
        original_targets: One-dimensional array of original target indices,
            aligned elementwise with ``sources``.
        probability: Probability in [0, 1] of rewiring each edge.
        rng: NumPy random generator used for edge selection and new targets.

    Returns:
        A copy of ``original_targets`` with selected targets reassigned. The
        result contains no self-connections or duplicate source-target pairs.

    Raises:
        ValueError: If ``probability`` is outside [0, 1].
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Rewiring probability must be between 0 and 1.")

    targets = original_targets.copy()
    occupied = set(zip(sources.tolist(), targets.tolist()))
    selected = rng.random(len(sources)) < probability
    for index in rng.permutation(np.flatnonzero(selected)):
        source = int(sources[index])
        occupied.remove((source, int(targets[index])))
        while True:
            target = int(rng.integers(N_EXC))
            if target != source and (source, target) not in occupied:
                break
        targets[index] = target
        occupied.add((source, target))
    return targets


def build_network(probability, sources, original_targets, seed):
    """Build a network and classify all synapses in its connectivity matrix.

    Args:
        probability: E-to-E rewiring probability in [0, 1].
        sources: Source indices for the initial E-to-E edges.
        original_targets: Target indices for the initial E-to-E edges.
        seed: Seed for rewiring, synaptic weights/delays, and neuron parameters.

    Returns:
        A tuple containing the configured ``IzNetwork`` simulator, an
        (800, 800) Boolean E-to-E adjacency matrix, and a (1000, 1000) uint8
        synapse-class matrix. Class codes are EE_CLASS, EI_CLASS, IE_CLASS,
        and II_CLASS; zero denotes no connection.
    """
    rng = np.random.default_rng(seed)
    targets = rewire_ee_edges(sources, original_targets, probability, rng)

    weights = np.zeros((N_NEURONS, N_NEURONS), dtype=np.float64)
    delays = np.ones((N_NEURONS, N_NEURONS), dtype=np.int32)
    synapse_classes = np.zeros((N_NEURONS, N_NEURONS), dtype=np.uint8)
    weights[sources, targets] = 17.0
    delays[sources, targets] = rng.integers(1, MAX_DELAY + 1, len(sources))
    synapse_classes[sources, targets] = EE_CLASS

    focal_modules = rng.integers(N_MODULES, size=N_INH)
    for inhibitory_index, module in enumerate(focal_modules):
        module_neurons = np.arange(
            module * MODULE_SIZE, (module + 1) * MODULE_SIZE
        )
        presynaptic = rng.choice(module_neurons, size=4, replace=False)
        weights[presynaptic, N_EXC + inhibitory_index] = 50.0 * rng.random(4)
        synapse_classes[presynaptic, N_EXC + inhibitory_index] = EI_CLASS

    weights[N_EXC:, :N_EXC] = -2.0 * rng.random((N_INH, N_EXC))
    weights[N_EXC:, N_EXC:] = -rng.random((N_INH, N_INH))
    synapse_classes[N_EXC:, :N_EXC] = IE_CLASS
    synapse_classes[N_EXC:, N_EXC:] = II_CLASS

    network = IzNetwork(N_NEURONS, MAX_DELAY)
    network.setParameters(*neuron_parameters(rng))
    network.setWeights(weights)
    network.setDelays(delays)

    connectivity = np.zeros((N_EXC, N_EXC), dtype=bool)
    connectivity[sources, targets] = True
    assert np.count_nonzero(synapse_classes == EE_CLASS) == N_MODULES * EE_PER_MODULE
    assert np.count_nonzero(synapse_classes == EI_CLASS) == N_INH * 4
    assert np.count_nonzero(synapse_classes == IE_CLASS) == N_INH * N_EXC
    assert np.count_nonzero(synapse_classes == II_CLASS) == N_INH * N_INH
    assert connectivity.sum() == N_MODULES * EE_PER_MODULE
    assert delays.min() >= 1 and delays.max() <= MAX_DELAY
    assert np.all(weights[:N_EXC, :N_EXC] >= 0)
    assert np.all(weights[N_EXC:] <= 0)
    return network, connectivity, synapse_classes


def simulate(network, seed):
    """Simulate network activity for 1000 ms with Poisson background input.

    Args:
        network: Configured ``IzNetwork`` instance.
        seed: Seed for the independent external Poisson input sequence.

    Returns:
        A tuple of arrays: spike times in milliseconds, neuron indices, and
        excitatory spike counts with shape (8, 1000) indexed by module and time.
    """
    rng = np.random.default_rng(seed)
    spike_times = []
    spike_neurons = []
    module_counts = np.zeros((N_MODULES, RUN_MS), dtype=np.int32)

    for time_ms in range(RUN_MS):
        network.setCurrent(15.0 * rng.poisson(0.01, size=N_NEURONS))
        fired = network.update()
        if fired.size:
            spike_times.extend([time_ms] * len(fired))
            spike_neurons.extend(fired.tolist())
            excitatory = fired[fired < N_EXC]
            module_counts[:, time_ms] = np.bincount(
                excitatory // MODULE_SIZE,
                minlength=N_MODULES,
            )
    return np.asarray(spike_times), np.asarray(spike_neurons), module_counts


def windowed_rates(module_counts):
    """Calculate module firing rates in overlapping time windows.

    Args:
        module_counts: Integer spike-count array of shape (8, 1000), indexed
            by module and time in milliseconds.

    Returns:
        A pair of arrays: 48 window-centre times in milliseconds and rates
        of shape (8, 48) in spikes per module per millisecond.
    """
    starts = np.arange(0, RUN_MS - 50 + 1, 20)
    rates = np.stack(
        [
            module_counts[:, start:start + 50].sum(axis=1) / 50.0
            for start in starts
        ],
        axis=1,
    )
    assert rates.shape == (N_MODULES, 48)
    return starts + 25, rates


def save_result_panels(
    directory, index, connectivity, spike_times, spike_neurons,
    window_centres, rates,
):
    """Write the three vector panels for one rewiring probability.

    Args:
        directory: Folder that receives the PDF panels.
        index: Position of this probability in ``REWIRING_PROBABILITIES``.
        connectivity: Boolean E-to-E adjacency matrix of shape (800, 800).
        spike_times: Spike times in milliseconds for the full network.
        spike_neurons: Neuron indices aligned with ``spike_times``.
        window_centres: Window-centre times in milliseconds.
        rates: Module rates of shape (8, 48), in spikes per module per ms.

    Returns:
        The stem used in the file names, such as ``p00``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tag = f"p{index:02d}"
    excitatory_mask = spike_neurons < N_EXC

    connectivity_figure, connectivity_ax = plt.subplots(figsize=(5.4, 5.4))
    rows, columns = np.nonzero(connectivity)
    connectivity_ax.scatter(
        columns, rows, s=2.2, marker="s", linewidths=0, color="#123A63",
        rasterized=False,
    )
    connectivity_ax.set(
        xlim=(0, N_EXC), ylim=(N_EXC, 0),
        xlabel="Target excitatory neuron",
        ylabel="Source excitatory neuron",
        title="(a) E-to-E connectivity matrix (800 $\\times$ 800)",
    )
    connectivity_ax.set_aspect("equal", adjustable="box")
    for boundary in range(MODULE_SIZE, N_EXC, MODULE_SIZE):
        connectivity_ax.axhline(boundary, lw=0.55, color="0.65")
        connectivity_ax.axvline(boundary, lw=0.55, color="0.65")

    raster_figure, raster_ax = plt.subplots(figsize=(7.6, 2.7))
    raster_ax.scatter(
        spike_times[excitatory_mask], spike_neurons[excitatory_mask],
        marker="|", s=4, linewidths=0.35, color="#225e9b", rasterized=False,
    )
    raster_ax.set(
        xlim=(0, RUN_MS), ylim=(0, N_EXC),
        xlabel="Time (ms)", ylabel="Excitatory neuron",
        title="(b) Excitatory spike raster (1000 ms)",
    )

    rate_figure, rate_ax = plt.subplots(figsize=(7.6, 3.15))
    for module in range(N_MODULES):
        rate_ax.plot(
            window_centres, rates[module], lw=1.25,
            label=f"Module {module + 1}",
        )
    rate_ax.set(
        xlim=(0, RUN_MS), ylim=(0, None),
        xlabel="Time (ms)", ylabel="Spikes / module / ms",
        title="(c) Mean module firing rate (50 ms window / 20 ms shift)",
    )
    rate_ax.legend(
        ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24),
        frameon=False, columnspacing=1.0, handlelength=1.6,
    )

    for figure, axis, name in (
        (connectivity_figure, connectivity_ax, "connectivity"),
        (raster_figure, raster_ax, "raster"),
        (rate_figure, rate_ax, "rates"),
    ):
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
        axis.title.set_size(10)
        figure.savefig(
            directory / f"{tag}_{name}.pdf", bbox_inches="tight", pad_inches=0.12,
        )
        plt.close(figure)
    return tag


def _latex_int(value):
    """Format an integer with a LaTeX thousands separator."""
    return f"{int(value):,}".replace(",", "{,}")


def modularity(connectivity):
    """Newman modularity of the eight modules on the excitatory graph.

    Args:
        connectivity: Boolean E-to-E adjacency matrix of shape (800, 800).
            Entry ``[i, j]`` is an edge from neuron ``i`` to neuron ``j``.

    Returns:
        The modularity ``Q`` of the fixed eight-module partition. The matrix
        is symmetrised first, so a reciprocal pair counts as one undirected
        edge, matching the formula in Topic 8.
    """
    undirected = np.logical_or(connectivity, connectivity.T)
    np.fill_diagonal(undirected, False)
    degrees = undirected.sum(axis=1).astype(np.float64)
    edge_count = degrees.sum() / 2.0
    score = 0.0
    for module in range(N_MODULES):
        block = slice(module * MODULE_SIZE, (module + 1) * MODULE_SIZE)
        inside = undirected[block, block].sum() / 2.0
        degree_sum = degrees[block].sum()
        score += inside / edge_count - (degree_sum / (2.0 * edge_count)) ** 2
    return float(score)


def write_overleaf_numbers(directory, probabilities, inter_counts, spike_totals,
                           peak_rates, module_ranges, total_edges, modularities):
    """Write the generated number file included by ``main.tex``.

    Args:
        directory: Overleaf project directory.
        probabilities: Rewiring probabilities, in ascending order.
        inter_counts: Cross-module E-to-E edge counts, aligned with
            ``probabilities``.
        spike_totals: Excitatory spike totals, aligned with ``probabilities``.
        peak_rates: Peak module rates, aligned with ``probabilities``.
        module_ranges: Per-module spike-count arrays, aligned with
            ``probabilities``.
        total_edges: Fixed number of E-to-E edges.
        modularities: Newman modularity of the eight modules, aligned with
            ``probabilities``.

    Returns:
        The path of the written file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    peak_drop = 100 * (1 - peak_rates[-1] / peak_rates[0])
    spike_drop = 100 * (1 - spike_totals[-1] / spike_totals[0])
    window_spikes = [rate * 50 for rate in (peak_rates[0], peak_rates[-1])]
    window_hz = [rate * 10 for rate in (peak_rates[0], peak_rates[-1])]
    mean_hz = [total / N_EXC for total in (spike_totals[0], spike_totals[-1])]

    lines = ["% Generated by CN_coursework4.py. Do not edit by hand."]
    lines.append(f"\\newcommand{{\\PeakDrop}}{{{peak_drop:.1f}}}")
    lines.append(f"\\newcommand{{\\SpikeDrop}}{{{spike_drop:.1f}}}")
    lines.append(f"\\newcommand{{\\TotalEdges}}{{{_latex_int(total_edges)}}}")
    lines.append(
        f"\\newcommand{{\\LastInterEdges}}{{{_latex_int(inter_counts[-1])}}}"
    )
    lines.append(
        f"\\newcommand{{\\LastShare}}{{{100 * inter_counts[-1] / total_edges:.1f}}}"
    )
    names = ("Zero", "One", "Two", "Three", "Four", "Five")
    for index, probability in enumerate(probabilities):
        prefix = names[index]
        lines.append(
            f"\\newcommand{{\\{prefix}Label}}{{{probability:g}}}"
        )
        lines.append(f"\\newcommand{{\\{prefix}Inter}}{{{_latex_int(inter_counts[index])}}}")
        lines.append(
            f"\\newcommand{{\\{prefix}Share}}"
            f"{{{100 * inter_counts[index] / total_edges:.1f}}}"
        )
        lines.append(
            f"\\newcommand{{\\{prefix}Spikes}}{{{_latex_int(spike_totals[index])}}}"
        )
        lines.append(f"\\newcommand{{\\{prefix}Peak}}{{{peak_rates[index]:.2f}}}")
        lines.append(f"\\newcommand{{\\{prefix}Q}}{{{modularities[index]:.3f}}}")
    lines.append("\\newcommand{\\SummaryRows}{%")
    for probability, inter, total, peak, counts, score in zip(
        probabilities, inter_counts, spike_totals, peak_rates, module_ranges,
        modularities,
    ):
        lines.append(
            f"  {probability:g} & {_latex_int(inter)} & "
            f"{100 * inter / total_edges:.1f} & {score:.3f} & "
            f"{_latex_int(total)} & {peak:.2f} & "
            f"{int(counts.min())}--{int(counts.max())} \\\\"
        )
    lines.append("}")
    lines.append("\\newcommand{\\EndpointRows}{%")
    lines.append(
        f"  Peak rate (spikes/module/ms) & {peak_rates[0]:.2f} & "
        f"{peak_rates[-1]:.2f} & $-{peak_drop:.1f}$ \\\\"
    )
    lines.append(
        f"  Excitatory spikes & {_latex_int(spike_totals[0])} & "
        f"{_latex_int(spike_totals[-1])} & $-{spike_drop:.1f}$ \\\\"
    )
    lines.append(
        f"  Spikes in the peak 50 ms window & {window_spikes[0]:.0f} & "
        f"{window_spikes[1]:.0f} & $-{peak_drop:.1f}$ \\\\"
    )
    lines.append(
        f"  Mean rate per neuron in that window (Hz) & {window_hz[0]:.0f} & "
        f"{window_hz[1]:.0f} & $-{peak_drop:.1f}$ \\\\"
    )
    lines.append(
        f"  Mean rate, all excitatory cells (Hz) & {mean_hz[0]:.1f} & "
        f"{mean_hz[1]:.1f} & $-{spike_drop:.1f}$ \\\\"
    )
    lines.append("}")
    path = directory / "numbers.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_report(connectivities, spike_records, rate_records):
    """Write the vector panels and the number file used by the report.

    Args:
        connectivities: Mapping from rewiring probability to (1000, 1000)
            uint8 synapse-class matrices. Zero means no edge; EE_CLASS,
            EI_CLASS, IE_CLASS, and II_CLASS identify the four connection
            classes.
        spike_records: Mapping from rewiring probability to the tuple returned
            by ``simulate``.
        rate_records: Mapping from rewiring probability to the tuple returned
            by ``windowed_rates``.

    Returns:
        The Overleaf project directory as a ``Path``. It contains
        ``figures/`` and ``numbers.tex``.
    """
    module_ids = np.arange(N_EXC) // MODULE_SIZE
    inter_module_mask = module_ids[:, None] != module_ids[None, :]
    overleaf_dir = Path(__file__).resolve().parent / "overleaf"
    figure_dir = overleaf_dir / "figures"

    for index, probability in enumerate(REWIRING_PROBABILITIES):
        synapse_classes = connectivities[probability]
        connectivity = synapse_classes[:N_EXC, :N_EXC] == EE_CLASS
        spike_times, spike_neurons, _ = spike_records[probability]
        window_centres, rates = rate_records[probability]
        save_result_panels(
            figure_dir, index, connectivity, spike_times, spike_neurons,
            window_centres, rates,
        )

    total_edges = N_MODULES * EE_PER_MODULE
    inter_counts = [
        int(np.count_nonzero(
            (connectivities[probability][:N_EXC, :N_EXC] == EE_CLASS)
            & inter_module_mask
        ))
        for probability in REWIRING_PROBABILITIES
    ]
    module_ranges = [
        spike_records[probability][2].sum(axis=1)
        for probability in REWIRING_PROBABILITIES
    ]
    spike_totals = [int(counts.sum()) for counts in module_ranges]
    peak_rates = [
        float(np.max(rate_records[probability][1]))
        for probability in REWIRING_PROBABILITIES
    ]
    modularities = [
        modularity(connectivities[probability][:N_EXC, :N_EXC] == EE_CLASS)
        for probability in REWIRING_PROBABILITIES
    ]
    write_overleaf_numbers(
        overleaf_dir, REWIRING_PROBABILITIES, inter_counts, spike_totals,
        peak_rates, module_ranges, total_edges, modularities,
    )
    return overleaf_dir


def run_experiment():
    """Run all six simulations and refresh the Overleaf figures and numbers.

    Args:
        None. Experiment settings and random seeds are defined by module
        constants.

    Returns:
        None. Writes ``overleaf/figures`` and ``overleaf/numbers.tex``, and
        prints summary metrics for each rewiring probability.
    """
    # Fixed at 701004. All six values of p share this initial E-to-E edge set.
    topology_rng = np.random.default_rng(BASE_SEED)
    sources, initial_targets = initial_ee_edges(topology_rng)
    connectivities = {}
    spike_records = {}
    rate_records = {}

    for index, probability in enumerate(REWIRING_PROBABILITIES):
        # Fixed at 701014-701019, one seed per p. Used for rewiring, r,
        # inhibitory wiring, synaptic weights, and E-to-E delays.
        seed = BASE_SEED + 10 + index
        network, connectivity, synapse_classes = build_network(
            probability, sources, initial_targets, seed
        )
        connectivities[probability] = synapse_classes
        # Fixed at 701204. All six values of p share this Poisson current sequence.
        spike_records[probability] = simulate(
            network, seed=BASE_SEED + 200
        )
        _, _, module_counts = spike_records[probability]
        rate_records[probability] = windowed_rates(module_counts)

        inter_edges = np.count_nonzero(
            connectivity & (module_ids_mask()[:, None] != module_ids_mask()[None, :])
        )
        print(
            f"p={probability:.1f}: inter-module E-to-E={inter_edges}/8000, "
            f"Q={modularity(connectivity):.3f}, "
            f"excitatory spikes={np.count_nonzero(spike_records[probability][1] < N_EXC)}, "
            f"peak module rate={np.max(rate_records[probability][1]):.2f}",
            flush=True,
        )

    overleaf = export_report(connectivities, spike_records, rate_records)
    print(f"Wrote Overleaf project: {overleaf}")


def module_ids_mask():
    """Map every excitatory neuron index to its module.

    Args:
        None. The module layout is defined by ``N_MODULES`` and
        ``MODULE_SIZE``.

    Returns:
        An integer array of length 800 containing module indices 0 through 7.
    """
    return np.arange(N_EXC) // MODULE_SIZE


if __name__ == "__main__":
    run_experiment()

"""COMP70100 Exercise 4: modular small-world Izhikevich networks.

Dependencies: NumPy, Matplotlib, and the supplied iznetwork.py.
Run from this directory with: python CN_coursework4.py
Output: CN_coursework4.pdf, saved beside this script.
The PDF contains a README, six grouped results pages, and a discussion.
All plots are written as vector graphics.
"""
from pathlib import Path
from textwrap import fill

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from iznetwork import IzNetwork

N_MODULES = 8
MODULE_SIZE = 100
N_EXC = N_MODULES * MODULE_SIZE
N_INH = 200
N_NEURONS = N_EXC + N_INH
EE_PER_MODULE = 1000
RUN_MS = 1000
MAX_DELAY = 20
REWIRING_PROBABILITIES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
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


def report_text_page(
    pdf, title, sections, subtitle=None, *, page_size=(11.7, 8.3), wrap_width=105,
    section_tables=None, table_fontsize=9, table_row_pt=19,
):
    """Add one formatted text page to an open PDF report.

    Args:
        pdf: Open Matplotlib ``PdfPages`` writer.
        title: Page heading.
        sections: Sequence of (heading, paragraph) string pairs.
        subtitle: Optional subtitle printed below the page heading.
        page_size: Page width and height in inches.
        wrap_width: Maximum character count per body-text line.
        section_tables: Optional heading-to-(columns, rows, widths) mapping.
            Each table is placed below its section paragraph.
        table_fontsize: Font size used for every table on the page.
        table_row_pt: Height, in points, reserved for each table row.

    Returns:
        None. The rendered page is appended to ``pdf``.
    """
    figure = plt.figure(figsize=page_size)
    page_height_pt = page_size[1] * 72
    figure.text(0.075, 0.92, title, fontsize=20, weight="bold", va="top")
    if subtitle:
        figure.text(0.075, 0.865, subtitle, fontsize=11, color="0.3", va="top")

    y_position = 0.80 if subtitle else 0.85
    for heading, paragraph in sections:
        figure.text(
            0.075, y_position, heading, fontsize=12, weight="bold", va="top"
        )
        # Convert point spacing to a figure fraction so portrait and landscape pages match.
        y_position -= 18 / page_height_pt
        wrapped = fill(paragraph, width=wrap_width)
        figure.text(
            0.075, y_position, wrapped, fontsize=10.5, va="top", linespacing=1.4
        )
        # Body line spacing is about 10.5 * 1.4 = 14.7 pt; reserve 15 pt per line.
        y_position -= (12 + 15 * (wrapped.count("\n") + 1)) / page_height_pt
        if section_tables and heading in section_tables:
            columns, rows, widths = section_tables[heading]
            # Keep the table as vector graphics; size it by row count and leave space below.
            table_height = table_row_pt * (len(rows) + 1) / page_height_pt
            table_ax = figure.add_axes(
                [0.075, y_position - table_height, 0.85, table_height]
            )
            table_ax.axis("off")
            table = table_ax.table(
                cellText=rows, colLabels=columns, colWidths=widths,
                cellLoc="center", bbox=(0, 0, 1, 1),
            )
            table.auto_set_font_size(False)
            table.set_fontsize(table_fontsize)
            for (row, column), cell in table.get_celld().items():
                cell.set_edgecolor("#D5DEE6")
                cell.set_linewidth(0.5)
                if row == 0:
                    cell.set_facecolor("#E9EFF5")
                    cell.set_text_props(weight="bold", color="#123A63")
                else:
                    cell.set_facecolor("#F8FAFC" if row % 2 else "white")
            y_position -= table_height + 16 / page_height_pt
    pdf.savefig(figure)
    plt.close(figure)


def add_readme_page(pdf):
    """Append the report README, including model and method descriptions.

    Args:
        pdf: Open Matplotlib ``PdfPages`` writer.

    Returns:
        None. The README page is appended to ``pdf``.
    """
    report_text_page(
        pdf,
        "COMP70100 | Exercise 4",
        [
            (
                "Purpose and report structure",
                "Six pages cover p = 0, 0.1, 0.2, 0.3, 0.4, 0.5. Each shows "
                "(a) an 800 x 800 E-to-E matrix, (b) a 1000 ms excitatory raster, "
                "and (c) eight module-rate traces from the same run. All 200 "
                "inhibitory neurons are simulated. A discussion follows.",
            ),
            (
                "Network construction",
                "Each of eight 100-neuron E modules starts with 1000 distinct "
                "directed E-to-E edges, without self-links. Rewiring keeps the "
                "source and redraws the E target with probability p. Each I "
                "neuron receives four E inputs from one module and projects to "
                "all neurons. Weights and delays follow Topic 9. U is uniform on "
                "the given interval; E-to-E delays are uniform integers.",
            ),
            (
                "Neuron parameters and input",
                "Each neuron draws its own r from U(0, 1). Every millisecond, "
                "each neuron also receives an external current of 15 times a "
                "Poisson value with mean 0.01. Seeds are fixed.",
            ),
            (
                "Rate calculation and dependencies",
                "Rates = module spikes / 50 ms, with no division by 100 neurons. "
                "Windows start at 0, 20, ..., 940 ms (48 samples; centres "
                "25-965 ms). Units: spikes/module/ms. Run: python "
                "CN_coursework4.py. Dependencies: NumPy, Matplotlib, "
                "supplied iznetwork.py. All plots are vector graphics.",
            ),
            (
                "Function structure and call flow",
                "run_experiment(): initial_ee_edges(), then for each p: "
                "build_network() -> simulate() -> windowed_rates(). "
                "build_network() uses rewire_ee_edges() and neuron_parameters() "
                "to configure IzNetwork. module_ids_mask() supplies module "
                "labels. export_report() uses add_readme_page() / "
                "report_text_page() for text pages and writes the result plots. "
                "Data are passed as arguments; shared settings are constants.",
            ),
        ],
        "Zifeng Wen  ·  06080409",
        # Use portrait A4 and a narrower wrap width so every paragraph fits.
        page_size=(210 / 25.4, 297 / 25.4),
        wrap_width=76,
        table_row_pt=17,
        section_tables={
            "Network construction": (
                ["Connection", "Weight", "Delay (ms)"],
                [
                    ["E-to-E", "+17", "1-20"],
                    ["E-to-I", "50 U(0, 1)", "1"],
                    ["I-to-E", "2 U(-1, 0)", "1"],
                    ["I-to-I", "U(-1, 0)", "1"],
                ],
                [0.30, 0.40, 0.30],
            ),
            "Neuron parameters and input": (
                ["Parameter", "Excitatory", "Inhibitory"],
                [
                    ["a", "0.02", "0.02 + 0.08r"],
                    ["b", "0.2", "0.25 − 0.05r"],
                    ["c", "−65 + 15r²", "−65"],
                    ["d", "8 − 6r²", "2"],
                ],
                [0.24, 0.38, 0.38],
            ),
        },
    )


def export_report(output, connectivities, spike_records, rate_records):
    """Write the complete report with one grouped figure page per p value.

    Args:
        output: Destination path for the vector PDF report.
        connectivities: Mapping from rewiring probability to (1000, 1000)
            uint8 synapse-class matrices. Zero means no edge; EE_CLASS, EI_CLASS,
            IE_CLASS, and II_CLASS identify the four connection classes.
        spike_records: Mapping from rewiring probability to the tuple returned
            by ``simulate``.
        rate_records: Mapping from rewiring probability to the tuple returned
            by ``windowed_rates``.

    Returns:
        The report destination as a ``Path``. The PDF contains a README page,
        six results pages, and a discussion.
    """
    module_ids = np.arange(N_EXC) // MODULE_SIZE
    inter_module_mask = module_ids[:, None] != module_ids[None, :]

    with PdfPages(output) as pdf:
        add_readme_page(pdf)
        for probability in REWIRING_PROBABILITIES:
            synapse_classes = connectivities[probability]
            connectivity = synapse_classes[:N_EXC, :N_EXC] == EE_CLASS
            spike_times, spike_neurons, _ = spike_records[probability]
            window_centres, rates = rate_records[probability]
            inter_edges = int(np.count_nonzero(connectivity & inter_module_mask))
            excitatory_mask = spike_neurons < N_EXC
            excitatory_spikes = int(np.count_nonzero(excitatory_mask))
            peak_rate = float(np.max(rates))

            # One (a)(b)(c) page per p, with explicit margins so axis labels are not clipped.
            figure = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
            grid = figure.add_gridspec(
                4, 1, height_ratios=[0.24, 1.65, 1.0, 1.08],
                left=0.12, right=0.96, bottom=0.12, top=0.96, hspace=0.52,
            )
            header_ax = figure.add_subplot(grid[0])
            connectivity_ax = figure.add_subplot(grid[1])
            raster_ax = figure.add_subplot(grid[2])
            rate_ax = figure.add_subplot(grid[3])
            header_ax.axis("off")
            header_ax.text(
                0.5,
                0.9,
                f"Modular neural network | rewiring probability p = {probability:g}",
                transform=header_ax.transAxes,
                ha="center",
                va="top",
                fontsize=14,
                weight="bold",
            )
            header_ax.text(
                0.5,
                0.10,
                f"Inter-module E-to-E edges: {inter_edges}/8000 | "
                f"Excitatory spikes: {excitatory_spikes} | "
                f"Peak module rate: {peak_rate:.2f} spikes/module/ms",
                transform=header_ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )

            # Plot only the rewired E-to-E submatrix; the full 1000-neuron network is still simulated.
            rows, columns = np.nonzero(connectivity)
            connectivity_ax.scatter(
                columns,
                rows,
                s=1.5,
                marker="s",
                linewidths=0,
                color="#123A63",
                alpha=0.9,
                rasterized=False,
            )
            connectivity_ax.set(
                xlim=(0, N_EXC),
                ylim=(N_EXC, 0),
                xlabel="Target excitatory neuron",
                ylabel="Source excitatory neuron",
                title="(a) E-to-E connectivity matrix (800 x 800)",
            )
            connectivity_ax.set_aspect("equal", adjustable="box")
            for boundary in range(MODULE_SIZE, N_EXC, MODULE_SIZE):
                connectivity_ax.axhline(boundary, lw=0.55, color="0.6")
                connectivity_ax.axvline(boundary, lw=0.55, color="0.6")

            raster_ax.scatter(
                spike_times[excitatory_mask],
                spike_neurons[excitatory_mask],
                marker="|",
                s=4,
                linewidths=0.35,
                color="#225e9b",
            )
            raster_ax.set(
                xlim=(0, RUN_MS),
                ylim=(0, N_EXC),
                xlabel="Time (ms)",
                ylabel="Excitatory neuron",
                title="(b) Excitatory spike raster (1000 ms)",
            )

            for module in range(N_MODULES):
                rate_ax.plot(
                    window_centres,
                    rates[module],
                    lw=1.2,
                    label=f"Module {module + 1}",
                )
            rate_ax.set(
                xlim=(0, RUN_MS),
                ylim=(0, None),
                xlabel="Time (ms)",
                ylabel="Spikes / module / ms",
                title="(c) Mean module firing rate (50 ms window / 20 ms shift)",
            )
            rate_ax.legend(
                ncol=4,
                fontsize=7.5,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.22),
                frameon=False,
                columnspacing=1.1,
                handlelength=1.8,
            )
            for axis in (connectivity_ax, raster_ax, rate_ax):
                axis.tick_params(labelsize=8)
                axis.xaxis.label.set_size(9)
                axis.yaxis.label.set_size(9)
                axis.title.set_size(10)
            pdf.savefig(figure)
            plt.close(figure)

        # Discussion numbers are taken from the plotted data so they stay in sync on reruns.
        first_p, last_p = REWIRING_PROBABILITIES[0], REWIRING_PROBABILITIES[-1]
        first_counts = spike_records[first_p][2].sum(axis=1)
        last_counts = spike_records[last_p][2].sum(axis=1)
        first_total, last_total = int(first_counts.sum()), int(last_counts.sum())
        peak_rates = [
            float(np.max(rate_records[p][1])) for p in REWIRING_PROBABILITIES
        ]
        total_edges = N_MODULES * EE_PER_MODULE
        inter_counts = [
            int(np.count_nonzero(
                (connectivities[p][:N_EXC, :N_EXC] == EE_CLASS) & inter_module_mask
            ))
            for p in REWIRING_PROBABILITIES
        ]
        module_ranges = [
            spike_records[p][2].sum(axis=1) for p in REWIRING_PROBABILITIES
        ]
        spike_totals = [int(counts.sum()) for counts in module_ranges]
        spike_reduction = 100 * (1 - last_total / first_total)
        peak_reduction = 100 * (1 - peak_rates[-1] / peak_rates[0])
        # A rate of r spikes/module/ms is r * 50 spikes in the window, hence
        # r * 50 / 100 spikes per cell, or r * 10 Hz over that 50 ms.
        window_spikes = [rate * 50 for rate in (peak_rates[0], peak_rates[-1])]
        window_hz = [rate * 10 for rate in (peak_rates[0], peak_rates[-1])]
        mean_hz = [spike_totals[0] / N_EXC, spike_totals[-1] / N_EXC]
        summary_rows = [
            [
                f"{probability:g}",
                f"{inter:,}",
                f"{100 * inter / total_edges:.1f}%",
                f"{total:,}",
                f"{peak:.2f}",
                f"{int(counts.min())}-{int(counts.max())}",
            ]
            for probability, inter, total, peak, counts in zip(
                REWIRING_PROBABILITIES, inter_counts, spike_totals,
                peak_rates, module_ranges,
            )
        ]
        endpoint_rows = [
            [
                "Peak rate (spikes/module/ms)",
                f"{peak_rates[0]:.2f}",
                f"{peak_rates[-1]:.2f}",
                f"-{peak_reduction:.1f}%",
            ],
            [
                "Excitatory spikes",
                f"{spike_totals[0]:,}",
                f"{spike_totals[-1]:,}",
                f"-{spike_reduction:.1f}%",
            ],
            [
                "Spikes in the peak 50 ms window",
                f"{window_spikes[0]:.0f}",
                f"{window_spikes[1]:.0f}",
                "",
            ],
            [
                "Rate inside that window (Hz)",
                f"{window_hz[0]:.0f}",
                f"{window_hz[1]:.0f}",
                "",
            ],
            [
                "Mean rate, all excitatory cells (Hz)",
                f"{mean_hz[0]:.1f}",
                f"{mean_hz[1]:.1f}",
                "",
            ],
        ]

        report_text_page(
            pdf,
            "Discussion | Effect of rewiring",
            [
                (
                    "The six runs",
                    "Cross-module edges are counted out of 8,000 E-to-E synapses. "
                    "Peak rate is spikes per module per millisecond. Module range "
                    "is the lowest and highest excitatory spike count among the "
                    "eight modules.",
                ),
                (
                    "p = 0 is competition through shared inhibition",
                    f"At p = {first_p:g} the E-to-E matrix is block diagonal, so a "
                    "module can excite only itself. Once a few of its cells fire, "
                    "its 1000 recurrent edges amplify that module. Each inhibitory "
                    "neuron projects to every cell, so the same burst suppresses "
                    "the other modules. The raster is sequential competition, not "
                    "eight independent clocks.",
                ),
                (
                    "Peaks collapse more than total firing",
                    "Each row reads the p = 0 and p = 0.5 endpoints as a 50 ms "
                    "window in one module, or as a mean over all excitatory cells. "
                    "Result pages use separate vertical scales, so amplitudes are "
                    "these numbers. The peak falls much faster than the spike "
                    "count: rewiring unpacks spikes from one short window.",
                ),
                (
                    "Rewiring moves edges; it does not add them",
                    f"The E-to-E count stays at {total_edges:,}, so each "
                    "cross-module edge is a within-module edge removed. Weaker "
                    "local recurrence makes a module harder to ignite, and the "
                    "displaced edges excite other modules, so bursts overlap. "
                    "Shares at p = 0.1, 0.2 and 0.4 match the lecture figures of "
                    "about 9%, 17% and 35%. Modularity Q was not recomputed.",
                ),
            ],
            "Mechanism, what the numbers show, and what was not measured",
            page_size=(210 / 25.4, 297 / 25.4),
            wrap_width=78,
            table_fontsize=8,
            table_row_pt=17,
            section_tables={
                "The six runs": (
                    [
                        "p", "Cross-module", "Share", "E spikes",
                        "Peak rate", "Module range",
                    ],
                    summary_rows,
                    [0.10, 0.18, 0.14, 0.16, 0.18, 0.24],
                ),
                "Peaks collapse more than total firing": (
                    ["Quantity", "p = 0", "p = 0.5", "Change"],
                    endpoint_rows,
                    [0.46, 0.18, 0.18, 0.18],
                ),
            },
        )
        report_text_page(
            pdf,
            "Discussion | What the pattern does not show",
            [
                (
                    "Less segregation is not yet a complexity score",
                    "The module-range column narrows, so modules participate more "
                    f"evenly. That is not synchrony: at p = {last_p:g} the "
                    "diagonal blocks remain and the rate traces are not locked. "
                    "Joint rise and fall is the lecture's p = 1 case, which this "
                    "exercise does not require. Overlapping but still distinct "
                    "bursts are clearest in this run at p = 0.2. That agrees "
                    "qualitatively with the regime the slides call interesting; "
                    "it is not a measured complexity optimum. Entropy, mutual "
                    "information and avalanche size were not computed, so these "
                    "plots do not locate a complexity peak.",
                ),
                (
                    "What this comparison can support",
                    "Each value of p is one 1000 ms run. Neuron parameters, "
                    "inhibitory wiring, weights and E-to-E delays are redrawn "
                    "with the topology, so the runs are not a pure rewiring "
                    "contrast. The peak rate falls at every step of p, in the "
                    "same direction as the lecture examples. That monotonic "
                    "pattern is consistent with the slides, but one run per p "
                    "does not estimate the variance across realisations. "
                    "Repeated simulations would be needed to assess that "
                    "variability; holding the non-rewired draws fixed would "
                    "also isolate topology.",
                ),
            ],
            "Segregation, complexity, and the limit of one run per p",
            page_size=(210 / 25.4, 297 / 25.4),
            wrap_width=78,
        )
    return Path(output)


def run_experiment():
    """Run all six simulations and write the final vector PDF report.

    Args:
        None. Experiment settings and random seeds are defined by module
        constants.

    Returns:
        None. Writes ``CN_coursework4.pdf`` beside this script and
        prints summary metrics for each rewiring probability.
    """
    topology_rng = np.random.default_rng(BASE_SEED)
    sources, initial_targets = initial_ee_edges(topology_rng)
    connectivities = {}
    spike_records = {}
    rate_records = {}

    for index, probability in enumerate(REWIRING_PROBABILITIES):
        seed = BASE_SEED + 10 + index
        network, connectivity, synapse_classes = build_network(
            probability, sources, initial_targets, seed
        )
        connectivities[probability] = synapse_classes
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
            f"excitatory spikes={np.count_nonzero(spike_records[probability][1] < N_EXC)}, "
            f"peak module rate={np.max(rate_records[probability][1]):.2f}",
            flush=True,
        )

    output = Path(__file__).resolve().with_name("CN_coursework4.pdf")
    export_report(output, connectivities, spike_records, rate_records)
    print(f"Wrote vector report: {output}")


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

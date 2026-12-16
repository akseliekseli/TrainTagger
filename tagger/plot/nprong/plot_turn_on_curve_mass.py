"""Mass turn-on curves from the shared compact plotting data."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta


def _leading_indices(sample, selection=None):
    """First highest-pT selected jet per event, before applying any score cut."""
    selected = (
        np.arange(len(sample["pt"]))
        if selection is None
        else np.flatnonzero(selection)
    )

    if not len(selected):
        return selected

    order = np.lexsort(
        (
            selected,
            -sample["pt"][selected],
            sample["event_index"][selected],
        )
    )

    selected = selected[order]
    event_indices = sample["event_index"][selected]

    first_in_event = np.r_[
        True,
        event_indices[1:] != event_indices[:-1],
    ]

    return selected[first_in_event]


def _score_pass(scores, cut):
    """None represents a genuinely score-free baseline."""
    return np.ones(scores.shape, dtype=bool) if cut is None else scores > cut


def _working_point(pt, scores, score_cut, target_rate_hz, total_rate_hz):
    """Calculate the pT threshold for a fixed score cut and target rate."""

    # Includes zero-jet events, whose stored pT and score are -1.
    n = len(pt)

    if not n:
        raise ValueError("No MinBias events")

    eligible = pt[
        (pt > 0) & _score_pass(scores, score_cut)
    ]

    budget = int(target_rate_hz / total_rate_hz * n)

    if len(eligible) <= budget:
        # Already below target rate without a positive pT threshold.
        threshold = 0.0
    else:
        index = len(eligible) - budget - 1
        threshold = float(np.partition(eligible, index)[index])

    passed = int(
        np.sum(
            (pt > threshold) & _score_pass(scores, score_cut)
        )
    )

    return {
        "score_cut": score_cut,
        "pt_threshold": threshold,
        "background_pass": passed,
        "background_events": n,
        "achieved_rate_hz": passed / n * total_rate_hz,
        "rate_step_hz": total_rate_hz / n,
    }


def _interval(k, n, confidence=0.6827):
    """Calculate the Clopper-Pearson binomial confidence interval."""

    if n == 0:
        return None, None, None

    alpha = 1 - confidence

    low = beta.ppf(alpha / 2, k, n - k + 1) if k else 0.0
    high = beta.isf(alpha / 2, k + 1, n - k) if k < n else 1.0

    return k / n, float(low), float(high)


def plot_turn_on_curve_mass(
    plot_data,
    *,
    mass_centers=(20, 30, 40, 50, 60, 70, 80, 90),
    mass_window=2.0,
    score_cuts=(0.2, 0.4, 0.6, 0.8, 0.9),
    signal_classes=("H_bb", "H_cc", "H_qq", "H_gg"),
    target_rate_hz=50000,
    n_bunches=2760,
    revolution_frequency_hz=11246,
    output_dir=None,
):
    """
    Plot signal efficiency as a function of matched Higgs mass.

    Score thresholds are fixed and the corresponding L1 jet pT
    thresholds are calibrated using MinBias events.

    The no-score-cut baseline is evaluated and plotted last.

    No ROOT reads or inference.
    """

    mass_centers = tuple(mass_centers)
    score_cuts = tuple(float(cut) for cut in score_cuts)
    score_classes = tuple(plot_data["score_classes"])

    if not mass_centers or len(set(mass_centers)) != len(mass_centers):
        raise ValueError("Specify unique mass centers")

    if (
        any(not np.isfinite(m) or m < 0 for m in mass_centers)
        or not np.isfinite(mass_window)
        or mass_window <= 0
    ):
        raise ValueError(
            "Mass centers must be finite/nonnegative "
            "and window finite/positive"
        )

    if len(set(score_cuts)) != len(score_cuts):
        raise ValueError("Specify unique score cuts")

    if any(not np.isfinite(cut) or not 0 <= cut <= 1 for cut in score_cuts):
        raise ValueError("Score cuts must be finite and between 0 and 1")

    total_rate = n_bunches * revolution_frequency_hz

    if (
        not np.isfinite(total_rate)
        or total_rate <= 0
        or not 0 < target_rate_hz < total_rate
    ):
        raise ValueError("Invalid rate normalization or target rate")

    signal = plot_data["signal"]
    background = plot_data["background"]

    print(
        "Turn-on score: " + " + ".join(score_classes),
        flush=True,
    )

    print(
        "Signal: leading merged, matched jet per mass window, "
        "selected by source labels. "
        "MinBias: leading jet, all saved events including zero jets.",
        flush=True,
    )

    # ---------------------------------------------------------
    # MinBias working point calibration
    # ---------------------------------------------------------

    # Do not use the ROC's QCD-label filter here.
    leaders = _leading_indices(background)

    mb_pt = np.full(background["n_events"], -1.0)
    mb_score = np.full(background["n_events"], -1.0)

    event_indices = background["event_index"][leaders]

    mb_pt[event_indices] = background["pt"][leaders]
    mb_score[event_indices] = background["tagger"][leaders]

    # Fixed score cuts with calibrated pT thresholds.
    working_points = [
        _working_point(
            mb_pt,
            mb_score,
            score_cut,
            target_rate_hz,
            total_rate,
        )
        for score_cut in score_cuts
    ]

    # Append the no-score-cut baseline last.
    working_points.append(
        _working_point(
            mb_pt,
            mb_score,
            None,
            target_rate_hz,
            total_rate,
        )
    )

    del leaders, event_indices, mb_pt, mb_score

    for wp in working_points:

        cut = wp["score_cut"]

        title = (
            "No score cut"
            if cut is None
            else f"Score > {cut:g}"
        )

        print(
            f"{title}: "
            f"pT > {wp['pt_threshold']:.6g} GeV; "
            f"achieved rate {wp['achieved_rate_hz'] / 1000:.4g} kHz "
            f"({wp['background_pass']}/{wp['background_events']} events)",
            flush=True,
        )

        if wp["background_pass"] < 10:
            print(
                "  WARNING: fewer than 10 passing MinBias events; "
                "rate estimate has limited statistics",
                flush=True,
            )

        if (
            wp["pt_threshold"] == 0.0
            and wp["achieved_rate_hz"] < target_rate_hz
        ):
            print(
                "  WARNING: rate is already below target "
                "at pT > 0 GeV",
                flush=True,
            )

    # ---------------------------------------------------------
    # Signal selection
    # ---------------------------------------------------------

    signal_indices = [
        signal["source_labels"][name]
        for name in signal_classes
    ]

    merged = np.isin(
        signal["class_label"],
        signal_indices,
    )

    numerator = np.zeros(
        (len(working_points), len(mass_centers)),
        dtype=np.int64,
    )

    denominator = np.zeros(
        len(mass_centers),
        dtype=np.int64,
    )

    # ---------------------------------------------------------
    # Efficiency calculation
    # ---------------------------------------------------------

    for mass_index, mass in enumerate(mass_centers):

        matched = merged & (
            np.abs(signal["higgs_mass"] - mass) < mass_window
        )

        # Select the highest-pT matched jet before applying cuts.
        leaders = _leading_indices(signal, matched)

        denominator[mass_index] = len(leaders)

        pt = signal["pt"][leaders]
        score = signal["tagger"][leaders]

        for cut_index, wp in enumerate(working_points):

            numerator[cut_index, mass_index] = np.count_nonzero(
                (pt > wp["pt_threshold"])
                & _score_pass(score, wp["score_cut"])
            )

    # ---------------------------------------------------------
    # Confidence intervals
    # ---------------------------------------------------------

    intervals = [
        [
            _interval(int(k), int(n))
            for k, n in zip(row, denominator)
        ]
        for row in numerator
    ]

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    result = {
        "signal_dir": signal["directory"],
        "background_dir": background["directory"],
        "score_classes": score_classes,
        "mass_centers": mass_centers,
        "mass_window": mass_window,
        "target_rate_hz": target_rate_hz,
        "total_mb_rate_hz": total_rate,
        "score_cuts": score_cuts,
        "signal_classes": list(signal_classes),
        "calibration": (
            "pT thresholds calibrated on leading MinBias jets "
            "at fixed score cuts; "
            "no-score baseline uses a calibrated pT threshold. "
            "Rates are measured on the same MinBias events "
            "used for calibration."
        ),
        "signal_events_read": signal["n_events"],
        "signal_denominator": denominator.tolist(),
        "signal_pass": numerator.tolist(),
        "working_points": working_points,
        "efficiency_and_6827pct_interval": intervals,
        "max_chunks": plot_data["max_chunks"],
        "signal_chunks_read": signal["n_chunks"],
        "background_chunks_read": background["n_chunks"],
        "definition": (
            "conditional on at least one merged, matched signal "
            "jet in the mass window; "
            "merged selection from source class labels; "
            "highest-pT selected jet before cuts; "
            "PDG25 mass assigned via L1-GenJet dR<0.3 "
            "and GenJet-Higgs dR<0.8"
        ),
    }

    output_dir = Path(
        output_dir
        or Path(plot_data["output_directory"]) / "plots/turn_on_mass"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "turn_on_mass.json").open("w") as stream:
        json.dump(
            result,
            stream,
            indent=2,
            allow_nan=False,
        )

    _plot(result, output_dir)

    return result


def _plot(result, output_dir):

    import matplotlib.pyplot as plt
    import mplhep as hep
    from tagger.plot import style

    plt.style.use(hep.style.CMS)

    fig, ax = plt.subplots(figsize=style.FIGURE_SIZE)

    masses = np.asarray(result["mass_centers"])

    for wp, bounds in zip(
        result["working_points"],
        result["efficiency_and_6827pct_interval"],
    ):

        values = np.asarray(
            [
                [
                    np.nan if v is None else 100 * v
                    for v in row
                ]
                for row in bounds
            ]
        )

        valid = np.isfinite(values[:, 0])

        for m in masses[~valid]:
            print(
                f"No merged, matched signal events for "
                f"m_X={m:g} GeV; omitting point",
                flush=True,
            )

        if not valid.any():
            continue

        efficiency, low, high = values[valid].T

        cut = wp["score_cut"]
        baseline = cut is None

        title = (
            "No score cut"
            if baseline
            else f"Score > {cut:g}"
        )

        label = (
            title
            + rf", $p_T^{{L1}}>{wp['pt_threshold']:.2f}$ GeV"
            + f" ({wp['achieved_rate_hz'] / 1000:.2f} kHz)"
        )

        ax.errorbar(
            masses[valid],
            efficiency,
            yerr=[
                efficiency - low,
                high - efficiency,
            ],
            fmt="o--" if baseline else "o-",
            fillstyle="none" if baseline else "full",
            color="black" if baseline else None,
            markersize=style.MARKERSIZE,
            linewidth=style.LINEWIDTH,
            label=label,
        )

    hep.cms.label(
        ax=ax,
        llabel=style.CMSHEADER_LEFT,
        rlabel=style.CMSHEADER_RIGHT,
        fontsize=style.CMSHEADER_SIZE,
    )

    ax.set(
        xlabel=r"Matched Higgs mass $m_X$ [GeV]",
        ylabel=(
            f"Level-1 Efficiency [%] "
            f"@ (target {result['target_rate_hz'] / 1000:g} kHz)"
        ),
        ylim=(0, 105),
        xlim=(
            float(masses.min()) - 5,
            float(masses.max()) + 5,
        ),
    )

    ax.axhline(
        100,
        color="gray",
        linestyle=":",
        alpha=0.5,
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
    )

    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            loc="best",
            fontsize=style.SMALL_SIZE,
        )

    fig.tight_layout()

    for ext in ("png", "pdf"):

        path = output_dir / f"turn_on_mass.{ext}"

        fig.savefig(path)

        print(f"Saved {path}", flush=True)

    plt.close(fig)

def _score_working_point(pt, scores, pt_cut, target_rate_hz, total_rate_hz):
    """Calculate the score threshold for a fixed pT cut and target rate."""

    n = len(pt)

    if not n:
        raise ValueError("No MinBias events")

    eligible = scores[pt > pt_cut]
    budget = int(target_rate_hz / total_rate_hz * n)

    if len(eligible) <= budget:
        score_cut = None
    else:
        index = len(eligible) - budget - 1
        score_cut = float(np.partition(eligible, index)[index])

    passed = int(
        np.sum(
            (pt > pt_cut) & _score_pass(scores, score_cut)
        )
    )

    return {
        "score_cut": score_cut,
        "pt_threshold": pt_cut,
        "background_pass": passed,
        "background_events": n,
        "achieved_rate_hz": passed / n * total_rate_hz,
        "rate_step_hz": total_rate_hz / n,
    }

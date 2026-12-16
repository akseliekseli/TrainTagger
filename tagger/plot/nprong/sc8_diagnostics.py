"""Replace tagger/plot/nprong/sc8_diagnostics.py with this module."""
from pathlib import Path


def plot_sc8_diagnostics(
    plot_data,
    *,
    masses=tuple(range(20, 100, 10)),
    window=2.0,
    cuts=(0.2, 0.4, 0.6, 0.8, 0.9),
    channels=("H_bb", "H_cc", "H_qq", "H_gg"),
    target=50000.0,
    total=2760 * 11246,
    tolerance=0.02,
    pt_edges=(0, 75, 100, 125, 150, 200, 300, float("inf")),
    mass_key="mass",
    output_dir=None,
):
    """Use the compact arrays. mass_key must be reconstructed L1 jet mass in GeV."""
    import json
    import numpy as np
    from .plot_turn_on_curve_mass import _leading_indices, _working_point, _score_pass

    s, b = plot_data["signal"], plot_data["background"]
    out = Path(
        output_dir or Path(plot_data["output_directory"]) / "plots/sc8_diagnostics"
    )
    out.mkdir(parents=True, exist_ok=True)
    m = np.asarray(masses, float)
    if not 0 < target < total or not len(m) or not window > 0:
        raise ValueError("Check rate and mass settings")
    idx = _leading_indices(b)
    pt, score = np.full((2, b["n_events"]), -1.0)
    events = b["event_index"][idx]
    pt[events], score[events] = b["pt"][idx], b["tagger"][idx]
    labels = [s["source_labels"][c] for c in channels]
    signal = np.isin(s["class_label"], labels)

    def leaders(mask):
        return [
            _leading_indices(s, mask & (abs(s["higgs_mass"] - x) < window)) for x in m
        ]

    selected = leaders(signal)

    def wp(c):
        return _working_point(pt, score, c, target, total)

    def matched(w):
        return abs(w["achieved_rate_hz"] / target - 1) <= tolerance

    def accept(j, w):
        return (s["pt"][j] > w["pt_threshold"]) & _score_pass(
            s["tagger"][j], w["score_cut"]
        )

    def efficiency(groups, w):
        return np.array(
            [accept(j, w).mean() * 100 if len(j) else np.nan for j in groups]
        )

    baseline = wp(None)
    fixed = [wp(float(c)) for c in cuts]
    scan = [wp(i / 100) for i in range(101)]
    valid = [w for w in scan if matched(w)]

    def clean(a):
        return [float(x) if np.isfinite(x) else None for x in a]

    counts = lambda groups: [int(len(j)) for j in groups]
    info = dict(
        masses_GeV=m.tolist(),
        half_window_GeV=window,
        target_Hz=target,
        total_Hz=total,
        relative_tolerance=tolerance,
        baseline=baseline,
        fixed=fixed,
        scan=scan,
        denominator=counts(selected),
        score_classes=list(plot_data["score_classes"]),
        channels=list(channels),
        baseline_pct=clean(efficiency(selected, baseline)),
        fixed_pct=[clean(efficiency(selected, w)) for w in fixed],
        valid_scores=[w["score_cut"] for w in valid],
        scan_pct=[clean(efficiency(selected, w)) for w in valid],
        skipped=[],
        grouped_counts={},
    )

    def skip(reason):
        print("SC8 diagnostics:", reason, flush=True)
        info["skipped"].append(reason)

    import matplotlib.pyplot as plt
    import mplhep as hep
    from tagger.plot import style

    plt.style.use(hep.style.CMS)

    palette = list(plt.get_cmap("tab10").colors)
    ncolors = max(len(m), len(pt_edges), len(cuts), len(channels)+1)
    if ncolors > len(palette):
        palette = plt.get_cmap("turbo")(np.linspace(.05, .95, ncolors))
    mass_colors = {f"{v:g} GeV": palette[i] for i,v in enumerate(m)}

    def axes(x, y):
        fig, ax = plt.subplots(figsize=style.FIGURE_SIZE)
        ax.set_prop_cycle(color=palette)
        hep.cms.label(
            ax=ax,
            llabel=style.CMSHEADER_LEFT,
            rlabel=style.CMSHEADER_RIGHT,
            fontsize=style.CMSHEADER_SIZE,
        )
        ax.set(xlabel=x, ylabel=y)
        ax.grid(True, linestyle="--", alpha=0.3)
        return ax

    def save(ax, name):
        fig = ax.figure
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=style.SMALL_SIZE)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)

    def line(ax, x, y, label=None, base=False):
        ax.plot(
            x,
            y,
            "o--" if base else "o-",
            label=label,
            color="black" if base else mass_colors.get(label),
            markevery=5 if len(x)>40 else 1,
            fillstyle="none" if base else "full",
            markersize=style.MARKERSIZE,
            linewidth=style.LINEWIDTH,
        )

    def title(w):
        c = w["score_cut"]
        return (
            "No score cut" if c is None else f"Score > {c:g}"
        ) + rf", $p_T^{{L1}}>{w['pt_threshold']:g}$ GeV"

    def hist(ax, x, edges, label, base=False):
        if len(x):
            h = np.histogram(x, edges)[0]
            ax.stairs(
                100 * h / len(x),
                edges,
                label=label,
                linewidth=style.LINEWIDTH,
                **({"color": "black", "linestyle": "--"} if base else ({"color": mass_colors[label]} if label in mass_colors else {})),
            )

    mass_label = r"Matched Higgs mass [GeV]"
    ax = axes("Tagger score", "Selected events per bin [%]")
    for x, j in zip(m, selected):
        hist(ax, s["tagger"][j], np.linspace(0, 1, 41), f"{x:g} GeV")
    save(ax, "score_by_mass")
    if matched(baseline) and any(map(matched, fixed)):
        ax = axes(mass_label, "Efficiency gain [percentage points]")
        for w in fixed:
            if matched(w):
                line(
                    ax,
                    m,
                    efficiency(selected, w) - efficiency(selected, baseline),
                    title(w),
                )
        ax.axhline(0, color="black", linestyle="--")
        save(ax, "gain_vs_mass")
    else:
        skip("No rate-matched gain comparison")
    if valid and any(map(len, selected)):
        a = np.array(info["scan_pct"], dtype=float)
        grid = np.array(info["valid_scores"])
        ax = axes("Score threshold", f"Efficiency [%] at {target/1000:g} kHz target")
        best = np.full(len(m), np.nan)
        for i, x in enumerate(m):
            if len(selected[i]):
                y = np.full(len(scan), np.nan)
                y[[matched(w) for w in scan]] = a[:, i]
                line(ax, np.arange(101) / 100, y, f"{x:g} GeV")
                best[i] = grid[np.argmax(a[:, i])]
        save(ax, "efficiency_vs_score_cut")
        info["best_score"] = clean(best)
        ax = axes(mass_label, "Best scanned score threshold")
        line(ax, m, best)
        ax.set_ylim(0, 1)
        save(ax, "best_score_vs_mass")
    else:
        skip("No rate-matched scan points or no selected signal")
    # Keep one fixed trigger across pT bins and decay modes.
    ref = wp(0.6)
    info["reference"] = ref
    for kind in ("pt", "channel"):
        if kind == "pt":
            groups = []
            for lo, hi in zip(pt_edges, pt_edges[1:]):
                label = (
                    rf"{lo:g} $\leq p_T^{{L1}} <$ {hi:g} GeV"
                    if np.isfinite(hi)
                    else rf"$p_T^{{L1}} \geq$ {lo:g} GeV"
                )
                groups.append(
                    (
                        label,
                        [j[(s["pt"][j] >= lo) & (s["pt"][j] < hi)] for j in selected],
                    )
                )
        else:
            display = list(dict.fromkeys([*channels, "H_tautau"]))
            if "H_tautau" not in s["source_labels"]:
                skip(f"H_tautau missing from signal source_labels. Available: {list(s['source_labels'])}")
                display.remove("H_tautau")
            info["display_channels"] = display
            groups = [
                (name, leaders(s["class_label"] == s["source_labels"][name]))
                for name in display
            ]
        ax = axes(mass_label, "Efficiency [%]")
        ax.set_title(
            title(ref) + f" ({ref['achieved_rate_hz']/1000:.2f} kHz)",
            y=0.89,
            fontsize=style.SMALL_SIZE,
        )
        ax.set_ylim(-3, 115)
        info[kind + "_pct"] = {}
        for name, g in groups:
            info["grouped_counts"][name] = counts(g)
            # In pT bins measure score acceptance alone to avoid a trivial threshold step.
            w = ref if kind == "channel" else dict(ref, pt_threshold=-np.inf)
            vals = efficiency(g, w)
            info[kind + "_pct"][name] = clean(vals)
            if any(map(len, g)):
                line(ax, m, vals, name)
            elif kind == "channel":
                skip(f"No matched {name} jets in the requested mass windows")
        if kind == "pt":
            ax.set_title("Score > 0.6 only", y=0.89, fontsize=style.SMALL_SIZE)
            ax.set_ylabel("Score acceptance [%]")
        save(ax, "efficiency_by_" + kind)
    if mass_key not in b:
        skip(
            f"Background mass plot needs background[{mass_key!r}] aligned with pt in GeV"
        )
    else:
        bm = np.asarray(b[mass_key])[idx]
        ok = np.isfinite(bm) & (bm >= 0) & (pt[events] > ref["pt_threshold"])
        if ok.any():
            ax = axes(r"L1 jet mass [GeV]", "Fraction per bin [%]")
            edges = np.linspace(0, max(1.0, float(bm[ok].max())), 51)
            for w in fixed + [baseline]:
                mask = ok & _score_pass(score[events], w["score_cut"])
                c = w["score_cut"]
                hist(
                    ax,
                    bm[mask],
                    edges,
                    ("No score cut" if c is None else f"Score > {c:g}")
                    + f" (N={mask.sum()})",
                    c is None,
                )
            ax.set_title(
                rf"MinBias, common $p_T^{{L1}}>{ref['pt_threshold']:g}$ GeV",
                y=0.9,
                fontsize=style.SMALL_SIZE,
            )
            save(ax, "background_mass")
        else:
            skip("No finite nonnegative background masses above common pT cut")
    (out / "diagnostics.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print("Saved SC8 diagnostics to", out, flush=True)
    return info




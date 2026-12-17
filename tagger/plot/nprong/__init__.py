"""SC8 validation with one prediction pass per event sample."""

from .plot_auc_mass import plot_auc_mass
from .plot_auc_pt import plot_auc_gen_pt, plot_auc_jet_pt
from .plot_data import load_plot_data
from .plot_roc_bins import plot_ROC_bins
from .plot_scores_vs_pt import plot_background_scores_vs_pt, plot_signal_scores_vs_pt
from .plot_turn_on_curve_mass import plot_turn_on_curve_mass
from .plot_turn_on_curve_pT import plot_turn_on_curve_pT
from .plot_turn_on_curve_pT_3mass import plot_turn_on_curve_pT_3mass
from .plot_turn_on_pt_by_class import plot_turn_on_pt_by_class
from .plot_signal_scores_gen_pt import plot_signal_scores_gen_pt
from .sc8_diagnostics import plot_sc8_diagnostics


def plot_sc8(model):
    config = model.config["plot_config"]
    samples = {sample["name"]: sample["output"] for sample in config["signal_processes"]}
    channels = config["score_classes"]
    background = [name for name in model.class_labels if name not in channels]
    data = load_plot_data(model, samples["XtoHH"], samples["MinBias"], score_classes=channels,
                          include_gen_pt=True, include_jet_mass=True, include_gen_mass=True)
    window = config["mass_window"]
    masses = config["mass_targets"]
    rate = config["target_rate_hz"]
    options = dict(signal_classes=channels, background_classes=background, mass_targets=masses, mass_window=window)
    plot_signal_scores_vs_pt(data, signal_classes=channels)
    plot_background_scores_vs_pt(data, background_classes=background)
    plot_ROC_bins(data, **options)
    plot_turn_on_curve_mass(data, signal_classes=channels, mass_window=window, target_rate_hz=rate)
    plot_sc8_diagnostics(data, channels=channels, window=window, target=rate)
    pt = plot_turn_on_curve_pT(data, signal_classes=channels, window=window,
                               study_masses=masses[:2], target_rate_hz=rate)
    plot_turn_on_pt_by_class(data, working_points=pt["working_points"], signal_classes=channels,
                             study_mass=masses[0], window=window)
    plot_signal_scores_gen_pt(data, signal_classes=channels, study_mass=masses[0], window=window,
                              score_cuts=[wp["score_cut"] for wp in pt["working_points"] if wp["score_cut"] is not None])
    plot_turn_on_curve_pT_3mass(data, signal_classes=channels, window=window, target_mh_masses=masses,
                               fixed_pt_cut=100, target_rate_hz=rate)
    plot_auc_jet_pt(data, **options)
    plot_auc_gen_pt(data, **options)
    for field in ("mass", "gen_mass"):
        plot_auc_mass(data, mass_field=field, **options)

import os
from argparse import ArgumentParser

# Third parties
import awkward as ak
import numpy as np
import yaml

# Import from other modules
from tagger.data.tools import load_data, to_ML
from tagger.model.common import fromConfig, load_trained_model
from tagger.plot.basic import basic


def save_test_data(out_dir, test_dict, y_test, truth_pt_test, reco_pt):

    os.makedirs(os.path.join(out_dir, 'testing_data'), exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "testing_data/test_dict.npz"), **test_dict)
    np.savez_compressed(os.path.join(out_dir, "testing_data/y_test.npz"), label=y_test)
    np.savez_compressed(os.path.join(out_dir, "testing_data/truth_pt_test.npz"), truth_pt=truth_pt_test)
    np.savez_compressed(os.path.join(out_dir, "testing_data/reco_pt_test.npz"), reco_pt=reco_pt)

    print(f"Test labels saved to {out_dir}")


def train_weights(y_train, reco_pt_train, class_labels, weightingMethod, debug, mass=None, pt_bins=None, mass_bins=None,
                  alpha=1.0):
    """Balance classes or match their distributions in mass and/or pT."""
    if weightingMethod == "none":
        return None

    def bin_indices(values, edges, name):
        if not len(edges) or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError(f"training_config.{name} must contain finite, strictly increasing edges")
        return np.digitize(values, edges)

    labels = y_train.argmax(axis=1)
    valid = np.isfinite(reco_pt_train)
    if weightingMethod == "onlyclass":
        bins = np.zeros(len(labels), dtype=int)
    elif weightingMethod == "ptref":
        if pt_bins is None:
            pt_bins = [15, 17, 19, 22, 25, 30, 35, 40, 45, 50, 60, 76, 97, 122, 154]
        bins = bin_indices(reco_pt_train, pt_bins, "pt_bins")
    elif weightingMethod in ("massref", "ptmassref"):
        if mass is None:
            raise ValueError(f"{weightingMethod} requires jet_mass_phys")
        valid &= np.isfinite(mass) & (mass >= 0)
        if mass_bins is None:
            mass_bins = [0, 40, 70, 90, 110, 130, 150, 180, 220]
        bins = bin_indices(mass, mass_bins, "mass_bins")
        if weightingMethod == "ptmassref":
            if pt_bins is None:
                pt_bins = [15, 30, 50, 80, 120, 200, 350]
            bins += (len(mass_bins) + 1) * bin_indices(reco_pt_train, pt_bins, "pt_bins")
    else:
        raise ValueError(f"Unknown weight method: {weightingMethod}")

    counts = np.zeros((len(class_labels), int(bins.max()) + 1), dtype=int)
    np.add.at(counts, (labels[valid], bins[valid]), 1)
    # Only use shared bins for mass decorrelation. Class and pT weighting
    # use inverse occupancy, independent of which class appears first.
    weights = np.zeros(len(labels))
    weights[valid] = 1.0 / counts[labels[valid], bins[valid]]
    if weightingMethod in ("massref", "ptmassref"):
        weights *= counts.min(axis=0)[bins]
    elif weightingMethod == "ptref":
        weights[valid] *= reco_pt_train[valid]
    if not weights.any():
        raise ValueError(f"No nonzero {weightingMethod} weights. Check class counts and bin overlap.")
    if alpha != 1.0:
        # Keep excluded jets at zero and restore equal class totals after softening.
        np.power(weights, alpha, out=weights, where=weights > 0)
        totals = np.bincount(labels, weights=weights, minlength=len(class_labels))
        np.divide(weights, totals[labels], out=weights, where=weights > 0)
    weights /= weights.mean()
    if debug:
        if weightingMethod == "ptmassref":
            print(f"ptmassref (alpha={alpha:g}): {np.count_nonzero(weights):,}/{len(weights):,} jets with nonzero weight, "
                  f"effective sample size {weights.sum()**2 / (weights @ weights):,.0f}")
        print("Weighted class totals:", dict(zip(class_labels, y_train.T @ weights)))
    return weights


def train(model):
    config = model.config
    settings = config["data_config"]
    test_dirs = settings.get("test_data_dirs", [])
    data_train, data_test, class_labels, input_vars, jet_vars, extra_vars = load_data(
        settings["output"], config["experiment"]["training_percentage"], model,
        test_ratio=0 if test_dirs else 0.1, save_seed=True
    )
    if test_dirs:
        parts = []
        for directory in test_dirs:
            part, _, labels, inputs, jets, _ = load_data(directory, 100, model, test_ratio=0)
            if (labels, inputs, jets) != (class_labels, input_vars, jet_vars):
                raise ValueError(f"Incompatible testing dataset: {directory}")
            parts.append(part)
        data_test = ak.concatenate(parts)
    input_vars = [var for var in input_vars if var in model.input_config['basic_input_config']] # keep only the input variables that are in the model's input config
    jet_vars = [var for var in jet_vars if var in model.input_config['jet_features']]
    model.set_labels(
        input_vars,
        jet_vars,
        extra_vars,
        class_labels,
    )

    # Make into ML-like data for training
    particle_features_train, jet_features_train, y_train, pt_target_train, _, reco_pt_train = to_ML(data_train, class_labels)

    # Save particle_features_test, y_test, and truth_pt_test for plotting later
    particle_features_test, jet_features_test, y_test, _, truth_pt_test, reco_pt_test = to_ML(data_test, class_labels)

    # collect all possible train and test inputs
    raw_inputs_train = {
        'basic_input': particle_features_train,
        'jet_features': jet_features_train,
    }

    raw_inputs_test = {
        'basic_input': particle_features_test,
        'jet_features': jet_features_test,
    }
    test_dict, _ = model.prepare_inputs(raw_inputs_test)  # to set the input keys
    save_test_data(model.output_directory, test_dict, y_test, truth_pt_test, reco_pt_test)

    # Calculate the sample weights for training
    jet_weights = []
    alphas = model.training_config.get('weight_alpha', [1.0, 1.0])
    for w, alpha in zip(model.training_config['weight_method'], alphas, strict=True):
        sample_weight_class = train_weights(
            y_train,
            reco_pt_train,
            class_labels,
            weightingMethod=w,
            alpha=alpha,
            debug=model.run_config['debug'],
            pt_bins=model.training_config.get('pt_bins'),
            mass_bins=model.training_config.get('mass_bins'),
            mass=np.asarray(data_train['jet_mass_phys']) if w in ('massref', 'ptmassref') else None,
        )
        jet_weights.append(sample_weight_class)

    # Get input shape and inputs dict
    train_dict, input_shapes = model.prepare_inputs(raw_inputs_train)

    print("Total jets for training: ", particle_features_train.shape[0] )

    model.results_dict['num_jets'] = particle_features_train.shape[0]
    model.results_dict['num_candidates_per_jet'] = input_shapes['basic_input'][0]
    model.results_dict['num_candidate_input_features'] = input_shapes['basic_input'][1]
    try:
        model.results_dict['num_jet_input_features'] = input_shapes['jet_features'][0]
    except:
        pass
    model.results_dict['num_class_outputs'] = y_train.shape[1:]
    model.results_dict['num_regression_outputs'] = pt_target_train.shape[1:]

    output_shape = y_train.shape[1:]

    model.build_model(input_shapes, output_shape)

    # Train it with a pruned model
    num_samples = particle_features_train.shape[0] * (1 - model.training_config['validation_split'])

    model.compile_model(num_samples)
    model.fit(train_dict, y_train, pt_target_train, jet_weights)

    # Finished training, save model
    model.save()

    model.plot_loss()

    return


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--config", "-y", "--yaml_config", required=True, help="Experiment YAML")
    parser.add_argument("--plot-basic", action="store_true", help="Plot a trained model")
    args = parser.parse_args()

    if args.plot_basic:
        basic(load_trained_model(args.config))
    else:
        with open(args.config) as stream:
            config = yaml.safe_load(stream)
        train(fromConfig(config, config["experiment"]["output"]))

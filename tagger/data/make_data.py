import json
import os
from argparse import ArgumentParser
import yaml

# Import from other modules
from tagger.data.tools import make_data

if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--config", "-y", required=True, help="Experiment YAML")
    args = parser.parse_args()

    with open(args.config) as stream:
        config = yaml.safe_load(stream)

    make_data(config)
    for signal in config["plot_config"]["signal_processes"]:
        if os.path.exists(signal["output"]):
            if config["data_config"].get("jet_collection") == "sc8":
                with open(os.path.join(signal["output"], "variables.json")) as stream:
                    saved = json.load(stream)
                if not saved.get("event_aware") or saved.get("keep_labels") != signal.get("keep_labels"):
                    raise ValueError(f"Incompatible SC8 sample: {signal['output']}. Choose a fresh output directory.")
            print(f"Signal output exists, skipping: {signal['output']}")
            continue
        make_data(config, signal)

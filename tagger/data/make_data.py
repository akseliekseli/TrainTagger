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
            print(f"Signal output exists, skipping: {signal['output']}")
            continue
        make_data(config, signal)

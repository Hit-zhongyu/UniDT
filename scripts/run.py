from __future__ import annotations

import argparse
import runpy
import sys

COMMANDS = {
    "train-joint": "training.joint",
    "train-uncertainty": "training.uncertainty",
    "predict": "inference.predict",
    "merge": "inference.export",
    "prepare-joint": "data.prepare_joint",
    "prepare-dti": "data.prepare_pdbbind",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        parser.parse_args()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    module = COMMANDS[command]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()

"""Check dataset/method/seed coverage, finite metrics, figures and pinned input hashes."""
import _bootstrap  # noqa: F401

import argparse
import json

from omar.reproducibility import validate_outputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    print(json.dumps(validate_outputs(args.quick), indent=2))

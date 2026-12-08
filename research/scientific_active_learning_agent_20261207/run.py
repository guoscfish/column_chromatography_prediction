"""Command line entry for staging, resuming and summarizing the four-track study."""

import argparse
from importlib import import_module
import sys

ENTRY = {
    "a-pilot": "track_a_numerical.pilot", "a-screen": "track_a_numerical.candidate_refit",
    "p1": "track_b_purellm.runner", "h1": "track_b_purellm.runner",
    "h2": "track_c_quantitative_feedback.runner", "a1": "track_d_agent.run",
    "n0": "baseline", "hardware": "track_b_purellm.hardware", "api": "gateway", "summary": "summary",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", choices=ENTRY)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv[1:] = args.arguments
    if args.entry in {"p1", "h1"}:
        sys.argv += ["--method", args.entry.upper()]
    return import_module(f"{__package__}.{ENTRY[args.entry]}").main()


if __name__ == "__main__":
    raise SystemExit(main())

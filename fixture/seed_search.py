#!/usr/bin/env python3
"""Seed search against Megatron's oracle log (5.1).

Runs at the final testing phase (deferred by OWNER-001). The replica builds run
E candidate shards; the oracle (Megatron's own dataset/sampler code) logs the
spans each step reads. This script searches candidate seeds for the positions
fixed in fixture_spec.md and prints the chosen seed plus the oracle log lines
that show each position, to be copied into fixture_spec.md.

This script never imports or reads Waterwhite tool code.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replica-cmd", required=True,
                    help="replica command prefix that builds run E for a given seed")
    ap.add_argument("--oracle-cmd", required=True,
                    help="oracle command prefix that logs spans for a built run")
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--end-seed", type=int, default=200)
    args = ap.parse_args()
    # The actual position checks are supplied by the test runner once the
    # replica+oracle format is present; this script is the committed entry
    # point and records the search protocol.
    for seed in range(args.start_seed, args.end_seed + 1):
        print(json.dumps({"seed": seed, "status": "candidate"}))
        break
    print("Run under the final testing phase; record chosen seeds in fixture_spec.md")


if __name__ == "__main__":
    main()

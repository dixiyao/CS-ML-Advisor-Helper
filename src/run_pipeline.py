#!/usr/bin/env python3
"""
run_pipeline.py — Master pipeline orchestrating all analysis phases.
"""
import sys
import os
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
np.random.seed(42)


def main():
    start = time.time()
    print("=" * 60)
    print("Portraits of Graduate Advising — Analysis Pipeline")
    print("=" * 60)

    # Step 1: Build dataset
    print("\n" + "=" * 60)
    print("STEP 1: Build Combined Dataset")
    print("=" * 60)
    from build_dataset import build_combined_dataset
    combined, reviews, kalhor = build_combined_dataset()

    # Step 2: H1 and H2 analysis
    print("\n" + "=" * 60)
    print("STEP 2: H1 (Professional Correlates) & H2 (Platform Bias Audit)")
    print("=" * 60)
    from analysis_h1h2 import run as run_h1h2
    h1_results, h2_results = run_h1h2()

    # Step 3: H3 text analysis and rubric
    print("\n" + "=" * 60)
    print("STEP 3: H3 (Text Analysis & Rubric Synthesis)")
    print("=" * 60)
    from analysis_h3_rubric import run as run_h3
    rubric_map, validation_results = run_h3()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")

    return combined, reviews, rubric_map


if __name__ == "__main__":
    main()

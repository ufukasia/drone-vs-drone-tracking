#!/usr/bin/env python3
"""Reproduce the data of Figure 5 (fig:kahin) position relative to ground-truth-fed Elastic-Tracker from results/ (no simulator). Exit 0 iff identical to the paper's figure data."""
import sys
from _repro import reproduce_figure

sys.exit(reproduce_figure("gt_rival"))

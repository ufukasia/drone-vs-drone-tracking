#!/usr/bin/env python3
"""Reproduce the data of Figure 4 (fig:isi) family x level success from results/ (no simulator). Exit 0 iff identical to the paper's figure data."""
import sys
from _repro import reproduce_figure

sys.exit(reproduce_figure("heatmap"))

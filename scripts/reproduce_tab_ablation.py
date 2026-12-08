#!/usr/bin/env python3
"""Reproduce Table 3 (tab:ablasyon) ablation from results/ (no simulator). Exit 0 iff identical to the paper's table."""
import sys
from _repro import reproduce_table

sys.exit(reproduce_table("ablation"))

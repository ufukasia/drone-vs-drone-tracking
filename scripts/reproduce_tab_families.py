#!/usr/bin/env python3
"""Reproduce Supplementary table (tab:aile) family x level from results/ (no simulator). Exit 0 iff identical to the paper's table."""
import sys
from _repro import reproduce_table

sys.exit(reproduce_table("families"))

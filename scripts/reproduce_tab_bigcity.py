#!/usr/bin/env python3
"""Reproduce Table 2 (tab:bigcity) second map, Big City from results/ (no simulator). Exit 0 iff identical to the paper's table."""
import sys
from _repro import reproduce_table

sys.exit(reproduce_table("bigcity"))

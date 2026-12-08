#!/usr/bin/env python3
"""Rebuild the evidence ledger (every number of the paper, 6061 records) from results/ into build/evidence.json.
Use verify_paper_numbers.py for the record-by-record comparison with the ledger used for the paper."""
import json
from _repro import build_ledger, REPO

p = build_ledger(fresh=True)
d = json.load(open(p))
print(f"{p.relative_to(REPO)}: {len(d['kayitlar'])} records, {len(d['tutmayan_beklentiler'])} failed pre-registered expectations")

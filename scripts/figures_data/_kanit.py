# -*- coding: utf-8 -*-
"""Figur veri betikleri icin ortak: evidence.json'dan anahtarla okuma (figur verisi yalniz kanit kayitlarindan)."""
import json, os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository version
WS = os.environ.get("DVD_RESULTS") or os.path.join(REPO, "results")
BUILD = os.environ.get("DVD_BUILD") or os.path.join(REPO, "build")
EV = {r["anahtar"]: r for r in json.load(open(os.environ.get("KANIT_GIRDI") or WS + "/evidence/evidence.json"))["kayitlar"] if "anahtar" in r}
DD_ = os.environ.get("FIGUR_VERI")      # deneme icin baska veri dizini
DD = os.environ.get("FIGUR_VERI") or os.path.join(BUILD, "figures_data")
os.makedirs(DD, exist_ok=True)
E = lambda a: EV[a]["deger"]
P = lambda a: EV[a]["payda"]
ID = lambda a: EV[a]["id"]
AILE_EN = {"D1": "straight", "D2": "speed burst", "D3": "lateral escape", "D4": "zigzag", "D5": "vertical", "D6": "hover, take-off", "D7": "turn-back", "D8": "climb, descent", "D9": "90-deg turn", "D10": "combined"}

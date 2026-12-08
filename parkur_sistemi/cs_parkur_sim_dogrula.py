# -*- coding: utf-8 -*-
"""City Sample parkurlarinin simulatorde isin tupu denetimi (simTestLineOfSightBetweenPoints).

Her parkur geometrisi (hiz varyantlarindan biri yeter) icin:
  (1) hedef yolu tupu: ardisik ornekler arasi isinlar; merkez + yanal +-yanal_m + dikey +-dikey_m kaydirilmis paralel isinlar,
  (2) takipci kirisleri: P[i] ile yol boyunca g m gerideki nokta arasi isin (g in --kiris-boylari) — takipci kose keserse ve
      takipci->hedef gorus hatti.
Engelli isin sayisi ve ilk engel konumlari yazilir. Sinir: gorus hatti testi carpismasi olmayan kabuklari kacirir (cati haritasi yakalar).
Kullanim: PYTHONPATH=<Colosseum/PythonClient> .venv-msgpack/bin/python parkur_sistemi/cs_parkur_sim_dogrula.py [--parkur ID ...]
"""
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import msgpack_fast  # noqa: E402
msgpack_fast.install()
import airsim  # noqa: E402
from parkur_runtime import ned_to_geo  # noqa: E402

PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parkur", nargs="*"); ap.add_argument("--adim", type=float, default=2.0)
    ap.add_argument("--dosya", default="cs_parkurlar.json", help="parkur dosyasi (proje kokune gore); v2 icin cs_parkurlar_v2.json")
    ap.add_argument("--yanal-m", type=float, default=2.5); ap.add_argument("--dikey-m", type=float, default=1.5)
    ap.add_argument("--kiris-boylari", type=float, nargs="+", default=[4.0, 8.0, 12.0, 16.0])
    ap.add_argument("--cikti", default=os.path.join(PROJE, "parkur_sonuclari", "cs_parkur_tasarim", "isin_denetimi.json"))
    a = ap.parse_args()
    R = json.load(open(os.path.join(PROJE, a.dosya)))["parkurlar"]
    geo = {}
    for pid, r in R.items():                                  # geometri basina bir varyant
        g = pid.rsplit("_t", 1)[0] if r.get("set") in ("v2", "bc2") else pid.rsplit("_v", 1)[0]
        if (not a.parkur or pid in a.parkur or g in a.parkur) and g not in geo:
            geo[g] = r
    c = airsim.MultirotorClient(timeout_value=60); c.confirmConnection()
    home = c.getHomeGeoPoint(vehicle_name="drone1")
    los = lambda p, q: c.simTestLineOfSightBetweenPoints(ned_to_geo(home, p), ned_to_geo(home, q))
    rapor = {}
    for g, r in geo.items():
        P = np.array([n["position"] for n in r["nodes"]], float)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        s = np.arange(0, L[-1], a.adim); Q = np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)
        Q = np.vstack([np.array(r["follower_start"], float), Q])
        s = np.r_[-np.linalg.norm(Q[1] - Q[0]), s]
        tup_engel, kiris_engel, ornek = 0, 0, []
        tup_n = kiris_n = 0
        for i in range(len(Q) - 1):
            d = Q[i + 1] - Q[i]; u = d / max(1e-9, np.linalg.norm(d)); sag = np.array([-u[1], u[0], 0.0])
            sag = sag / max(1e-9, np.linalg.norm(sag))
            for ofs in (np.zeros(3), sag * a.yanal_m, -sag * a.yanal_m, np.array([0, 0, -a.dikey_m]), np.array([0, 0, a.dikey_m])):
                tup_n += 1
                if not los(Q[i] + ofs, Q[i + 1] + ofs):
                    tup_engel += 1
                    if len(ornek) < 8:
                        ornek.append(dict(tur="tup", i=i, s_m=round(float(s[i]), 1), p=[round(float(x), 1) for x in Q[i] + ofs]))
        for gb in a.kiris_boylari:
            j = np.searchsorted(s, s - gb)
            for i in range(len(Q)):
                if s[i] - s[0] >= gb:
                    kiris_n += 1
                    if not los(Q[j[i]], Q[i]):
                        kiris_engel += 1
                        if len(ornek) < 16:
                            ornek.append(dict(tur=f"kiris{gb:g}", i=i, s_m=round(float(s[i]), 1), p=[round(float(x), 1) for x in Q[i]]))
        rapor[g] = dict(tup_isin=tup_n, tup_engelli=tup_engel, kiris_isin=kiris_n, kiris_engelli=kiris_engel, ornekler=ornek,
                        ok=(tup_engel == 0 and kiris_engel == 0))
        print(f"{g:28s} tup {tup_engel}/{tup_n} engelli, kiris {kiris_engel}/{kiris_n} engelli  {'OK' if rapor[g]['ok'] else 'ENGEL VAR'}", flush=True)
    os.makedirs(os.path.dirname(a.cikti), exist_ok=True)
    json.dump(rapor, open(a.cikti, "w"), indent=1)


if __name__ == "__main__":
    main()

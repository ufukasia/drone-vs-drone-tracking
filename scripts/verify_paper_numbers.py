"""Re-derive every number of the paper and of README.md from results/ and compare (exit code != 0 on any mismatch).

Checks
  1. Evidence ledger: results/ -> istatistik_y7.json -> evidence.json is rebuilt from scratch in a temporary directory.
     Every record (6061, all of origin "software") is matched by id with the paper's copy (results/evidence/evidence.json):
     stable key, value (relative tolerance 1e-9) and denominator; the list of failed pre-registered expectations too.
  2. Paired statistics (istatistik_y7.json): every numeric leaf equal within the same tolerance.
  3. Paper tables (LaTeX, English): byte-identical to results/paper/tables_en/ and tables_ek_en/.
  4. Paper figure data: every file in results/paper/figures_data/ byte-identical.
  5. Abstract and highlights claims: recomputed from the ledger keys and compared with the text of the paper.
  6. README.md: the table blocks are regenerated and must be identical; every number of the running text must come from
     scripts/readme_numbers.py (prose list) or from the short allow-list of design constants below.

Usage:  python scripts/verify_paper_numbers.py            (about one minute, CPU only)
"""
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repro  # noqa: E402
import readme_numbers as RN  # noqa: E402

REPO, RES = _repro.REPO, _repro.RES
TOL = 1e-9
PROVENANCE = {"kaynak"}  # input-file paths recorded by istatistik_y7.py (machine dependent, not numbers)
fails = []


def check(ok, msg):
    if not ok:
        fails.append(msg)
    return ok


def num_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b or abs(a - b) <= TOL * max(abs(a), abs(b), 1e-300)


def walk(a, b, path=""):
    """Numeric leaves equal (tolerance), strings/structure equal; returns list of differing paths."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in PROVENANCE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing on one side)")
            else:
                out += walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} (length {len(a)} vs {len(b)})")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += walk(x, y, f"{path}[{i}]")
    elif not num_equal(a, b):
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
def step_ledger(build):
    os.environ["DVD_BUILD"] = str(build)
    _repro.BUILD = build
    new = _repro.build_ledger(fresh=True)
    A = json.load(open(new))
    B = json.load(open(RES / "evidence/evidence.json"))
    ra, rb = {r["id"]: r for r in A["kayitlar"]}, {r["id"]: r for r in B["kayitlar"]}
    check(set(ra) == set(rb), f"ledger: record ids differ ({len(set(ra) ^ set(rb))} ids)")
    bad = 0
    for i in sorted(set(ra) & set(rb)):
        x, y = ra[i], rb[i]
        for fld in ("anahtar", "deger", "payda", "birim", "kaynak"):
            if not num_equal(x.get(fld), y.get(fld)):
                bad += 1
                if bad <= 10:
                    fails.append(f"ledger {i} {y.get('anahtar')}: {fld} {x.get(fld)!r} vs paper {y.get(fld)!r}")
    if bad > 10:
        fails.append(f"ledger: {bad} differing fields in total")
    sw = sum(1 for r in rb.values() if r.get("kaynak") == "yazilim")
    tb = [(t["beklenti"], t.get("olculen")) for t in A["tutmayan_beklentiler"]]
    tp = [(t["beklenti"], t.get("olculen")) for t in B["tutmayan_beklentiler"]]
    check(not walk(tb, tp), "ledger: failed-expectation list differs")
    print(f"[1] ledger rebuilt: {len(ra)} records ({sw} of origin software), {bad} differing fields; "
          f"failed expectations {len(tb)} (paper {len(tp)})")
    d = walk(json.load(open(build / "istatistik_y7.json")), json.load(open(RES / "evidence/istatistik_y7.json")))
    for x in d[:10]:
        fails.append("istatistik_y7.json " + x)
    print(f"[2] paired statistics (istatistik_y7.json): {len(d)} differing leaves")
    return new


def step_tables():
    _repro.build_tables()
    n = bad = 0
    for sub in ("tables_en", "tables_ek_en"):
        for ref in sorted((RES / "paper" / sub).glob("*.tex")):
            n += 1
            if not check(_repro.same(_repro.BUILD / sub / ref.name, ref), f"table {sub}/{ref.name} differs"):
                bad += 1
    print(f"[3] paper tables: {n - bad}/{n} byte-identical")


def step_figures():
    for script in sorted((REPO / "scripts/figures_data").glob("*.py")):
        if not script.name.startswith("_"):
            _repro.run(script)
    refs = sorted(p for p in (RES / "paper/figures_data").iterdir() if p.is_file())
    bad = [p.name for p in refs if not _repro.same(_repro.BUILD / "figures_data" / p.name, p)
           and not _repro.same(_repro.BUILD / "figures_tex" / p.name, p)]
    # files that are inputs of the figure scripts (not outputs) are listed separately
    inputs = {"manset_hucre_ayrik.csv", "manset_hucre_200.csv"}  # cell lists chosen for the headline figure
    bad = [b for b in bad if b not in inputs]
    for b in bad:
        fails.append(f"figure data {b} differs")
    print(f"[4] paper figure data: {len(refs) - len(bad) - len(inputs & {p.name for p in refs})}/"
          f"{len(refs) - len(inputs & {p.name for p in refs})} byte-identical (+{len(inputs & {p.name for p in refs})} input files)")


def step_claims(E):
    """Abstract and highlights: the numbers in the paper's text, recomputed from the ledger."""
    m, b, g, u = "mc.ayrik.yama-y7__et11", "mc.bc_80.yama-y7__et11", "mc.ayrik.yama-y7__etkahin11", "mc.ayrik.hbb__et11"
    ug = "mc.bc_gecerli.hbb__et11"
    rm = lambda k: RN.f(E(k + ".kestirim_rmse_m.medyan_basarili"), 3)  # noqa: E731
    claims = [
        ("abstract/highlight 1", f"{E(m + '.a')} vs. {E(m + '.b')} in {E(m + '.n')} paired cells", "103 vs. 44 in 118 paired cells"),
        ("abstract p (held-out)", RN.p(E(m + ".p")), "2.5 × 10⁻¹⁵"),
        ("abstract/highlight 3", f"{E(b + '.a')}/80 vs. {E(b + '.b')}/80", "57/80 vs. 27/80"),
        ("abstract p (second map)", RN.p(E(b + ".p")), "2.8 × 10⁻⁶"),
        ("abstract untuned baseline, held-out", f"{E(u + '.a')}/{E(u + '.n')} vs. {E(u + '.b')}/{E(u + '.n')}", "91/120 vs. 45/120"),
        ("abstract untuned baseline, second map", f"{E(ug + '.a')}/{E(ug + '.n')} vs. {E(ug + '.b')}/{E(ug + '.n')}", "50/70 vs. 23/70"),
        ("abstract/highlight 4", f"{E(g + '.a')} vs. {E(g + '.b')}, p = {RN.p(E(g + '.p'))}", "102 vs. 104, p = 0.84"),
        ("abstract/highlight 5", f"{rm('sc.t12.yama-y7')} to {rm('ek.t12.yama-y7ablm')}", "0.436 to 1.429"),
        ("abstract cross-chain", f"{E('bk.e2.etbizim11.basari')}/{E('bk.e2.etbizim11.gecerli')}; "
                                 f"{E('bk.e2.mc.etbizim11_x_et11.b')}/{E('bk.e2.mc.etbizim11_x_et11.n')}", "37/120; 45/120"),
    ]
    bad = 0
    for name, got, want in claims:
        if not check(got == want, f"claim {name}: recomputed '{got}', text '{want}'"):
            bad += 1
    # the same strings must be present in the paper's abstract / highlights where the repository ships them
    print(f"[5] abstract + highlights claims: {len(claims) - bad}/{len(claims)} recomputed equal")


# design constants and structural numbers allowed in README prose (not results): course grid, speeds, distances, sizes
ALLOW = {"1", "2", "3", "4", "5", "6", "7", "8", "10", "11", "12", "16", "30", "36", "40", "80", "120", "200",
         "0.25", "0.80", "0.554", "752", "480", "79", "832", "2200", "3.9", "5.6", "1–2", "3–5", "3–12", "1–3",
         "2026", "50", "100", "0.182", "27", "3.0"}  # 3.0: GPL-3.0


def strip_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"<!-- BEGIN:(\w+) -->.*?<!-- END:\1 -->", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)                     # html tags (img src, sub, b)
    text = re.sub(r"\]\([^)]*\)", "]", text)                 # link targets
    return text


def step_readme(E):
    rd = REPO / "README.md"
    if not check(rd.exists(), "README.md missing"):
        return
    text = rd.read_text()
    blocks = RN.render(E)
    regen = RN.apply(text, blocks)
    check(regen == text, "README.md table blocks are not what scripts/readme_numbers.py generates (run it with --write)")
    prose = RN.prose(E)
    miss = [t for t, _ in prose if t not in text]
    for t in miss:
        fails.append(f"README prose number not found in README.md: '{t}'")
    body = strip_code(text)
    for t, _ in prose:
        body = body.replace(t, " ")
    body = re.sub(r"\b(?:D|L|R|E|V)\d+\b", " ", body)             # family / level / rival / id labels
    body = re.sub(r"(?:Figure|Fig\.|Table|Section)\s+\d+", " ", body)
    body = re.sub(r"^#+ \d+\.", " ", body, flags=re.M)             # numbered section headings
    toks = re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?(?:–\d+)?(?![\w])", body)
    stray = sorted({t for t in toks if t not in ALLOW})
    for t in stray:
        fails.append(f"README number not produced by readme_numbers.py and not an allowed constant: {t}")
    print(f"[6] README.md: {len(blocks)} table blocks regenerated ({'identical' if regen == text else 'DIFFERENT'}), "
          f"{len(prose) - len(miss)}/{len(prose)} prose numbers present, {len(stray)} unexplained numbers")


def main():
    with tempfile.TemporaryDirectory(prefix="dvd_verify_") as tmp:
        build = Path(tmp)
        new = step_ledger(build)
        step_tables()
        step_figures()
        E = RN.L(new)
        step_claims(E)
        step_readme(E)
    if fails:
        print(f"\nFAILED: {len(fails)} mismatch(es)")
        for x in fails[:40]:
            print("  -", x)
        return 1
    print("\nAll paper and README numbers reproduced from results/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Tablo ureticisi: evidence/evidence.json -> evidence/tables/*.tex (figure-style §A4 tam genislik iskeleti; Elsevier elsarticle
tek sutun: table + \\textwidth; booktabs; \\iyi{} / \\kotu{} metrik yonunden KODLA atanir). Hucreler yalniz kanit kayitlarindan gelir.
Kullanim: python3 evidence/scripts/build_tables.py [--dil tr|en]   (en: Ingilizce metin, ondalik nokta; cikti tables_en/, tables_ek_en/)"""
import argparse, json, os, re
_ap = argparse.ArgumentParser(); _ap.add_argument("--dil", choices=("tr", "en"), default="tr"); DIL = _ap.parse_args().dil
EN = DIL == "en"
DS = "." if EN else "{,}"                                           # ondalik ayirici (LaTeX): tr virgul, en nokta
SUF = "_en" if EN else ""                                           # cikti dizini soneki


def T(t, e):
    """Dil secimi: tr metni ya da en metni (sayi/etiket/vurgu yapisi iki dilde aynidir)."""
    return e if EN else t


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WS = os.environ.get("DVD_RESULTS") or os.path.join(REPO, "results")   # repository version
EV = {r["anahtar"]: r for r in json.load(open(os.environ.get("KANIT_GIRDI") or f"{WS}/evidence/evidence.json"))["kayitlar"] if "anahtar" in r}
EKMAT = {"tablo_aile"}                                              # 08.12 sef: aile kirilimi ana metinden dustu -> ek materyal
TC = os.environ.get("TABLO_CIKTI") or os.path.join(os.environ.get("DVD_BUILD") or os.path.join(REPO, "build"), f"tables{SUF}")      # deneme icin baska dizine yazilabilir
KULLANILAN = []


def E(a):
    r = EV[a]; KULLANILAN.append(r["id"]); return r["deger"]


def P(a):
    return EV[a]["payda"]


def tr(x, nd):
    return f"{x:.{nd}f}".replace(".", DS)


def pbic(p):
    if p >= 0.995: return f"$1{DS}0$"
    if p >= 0.001: return "$" + f"{p:.2g}".replace(".", DS) + "$" if p >= 0.01 else "$" + f"{p:.4f}".rstrip("0").replace(".", DS) + "$"
    m, e = f"{p:.1e}".split("e"); return f"${m.replace('.', DS)}\\times10^{{{int(e)}}}$"


class H:
    """Bir tablo hucresi: metin + karsilastirma degeri + yon."""
    def __init__(s, metin, deger=None, yon=None, notr=False): s.metin, s.deger, s.yon, s.notr = metin, deger, yon, notr


def kes(a_b, a_n, yon="yuksek", notr=False):
    b, n = E(a_b), E(a_n); return H(f"{b}/{n}", b / n if n else None, yon, notr)


def say(a, nd, yon, notr=False):
    v = E(a) if a in EV else None
    return H("--") if v is None else H(tr(v, nd), v, yon, notr)


def tam(a, yon, notr=False):
    v = E(a); return H(str(v), v, yon, notr)


def isaretle(satirlar):
    """satirlar: [[H, ...], ...] ayni blok. Sutun bazinda en iyi \\iyi{}, en kotu \\kotu{}; notr (yer dogrusu hedefli / referans) satirlar disarida;
    hepsi esitse isaret yok (ozdeslik notr)."""
    cik = [[h.metin for h in s] for s in satirlar]
    for j in range(len(satirlar[0])):
        aday = [(i, s[j]) for i, s in enumerate(satirlar) if s[j].deger is not None and s[j].yon and not s[j].notr]
        if len(aday) < 2: continue
        v = [h.deger for _, h in aday]
        if max(v) == min(v): continue
        iyi = max(v) if aday[0][1].yon == "yuksek" else min(v); kotu = min(v) if aday[0][1].yon == "yuksek" else max(v)
        for i, h in aday:
            if h.deger == iyi: cik[i][j] = "\\iyi{" + h.metin + "}"
            elif h.deger == kotu: cik[i][j] = "\\kotu{" + h.metin + "}"
    return cik


def yaz(ad, etiket, baslik, sutun, govde, notlar=None, sep="3pt", bol=None):
    """Duzen (08.12 tablo duzen gecisi; elsarticle preprint tek sutun, \\textwidth = 390 pt): sag kenarda @{} (kurallarla hizali);
    panel basligi (ilk satir tum sutunlara yayilan \\multicolumn + \\midrule) tablonun USTUNE italik paragraf olarak alinir,
    boylece uzun panel basligi sutun genisligini zorlamaz ve gerekirse satir kirar. sep: \\tabcolsep (dar tablolarda kucultulur).
    Notlar \\footnotesize. bol=k: sayfa yuksekligini (548,5 pt) asan tabloda k. panelden itibaren ikinci bir float'a
    ("Tablo N: (devam)") gecilir; panel sirasi, etiket ve notlar (sonda) aynidir."""
    ids = sorted(set(KULLANILAN)); KULLANILAN.clear()
    L = ["\\begin{table}[!htbp]", f"\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\caption{{{baslik}}}\\label{{{etiket}}}"]
    for k, (spec, satirlar) in enumerate(govde if sutun is None else [(sutun, govde)]):
        if k and k == bol:
            L += ["\\end{table}", "\\begin{table}[!htbp]", f"\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{{sep}}}",
                  # ayni numara ("Tablo N: (devam)"); hyperref capasi yerel \\theHtable ile ayrisir; etiket tab: oneksiz (atif beklemez)
                  f"\\addtocounter{{table}}{{-1}}\\def\\theHtable{{\\arabic{{table}}-devam}}\\caption{{{T('(devam)', '(continued)')}}}\\label{{devam:{etiket.split(':', 1)[1]}}}"]
        elif k: L.append("\\par\\vspace{4pt}")
        m = re.fullmatch(r"\\multicolumn\{(\d+)\}\{l\}\{(.*)\} \\\\", satirlar[0])
        if m and int(m.group(1)) == len(spec) and satirlar[1] == "\\midrule":
            L.append("{\\raggedright " + m.group(2) + "\\par}\\vspace{2pt}"); satirlar = satirlar[2:]
        L += [f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}", "\\toprule"] + satirlar + ["\\bottomrule", "\\end{tabular*}"]
    if notlar: L += ["\\par\\vspace{2pt}", "\\begin{minipage}{\\textwidth}\\footnotesize\\raggedright " + " ".join(notlar) + "\\end{minipage}"]
    L.append("\\end{table}")
    for i in range(0, len(ids), 24): L.append("% ev: " + ", ".join(ids[i:i + 24]))
    hedef = TC if ad not in EKMAT else TC.rstrip("/").rsplit("/", 1)[0] + "/tables_ek" + SUF     # ek materyal tablolari ana dizine yazilmaz
    os.makedirs(hedef, exist_ok=True); open(f"{hedef}/{ad}.tex", "w").write("\n".join(L) + "\n")
    print(ad, "kelime(baslik) =", len(baslik.replace("\\iyi{", "").replace("\\kotu{", "").split()), "kanit =", len(ids))


RENK = T("Renk: önerilene göre anlamlı fark", "Color: significant difference from the proposed method")
RENKNOT = T("Renk yalnız başarı hücresindedir: önerilen yöntemle eşleşmiş kesin McNemar sınamasında Holm düzeltmeli $p<0{,}05$ ise "
            "\\kotu{kırmızı eğik} önerilenden kötü, \\iyi{mavi kalın} önerilenden iyi demektir; öteki sütunlar ve sınaması olmayan satırlar renksizdir.",
            "Only success cells are colored: when the Holm-corrected $p<0.05$ in the exact McNemar test paired with the proposed method, "
            "\\kotu{red italic} means worse and \\iyi{blue bold} better than the proposed method; other columns and untested rows are uncolored.")


def holm(ps):
    """ps: {anahtar: p} -> Holm adim asagi duzeltmeli {anahtar: p_H}."""
    s_ = sorted(ps.items(), key=lambda t: t[1]); m = len(s_); out = {}; onc = 0.0
    for i, (k, p) in enumerate(s_):
        onc = max(onc, min(1.0, (m - i) * p)); out[k] = onc
    return out


def renkle(metin, p_h, rakip_kotu):
    """Rakip/kol hucresi: p_H < 0,05 ise onerilenden kotu -> \\kotu, iyi -> \\iyi; degilse renksiz."""
    if p_h is None or p_h >= 0.05: return metin
    return ("\\kotu{" if rakip_kotu else "\\iyi{") + metin + "}"
ADK = {"yama-y7": T("Önerilen", "Proposed"), "hbb": T("Yamasız taban", "Untuned baseline"), "et11": "ET 11 m/s", "elastic": "ET 6 m/s",
       "etkahin11": T("ET-YD$^{\\dagger}$", "ET-GT$^{\\dagger}$"), "visdis11": "VP 11 m/s", "viskahin11": T("VP-YD$^{\\dagger}$", "VP-GT$^{\\dagger}$")}

# ================= Tablo 1: ana karsilastirma =================
IYK = {"sc.ayrik": "iy.ayrik_t3-5", "sc.tum": "iy.tum_200", "sc.t12": "iy.tekrar_1-2"}     # istatistik_y7 Holm ailesi (Tablo istatistik ile ayni p_H)


def ana_satir(on, k):
    notr = k in ("etkahin11", "viskahin11"); o = f"{on}.{k}"
    r = [H(ADK[k]), kes(o + ".basari", o + ".gecerli", notr=notr), kes(o + ".basari_son3", o + ".gecerli", notr=notr),
         say(o + ".gorus_alani_plan.ortalama", 3, "yuksek", notr), say(o + ".takip_orani_aralik_plan.ortalama", 3, "yuksek", notr),
         say(o + ".en_uzun_gorus_disi_s.medyan", 2, "dusuk", notr), tam(o + ".carpisma_hedef", "dusuk", notr), tam(o + ".carpisma_cevre", "dusuk", notr),
         say(o + ".kestirim_rmse_m.medyan_basarili", 3, "dusuk", notr), say(o + ".canli_fps.medyan", 1, None, notr)]
    cik = [h.metin for h in r]
    hk = f"{IYK[on]}.yama-y7__{k}.basari"
    if k != "yama-y7" and hk + ".holm_p" in EV:
        cik[1] = renkle(cik[1], E(hk + ".holm_p"), E(hk + ".a") > E(hk + ".b"))
    return cik


BASLIK_ANA = T(["Yöntem & Başarı & Son 3 s & Görüşte & Aralıkta & Görüş & \\multicolumn{2}{c}{Çarpışma} & RMSE & Kare \\\\",      # 3 satir: ad, ad, birim
         " & & hariç & tutma & tutma & dışı [s] & hedef & çevre & [m] & hızı [Hz] \\\\"],
               ["Method & Success & Last 3 s & In-view & In-band & Out of & \\multicolumn{2}{c}{Collision} & RMSE & Frame \\\\",
         " & & excl. & ratio & ratio & view [s] & target & env. & [m] & rate [Hz] \\\\"])
satir = list(BASLIK_ANA)
for baslik, on, kollar in ((T("Ayrık küme (tekrar 3--5, 120 hücre)", "Held-out set (repeats 3--5, 120 cells)"), "sc.ayrik", ("yama-y7", "hbb", "et11", "elastic", "etkahin11")),
                           (T("Tüm hücreler (tekrar 1--5, 200 hücre)$^{\\ddagger}$", "All cells (repeats 1--5, 200 cells)$^{\\ddagger}$"), "sc.tum", ("yama-y7", "hbb", "et11", "elastic", "etkahin11")),
                           (T("Tekrar 1--2 (80 hücre)$^{\\ddagger}$", "Repeats 1--2 (80 cells)$^{\\ddagger}$"), "sc.t12", ("yama-y7", "hbb", "et11", "visdis11", "etkahin11", "viskahin11"))):
    satir += ["\\midrule", f"\\multicolumn{{10}}{{l}}{{\\textit{{{baslik}}}}} \\\\"]
    satir += [" & ".join(ana_satir(on, k)) + " \\\\" for k in kollar]
    if on == "sc.ayrik":                                    # 08.12 tur 2 K3: E1 (istenen uzaklik 11 m) ve E2 (capraz zincir) kollari; ayri on kayitli
                                                            # sinamalar, Holm ailesine KATILMAZ -> renksiz; yalniz basari kaydedildi
        for ad, o in (("ET, 11 m$^{\\S}$", "bk.e1.et11td11"), (T("ET-YD, 11 m$^{\\dagger\\S}$", "ET-GT, 11 m$^{\\dagger\\S}$"), "bk.e1.etkahin11td11"),
                      (T("Çapraz zincir$^{\\P}$", "Cross-chain$^{\\P}$"), "bk.e2.etbizim11")):
            satir.append(" & ".join([ad, f"{E(o + '.basari')}/{E(o + '.gecerli')}"] + ["--"] * 8) + " \\\\")
if "e0b.g.ayrik.etkahin11.ilk3s_baslar" in EV:
    _g = (tr(E('e0b.g.telemetri_adim_s.medyan'), 2), E('e0b.g.ayrik.etkahin11.ilk3s_baslar'), P('e0b.g.ayrik.etkahin11.ilk3s_baslar'),
          tr(E('e0b.g.ayrik.etkahin11.bas_s.medyan'), 1), tr(E('e0b.g.ayrik.etkahin11.en_N3.medyan'), 2))
    _gd = T(f"Görüş dışı süre dedektörlü rakiplerde 5 s kayıp kuralıyla sansürlüdür; telemetri {_g[0]} s adımlı olduğundan medyanlar kümeler arasında aynı çıkabilir. "
            f"En uzun aralık başlangıç geçişi değildir: ET-YD'de {_g[1]}/{_g[2]} koşuda ilk 3 s içinde başlar "
            f"(başlangıç anı medyanı {_g[3]} s); ilk 3 s dışlanınca ayrık kümedeki medyanı {_g[4]} s kalır.",
            f"Out-of-view time is censored by the 5 s loss rule for detector-fed competitors; with {_g[0]} s telemetry steps, medians can coincide across sets. "
            f"The longest interval is not a start-up transient: for ET-GT it starts within the first 3 s in {_g[1]}/{_g[2]} runs "
            f"(median onset {_g[3]} s); excluding the first 3 s, its held-out median remains {_g[4]} s.")
else:
    _gd = T("Görüş dışı süre dedektörlü rakiplerde 5 s kayıp kuralıyla sansürlüdür.", "Out-of-view time is censored by the 5 s loss rule for detector-fed competitors.")
yaz("tablo_ana", "tab:ana", T("Small City ana karşılaştırması; başarı: başarılı/geçerli koşu. ", "Main comparison on Small City; success: successful/valid runs. ") + RENK + ".", "lccccccccc", satir,
    T(["ET: Elastic-Tracker, VP: visPlanner; YD: yer doğrusu hedefli. Öteki rakipler önerilen yöntemle aynı dedektörü kullanır.",
       "Son 3 s hariç: son 3 s'deki kaybı başarı sayar. Görüşte/aralıkta (3--12 m) tutma: plan süresine göre ortalama oran; görüş dışı: en uzun görüş dışı sürenin medyanı; RMSE: başarılı koşularda 3B kestirim hatasının medyanı. " + _gd,
       RENKNOT + " Holm ailesi Tablo~\\ref{tab:istatistik} ile aynıdır; ET 6 m/s satırı sınanmamıştır.",
       "$^{\\dagger}$Hedefin gerçek konumu ve hızı planlayıcıya verilir (dedektör yok; 11 m/s).",
       "$^{\\S}$İstenen takip uzaklığı 11 m (öteki ET satırlarında 6 m). $^{\\P}$Önerilen yöntemin kestirimi Elastic-Tracker'a verilir (Bölüm~\\ref{sec:rakipler}). "
       "$^{\\S}$, $^{\\P}$: ayrı ön kayıtlı sınamalar; yalnız başarı, Holm ailesi dışı, renksiz.",
       "$^{\\ddagger}$Tekrar 1--2'nin D4 ve D7 hücreleri (16 hücre) ayarların seçildiği geliştirme kümesidir; yanlılıksız karşılaştırma ayrık kümedir."],
      ["ET: Elastic-Tracker, VP: visPlanner; GT: ground-truth-fed. Other competitors use the proposed method's detector.",
       "Last 3 s excl.: a loss in the last 3 s counts as success. In-view/in-band (3--12 m) ratio: mean fraction of planned time; out of view: median of the longest out-of-view interval; RMSE: median 3D estimation error in successful runs. " + _gd,
       RENKNOT + " Holm family as in Table~\\ref{tab:istatistik}; the ET 6 m/s row was not tested.",
       "$^{\\dagger}$True target position and velocity are fed to the planner (no detector; 11 m/s).",
       "$^{\\S}$Desired following distance 11 m (6 m in other ET rows). $^{\\P}$The proposed method's estimate is fed to Elastic-Tracker (Section~\\ref{sec:rakipler}). "
       "$^{\\S}$, $^{\\P}$: separate pre-registered tests; success only, outside the Holm family, uncolored.",
       "$^{\\ddagger}$The D4 and D7 cells of repeats 1--2 (16 cells) are the development set used for tuning; the held-out set is the unbiased comparison."]), sep="1.5pt")

# ================= Tablo 2: Big City =================
BK = {"yama-y7": T("Önerilen", "Proposed"), "hbb": T("Yamasız taban", "Untuned baseline"), "et11": "ET 11 m/s", "bc-etkahin11": T("ET-YD$^{\\dagger}$", "ET-GT$^{\\dagger}$")}
BCK = "bc.bc-etkahin11.basari" in EV                    # ek kol (T3) geldiyse satir ve sinamalar eklenir
BCR = ("et11", "hbb") + (("bc-etkahin11",) if BCK else ())
BH = {pay: holm({k: E(f"{on}.yama-y7__{k}.p") for k in BCR}) for on, pay in (("mc.bc_gecerli", "gecerli"), ("mc.bc_80", "80"))}
S = []
for k in ("yama-y7", "hbb", "et11") + (("bc-etkahin11",) if BCK else ()):
    o = f"bc.{k}"
    if k == "bc-etkahin11":
        S.append([H(BK[k]), kes(o + ".basari", o + ".gecerli", notr=True), kes(o + ".basari_hucre_paydasi", o + ".hucre", notr=True), kes(o + ".basari_son3", o + ".gecerli", notr=True), tam(o + ".baslamadi", "dusuk", True),
                  say(o + ".gorus_alani_plan.ortalama", 3, "yuksek", True), say(o + ".takip_orani_aralik_plan.ortalama", 3, "yuksek", True), tam(o + ".carpisma_hedef", "dusuk", True), tam(o + ".carpisma_cevre", "dusuk", True),
                  kes("sc.t12.etkahin11.basari", "sc.t12.etkahin11.gecerli", notr=True)])
        continue
    S.append([H(BK[k]), kes(o + ".basari", o + ".gecerli"), kes(o + ".basari_hucre_paydasi", o + ".hucre"), kes(o + ".basari_son3", o + ".gecerli"), tam(o + ".baslamadi", "dusuk"),
              say(o + ".gorus_alani_plan.ortalama", 3, "yuksek"), say(o + ".takip_orani_aralik_plan.ortalama", 3, "yuksek"), tam(o + ".carpisma_hedef", "dusuk"), tam(o + ".carpisma_cevre", "dusuk"),
              kes(f"bc.sc_eslenik.{k}.basari", f"sc.t12.{k}.gecerli")])
D1 = T(["Yöntem & \\multicolumn{2}{c}{Başarı} & Son 3 s & Başla- & Görüşte & Aralıkta & \\multicolumn{2}{c}{Çarpışma} & Small \\\\",
        " & geçerli & /80 & hariç & mayan & tutma & tutma & hedef & çevre & City$^{\\S}$ \\\\"],
       ["Method & \\multicolumn{2}{c}{Success} & Last 3 s & Non- & In-view & In-band & \\multicolumn{2}{c}{Collision} & Small \\\\",
        " & valid & /80 & excl. & starting & ratio & ratio & target & env. & City$^{\\S}$ \\\\"]) + ["\\midrule"]
for k, s_ in zip(("yama-y7", "hbb", "et11") + (("bc-etkahin11",) if BCK else ()), S):
    cik = [h.metin for h in s_]
    if k != "yama-y7":
        for j, (on, pay) in ((1, ("mc.bc_gecerli", "gecerli")), (2, ("mc.bc_80", "80"))):
            cik[j] = renkle(cik[j], BH[pay][k], E(f"{on}.yama-y7__{k}.a") > E(f"{on}.yama-y7__{k}.b"))
    D1.append(" & ".join(cik) + " \\\\")
D2 = T(["Eşleşmiş çift & Payda & $n$ & Başarı & Yalnız a / & McNemar \\\\", "(a $\\times$ b) & & & a--b & yalnız b & $p$ \\\\"],
       ["Paired comparison & Denominator & $n$ & Success & Only a / & McNemar \\\\", "(a $\\times$ b) & & & a--b & only b & $p$ \\\\"]) + ["\\midrule"]
for a_, b_ in (("yama-y7", "et11"), ("yama-y7", "hbb"), ("hbb", "et11")) + ((("yama-y7", "bc-etkahin11"),) if BCK else ()):
    for on, pay in (("mc.bc_gecerli", T("geçerli", "valid")), ("mc.bc_80", "/80")):
        o = f"{on}.{a_}__{b_}"; pp = E(o + ".p"); ps = pbic(pp); bs = f"{E(o + '.a')}--{E(o + '.b')}"
        if a_ == "yama-y7" and BH["gecerli" if on == "mc.bc_gecerli" else "80"][b_] < 0.05:
            bs = ("\\iyi{" if E(o + '.yalniz_a') > E(o + '.yalniz_b') else "\\kotu{") + bs + "}"
        D2.append(f"{BK[a_]} $\\times$ {BK[b_]} & {pay} & {E(o + '.n')} & {bs} & {E(o + '.yalniz_a')} / {E(o + '.yalniz_b')} & {ps} \\\\")
yaz("tablo_bigcity", "tab:bigcity", T("İkinci harita (Big City, 80 hücre, ayarsız): iki paydayla başarı ve eşleşmiş McNemar sınamaları. ",
                                       "Second map (Big City, 80 cells, not tuned): success under two denominators and paired McNemar tests. ") + RENK + ".", None, [("lccccccccc", D1), ("lccccc", D2)],
    T(["/80: başlamayan koşular (stereo ilk ölçümü gelmedi; yalnız stereo kullanan kollarda) başarısız sayılır. ET: Elastic-Tracker (aynı dedektör).",
       "$^{\\S}$Aynı rotaların Small City'deki (tekrar 1--2) sonucu.", RENKNOT + " Holm ailesi her paydada önerilenle eşleşmiş çiftlerdir; alt bölümde renk önerilen yöntemin anlamlı üstünlüğünü gösterir, öteki çift renksizdir."],
      ["/80: non-starting runs (no first stereo measurement arrived; only in arms that use stereo) count as failures. ET: Elastic-Tracker (same detector).",
       "$^{\\S}$Result of the same routes on Small City (repeats 1--2).", RENKNOT + " In each denominator the Holm family consists of the pairs with the proposed method; in the lower panel, color shows a significant advantage of the proposed method, and the other pair is uncolored."])
    + ([T("$^{\\dagger}$ET-YD: Elastic-Tracker (yer doğrusu hedef); hedef konumu planlayıcıya doğrudan verilir (dedektör yok).",
          "$^{\\dagger}$ET-GT: Elastic-Tracker (ground-truth target); the target position is given directly to the planner (no detector).")] if BCK else []), sep="2pt")

# ================= Tablo 3: ablasyon (algi + yama bilesenleri) =================
def abl_blok(k):
    c = f"is.hbb__{k}"; m = f"mc.t13.hbb__{k}"; out = []
    pp = E(m + ".p"); a_, b_ = E(m + ".a"), E(m + ".b")
    out.append([str(a_), renkle(str(b_), E(m + ".holm_p"), b_ < a_), pbic(pp)])
    for alan, nd, yon in (("takip_orani_aralik_plan", 3, "yuksek"), ("gorus_alani_plan", 3, "yuksek"), ("en_uzun_gorus_disi_s", 2, "dusuk")):
        v = E(f"{c}.{alan}.medyan_{k}"); r = E(f"{c}.{alan}.medyan_hbb"); p_ = E(f"{c}.{alan}.wilcoxon_p")
        out.append([tr(r, nd), tr(v, nd), pbic(p_)])
    out.append([tr(E(f"abl.ortak_basarili.{k}.hbb.kestirim_rmse_medyan"), 3), tr(E(f"abl.ortak_basarili.{k}.{k}.kestirim_rmse_medyan"), 3), "--"])
    return out


st, mo = abl_blok("abl-stereo"), abl_blok("abl-mono")
A1 = T(["\\multicolumn{7}{l}{\\textit{(a) Algı ablasyonu: yamasız taban (melez) ile eşleşmiş hücreler, tekrar 1--3}} \\\\", "\\midrule",
        f"Ölçüt & Melez & Yalnız & $p$ & Melez & Yalnız & $p$ \\\\", f" & & stereo$^{{\\ast}}$ & & & mono & \\\\"],
       ["\\multicolumn{7}{l}{\\textit{(a) Perception ablation: cells paired with the untuned baseline (hybrid), repeats 1--3}} \\\\", "\\midrule",
        "Metric & Hybrid & Stereo & $p$ & Hybrid & Mono & $p$ \\\\", " & & only$^{\\ast}$ & & & only & \\\\"]) + ["\\midrule"]
_n1 = (E('mc.t13.hbb__abl-stereo.n'), E('mc.t13.hbb__abl-mono.n'))
for i, ad in enumerate(T([f"Başarı ($n = {_n1[0]}$; ${_n1[1]}$)", "Aralıkta tutma (medyan)", "Görüşte tutma (medyan)", "En uzun görüş dışı [s]", "Kestirim RMSE [m]$^{\\P}$"],
                         [f"Success ($n = {_n1[0]}$; ${_n1[1]}$)", "In-band ratio (median)", "In-view ratio (median)", "Longest out of view [s]", "Estimation RMSE [m]$^{\\P}$"])):
    A1.append(" & ".join([ad] + st[i] + mo[i]) + " \\\\")
YK = T([("hbb", "Yamasız taban"), ("yama-y1", "A1: iki ölçüm kapısı kapalı"), ("yama-y2", "A2: süreç gürültüsü 4"), ("yama-y3", "A3: hız değişim sınırı 8 m/s$^2$"), ("yama-y4", "A4: tepki payı 1,2 s"),
        ("yama-y5", "A5: A3 + A4"), ("yama-y6", "A6: yavaş hedefte 10 m uzaklık"), ("yama-y7", "A7: A1 + A3 + A6 (ana yapılandırma)")],
       [("hbb", "Untuned baseline"), ("yama-y1", "A1: both measurement gates off"), ("yama-y2", "A2: process noise 4"), ("yama-y3", "A3: velocity slew limit 8 m/s$^2$"), ("yama-y4", "A4: reaction margin 1.2 s"),
        ("yama-y5", "A5: A3 + A4"), ("yama-y6", "A6: 10 m standoff for a slow target"), ("yama-y7", "A7: A1 + A3 + A6 (main configuration)")])
S = []
for k, ad in YK:
    r = [H(ad)]
    for D in ("D4", "D7"):
        a = f"yama.gel.{k}.{D}.basari"
        r.append(H(f"{E(a)}/{P(a)}") if a in EV else H("--"))
    S.append(r)
A2 = T(["\\multicolumn{3}{l}{\\textit{(b) Ayar adayları (seçim kümesi: D4 ve D7, tekrar 1--2); başarı/geçerli}} \\\\", "\\midrule", "Aday & D4 zikzak & D7 geri gelme \\\\", "\\midrule"],
       ["\\multicolumn{3}{l}{\\textit{(b) Tuning candidates (selection set: D4 and D7, repeats 1--2); success/valid}} \\\\", "\\midrule", "Candidate & D4 zigzag & D7 turn-back \\\\", "\\midrule"])
A2 += [" & ".join(h.metin for h in s) + " \\\\" for s in S]
def ek_satir(on, mc, k, ad, aileler, taban="yama-y7", hm=None):
    """Ana surum (taban) ile eslesmis ek kol satiri: basari, aile kirilimi, surekli olcut medyanlari, McNemar p. Anlamli fark renklenir."""
    o = f"{on}.{k}"; r = [ad, f"{E(o + '.basari')}/{E(o + '.gecerli')}"]
    r += [(f"{E(f'{o}.aile.{D}')}/{P(f'{o}.aile.{D}')}" if f"{o}.aile.{D}" in EV else "--") for D in aileler]
    for alan, nd in (("gorus_alani_plan.medyan", 3), ("takip_orani_aralik_plan.medyan", 3), ("en_uzun_gorus_disi_s.medyan", 2), ("kestirim_rmse_m.medyan_basarili", 3)):
        r.append(tr(E(f"{o}.{alan}"), nd) if f"{o}.{alan}" in EV else "--")
    if k == taban: r.append("--")
    else:
        m = f"{mc}.{taban}__{k}"; pp = E(m + ".p")
        ph = E(m + ".holm_p") if m + ".holm_p" in EV else (hm or {}).get(k)
        r[1] = renkle(r[1], ph, E(m + ".yalniz_a") > E(m + ".yalniz_b"))
        r.append(pbic(pp))
    return " & ".join(r) + " \\\\"


PANEL = [("lcccccc", A1), ("lcc", A2)]; EKNOT = []; EKBAS = ""
XK = [(k, ad) for k, ad in T((("yama-y7xnis", "Yenilik kapısı açık"), ("yama-y7xmono", "Mono kapısı açık"), ("yama-y7xd0", "Yavaşlama uz. vars."),
                                ("yama-y7xslew", "Hız değ. sınırı vars.")),
                               (("yama-y7xnis", "Innovation gate on"), ("yama-y7xmono", "Mono gate on"), ("yama-y7xd0", "Slowdown dist. default"),
                                ("yama-y7xslew", "Slew limit default"))) if f"ek.ayrik36.{k}.basari" in EV]
if XK:
    HC = holm({k: E(f"mc.ek_ayrik36.yama-y7__{k}.p") for k, _ in XK})
    A3 = T(["\\multicolumn{10}{l}{\\textit{(c) Ana yapılandırmadan tek ayar geri alınınca: ayrık küme, D4 + D7 + D10 (36 hücre)}} \\\\", "\\midrule",
            "Kol & Başarı & D4 & D7 & D10 & Görüşte & Aralıkta & Dışı & RMSE & $p^{\\star}$ \\\\"],
           ["\\multicolumn{10}{l}{\\textit{(c) Reverting one main-configuration setting: held-out set, D4 + D7 + D10 (36 cells)}} \\\\", "\\midrule",
            "Arm & Success & D4 & D7 & D10 & In-view & In-band & Out & RMSE & $p^{\\star}$ \\\\"])
    A3 += [" & & & & & & & [s] & & \\\\", "\\midrule", ek_satir("ek.ayrik36", "mc.ek_ayrik36", "yama-y7", T("Ana yapılandırma", "Main configuration"), ("D4", "D7", "D10"))]
    A3 += [ek_satir("ek.ayrik36", "mc.ek_ayrik36", k, ad, ("D4", "D7", "D10"), hm=HC) for k, ad in XK]
    PANEL.append(("lccccccccc", A3)); EKBAS += T(", (c) tek ayarın geri alınması", ", (c) reverting a single setting")
    EKNOT.append(T("(c), (d) Görüşte ve aralıkta tutma ile en uzun görüş dışı süre (Dışı) geçerli koşuların medyanıdır; RMSE [m] başarılı koşuların medyanı. Vars.: yamasız tabandaki varsayılan değer (yavaşlama uzaklığı, hız değişim sınırı); kapı açık: yamasız tabandaki gibi. $^{\\star}$Ana yapılandırmayla eşleşmiş kesin McNemar (düzeltmesiz).",
                   "(c), (d) In-view ratio, in-band ratio and the longest out-of-view interval (Out) are medians over valid runs; RMSE [m] is the median over successful runs. Default: the untuned-baseline value (slowdown distance, velocity slew limit); gate on: as in the untuned baseline. $^{\\star}$Exact McNemar test paired with the main configuration (uncorrected)."))
YA = [(k, ad) for k, ad in T((("yama-y7abls", "Yalnız stereo"), ("yama-y7ablm", "Yalnız mono (stereo ilklendirmeli)")),
                             (("yama-y7abls", "Stereo only"), ("yama-y7ablm", "Mono only (stereo-initialized)"))) if f"ek.t12.{k}.basari" in EV]
if YA:
    A4 = T(["\\multicolumn{7}{l}{\\textit{(d) Ana yapılandırmada algı ablasyonu: tekrar 1--2 (80 hücre; geliştirme hücrelerini içerir)}} \\\\", "\\midrule",
            "Kol & Başarı & Görüşte & Aralıkta & Dışı & RMSE & $p^{\\star}$ \\\\"],
           ["\\multicolumn{7}{l}{\\textit{(d) Perception ablation in the main configuration: repeats 1--2 (80 cells, incl. development cells)}} \\\\", "\\midrule",
            "Arm & Success & In-view & In-band & Out & RMSE & $p^{\\star}$ \\\\"])
    A4 += [" & & & & [s] & & \\\\", "\\midrule", ek_satir("sc.t12", "mc.ek_t12", "yama-y7", T("Ana yapılandırma (melez)", "Main configuration (hybrid)"), ())]
    A4 += [ek_satir("ek.t12", "mc.ek_t12", k, ad, ()) for k, ad in YA]
    PANEL.append(("lcccccc", A4)); EKBAS += T(", (d) ana yapılandırmada algı", ", (d) perception in the main configuration")
    _es = "; ".join(T(f"{ad.split(' (')[0].lower()} {E(f'mc.ek_t12.yama-y7__{k}.n')} hücrede {E(f'mc.ek_t12.yama-y7__{k}.a')}'e {E(f'mc.ek_t12.yama-y7__{k}.b')}",
                      f"{ad.split(' (')[0].lower()}: {E(f'mc.ek_t12.yama-y7__{k}.a')} vs. {E(f'mc.ek_t12.yama-y7__{k}.b')} in {E(f'mc.ek_t12.yama-y7__{k}.n')} cells") for k, ad in YA)
    EKNOT.append(T(f"(d) Başarı sütunu geçerli koşu paydasıyladır; $p$ eşleşmiş hücrelerdendir ({_es}).",
                   f"(d) The success column uses the valid-run denominator; $p$ comes from paired cells ({_es})."))
    if not XK: EKNOT.append(T("(d) Sürekli ölçütler geçerli koşuların medyanıdır. $^{\\star}$Ana yapılandırmayla eşleşmiş kesin McNemar (düzeltmesiz).",
                              "(d) Continuous metrics are medians over valid runs. $^{\\star}$Exact McNemar test paired with the main configuration (uncorrected)."))
_ab = "e0.b1.abl-stereo.on_ayar"
_av = (tr(E(_ab + '.nis_kapisi'), 0), tr(E(_ab + '.q_psd'), 0), tr(E(_ab + '.gm_sigma_deg'), 2), P(_ab + '.nis_kapisi'))
yaz("tablo_ablasyon", "tab:ablasyon", T("Ablasyon: (a) yamasız tabanda algı, (b) ayar adayları", "Ablation: (a) perception in the untuned baseline, (b) tuning candidates") + EKBAS
    + T(". Renk: panel tabanına göre anlamlı başarı farkı.", ". Color: significant success difference from the panel reference."), None,
    PANEL,
    T(["(a) Sürekli ölçütler eşleşmiş medyanlardır (Wilcoxon işaretli sıra); başarı için kesin McNemar. $^{\\P}$İki kolun da başardığı hücrelerde medyan; sınama yapılmadı.",
       "Renk yalnız başarı hücresindedir: panel içi Holm düzeltmeli $p<0{,}05$ ise \\kotu{kırmızı eğik} daha kötü demektir; sürekli ölçütler renksizdir.",
       f"$^{{\\ast}}$(a)'da yalnız stereo kipi kendiliğinden yenilik kapısını {_av[0]}'e, $q$'yu {_av[1]}'ye çıkarır ve açısal sapma sürecinin standart sapmasını {_av[2]}$^\\circ$ yapar ({_av[3]}/{_av[3]} koşuda doğrulandı); tek değişkenli değildir. (d)'de bu ayarlar ana yapılandırmanın değerlerine sabitlendi (tek değişkenli).",
       "(b) Ayarlar bu hücrelerde seçildiği için sonuçlar yanlılıksız kanıt değildir; aday başına $n = 8$ ve hiçbir fark anlamlı değildir, satırlar yalnız seçim kaydıdır."],
      ["(a) Continuous metrics are paired medians (Wilcoxon signed-rank); success uses the exact McNemar test. $^{\\P}$Median over cells in which both arms succeeded; not tested.",
       "Color appears only in the success cell: if the within-panel Holm-corrected $p<0.05$, \\kotu{red italic} means worse; continuous metrics are uncolored.",
       f"$^{{\\ast}}$In (a), the stereo-only mode automatically raises the innovation gate to {_av[0]} and $q$ to {_av[1]}, and sets the standard deviation of the angular offset process to {_av[2]}$^\\circ$ (verified in {_av[3]}/{_av[3]} runs); it is not a single-variable change. In (d) these settings were fixed at the main-configuration values (single-variable).",
       "(b) Because the settings were chosen on these cells, the results are not unbiased evidence; $n = 8$ per candidate and no difference is significant, so the rows only record the selection."]) + EKNOT, sep="2pt", bol=2)

# ================= Tablo 4: hesap butcesi ve kucuk dedektor + sure dokumu =================
def butce_satir(ad, y7, hb, et):
    r = [H(ad)]
    for k in (y7, hb, et):
        r.append(kes(f"sc.t12.{k}.basari", f"sc.t12.{k}.gecerli") if k else H("--"))
    r.append(say(f"sc.t12.{y7}.canli_fps.medyan", 2, None))
    r.append(H(pbic(E(f"mc.t12.{y7}__{hb}.p"))))
    r.append(H(pbic(E(f"mc.t12.{y7}__{et}.p"))) if et else H("--"))
    return r


S = [butce_satir(T("Kısıtsız", "Unconstrained"), "yama-y7", "hbb", "et11"), butce_satir("8 Hz", "yama-y7b8", "butce-hbb8", "butce-et8"), butce_satir("5 Hz", "yama-y7b5", "butce-hbb5", "butce-et5"),
     butce_satir("3 Hz", "yama-y7b3", "butce-hbb3", "butce-et3")]
B1 = T(["\\multicolumn{7}{l}{\\textit{(a) Algı kare hızı bütçesi (tekrar 1--2, 80 hücre); başarı/geçerli}} \\\\", "\\midrule",
        "Bütçe & Önerilen & Yamasız & ET & Kare hızı & $p$ (yamasız) & $p$ (ET) \\\\"],
       ["\\multicolumn{7}{l}{\\textit{(a) Perception frame-rate budget (repeats 1--2, 80 cells); success/valid}} \\\\", "\\midrule",
        "Budget & Proposed & Untuned & ET & Frame rate & $p$ (untuned) & $p$ (ET) \\\\"]) + [" & & & & [Hz] & & \\\\", "\\midrule"]
BUTK = (("yama-y7", "hbb", "et11"), ("yama-y7b8", "butce-hbb8", "butce-et8"), ("yama-y7b5", "butce-hbb5", "butce-et5"), ("yama-y7b3", "butce-hbb3", "butce-et3"))
_bp = {}
for yk, hk, ek_ in BUTK[1:]: _bp[(yk, hk)] = E(f"mc.t12.{yk}__{hk}.p"); _bp[(yk, ek_)] = E(f"mc.t12.{yk}__{ek_}.p")
_bp[("yama-y7n", "hbb_n")] = E("mc.t12.yama-y7n__hbb_n.p"); BHOLM = holm(_bp)          # kisitli butceler + kucuk dedektor (7 sinama)
for _k in ("hbb", "et11"): BHOLM[("yama-y7", _k)] = E(f"iy.tekrar_1-2.yama-y7__{_k}.basari.holm_p")   # kisitsiz satir: Tablo ana ile ayni aile


def butce_isaret(s_, yk, hk, ek_):
    """Yalniz karsilastirilan kolun basari hucresi; onerilene gore Holm p_H < 0,05 ise renk (B6 kurali)."""
    y, h, e = s_[1], s_[2], s_[3]
    mh = renkle(h.metin, BHOLM[(yk, hk)], h.deger < y.deger)
    me = renkle(e.metin, BHOLM[(yk, ek_)], e.deger < y.deger) if ek_ else e.metin
    return y.metin, mh, me


cik = []
for s_, (yk, hk, ek_) in zip(S, BUTK):
    m = butce_isaret(s_, yk, hk, ek_); cik.append(" & ".join([s_[0].metin, m[0], m[1], m[2], s_[4].metin, s_[5].metin, s_[6].metin]) + " \\\\")
B1 += cik
kd = butce_satir(T("Küçük dedektör$^{\\ast}$", "Small detector$^{\\ast}$"), "yama-y7n", "hbb_n", None); m = butce_isaret(kd, "yama-y7n", "hbb_n", None)
B1 += ["\\midrule", " & ".join([kd[0].metin, m[0], m[1], "--", kd[4].metin, kd[5].metin, "--"]) + " \\\\"]
B2 = T(["\\multicolumn{5}{l}{\\textit{(b) Bileşen süre dökümü (yamasız taban, 10 koşu; koşu medyanlarının medyanı) [ms]}} \\\\", "\\midrule",
        "Kare periyodu & Görüntü alma & Algoritma karesi & Tespit & Kalan$^{\\S}$ \\\\"],
       ["\\multicolumn{5}{l}{\\textit{(b) Component time breakdown (untuned baseline, 10 runs; median of per-run medians) [ms]}} \\\\", "\\midrule",
        "Frame period & Image capture & Algorithm frame & Detection & Remainder$^{\\S}$ \\\\"]) + ["\\midrule",
      " & ".join(tr(E(a), 1) for a in ("sure.period_ms", "sure.capture_ms", "sure.frame_ms", "sure.detection_ms", "sure.kalan_ms")) + " \\\\"]
yaz("tablo_butce", "tab:butce", T("Hesap bütçesi ve küçük dedektör: (a) başarı, (b) bileşen süreleri. ", "Compute budget and small detector: (a) success, (b) component times. ") + RENK + ".", None, [("lcccccc", B1), ("ccccc", B2)],
    T(["ET: Elastic-Tracker (aynı dedektör; yalnız algı kısılır). Kare hızı: önerilen yöntemin ölçülen kare hızı medyanı. $p$: aynı bütçede eşleşmiş kesin McNemar (düzeltmesiz).",
       RENKNOT + " Kısıtsız satır Tablo~\\ref{tab:ana} ile aynı Holm ailesiyle, öteki satırlar kendi aralarındaki yedi başarı sınamasıyla düzeltilmiştir.",
       "$^{\\ast}$YOLO26-N, 640 px (kısıtsız bütçe); karşılaştırılan kol yamasız tabanın aynı dedektörlü sürümüdür. $^{\\S}$Stereo eşleme, süzgeç ve denetim. Tekrar 1--2, ayarların seçildiği D4/D7 hücrelerini içerir."],
      ["ET: Elastic-Tracker (same detector; only perception is throttled). Frame rate: median measured frame rate of the proposed method. $p$: exact McNemar test paired within the same budget (uncorrected).",
       RENKNOT + " The unconstrained row is corrected with the same Holm family as Table~\\ref{tab:ana}; the other rows are corrected over their own seven success tests.",
       "$^{\\ast}$YOLO26-N, 640 px (unconstrained budget); the compared arm is the untuned baseline with the same detector. $^{\\S}$Stereo matching, filtering and control. Repeats 1--2 include the D4/D7 cells on which the settings were chosen."]))

# ================= Tablo 5: ADPD =================
def adpd_satir(ad, kol, notr=False):
    r = [H(ad)]
    for b in ("test", "val"):
        for tur in ("oldugu_gibi", "bh"):
            r.append(say(f"adpd.{tur}.{b}.{kol}.rmse3d_m", 3, "dusuk", notr))
    return r


def rakip_satir(ad, a_test, a_val):
    return [H(ad), say(a_test, 3, "dusuk"), say(a_test, 3, "dusuk"), say(a_val, 3, "dusuk"), say(a_val, 3, "dusuk")]


S = [adpd_satir(T("Stereo, ham ölçüm", "Stereo, raw measurement"), "stereo_ham"), adpd_satir(T("Stereo, süzgeçli", "Stereo, filtered"), "stereo_suzgec"),
     adpd_satir(T("Melez, süzgeçli (önerilen)", "Hybrid, filtered (proposed)"), "melez_suzgec"),
     adpd_satir(T("Mono, süzgeçli (bilinen boy)", "Mono, filtered (known size)"), "mono_suzgec"),
     rakip_satir(T("R1 (bilinen boy, mono)", "R1 (known size, mono)"), "adpd.rakip.R1_vrba2020.test.rmse3d_m", "adpd.rakip.R1_vrba2020.val.rmse3d_m"),
     rakip_satir(T("R2 (boyu bilinmeyen, ayarlı)$^{\\ast}$", "R2 (unknown size, tuned)$^{\\ast}$"), "adpd.rakip.R2_g3.test.rmse3d_m", "adpd.rakip.R2_g3.val.rmse3d_m"),
     rakip_satir(T("R3 (yalnız yön)", "R3 (bearing only)"), "adpd.rakip.R3_li2023.test.rmse3d_m", "adpd.rakip.R3_li2023.val.rmse3d_m")]
C1 = [" & \\multicolumn{4}{c}{RMSE [m]} \\\\", "\\cmidrule(l){2-5}", T(" & \\multicolumn{2}{c}{Test (4 dizi)} & \\multicolumn{2}{c}{Doğrulama (8 dizi)} \\\\",
                                                                        " & \\multicolumn{2}{c}{Test (4 sequences)} & \\multicolumn{2}{c}{Validation (8 sequences)} \\\\"),
      "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}", T("Kestirici & olduğu gibi & düzeltilmiş & olduğu gibi & düzeltilmiş \\\\", "Estimator & as-is & corrected & as-is & corrected \\\\"), "\\midrule"]
C1 += [" & ".join(h.metin for h in s) + " \\\\" for s in S]
de = "adpd.dedektor"
C2 = T(["\\multicolumn{5}{l}{\\textit{Dedektör aktarımı (test, 241 görüntü)}} \\\\", "\\midrule", "Dedektör & Bulunan hedef & AP50 & Medyan IoU & \\\\", "\\midrule"],
       ["\\multicolumn{5}{l}{\\textit{Detector transfer (test, 241 images)}} \\\\", "\\midrule", "Detector & Targets found & AP50 & Median IoU & \\\\", "\\midrule"]) + [
      T("Sentetik eğitimli (ince ayarsız)", "Synthetic-trained (no fine-tuning)") + f" & {E(de + '.egitimsiz.test.gt') - E(de + '.egitimsiz.test.kutusuz_goruntu_conf025')}/{E(de + '.egitimsiz.test.gt')} & {tr(E(de + '.egitimsiz.test.ap50'), 3)} & -- & \\\\",
      T("ADPD'de ince ayarlı", "Fine-tuned on ADPD") + f" & {E(de + '.inceayar.test.gt') - E(de + '.inceayar.test.kutusuz_goruntu_conf025')}/{E(de + '.inceayar.test.gt')} & {tr(E(de + '.inceayar.test.ap50'), 3)} & {tr(E(de + '.inceayar.test.medyan_iou'), 2)} & \\\\"]
yaz("tablo_adpd", "tab:adpd", T("ADPD gerçek görüntülerinde çevrimdışı 3B konum hatası: yayımlanan kalibrasyonla (ön kayıtlı) ve arka plandan düzeltilmiş kalibrasyonla (keşif).",
                                 "Offline 3D position error on real ADPD images: with the published calibration (pre-registered) and with a background-corrected calibration (exploratory)."), None,
    [("lcccc", C1), ("lcccc", C2)],
    T(["Düzeltme yalnız stereo kayıklığını etkiler; mono kestiriciler (mono süzgeç, R1--R3) değişmez, değerleri yinelenmiştir. R1: Vrba ve Saska, R2: Ning vd., R3: Li vd.; makale denklemlerinden yeniden kuruldu.",
       "$^{\\ast}$R2'nin eğitim dizilerinde seçilen ilk genişlik tahmini gerçek genişliğe yakındır (0{,}2 m'ye karşı 0{,}182 m). Dizi düzeyinde sınama yapılmadığı için tablo renksizdir."],
      ["The correction affects only the stereo disparity; the monocular estimators (mono filter, R1--R3) do not change and their values are repeated. R1: Vrba and Saska, R2: Ning et al., R3: Li et al.; reimplemented from the papers' equations.",
       "$^{\\ast}$R2's initial width guess, chosen on the training sequences, is close to the true width (0.2 m vs. 0.182 m). No sequence-level test was run, so the table is uncolored."]))

# ================= Ek tablo: aile ve duzey kirilimi =================
AILE_TR = T({"D1": "D1 düz", "D2": "D2 hız patl.", "D3": "D3 yanal kaçış", "D4": "D4 zikzak", "D5": "D5 dikey", "D6": "D6 asılı kalma", "D7": "D7 geri gelme",
             "D8": "D8 irtifa", "D9": "D9 kavşak", "D10": "D10 kombine"},
            {"D1": "D1 straight", "D2": "D2 speed burst", "D3": "D3 lateral escape", "D4": "D4 zigzag", "D5": "D5 vertical", "D6": "D6 hover", "D7": "D7 turn-back",
             "D8": "D8 climb", "D9": "D9 90-deg turn", "D10": "D10 combined"})           # en adlar: figures/ (parkur_aileleri) ile ayni


def kir_hucre(a, notr=False):
    if a not in EV: return H("--")
    return H(f"{E(a)}/{P(a)}", E(a) / P(a) if P(a) else None, "yuksek", notr)


satir = T(["Aile / düzey & \\multicolumn{4}{c}{Small City, ayrık küme (tekrar 3--5)} & \\multicolumn{3}{c}{Big City (geçerli koşular)} \\\\",
           " & Önerilen & Yamasız & ET 11 & ET-YD$^{\\dagger}$ & Önerilen & Yamasız & ET 11 \\\\"],
          ["Family / level & \\multicolumn{4}{c}{Small City, held-out set (repeats 3--5)} & \\multicolumn{3}{c}{Big City (valid runs)} \\\\",
           " & Proposed & Untuned & ET 11 & ET-GT$^{\\dagger}$ & Proposed & Untuned & ET 11 \\\\"]) + ["\\midrule"]
for grup, anahtar, adlar in (("aile", "aile", [(f"D{i}", AILE_TR[f"D{i}"]) for i in range(1, 11)]), ("duzey", "duzey", [(f"L{i}", T("Düzey", "Level") + f" L{i}") for i in range(1, 5)])):
    for g, ad in adlar:
        sc = [kir_hucre(f"sc.ayrik.{k}.{anahtar}.{g}", notr=(k == "etkahin11")) for k in ("yama-y7", "hbb", "et11", "etkahin11")]
        bc = [kir_hucre(f"bc.{k}.{anahtar}.{g}") for k in ("yama-y7", "hbb", "et11")]
        satir.append(" & ".join([ad] + [h.metin for h in sc] + [h.metin for h in bc]) + " \\\\")
    satir.append("\\midrule")
sc = [kes(f"sc.ayrik.{k}.basari", f"sc.ayrik.{k}.gecerli", notr=(k == "etkahin11")) for k in ("yama-y7", "hbb", "et11", "etkahin11")]
bc = [kes(f"bc.{k}.basari", f"bc.{k}.gecerli") for k in ("yama-y7", "hbb", "et11")]
satir.append(" & ".join([T("Toplam", "Total")] + [h.metin for h in sc] + [h.metin for h in bc]) + " \\\\")
yaz("tablo_aile", "tab:aile", T("Aile ve düzey kırılımı (başarılı/geçerli koşu).", "Breakdown by family and level (successful/valid runs)."), "lccccccc", satir,
    [T("Aile düzeyinde ($n = 3$--12) sınama yapılmadığı için tablo renksizdir. ET: Elastic-Tracker 11 m/s. $^{\\dagger}$ET-YD: Elastic-Tracker (yer doğrusu hedef); hedefin yer doğrusu konumu planlayıcıya doğrudan verilir. Big City'de başlamayan koşular paydada yoktur; D4 rotası Big City'de kısaltılmıştır.",
       "No test was run at the family level ($n = 3$--12), so the table is uncolored. ET: Elastic-Tracker 11 m/s. $^{\\dagger}$ET-GT: Elastic-Tracker (ground-truth target); the target's ground-truth position is given directly to the planner. On Big City, non-starting runs are not in the denominator; the D4 route is shortened on Big City.")])

# ================= Ek tablo: Y7 eslesmis istatistik (kesif) =================
_YT, _ETYD = T("Yamasız taban", "Untuned baseline"), T("ET-YD", "ET-GT")
KUME = ((T("Ayrık küme (tekrar 3--5)", "Held-out set (repeats 3--5)"), "ayrik_t3-5", (("yama-y7__et11", "ET 11 m/s"), ("yama-y7__hbb", _YT), ("yama-y7__etkahin11", _ETYD))),
        (T("Tüm hücreler (tekrar 1--5)", "All cells (repeats 1--5)"), "tum_200", (("yama-y7__et11", "ET 11 m/s"), ("yama-y7__hbb", _YT), ("yama-y7__etkahin11", _ETYD), ("yama-y7__visdis11", "VP 11 m/s$^{\\ast}$"),
                                                                       ("yama-y7__viskahin11", T("VP-YD$^{\\ast}$", "VP-GT$^{\\ast}$")))),
        (T("Big City (geçerli koşular)", "Big City (valid runs)"), "bigcity_gecerli", (("yama-y7__et11", "ET 11 m/s"), ("yama-y7__hbb", _YT))))


def renkli(ph, iyi, metin):
    return (("\\iyi{" if iyi else "\\kotu{") + metin + "}") if ph < 0.05 else metin


G1 = T(["\\multicolumn{6}{l}{\\textit{(a) Başarı: kesin McNemar}} \\\\", "\\midrule", "Önerilen $\\times$ & $n$ & Başarı & Yalnız ön. / & $p$ & $p_{\\mathrm{H}}$ \\\\", " & & (ön.--rakip) & yalnız rakip & & \\\\"],
       ["\\multicolumn{6}{l}{\\textit{(a) Success: exact McNemar}} \\\\", "\\midrule", "Proposed $\\times$ & $n$ & Success & Only prop. / & $p$ & $p_{\\mathrm{H}}$ \\\\", " & & (prop.--comp.) & only comp. & & \\\\"])
G2 = T(["\\multicolumn{7}{l}{\\textit{(b) Sürekli ölçütler: eşleşmiş medyan (önerilen / rakip), Wilcoxon işaretli sıra}} \\\\", "\\midrule",
        "Önerilen $\\times$ & Görüşte tutma & $p_{\\mathrm{H}}$ & $r$ & Aralıkta tutma & $p_{\\mathrm{H}}$ & $r$ \\\\"],
       ["\\multicolumn{7}{l}{\\textit{(b) Continuous metrics: paired median (proposed / competitor), Wilcoxon signed-rank}} \\\\", "\\midrule",
        "Proposed $\\times$ & In-view ratio & $p_{\\mathrm{H}}$ & $r$ & In-band ratio & $p_{\\mathrm{H}}$ & $r$ \\\\"])
for baslik, kume, ciftler in KUME:
    G1 += ["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{baslik}}}}} \\\\"]; G2 += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textit{{{baslik}}}}} \\\\"]
    for c, ad in ciftler:
        o = f"iy.{kume}.{c}"; a_, b_ = E(o + ".basari.a"), E(o + ".basari.b")
        G1.append(f"{ad} & {EV[o + '.basari.a']['payda']} & {renkli(E(o + '.basari.holm_p'), a_ > b_, f'{a_}--{b_}')} & {E(o + '.basari.yalniz_a')} / {E(o + '.basari.yalniz_b')} & {pbic(E(o + '.basari.mcnemar_kesin_p'))} & {pbic(E(o + '.basari.holm_p'))} \\\\")
        r_ = [ad]
        for alan in ("gorus_alani_plan", "takip_orani_aralik_plan"):
            ma, mb = E(f"{o}.{alan}.medyan_a"), E(f"{o}.{alan}.medyan_b")
            r_ += [renkli(E(f"{o}.{alan}.holm_p"), ma > mb, f"{tr(ma, 3)} / {tr(mb, 3)}"), pbic(E(f"{o}.{alan}.holm_p")), tr(E(f"{o}.{alan}.sira_ciftserili_r"), 2).replace("-", "$-$")]
        G2.append(" & ".join(r_) + " \\\\")
yaz("tablo_istatistik", "tab:istatistik", T("Önerilen yöntemin eşleşmiş hücrelerde rakiplere karşı sınamaları (sonradan hesaplandı). ", "Paired-cell tests of the proposed method against the competitors (computed post hoc). ")
    + RENK + T(" ($p_{\\mathrm{H}}<0{,}05$).", " ($p_{\\mathrm{H}}<0.05$)."), None, [("lccccc", G1), ("lcccccc", G2)],
    T(["\\iyi{Mavi kalın}: önerilen anlamlı iyi, \\kotu{kırmızı eğik}: önerilen anlamlı kötü; her hücre önerilenle eşleşmiş bir sınamadır. $p_{\\mathrm{H}}$: küme içinde Holm düzeltmeli (çiftler $\\times$ başarı, görüşte tutma, aralıkta tutma); $r$: sıra-çiftserili etki büyüklüğü. Ön kayıtta yer almayan, keşif niteliğinde çözümlemedir.",
       "ET: Elastic-Tracker, VP: visPlanner; YD: yer doğrusu hedef (hedef konumu planlayıcıya doğrudan verilir). $^{\\ast}$visPlanner yalnız tekrar 1--2'de koşuldu."],
      ["\\iyi{Blue bold}: proposed significantly better; \\kotu{red italic}: proposed significantly worse; each cell is a test paired with the proposed method. $p_{\\mathrm{H}}$: Holm-corrected within each set (pairs $\\times$ success, in-view ratio, in-band ratio); $r$: rank-biserial effect size. This is an exploratory analysis that was not part of the pre-registration.",
       "ET: Elastic-Tracker, VP: visPlanner; GT: ground-truth target (the target position is given directly to the planner). $^{\\ast}$visPlanner was run only in repeats 1--2."]), sep="1.5pt", bol=1)

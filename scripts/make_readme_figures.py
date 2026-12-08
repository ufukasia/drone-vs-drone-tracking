#!/usr/bin/env python3
"""README figures (docs/figures/*.png, every PNG exactly 2200 px wide; style: scripts/figstyle.py).

Data: the rebuilt evidence ledger (build/evidence.json) and the figure data rebuilt from results/ (build/figures_data/);
both are produced on the fly and are byte-identical to the copies used for the paper (see verify_paper_numbers.py).
usage: python scripts/make_readme_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from _repro import BUILD, REPO, RES, build_ledger, run  # noqa: E402
from readme_numbers import FAM, L, fr  # noqa: E402

OUT = REPO / "docs" / "figures"
DD = BUILD / "figures_data"
LETTERS = "abcdefghij"
SHORT = {"D1": "straight", "D2": "burst", "D3": "lateral", "D4": "zigzag", "D5": "vertical", "D6": "hover",
         "D7": "turn-back", "D8": "climb", "D9": "90° turn", "D10": "combined"}


def bar_labels(ax, xs, hs, texts, dy=1.5, size=10.5):
    for x, h, t in zip(xs, hs, texts):
        ax.text(x, h + dy, t, ha="center", va="bottom", fontsize=size, color="#222222")


def handle_bar(key, label):
    from matplotlib.patches import Patch
    c = fs.SYS[key][0] if key in fs.SYS else key
    return Patch(facecolor=c, edgecolor="none", label=label)


# ---------------------------------------------------------------------------------------------------------------------
def fig_hero(plt, E):
    """Headline figure of the paper, redrawn: the four held-out cells of evidence/vitrin.json (category A)."""
    P = json.load(open(DD / "manset_etiket.json"))["paneller"]
    OL = {r["kosu"]: r for r in json.load(open(RES / "parkur_sonuclari/cs_parkur_v2/tum_olcut.json"))}
    fig = fs.new_fig(plt, fs.HEIGHTS["hero"])
    gs = fig.add_gridspec(4, 2, left=0.075, right=0.985, top=0.885, bottom=0.075, hspace=0.62, wspace=0.16, width_ratios=[1.75, 1.0])
    for i, q in enumerate(P):
        rd = lambda s: np.genfromtxt(DD / f"manset_{q['i']}_{s}.dat", names=True)
        y7, et, tg = rd("y7"), rd("et11"), rd("hedef")
        # alignment: the plotted telemetry reproduces the in-view ratio of the ledger (and of the paper)
        for d, key, kosu in ((y7, q["id_y7"], q["kosu_y7"]), (et, q["id_et"], q["kosu_et"])):
            inview = np.isnan(d["gap_disi"]).mean() * min(1.0, d["t"][-1] / q["plan_s"])
            assert abs(inview - E(f"vitrin.vitrin.json.{key}")) < 5e-3, (q["hucre"], inview)
            assert abs(OL[kosu]["gorus_alani_plan"] - E(f"vitrin.vitrin.json.{key}")) < 1e-9
        ax = fig.add_subplot(gs[i, 0])
        bx, by = [], []
        for line in open(DD / f"manset_{q['i']}_bina.dat").read().split("\n")[1:] + [""]:
            if line.strip():
                a, b = map(float, line.split()); bx.append(a); by.append(b)
            elif bx:
                ax.fill(bx, by, facecolor="#E4E4E4", edgecolor="#BBBBBB", lw=0.6, zorder=0); bx, by = [], []
        fs.plot(ax, "gt", tg["boyuna"], tg["yanal"])
        fs.plot(ax, "rival1", et["boyuna"], et["yanal"])
        fs.plot(ax, "proposed", y7["boyuna"], y7["yanal"])
        ax.plot(et["boyuna"][-1], et["yanal"][-1], marker="x", ms=9, mew=2.2, color=fs.SYS["rival1"][0], zorder=6)
        lost = E(f"manset.{q['hucre']}.et11.takip_kaybi_t_s")
        ax.annotate(f"lost at {lost:.1f} s", (et["boyuna"][-1], et["yanal"][-1]),
                    xytext=(et["boyuna"][-1] + 0.03 * (q["bmax"] - q["bmin"]), -15.5), textcoords="data", fontsize=10.5, color="#222222",
                    va="center", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8, shrinkA=0, shrinkB=5), zorder=7)
        ax.set_xlim(q["bmin"], q["bmax"]); ax.set_ylim(-24, 24); ax.set_yticks([-20, 0, 20])
        ax.set_ylabel("lateral [m]")
        ax.set_title(f"({LETTERS[i]}) {q['aile']} {FAM[q['aile']]}, {q['duzey']}, rep. {q['tekrar']}")
        if i == 3:
            ax.set_xlabel("along-street position [m]  (axes not to scale)")
        ax2 = fig.add_subplot(gs[i, 1])
        ax2.axhspan(3, 12, color="#F1F1F1", zorder=0, lw=0)
        fs.plot(ax2, "rival1", et["t"], et["gap"])
        fs.plot(ax2, "proposed", y7["t"], y7["gap"])
        ax2.plot(et["t"][-1], et["gap"][-1], marker="x", ms=9, mew=2.2, color=fs.SYS["rival1"][0], zorder=6)
        ax2.set_xlim(0, q["plan_s"]); ax2.set_ylim(0, q["gmax"])
        ax2.set_ylabel("distance [m]")
        if i == 3:
            ax2.set_xlabel("time [s]")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fs.legend(fig, [fs.handle("gt", "Target path"), fs.handle("proposed"), fs.handle("rival1"),
                    Line2D([], [], ls="none", marker="x", ms=9, mew=2.2, color=fs.SYS["rival1"][0], label="Elastic-Tracker loses the target"),
                    Patch(facecolor="#F1F1F1", edgecolor="none", label="desired band 3–12 m"),
                    Patch(facecolor="#E4E4E4", edgecolor="#BBBBBB", label="buildings")], ncol=3)
    fs.save(fig, OUT, "hero_vs_elastic_tracker.png")


def fig_success(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["row"])
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.99, top=0.70, bottom=0.06, wspace=0.16, width_ratios=[5, 4, 6])
    panels = [("(a) Small City, held-out", "sc.ayrik", ["yama-y7", "hbb", "et11", "elastic", "etkahin11"], ".gecerli"),
              ("(b) Big City, /80", "bc", ["yama-y7", "hbb", "et11", "bc-etkahin11"], None),
              ("(c) Small City, repeats 1–2", "sc.t12", ["yama-y7", "hbb", "et11", "visdis11", "etkahin11", "viskahin11"], ".gecerli")]
    key = {"yama-y7": "proposed", "hbb": "variant", "et11": "rival1", "etkahin11": "rival2", "bc-etkahin11": "rival2", "elastic": "rival3",
           "visdis11": "rival4", "viskahin11": "rival5"}
    for j, (title, on, arms, den) in enumerate(panels):
        ax = fig.add_subplot(gs[j])
        hs, tx = [], []
        for k in arms:
            if den is None:
                b, n = E(f"{on}.{k}.basari_hucre_paydasi"), E(f"{on}.{k}.hucre")
            else:
                b, n = E(f"{on}.{k}.basari"), E(f"{on}.{k}{den}")
            hs.append(100 * b / n); tx.append(f"{b}/{n}")
        xs = np.arange(len(arms))
        ax.bar(xs, hs, 0.72, color=[fs.SYS[key[k]][0] for k in arms], zorder=3)
        bar_labels(ax, xs, hs, tx, size=9.5)
        ax.set_xticks([]); ax.set_ylim(0, 110); ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(title)
        if j == 0:
            ax.set_ylabel("success [%]")
        ax.grid(axis="x", visible=False)
    fs.legend(fig, [handle_bar("proposed", "Proposed"), handle_bar("variant", "Untuned baseline"),
                    handle_bar("rival1", "Elastic-Tracker 11 m/s"), handle_bar("rival3", "Elastic-Tracker 6 m/s"),
                    handle_bar("rival2", "Elastic-Tracker, GT target"), handle_bar("rival4", "visPlanner 11 m/s"),
                    handle_bar("rival5", "visPlanner, GT target")], ncol=4)
    fs.save(fig, OUT, "success_vs_rivals.png")


def fig_families(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["row"])
    ax = fig.add_axes([0.065, 0.17, 0.925, 0.62])
    arms = [("yama-y7", "proposed"), ("hbb", "variant"), ("et11", "rival1"), ("etkahin11", "rival2")]
    fams = [f"D{a}" for a in range(1, 11)]
    w = 0.2
    for j, (k, s) in enumerate(arms):
        v = [100 * E(f"sc.ayrik.{k}.aile.{D}") / E.pay(f"sc.ayrik.{k}.aile.{D}") for D in fams]
        ax.bar(np.arange(10) + (j - 1.5) * w, v, w * 0.92, color=fs.SYS[s][0], zorder=3)
        for x_, v_ in zip(np.arange(10) + (j - 1.5) * w, v):
            if v_ == 0:
                ax.text(x_, 1.0, "0", ha="center", va="bottom", fontsize=10.5, color=fs.SYS[s][0])
    ax.set_xticks(np.arange(10)); ax.set_xticklabels([f"{D}\n{SHORT[D]}" for D in fams], fontsize=11)
    ax.set_ylim(0, 105); ax.set_ylabel("success [%]"); ax.grid(axis="x", visible=False)
    ax.set_title("Held-out set (repeats 3–5): success per course family")
    fs.legend(fig, [handle_bar("proposed", "Proposed"), handle_bar("variant", "Untuned baseline"),
                    handle_bar("rival1", "Elastic-Tracker 11 m/s"), handle_bar("rival2", "Elastic-Tracker, GT target")], ncol=4)
    fs.save(fig, OUT, "success_by_family.png")


def fig_budget(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["row"])
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.985, top=0.78, bottom=0.17, wspace=0.22, width_ratios=[1.2, 1.0])
    ax = fig.add_subplot(gs[0])
    for s, arms in (("proposed", ("yama-y7b3", "yama-y7b5", "yama-y7b8", "yama-y7")), ("variant", ("butce-hbb3", "butce-hbb5", "butce-hbb8", "hbb")),
                    ("rival1", ("butce-et3", "butce-et5", "butce-et8", "et11"))):
        x = [E(f"sc.t12.{k}.canli_fps.medyan") for k in arms]
        y = [100 * E(f"sc.t12.{k}.basari") / E(f"sc.t12.{k}.gecerli") for k in arms]
        fs.plot(ax, s, x, y, marker="o", ms=6, mec="white", mew=0.6)
    ax.set_xlabel("measured perception rate [Hz]"); ax.set_ylabel("success [%]"); ax.set_ylim(0, 100); ax.set_xlim(2, 13.5)
    ax.set_title("(a) Success vs. perception rate, repeats 1–2")
    ax = fig.add_subplot(gs[1])
    names = [("period_ms", "frame\nperiod"), ("capture_ms", "image\ncapture"), ("frame_ms", "tracking\nalgorithm"), ("detection_ms", "detector"), ("kalan_ms", "rest")]
    v = [E(f"sure.{k}") for k, _ in names]
    ax.bar(np.arange(5), v, 0.66, color=fs.NEUTRAL_BAR, zorder=3)
    bar_labels(ax, np.arange(5), v, [f"{x:.1f}" for x in v], dy=1.0, size=10)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels([n for _, n in names], fontsize=10)
    ax.set_ylabel("time [ms]"); ax.set_ylim(0, 85); ax.grid(axis="x", visible=False)
    ax.set_title("(b) Time per frame")
    fs.legend(fig, [fs.handle("proposed", marker="o"), fs.handle("variant", marker="o"), fs.handle("rival1", marker="o")], ncol=3)
    fs.save(fig, OUT, "compute_budget.png")


def fig_adpd(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["row"])
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.985, top=0.74, bottom=0.17, wspace=0.3, width_ratios=[1.3, 1.0])
    ax = fig.add_subplot(gs[0])
    est = [("hybrid", "melez_suzgec", "proposed"), ("stereo", "stereo_suzgec", "variant"), ("mono", "mono_suzgec", "rival3"),
           ("R1", "adpd.rakip.R1_vrba2020.test.rmse3d_m", "rival1"), ("R2", "adpd.rakip.R2_g3.test.rmse3d_m", "rival2"),
           ("R3", "adpd.rakip.R3_li2023.test.rmse3d_m", "rival5")]
    for j, (ad, k, s) in enumerate(est):
        if k.startswith("adpd."):
            a = b = E(k)
        else:
            a, b = E(f"adpd.oldugu_gibi.test.{k}.rmse3d_m"), E(f"adpd.bh.test.{k}.rmse3d_m")
        c = fs.SYS[s][0]
        ax.bar(j - 0.19, a, 0.36, facecolor="white", edgecolor=c, hatch="////", lw=1.2, zorder=3)
        ax.bar(j + 0.19, b, 0.36, color=c, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(0.02, 5); ax.set_ylabel("RMSE [m], log scale")
    ax.set_xticks(np.arange(len(est))); ax.set_xticklabels([e[0] for e in est], fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) ADPD test set, 3D error")
    ax = fig.add_subplot(gs[1])
    S = [l.split() for l in open(DD / "adpd_kayma.dat") if not l.startswith("#")]
    for b, (mk, lab) in enumerate((("o", "train"), ("s", "validation"), ("^", "test"))):
        pts = [(float(s[1]), float(s[2])) for s in S if int(s[3]) == b]
        ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], ls="none", marker=mk, ms=6, mec="white", mew=0.6,
                color=["#0072B2", "#56B4E9", "#E69F00"][b], label=lab, zorder=3)
    eg, ks = E("adpd.kayma.egim"), E("adpd.kayma.kesim")
    xx = np.linspace(min(float(s[1]) for s in S), max(float(s[1]) for s in S), 10)
    ax.plot(xx, eg * xx + ks, color="#1A1A1A", lw=1.2, ls=(0, (4, 2)), zorder=2)
    ax.set_xlabel("background disparity shift [px]"); ax.set_ylabel("target bias [px]")
    ax.set_title(f"(b) Disparity bias, r = {E('adpd.kayma.pearson_r'):.3f}")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fs.legend(fig, [Patch(facecolor="white", edgecolor="#444444", hatch="////", label="(a) published calibration"),
                    Patch(facecolor="#444444", label="(a) background-corrected"),
                    Line2D([], [], ls="none", marker="o", color="#0072B2", label="(b) train sequence"),
                    Line2D([], [], ls="none", marker="s", color="#56B4E9", label="(b) validation"),
                    Line2D([], [], ls="none", marker="^", color="#E69F00", label="(b) test"),
                    Line2D([], [], color="#1A1A1A", lw=1.2, ls=(0, (4, 2)), label="(b) fit on train")], ncol=3)
    fs.save(fig, OUT, "real_images_adpd.png")


def fig_ablation(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["row"])
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.99, top=0.78, bottom=0.2, wspace=0.36, width_ratios=[3, 3, 5])
    arms = [("hybrid", "sc.t12.yama-y7", "proposed"), ("stereo\nonly", "ek.t12.yama-y7abls", "variant"), ("mono only\n(stereo init.)", "ek.t12.yama-y7ablm", NEUTRAL)]
    ax = fig.add_subplot(gs[0])
    v = [100 * E(o + ".basari") / E(o + ".gecerli") for _, o, _ in arms]
    ax.bar(range(3), v, 0.66, color=[_c(s) for *_, s in arms], zorder=3)
    bar_labels(ax, range(3), v, [fr(E, o + ".basari", o + ".gecerli") for _, o, _ in arms], size=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([a for a, *_ in arms], fontsize=10.5); ax.set_ylim(0, 105); ax.set_ylabel("success [%]")
    ax.grid(axis="x", visible=False); ax.set_title("(a) Success")
    ax = fig.add_subplot(gs[1])
    v = [E(o + ".kestirim_rmse_m.medyan_basarili") for _, o, _ in arms]
    ax.bar(range(3), v, 0.66, color=[_c(s) for *_, s in arms], zorder=3)
    bar_labels(ax, range(3), v, [f"{x:.3f}" for x in v], dy=0.02, size=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([a for a, *_ in arms], fontsize=10.5); ax.set_ylim(0, 1.7); ax.set_ylabel("RMSE [m]")
    ax.grid(axis="x", visible=False); ax.set_title("(b) 3D estimation error")
    ax = fig.add_subplot(gs[2])
    rev = [("main", "yama-y7"), ("innovation\ngate", "yama-y7xnis"), ("mono\ngate", "yama-y7xmono"), ("standoff\n6 m", "yama-y7xd0"),
           ("slew\n4 m/s²", "yama-y7xslew")]
    v = [100 * E(f"ek.ayrik36.{k}.basari") / E(f"ek.ayrik36.{k}.gecerli") for _, k in rev]
    ax.bar(range(5), v, 0.66, color=[fs.SYS["proposed"][0]] + [fs.NEUTRAL_BAR] * 4, zorder=3)
    bar_labels(ax, range(5), v, [fr(E, f"ek.ayrik36.{k}.basari", f"ek.ayrik36.{k}.gecerli") for _, k in rev], size=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([a for a, _ in rev], fontsize=10.5); ax.set_ylim(0, 100); ax.set_ylabel("success [%]")
    ax.grid(axis="x", visible=False); ax.set_title("(c) One setting reverted")
    fs.legend(fig, [handle_bar("proposed", "Proposed (main configuration)"), handle_bar("variant", "stereo only"),
                    handle_bar(NEUTRAL, "mono only / one setting reverted")], ncol=3)
    fs.save(fig, OUT, "ablation.png")


NEUTRAL = fs.NEUTRAL_BAR


def _c(s):
    return fs.SYS[s][0] if s in fs.SYS else s


def fig_courses(plt, E):
    fig = fs.new_fig(plt, fs.HEIGHTS["two_rows"])
    gs = fig.add_gridspec(2, 5, left=0.075, right=0.955, top=0.85, bottom=0.1, hspace=0.5, wspace=0.24)
    for a in range(1, 11):
        ax = fig.add_subplot(gs[(a - 1) // 5, (a - 1) % 5])
        for L_, key in ((1, NEUTRAL), (4, "gt")):
            d = np.genfromtxt(DD / f"parkur_D{a}_L{L_}.dat", names=True)
            if key == "gt":
                fs.plot(ax, "gt", d["t"], d["hiz"])
            else:
                ax.plot(d["t"], d["hiz"], color="#999999", lw=1.5, ls=(0, (4, 2)), zorder=2)
        ax.set_ylim(0, 12.5); ax.set_yticks([0, 5, 10])
        if (a - 1) % 5:
            ax.set_yticklabels([])
        ax.set_title(f"({LETTERS[a - 1]}) D{a} {SHORT[f'D{a}']}")
        if (a - 1) % 5 == 0:
            ax.set_ylabel("target speed [m/s]")
        if a > 5:
            ax.set_xlabel("time [s]")
    from matplotlib.lines import Line2D
    fs.legend(fig, [Line2D([], [], color="#999999", lw=1.5, ls=(0, (4, 2)), label="level L1 (easiest), repetition 1"),
                    fs.handle("gt", "level L4 (hardest), repetition 1")], ncol=2)
    fs.save(fig, OUT, "course_families.png")


def main():
    build_ledger()
    for s in ("manset.py", "parkur_aileleri.py", "adpd.py"):
        run(REPO / "scripts/figures_data" / s)
    E = L()
    plt = fs.style()
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_hero, fig_success, fig_families, fig_budget, fig_adpd, fig_ablation, fig_courses):
        fn(plt, E)
    fs.check_all(OUT)
    print("all PNGs are 2200 px wide")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Kosu sonu AKADEMIK sonuc paneli (makale figuru): kestirim dogrulugu, filtre tutarliligi, takip kalitesi.

Paneller
  (a) Menzil ||r|| (eksenden bagimsiz): GT, EKF kestirimi, ham stereo/mono olcum; tespit kaybi golgeli
  (b) Eksen basina hata (YEREL-YATAY eksen: ileri / sag / asagi) + 2-sigma bandi ve banda dusme orani
  (c) NEES (kosegen P) + chi^2_3 %95 iki yonlu bandi, ANEES
  (d) Goruntu duzleminde merkezleme e = sqrt((az/HFOV2)^2 + (el/VFOV2)^2); e = 1 FOV kenari
  (e) Menzile gore 3B RMSE (stereo belirsizligi ~Z^2 ile buyur)
  (f) Sayisal ozet: dogruluk, tutarlilik, takip (tespit, en uzun kayip, J), calisma zamani
Renk: dogrulanmis kategorik paletin ilk uc yuvasi (mavi EKF, aqua stereo, turuncu mono; tum ciftler CVD
gecti). Aqua'nin acik zemin kontrasti < 3:1 -> isaret sekliyle ikincil kodlama + lejant + tablo.

Kullanim: python parkur_sistemi/sonuc_figuru.py <kosu_dizini> [--show]   (PNG 300 dpi + vektor PDF)
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- palet (dataviz referans paleti, acik mod) ----
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e7e6e2"
BAND_GRAY = "#efeeea"
BLUE = "#2a78d6"        # EKF kestirimi
BLUE_BAND = "#cde2fb"   # sigma bandi (ayni ton, acik adim)
AQUA = "#1baf7a"        # stereo olcum
ORANGE = "#eb6834"      # mono olcum
CHI2_3_LO, CHI2_3_HI = 0.2158, 9.3484   # chi^2(3) %2.5 / %97.5


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _arr(rows, key):
    return np.array([np.nan if _f(r.get(key)) is None else _f(r.get(key)) for r in rows], dtype=float)


def load_run(run_dir):
    rd = lambda n: os.path.join(run_dir, n)
    frames = list(csv.DictReader(open(rd("frame_log.csv"), encoding="utf-8"))) if os.path.exists(rd("frame_log.csv")) else []
    telem = list(csv.DictReader(open(rd("telemetry.csv"), encoding="utf-8"))) if os.path.exists(rd("telemetry.csv")) else None
    summary = json.load(open(rd("summary.json"), encoding="utf-8")) if os.path.exists(rd("summary.json")) else {}
    route = json.load(open(rd("parkur.json"), encoding="utf-8")) if os.path.exists(rd("parkur.json")) else {}
    return frames, telem, summary, route


def _intervals(t, mask):
    """mask True olan ardisik araliklar [(t0, t1)]."""
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((t[i], t[min(j + 1, len(t) - 1)]))
            i = j + 1
        else:
            i += 1
    return out


def tracking_metrics(telem, planned_s=None):
    """escape_eval ile ayni tanimlar (J, tespit, en uzun kayip, FOV disi)."""
    import escape_eval as E
    t = _arr(telem, "t"); dt = np.diff(t, append=t[-1]);
    if len(dt) > 1:
        dt[-1] = dt[-2]
    az = _arr(telem, "gt_azimuth_deg"); el = _arr(telem, "gt_elevation_deg"); gap = _arr(telem, "gap_m")
    det = np.array([str(r.get("detected")) in ("True", "1") for r in telem])
    fov = np.array([str(r.get("gt_in_fov")) in ("True", "1") for r in telem])
    e = np.sqrt((az / E.HFOV2) ** 2 + (el / E.VFOV2) ** 2)
    ec = np.minimum(e, E.E_CAP)
    cc, cl, cr = ec ** 2, E.W_LOST * (~det), E.W_RANGE * E.range_penalty(gap)
    flown = float(dt.sum()); filled = max(0.0, (planned_s or 0) - flown)
    T = flown + filled
    J = (float(np.sum((cc + cl + cr) * dt)) + E.C_WORST * filled) / max(T, 1e-6)
    longest = cur = 0.0
    for d_, h in zip(det, dt):
        cur = 0.0 if d_ else cur + h
        longest = max(longest, cur)
    return {"t": t, "e": e, "det": det, "gap": gap, "J": J, "J_c": float(np.sum(cc * dt) / T),
            "J_l": float(np.sum(cl * dt) / T), "J_r": float(np.sum(cr * dt) / T),
            "det_frac": float(det.mean()), "longest_loss": longest, "fov_out": float(dt[~fov].sum()),
            "gap_mean": float(np.nanmean(gap)), "gap_max": float(np.nanmax(gap)),
            "success": bool(det.mean() >= E.DET_MIN and longest <= E.LOSS_MAX_S)}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _title(ax, letter, text, sub=None):
    ax.set_title(f"({letter})  {text}", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=14 if sub else 6)
    if sub:
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=7.8, color=INK_2, va="bottom")


def build_figure(frames, telem=None, summary=None, route=None, meta=None):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    summary = summary or {}; route = route or {}; meta = dict(meta or {})
    fr = [r for r in frames if _f(r.get("gt_x")) is not None and _f(r.get("est_x")) is not None]
    if len(fr) < 5:
        raise ValueError("yetersiz olcum karesi")
    t0 = summary.get("mission_start_epoch") or _f(fr[0]["t"])
    tf = _arr(fr, "t") - t0
    # Degerlendirme ekseni: YEREL-YATAY (yercekimi hizali, yaw'a gore ileri/sag/asagi) -- takipcinin kendi
    # yalpa/yunuslamasi hedef hatasi sayilmaz. Eski kayitlarda (tutum yok) govde eksenine dusulur ve etiketlenir.
    level = sum(_f(r.get("gt_lx")) is not None and _f(r.get("est_lx")) is not None for r in fr) >= 0.8 * len(fr)
    sfx = "l" if level else ""
    if level:
        fr = [r for r in fr if _f(r.get("gt_lx")) is not None and _f(r.get("est_lx")) is not None]
        tf = _arr(fr, "t") - t0
    FRAME_NAME = "local-level frame" if level else "body frame (attitude not logged)"
    E = np.stack([_arr(fr, f"est_{sfx}{a}") - _arr(fr, f"gt_{sfx}{a}") for a in "xyz"], 1)
    S = np.stack([_arr(fr, f"p_sig_{sfx}{a}") for a in "xyz"], 1)
    mode = np.array([str(r.get("mode")) for r in fr])
    # Menzil: eksenden bagimsiz 3-B mesafe ||r||
    gtr, estr = _arr(fr, "gt_dist_3d"), _arr(fr, "est_dist_3d")
    measr = np.linalg.norm(np.stack([_arr(fr, f"meas_{a}") for a in "xyz"], 1), axis=1)
    e3 = np.linalg.norm(E, axis=1)
    okS = np.all(np.isfinite(S) & (S > 0), 1)
    nees = np.where(okS, np.sum((E / np.where(okS[:, None], S, 1)) ** 2, 1), np.nan)
    full_nees = sum(_f(r.get("nees")) is not None for r in fr) >= 0.8 * len(fr)
    if full_nees:   # tam e^T P^-1 e (eksenden bagimsiz); yoksa kosegen yaklasimi (etiketlenir)
        nees = _arr(fr, "nees")
    nis = np.array([np.nanmax([_f(r.get("nis_mono")) or np.nan, _f(r.get("nis_stereo")) or np.nan]) for r in fr])

    tm = None
    if telem:
        tm = tracking_metrics(telem, _f(route.get("duration_s")) or _f(summary.get("duration_s")))
    losses = _intervals(tm["t"], ~tm["det"]) if tm else []

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(15.5, 10.2), facecolor=SURFACE)
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.15, 1, 1], hspace=0.62, wspace=0.26,
                  left=0.055, right=0.985, top=0.885, bottom=0.065)

    def shade_losses(ax):
        for a, b in losses:
            ax.axvspan(a, b, color=BAND_GRAY, lw=0, zorder=0)

    # (a) menzil
    ax = fig.add_subplot(gs[0, 0:2]); _style(ax); shade_losses(ax)
    ax.plot(tf, gtr, color=INK, lw=1.6, label="Ground truth", zorder=3)
    ax.plot(tf, estr, color=BLUE, lw=2.0, label="EKF estimate", zorder=4)
    st = mode == "STEREO"
    ax.scatter(tf[st], measr[st], s=9, marker="o", color=AQUA, alpha=0.75, lw=0, label="Stereo measurement", zorder=2)
    ax.scatter(tf[~st], measr[~st], s=12, marker="^", color=ORANGE, alpha=0.75, lw=0, label="Mono measurement", zorder=2)
    rr = np.isfinite(estr) & np.isfinite(gtr); mr = np.isfinite(measr) & np.isfinite(gtr)
    rng_rmse = float(np.sqrt(np.mean((estr[rr] - gtr[rr]) ** 2))) if rr.any() else float("nan")
    meas_rmse = float(np.sqrt(np.mean((measr[mr] - gtr[mr]) ** 2))) if mr.any() else float("nan")
    _title(ax, "a", "Range ‖r‖: estimate vs. ground truth (frame-independent)",
           f"EKF RMSE {rng_rmse:.2f} m  ·  raw measurement RMSE {meas_rmse:.2f} m  ·  shaded = detection lost")
    ax.set_xlabel("Time [s]", fontsize=8.5, color=INK_2); ax.set_ylabel("Range [m]", fontsize=8.5, color=INK_2)
    leg = ax.legend(loc="upper left", fontsize=7.8, frameon=False, ncol=4, bbox_to_anchor=(0, -0.16))
    for txt in leg.get_texts():
        txt.set_color(INK_2)
    ax.set_xlim(0, max(tf[-1], tm["t"][-1] if tm else 0))

    # (b) eksen basina hata + 2 sigma
    names = [f"Forward error ({FRAME_NAME})", "Right error", "Down error"]
    cover = []
    for i in range(3):
        ax = fig.add_subplot(gs[1, i]); _style(ax); shade_losses(ax)
        s2 = 2 * S[:, i]
        ax.fill_between(tf, -s2, s2, color=BLUE_BAND, lw=0, label="±2σ (filter)", zorder=1)
        ax.axhline(0, color=INK_MUTED, lw=0.8, zorder=2)
        ax.plot(tf, E[:, i], color=BLUE, lw=1.3, label="Error", zorder=3)
        ok = np.isfinite(E[:, i]) & np.isfinite(s2)
        c = float(np.mean(np.abs(E[ok, i]) <= s2[ok])) if ok.any() else float("nan"); cover.append(c)
        rm = float(np.sqrt(np.nanmean(E[:, i] ** 2)))
        _title(ax, "b" + str(i + 1), names[i], f"RMSE {rm:.2f} m  ·  bias {np.nanmean(E[:, i]):+.2f} m  ·  inside ±2σ {100 * c:.0f}% (ideal 95%)")
        ax.set_xlabel("Time [s]", fontsize=8.5, color=INK_2)
        if i == 0:
            ax.set_ylabel("Error [m]", fontsize=8.5, color=INK_2)
            lg = ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.9)
            for txt in lg.get_texts():
                txt.set_color(INK_2)
        lim = np.nanpercentile(np.abs(np.r_[E[:, i], s2]), 99) * 1.25
        ax.set_ylim(-lim, lim)
        ax.set_xlim(0, tf[-1])

    # (c) NEES
    ax = fig.add_subplot(gs[2, 0]); _style(ax); shade_losses(ax)
    ax.axhspan(CHI2_3_LO, CHI2_3_HI, color=BAND_GRAY, lw=0, zorder=0)
    ax.plot(tf, nees, color=BLUE, lw=1.1, zorder=3)
    ax.set_yscale("log")
    inb = np.isfinite(nees)
    anees = float(np.nanmean(nees)); in95 = float(np.mean((nees[inb] >= CHI2_3_LO) & (nees[inb] <= CHI2_3_HI)))
    _title(ax, "c", "Filter consistency (NEES)", f"ANEES {anees:.2f} (ideal 3.0)  ·  median {np.nanmedian(nees):.2f} (ideal 2.37)  ·  grey = χ²₃ 95% band, inside {100 * in95:.0f}%")
    ax.set_xlabel("Time [s]", fontsize=8.5, color=INK_2); ax.set_ylabel("NEES" if full_nees else "NEES (diag. P)", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, tf[-1])


    # (d) goruntu duzleminde merkezleme
    ax = fig.add_subplot(gs[2, 1]); _style(ax)
    if tm:
        shade_losses(ax)
        ax.axhline(1.0, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.text(tm["t"][-1], 1.0, " FOV edge", color=INK_2, fontsize=7.5, va="bottom", ha="right")
        ax.plot(tm["t"], np.minimum(tm["e"], 2.0), color=BLUE, lw=1.3, zorder=3)
        ax.set_ylim(0, max(1.25, min(2.05, np.nanmax(tm["e"]) * 1.1)))
        ax.set_xlim(0, tm["t"][-1])
        _title(ax, "d", "Image-plane centering error",
               f"detection {100 * tm['det_frac']:.0f}%  ·  longest loss {tm['longest_loss']:.1f} s  ·  out of FOV {tm['fov_out']:.1f} s")
    else:
        ax.text(0.5, 0.5, "telemetry not available (free-flight mode)", transform=ax.transAxes, ha="center", color=INK_2, fontsize=8)
        _title(ax, "d", "Image-plane centering error")
    ax.set_xlabel("Time [s]", fontsize=8.5, color=INK_2); ax.set_ylabel("Normalised offset e", fontsize=8.5, color=INK_2)

    # (e) menzile gore hata
    ax = fig.add_subplot(gs[2, 2]); _style(ax)
    ok = np.isfinite(gtr) & np.isfinite(e3)
    if ok.sum() > 5:
        lo, hi = np.floor(np.nanmin(gtr[ok]) / 2) * 2, np.ceil(np.nanmax(gtr[ok]) / 2) * 2
        edges = np.arange(lo, hi + 2, 2.0)
        cen, val, cnt = [], [], []
        for a, b in zip(edges, edges[1:]):
            m = ok & (gtr >= a) & (gtr < b)
            if m.sum() >= 3:
                cen.append((a + b) / 2); val.append(float(np.sqrt(np.mean(e3[m] ** 2)))); cnt.append(int(m.sum()))
        ax.bar(cen, val, width=1.7, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        for c_, v_, n_ in zip(cen, val, cnt):
            ax.text(c_, v_, f"n={n_}", ha="center", va="bottom", fontsize=6.8, color=INK_2)
        ax.set_ylim(0, max(val) * 1.25 if val else 1)
    _title(ax, "e", "3-D error vs. range", "RMSE per 2 m range bin")
    ax.set_xlabel("Ground-truth range [m]", fontsize=8.5, color=INK_2); ax.set_ylabel("3-D RMSE [m]", fontsize=8.5, color=INK_2)

    # (f) sayisal ozet
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
    ts = summary.get("tracking_stats", {}) or {}
    fps = (ts.get("cam_loop_n", 0) / ts["cam_loop_s"]) if ts.get("cam_loop_s") else None
    rows = [("ACCURACY", None),
            ("3-D position RMSE", f"{float(np.sqrt(np.nanmean(e3 ** 2))):.2f} m"),
            ("RMSE  fwd / right / down" + (" (level)" if level else " (body)"), " / ".join(f"{float(np.sqrt(np.nanmean(E[:, i] ** 2))):.2f}" for i in range(3)) + " m"),
            ("Range RMSE  EKF / raw", f"{rng_rmse:.2f} / {meas_rmse:.2f} m"),
            ("CONSISTENCY", None),
            ("ANEES / median NEES (ideal 3.0 / 2.37)", f"{anees:.2f} / {np.nanmedian(nees):.2f}"),
            ("Inside ±2σ  fwd / right / down", " / ".join(f"{100 * c:.0f}" for c in cover) + " %")]
    if tm:
        rows += [("TRACKING", None),
                 ("Detection rate", f"{100 * tm['det_frac']:.1f} %"),
                 ("Longest loss / out of FOV", f"{tm['longest_loss']:.1f} s / {tm['fov_out']:.1f} s"),
                 ("Mean / max range", f"{tm['gap_mean']:.1f} / {tm['gap_max']:.1f} m"),
                 ("Objective J (centre+loss+range)", f"{tm['J']:.2f} = {tm['J_c']:.2f}+{tm['J_l']:.2f}+{tm['J_r']:.2f}"),
                 ("Success (det. ≥ 80 %, loss ≤ 3 s)", "✓ PASS" if tm["success"] else "✗ FAIL")]
    if level:
        pit, rol = _arr(fr, "cap_pitch_deg"), _arr(fr, "cap_roll_deg")
        rows += [("Follower attitude |pitch| / |roll| p95", f"{np.nanpercentile(np.abs(pit), 95):.1f}° / {np.nanpercentile(np.abs(rol), 95):.1f}°")]
    rows += [("RUNTIME", None),
             ("Measurements (stereo share)", f"{len(fr)}  ({100 * np.mean(st):.0f}% stereo)"),
             ("Camera loop rate", f"{fps:.1f} FPS" if fps else "—")]
    y = 1.0
    for k, v in rows:
        if v is None:
            y -= 0.012
            ax.text(0.0, y, k, fontsize=7.4, color=INK_MUTED, fontweight="bold", transform=ax.transAxes, va="top")
            y -= 0.072
            continue
        ax.text(0.0, y, k, fontsize=8.2, color=INK_2, transform=ax.transAxes, va="top")
        col = ("#0ca30c" if v.startswith("✓") else "#d03b3b") if v[:1] in "✓✗" else INK
        ax.text(1.0, y, v, fontsize=8.4, color=col, transform=ax.transAxes, va="top", ha="right", fontweight="bold")
        ax.plot([0, 1], [y - 0.058, y - 0.058], color=GRID, lw=0.6, transform=ax.transAxes, clip_on=False)
        y -= 0.068
    ax.set_title("(f)  Summary", loc="left", fontsize=9.5, color=INK, fontweight="bold")

    # baslik
    rname = summary.get("route") or meta.get("route") or "free flight"
    method = summary.get("yontem") or meta.get("yontem") or "?"
    ctrl = summary.get("kontrol") or meta.get("kontrol") or "?"
    det = summary.get("dedektor") or meta.get("dedektor") or "?"
    fig.text(0.055, 0.955, f"Vision-based drone-to-drone tracking  —  {rname}", fontsize=14, color=INK, fontweight="bold")
    desc = route.get("description") or ""
    fig.text(0.055, 0.928, f"Loosely coupled EKF ({method})  ·  controller {ctrl}  ·  detector {det}"
             + (f"  ·  {desc[:110]}" if desc else ""), fontsize=8.6, color=INK_2)
    return fig


def make_for_run(run_dir, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames, telem, summary, route = load_run(run_dir)
    fig = build_figure(frames, telem, summary, route)
    png = os.path.join(run_dir, "sonuc_paneli.png"); pdf = os.path.join(run_dir, "sonuc_paneli.pdf")
    fig.savefig(png, dpi=300, facecolor=SURFACE); fig.savefig(pdf, facecolor=SURFACE)
    if show:
        plt.show()
    plt.close(fig)
    return png, pdf


if __name__ == "__main__":
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        print(make_for_run(d.rstrip("/\\"), show="--show" in sys.argv))

# drone-vs-drone: Stereo-Camera Tracking of a Maneuvering Drone of Unknown Size

> Code and result files of the paper *Stereo-Camera Tracking of a Maneuvering Drone of Unknown Size: Online Width
> Learning for Hybrid Stereo–Mono Ranging with View-Keeping Control* (Aerospace Science and Technology, under review).

A follower quadrotor tracks a non-cooperative drone of unknown width through a simulated city with a stereo camera
(Colosseum, Unreal Engine City Sample maps, 0.25 m baseline). Fixed-baseline stereo loses accuracy with range, and
tracking planners assume a known target size or a given target position. This repository holds the tracking code, the
bridges to the rival planners, the result files of every run behind the paper, and the scripts that regenerate every
table, figure and number of the paper from those files.

* **Online width learning:** the target's width is learned from stereo at close range, where stereo is reliable.
* **Hybrid stereo–mono ranging:** an extended Kalman filter fuses stereo and monocular range, so range stays available when stereo matching drops out.
* **View-keeping control:** an envelope-based velocity controller keeps the target in view at a speed-dependent distance.

<p align="center"><img src="docs/figures/hero_vs_elastic_tracker.png" width="100%"></p>
<p align="center"><sub><b>Figure 1.</b> The proposed method against Elastic-Tracker fed by the same detector (speed limit
11 m/s) in four held-out cells, the cells of the paper's headline figure. Left: top view along the street, buildings in
grey; right: follower–target distance with the desired 3–12 m band shaded. × marks where Elastic-Tracker loses the
target (out of view for 5 s), which ends its run.</sub></p>

<!-- BEGIN:hero_table -->
| Cell | Elastic-Tracker<br>in-view ratio | **Proposed**<br>in-view ratio | Elastic-Tracker<br>outcome | **Proposed**<br>outcome | Planned<br>time [s] |
|---|---:|---:|---|---|---:|
| (a) D4 zigzag, L2, rep. 4 | 0.110 | **0.999** | lost at 14.3 s | completed | 77.0 |
| (b) D7 turn-back, L2, rep. 3 | 0.190 | **0.986** | lost at 11.0 s | completed | 30.5 |
| (c) D6 hover, take-off, L1, rep. 5 | 0.227 | **0.998** | lost at 25.4 s | completed | 78.0 |
| (d) D5 vertical, L3, rep. 3 | 0.279 | **0.994** | lost at 17.6 s | completed | 37.9 |
<!-- END:hero_table -->

<p align="center"><sub>In-view ratio: fraction of the planned time with the target inside the camera's field of view
(ground truth). The cells are examples: the proposed method has the higher in-view ratio in 93.2 % of the paired
held-out cells; the cells where Elastic-Tracker is ahead are listed under Result 2.</sub></p>

## Highlights

Ten target-behaviour families (D1–D10) × four levels (L1–L4) × five repeats in Small City. The four settings of the
main configuration were chosen on D4 and D7 of repeats 1–2; the headline comparisons use the held-out repeats 3–5.
A run succeeds if the planned route is completed without collision and without track loss (target out of view or
farther than 30 m for 5 s). All numbers are reproduced by `scripts/verify_paper_numbers.py`.

<!-- BEGIN:highlights_table -->
| Comparison | Rival | Cells | Successes<br>**proposed** | Successes<br>rival | McNemar p |
|---|---|---:|---:|---:|---:|
| Held-out set (repeats 3–5) | Elastic-Tracker 11 m/s, same detector | 118 paired | **103** | 44 | 2.5 × 10⁻¹⁵ |
| Second map, not retuned (/80) | Elastic-Tracker 11 m/s, same detector | 80 | **57** | 27 | 2.8 × 10⁻⁶ |
| Held-out set (repeats 3–5) | Elastic-Tracker, ground-truth target | 117 paired | 102 | **104** | 0.84 |
| Held-out set, untuned baseline | Elastic-Tracker 11 m/s, same detector | 120 paired | **91** | 45 | 1.0 × 10⁻¹¹ |
<!-- END:highlights_table -->

<p align="center"><sub>Successes in paired cells (both arms valid), two-sided exact McNemar test. Same detector: the
rival receives the target state computed from the proposed method's detector box. Ground-truth target: the true target
position and velocity are given to the rival planner (reference arm, no detector).</sub></p>

* **Against the detector-fed rival.** With the same detector, the proposed method has 103 vs. 44 successes in 118 paired held-out cells against Elastic-Tracker (p = 2.5 × 10⁻¹⁵).
* **Second map without retuning.** On Big City, with non-starting runs counted as failures: 57/80 vs. 27/80 (p = 2.8 × 10⁻⁶).
* **Level with the ground-truth-fed rival.** Against Elastic-Tracker that receives the true target position: 102 vs. 104 successes, p = 0.84.
* **Stereo keeps the estimate accurate.** Without stereo (mono only, stereo-initialised) success is kept, but the median 3D estimation error grows from 0.436 m to 1.429 m.
* **The estimate alone does not carry the advantage.** Fed to Elastic-Tracker's planner, our estimate gives 37/120 vs. 45/120 with the rival's own chain.

**Limitations.** All closed-loop evidence comes from two simulated maps; continuity costs in-band holding (in-band ratio 0.544 vs. 0.697 for the untuned baseline and 0.798 for ground-truth-fed Elastic-Tracker), the rivals win in some families and cells (Result 2), and real images (ADPD) were tested offline only.

## Results

### 1. Success against the rival planners

<p align="center"><img src="docs/figures/success_vs_rivals.png" width="100%"></p>
<p align="center"><sub><b>Figure 2.</b> Success rate of all arms. (a) Small City, held-out repeats 3–5. (b) Big City, not
retuned, non-starting runs counted as failures. (c) Small City, repeats 1–2, the only set on which visPlanner was run.
GT target: true target position and velocity given to the planner, no detector.</sub></p>

<!-- BEGIN:main_table -->
| Method | Success | In-view<br>ratio | In-band<br>ratio | Out of<br>view [s] | Colli-<br>sions | Frame<br>rate [Hz] |
|---|---:|---:|---:|---:|---:|---:|
| **Proposed** | 103/118 | **0.895** | 0.544 | 0.63 | 3 | 12.3 |
| Proposed, untuned baseline | 91/120 | 0.841 | 0.697 | **0.41** | 7 | 12.2 |
| Elastic-Tracker 11 m/s | 45/120 | 0.500 | 0.410 | 4.81 | 1 | 10.1 |
| Elastic-Tracker 6 m/s | 39/120 | 0.550 | 0.437 | 4.81 | 2 | 10.0 |
| Elastic-Tracker, GT target † | **106/119** | 0.854 | **0.798** | 1.68 | **0** | – |
| Elastic-Tracker, 11 m dist. ‡ | 69/120 | – | – | – | – | – |
| Elastic-Tracker, GT, 11 m dist. †‡ | 102/118 | – | – | – | – | – |
| Elastic-Tracker + our estimate § | 37/120 | – | – | – | – | – |
<!-- END:main_table -->

<p align="center"><sub>Small City, held-out set; success over valid runs. In-view and in-band ratio: mean fraction of the
planned time (in-band: visible and 3–12 m away); out of view: median of the longest out-of-view interval; collisions:
target and environment. Frame rate: median measured
perception rate. † True target position and velocity (no detector). ‡ Desired following distance 11 m instead of
6 m. § The proposed method's perception and filter feed Elastic-Tracker's planner (cross-chain test).</sub></p>

<!-- BEGIN:bigcity_table -->
| Method | Success<br>(valid runs) | Success<br>(/80) | Not<br>started | In-view<br>ratio | In-band<br>ratio |
|---|---:|---:|---:|---:|---:|
| **Proposed** | 57/73 | 57/80 | 7 | **0.850** | 0.512 |
| Proposed, untuned baseline | 50/70 | 50/80 | 10 | 0.828 | 0.681 |
| Elastic-Tracker 11 m/s | 27/80 | 27/80 | 0 | 0.465 | 0.376 |
| Elastic-Tracker, GT target † | **66/78** | **66/80** | 0 | 0.839 | **0.796** |
<!-- END:bigcity_table -->

<p align="center"><sub>Big City: the routes of the main set moved by a rigid transform, repeats 1–2, no tuning.
Not started: no first stereo measurement arrived (only arms that use stereo), counted as failures in the /80 column;
7 of 80 for the proposed method.</sub></p>

### 2. Success per course family, and where the rival wins

<p align="center"><img src="docs/figures/success_by_family.png" width="100%"></p>
<p align="center"><sub><b>Figure 3.</b> Held-out success per course family (four levels × three repeats per family).
The ground-truth-fed rival is ahead in the zigzag and turn-back families: 11/12 vs. 8/12 in D4 and 12/12 vs. 8/12 in D7,
the two families on which the settings were chosen.</sub></p>

<!-- BEGIN:counter_table -->
| Cell (held-out set) | Elastic-Tracker<br>in-view ratio | **Proposed**<br>in-view ratio |
|---|---:|---:|
| D2 speed burst, L3, rep. 3 | **0.733** | 0.561 |
| D2 speed burst, L3, rep. 5 | **0.728** | 0.558 |
| D7 turn-back, L3, rep. 5 | **0.688** | 0.600 |
| D10 combined, L4, rep. 3 | **0.454** | 0.376 |
<!-- END:counter_table -->

<p align="center"><sub>Held-out cells in which the detector-fed Elastic-Tracker keeps the target in view longer than the
proposed method (all such cells of the paper's showcase selection; in-view ratio as in Figure 1).</sub></p>

### 3. Perception budget

<p align="center"><img src="docs/figures/compute_budget.png" width="100%"></p>
<p align="center"><sub><b>Figure 4.</b> (a) Success when perception is throttled to 8, 5 and 3 Hz (Small City,
repeats 1–2; only perception is throttled). (b) Time per frame of the proposed method without a budget: frame period,
image capture, tracking algorithm (stereo matching, filtering and control), detector (YOLO26-L with a P2 head)
and the rest.</sub></p>

<!-- BEGIN:budget_table -->
| Perception budget | **Proposed** | Untuned baseline | Elastic-Tracker 11 m/s | Frame rate [Hz]<br>proposed | Frame rate [Hz]<br>Elastic-Tracker |
|---|---:|---:|---:|---:|---:|
| Unconstrained | **66/79** | 58/79 | 27/80 | 12.60 | 9.96 |
| 8 Hz | **66/79** | 54/78 | 19/79 | 7.65 | 8.03 |
| 5 Hz | **59/76** | 48/78 | 8/80 | 4.79 | 5.05 |
| 3 Hz | **58/78** | 45/78 | 1/80 | 2.88 | 3.06 |
<!-- END:budget_table -->

<p align="center"><sub>Success over valid runs per perception budget and median measured frame rate. At the lowest
budget Elastic-Tracker completes 1/80 runs while the proposed method keeps 58/78 (66/79 without a budget).</sub></p>

### 4. Real images (ADPD, offline)

<p align="center"><img src="docs/figures/real_images_adpd.png" width="100%"></p>
<p align="center"><sub><b>Figure 5.</b> (a) 3D position RMSE on the Agile Drone Pose Dataset test sequences with the
published stereo calibration (hatched) and with a background-corrected calibration (solid); the monocular estimators
and R1–R3 do not use disparity, so their two bars are equal. (b) Per sequence, the target's disparity bias follows the
background's disparity shift; the fit on the training sequences gives the correction.</sub></p>

<!-- BEGIN:adpd_table -->
| Estimator | Test, as published [m] | Test, corrected [m] | Validation, as published [m] | Validation, corrected [m] |
|---|---:|---:|---:|---:|
| Stereo, raw | 0.320 | 0.038 | 0.306 | 0.051 |
| Stereo, filtered | 0.321 | **0.036** | 0.307 | **0.050** |
| **Hybrid, filtered (proposed)** | 0.320 | 0.043 | 0.306 | 0.053 |
| Mono, filtered (known width) | 0.131 | 0.131 | 0.156 | 0.156 |
| R1, Vrba & Saska (known width, mono) | **0.121** | 0.121 | **0.136** | 0.136 |
| R2, Ning et al. (unknown width) * | 0.300 | 0.300 | 0.206 | 0.206 |
| R3, Li et al. (bearing only) | 2.552 | 2.552 | 2.535 | 2.535 |
<!-- END:adpd_table -->

<p align="center"><sub>R1 known-size monocular, R2 bearing-angle with a filter-estimated size, R3 bearing-only; all
three reimplemented from the papers' equations and tuned on the training sequences. * R2's initial width guess, chosen
on the training sequences, is close to the true width. The detector was fine-tuned on ADPD; the tracking method was
not tuned.</sub></p>

### 5. Ablation

<p align="center"><img src="docs/figures/ablation.png" width="100%"></p>
<p align="center"><sub><b>Figure 6.</b> (a, b) Perception ablation in the main configuration (Small City, repeats 1–2):
hybrid, stereo only, and mono only initialised by stereo. (c) Reverting one of the four settings of the main
configuration on the held-out D4, D7 and D10 cells.</sub></p>

<!-- BEGIN:ablation_table -->
| Arm | Success | 3D estimation<br>RMSE [m] | McNemar p<br>vs. main |
|---|---:|---:|---:|
| **Hybrid (main configuration)** | 66/79 | 0.436 | – |
| Stereo only | 56/77 | 0.431 | 0.035 |
| Mono only (stereo-initialised) | 67/76 | 1.429 | 0.58 |
| *Reverting one setting (held-out D4 + D7 + D10, 36 cells)* | | | |
| **Main configuration** | 24/35 | 0.654 | – |
| Innovation gate back on | 19/36 | 0.787 | 0.11 |
| Mono plausibility gate back on | 20/36 | 0.829 | 0.23 |
| Slow-target standoff default (6 m) | 19/35 | 0.583 | 0.23 |
| Velocity slew limit default (4 m/s²) | 21/36 | 0.798 | 0.34 |
<!-- END:ablation_table -->

<p align="center"><sub>Success over valid runs; RMSE: median 3D estimation error of the successful runs; p: exact
McNemar test paired with the main configuration (uncorrected). Mono only keeps success, but its error grows from
0.436 m to 1.429 m.</sub></p>

## Course set

<p align="center"><img src="docs/figures/course_families.png" width="100%"></p>
<p align="center"><sub><b>Figure 7.</b> Target speed along the route in the ten course families, easiest (L1) and
hardest (L4) level. Each family has four levels and each course is flown five times with a perturbed follower start
(10 × 4 × 5 = 200 cells per arm in Small City).</sub></p>

The routes are in `cs_parkurlar_v2.json` (Small City) and `cs_parkurlar_bc.json` (Big City); course identifiers have
the form `cs2_D4_zikzak_L2_t4` (family, level, repeat). The target flies the route open-loop; the follower starts
behind it and the run ends when the route is completed, on a collision, or on track loss.

## Installation

Reproducing the paper's numbers needs only Python and the result files in this repository (no simulator, no GPU).

```bash
# reproduction of every table, figure and number (Python >= 3.10)
python3 -m pip install -r requirements.txt
```

Closed-loop runs need the simulator, two GPUs (simulator and detector) and Docker for the rival planners.

```bash
# Colosseum (AirSim fork) with Unreal Engine 5.6 and the City Sample maps (Small City, Big City)
export COLOSSEUM_PYTHONCLIENT=/path/to/Colosseum/PythonClient
# tracking code environment (Python 3.9; CUDA build of torch from the PyTorch index)
python3.9 -m venv .venv
.venv/bin/pip install -r requirements-sim.txt --extra-index-url https://download.pytorch.org/whl/cu126
# fast RPC environment: .venv plus msgpack 1.1 (used by parkur_sistemi/msgpack_fast.py)
python3.9 -m venv .venv-msgpack
.venv-msgpack/bin/pip install msgpack==1.1.1
echo "$PWD/.venv/lib/python3.9/site-packages" > .venv-msgpack/lib/python3.9/site-packages/_base_venv.pth
# SuperGlue code imported by the tracking code (Magic Leap, non-commercial license; not redistributed here)
git clone --depth 1 https://github.com/magicleap/SuperGluePretrainedNetwork.git third_party/SuperGlue
cp -r third_party/SuperGlue/models models
```

The rival planners run in Docker containers built from `rivals/elastic_tracker/Dockerfile`. Check out
[Elastic-Tracker](https://github.com/ZJU-FAST-Lab/Elastic-Tracker) at `0a302a2` and
[visPlanner](https://github.com/ZJU-FAST-Lab/visPlanner) at `8ea83df`, apply the patches in `rivals/`, and point
`ET_WS` / `VIS_WS` to the two catkin workspaces (see [rivals/NOTICE.md](rivals/NOTICE.md)).

| Variable | Used by | Meaning |
|---|---|---|
| `COLOSSEUM_PYTHONCLIENT` | all run scripts | Colosseum `PythonClient` folder (provides the `airsim` module) |
| `DVD_DATA` | course design, ADPD scripts, run scripts | data root: roof maps, ADPD images, image recordings (default `./data`) |
| `DVD_DETECTOR_GPU` | run scripts | CUDA device of the detector (default `0`) |
| `ET_WS`, `VIS_WS` | `rivals/*/konteyner_baslat.sh` | patched Elastic-Tracker / visPlanner workspaces |
| `DVD_ROOT` | `rivals/elastic_tracker/dedektor_yayinci.py` | repository root (default: found from the script path) |
| `DVD_RESULTS`, `DVD_BUILD` | `scripts/` | result files (default `results/`) and output folder (default `build/`) |

## Data

* `results/`: everything the paper's numbers are computed from (small CSV/JSON files): per-run metrics of all arms
  (`parkur_sonuclari/cs_parkur_v2/tum_olcut.json`, `cs_parkur_bc/bc_olcut.json`), the ADPD offline results
  (`adpd/`), the Small City roof map (`maps/`), the evidence ledger and statistics (`evidence/`), and the copies of the
  paper's tables and figure data (`paper/`) used as references. The telemetry of the eight runs of Figure 1 and the
  full logs of its first cell (both arms) are included as examples.
* **Detector weights** (YOLO26-L P2, synthetic City Sample data and ADPD fine-tuning) and the **run videos**: available
  on request from the author. The weights go to `drone_detection/cs_yolo26l_p2_hbb/weights/best.pt`.
* **ADPD** (Agile Drone Pose Dataset): download from the dataset authors and place it under `$DVD_DATA/adpd/ham`.
* The image recordings and the full folders of the closed-loop runs are not distributed (too large).

## Running

One closed-loop run per command; the simulator must be running with the map of the course. Each run writes
`parkur_sonuclari/<time>_<course>/` (telemetry, summary, logs).

```bash
# untuned baseline (code defaults)
experiments/cs_kapali_dongu.sh cs2_D4_zikzak_L2_t4 hbb
# proposed method: the main configuration's four settings on top of the code defaults
export FUSION_NIS_GATE=0 CS_ZNCC_BASLANGIC=0.60
export CTRL_SET="MONO_PLAUSIBILITY_GATE=0,GAP_D0_SLOW_M=10,VEL_SLEW_RATE=8"
experiments/cs_kapali_dongu.sh cs2_D4_zikzak_L2_t4 hbb
# Elastic-Tracker, same detector (dis) or ground-truth target (kahin), speed limit 11 m/s
experiments/cs_et_kos_v.sh cs2_D4_zikzak_L2_t4 dis 11.0
experiments/cs_et_kos_v.sh cs2_D4_zikzak_L2_t4 kahin 11.0
# visPlanner, same detector or ground-truth target
experiments/cs_vis_kos.sh cs2_D4_zikzak_L2_t4 dis 11.0
# cross-chain test: our estimate fed to Elastic-Tracker's planner
experiments/cs_et_bizim_kos.sh cs2_D4_zikzak_L2_t4 11.0
# metrics of one run (success, in-view and in-band ratio, out-of-view time)
.venv/bin/python parkur_sistemi/cs_takip_olcut.py parkur_sonuclari/<run folder>
```

The table scripts identify the arm by a suffix of the run folder (`_yama-y7` proposed, no suffix for the untuned
baseline, `_harici-et11` and `_harici-etkahin11` Elastic-Tracker); `parkur_sistemi/cs_tum_tablo.py` and `cs_bc_tablo.py` collect all runs into
`tum_olcut.json` and `bc_olcut.json`.

## Reproducing the paper

Every script reads only `results/` and writes only `build/`; each compares its output with the copy used in the paper.

```bash
# every number of the paper and of this README (ledger, statistics, tables, figure data, abstract, README)
python3 scripts/verify_paper_numbers.py
# the evidence ledger alone (6061 numbers with their source file)
python3 scripts/reproduce_ledger.py
# one table of the paper (main, bigcity, ablation, budget, adpd, stats, families)
python3 scripts/reproduce_tab_main.py
# the data of one figure of the paper (hero, courses, heatmap, gt_rival, bigcity, budget, adpd)
python3 scripts/reproduce_fig_hero.py
# the README tables and figures
python3 scripts/readme_numbers.py --write
python3 scripts/make_readme_figures.py
```

## Repository layout

```text
drone vs drone.py          tracking code: detection, stereo/mono ranging, EKF, view-keeping control
parkur_sistemi/            course runner, metrics, course design, ADPD offline evaluation
experiments/               one-run scripts of every arm
rivals/                    Elastic-Tracker and visPlanner bridges, launch files and patches (see NOTICE.md)
cs_parkurlar_v2.json       Small City courses
cs_parkurlar_bc.json       Big City courses
results/                   result files behind every number of the paper
scripts/evidence/          results -> statistics -> evidence ledger -> LaTeX tables
scripts/figures_data/      evidence ledger -> figure data of the paper
scripts/                   reproduce_*.py, verify_paper_numbers.py, README figures and tables
docs/figures/              README figures (2200 px)
```

## License

MIT for the code in this repository ([LICENSE](LICENSE)). Files in `rivals/` derived from Elastic-Tracker keep its
GPL-3.0 license, and files derived from visPlanner remain subject to its authors' rights; see
[rivals/NOTICE.md](rivals/NOTICE.md).

## Citation

```bibtex
@article{asil_drone_vs_drone,
  author  = {Ufuk ASIL},
  title   = {Stereo-Camera Tracking of a Maneuvering Drone of Unknown Size: Online Width Learning for Hybrid
             Stereo--Mono Ranging with View-Keeping Control},
  journal = {Aerospace Science and Technology},
  note    = {Under review},
  year    = {2026}
}
```

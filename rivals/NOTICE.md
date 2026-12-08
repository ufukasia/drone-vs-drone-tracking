# Third-party code used by the rival arms

This folder does **not** contain the source code of the compared planners. It holds our own bridges between the
simulator and the planners, the launch files we used, and our changes to the authors' code as patches against the
exact upstream commit. Build the planners from their upstream repositories and apply the patches.

| Planner | Upstream repository | Commit | Upstream license | What is here |
|---|---|---|---|---|
| Elastic-Tracker (Ji et al., ICRA 2022) | https://github.com/ZJU-FAST-Lab/Elastic-Tracker | `0a302a2` | GPL-3.0 | `elastic_tracker_0a302a2.patch`, `et_airsim.launch`, bridge, detector publisher, container script, Dockerfile |
| visPlanner (Wang et al., IROS 2021) | https://github.com/ZJU-FAST-Lab/visPlanner | `8ea83df` | none stated in the repository | `visplanner_8ea83df.patch`, `vis_airsim.launch`, bridge, container script |

## Licenses of the files in this folder

* `kopru.py`, `kopru_vis.py`, `dedektor_yayinci.py`, `konteyner_baslat.sh`, `Dockerfile`: written by us, MIT (see `../LICENSE`).
* `elastic_tracker_0a302a2.patch` and `et_airsim.launch` modify or are assembled from Elastic-Tracker files
  (`simulation1.launch`, `mapping.launch`, `planning.launch`, `target_ekf_node.cpp`, `local_sensing`); as derivative
  works of GPL-3.0 code they are distributed under **GPL-3.0**, not MIT.
* `visplanner_8ea83df.patch` and `vis_airsim.launch` modify or are assembled from visPlanner files
  (`advanced_param_tracker.xml`, `run_in_sim_tracker.launch`, `bezier_predict`). The upstream repository states no
  license; all rights in the upstream parts remain with the visPlanner authors. These two files are provided only so
  that the experiment can be reproduced from the authors' code, and are **not** covered by the MIT license of this
  repository.

## What the patches change

* **Elastic-Tracker** (53 lines): `target_ekf_node.cpp` reads the target height and the prediction speed limit as ROS
  parameters (`hedef_yukseklik`, `ekf_vmax`) instead of constants; CUDA rendering in `local_sensing` is switched off.
* **visPlanner** (222 lines): `bezier_predict` uses the dense LAPACK back end of OOQP instead of MA27 (same QP, same
  solver); `local_sensing` builds without CUDA.

Scale adaptations (camera intrinsics, sensing range, map size, speed limit, following distance) are set in the launch
files and are listed with their reasons in the comment block at the top of each launch file.

## Other third-party code

`drone vs drone.py` imports `models.matching` and `models.utils` from
[SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork) (Magic Leap; academic,
non-commercial license). That code is not redistributed here; see the README, section "Installation". The paper's
configuration uses ZNCC stereo matching, so SuperGlue is imported but not used in the reported runs.

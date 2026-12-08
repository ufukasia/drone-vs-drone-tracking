#!/bin/bash
# kullanim: konteyner_baslat.sh <hedef: kahin|dis> [vmax]  -> elastic_tracker konteyneri (arka planda)
H=${1:-kahin}; V=${2:-6.0}
docker rm -f et_kosu >/dev/null 2>&1
docker run -d --name et_kosu --network host \
  -v ${ET_WS:?set ET_WS to an Elastic-Tracker checkout (commit 0a302a2 + patch)}:/ws -v "$(dirname "$(readlink -f "$0")")":/kopru \
  -v ${COLOSSEUM_PYTHONCLIENT:?}:/airsim_client:ro -v "$(dirname "$(readlink -f "$0")")/../../parkur_sonuclari":/sonuc \
  elastic_tracker_kopru:1 bash -c "source /opt/ros/noetic/setup.bash; source /ws/devel/setup.bash; \
   roscore > /kopru/log_core.txt 2>&1 & sleep 4; \
   roslaunch /kopru/et_airsim.launch vmax:=$V ekf:=$([ $H = dis ] && echo true || echo false) ${ET_LAUNCH_EK} > /kopru/log_et.txt 2>&1 & sleep 6; \
   python3 /kopru/kopru.py --hedef $H ${KOPRU_EK} > /kopru/log_kopru.txt 2>&1; sleep 2"

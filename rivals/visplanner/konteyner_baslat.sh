#!/bin/bash
# kullanim: konteyner_baslat.sh <hedef: kahin|dis> <vmax> <ofs_x> <ofs_y> <map_x> <map_y>  -> visPlanner konteyneri (arka planda)
H=${1:-kahin}; V=${2:-11.0}; OX=${3:-0}; OY=${4:-0}; MX=${5:-300}; MY=${6:-120}
docker rm -f vis_kosu >/dev/null 2>&1
docker run -d --name vis_kosu --network host --memory 14g \
  -v ${VIS_WS:?set VIS_WS to a visPlanner checkout (commit 8ea83df + patch)}:/ws_vis -v "$(dirname "$(readlink -f "$0")")":/kopru \
  -v ${COLOSSEUM_PYTHONCLIENT:?}:/airsim_client:ro -v "$(dirname "$(readlink -f "$0")")/../../parkur_sonuclari":/sonuc \
  --entrypoint bash elastic_tracker_kopru:1 -c "source /opt/ros/noetic/setup.bash; source /ws_vis/devel/setup.bash; \
   roscore > /kopru/log_core.txt 2>&1 & sleep 4; \
   roslaunch /kopru/vis_airsim.launch hedef_vmax:=${VIS_HEDEF_VMAX:-5.0} hedef_amax:=${VIS_HEDEF_AMAX:-5.0} vmax:=$V map_x:=$MX map_y:=$MY gercek:=$([ $H = dis ] && echo true || echo false) > /kopru/log_vis.txt 2>&1 & sleep 6; \
   python3 /kopru/kopru_vis.py --hedef $H --ofs $OX $OY --v-sinir $V > /kopru/log_kopru.txt 2>&1; sleep 2"

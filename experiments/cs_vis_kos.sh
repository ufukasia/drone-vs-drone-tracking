#!/bin/bash
# cs_vis_kos.sh <parkur_id> <kahin|dis> [vmax]: visPlanner konteyneri + parkur (harici takipci). Harita kaydirmasi/boyutu rotadan hesaplanir.
P=$1; H=${2:-kahin}; V=${3:-11.0}; cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p parkur_sonuclari; echo $$ > parkur_sonuclari/cs_vis_pid.txt
read OX OY MX MY <<< $(python3 - "$P" <<'PY'
import json, sys, math
r = json.load(open('cs_parkurlar_v2.json'))['parkurlar'][sys.argv[1]]
N = [n['position'] for n in r['nodes']] + [r['follower_start']]
x = [p[0] for p in N]; y = [-p[1] for p in N]          # ROS: x = kuzey, y = -dogu
pay = 40.0
print(round((min(x) + max(x)) / 2, 1), round((min(y) + max(y)) / 2, 1), math.ceil(max(x) - min(x) + 2 * pay), math.ceil(max(y) - min(y) + 2 * pay))
PY
)
echo "$(date '+%m-%d %H:%M:%S') VIS $P $H vmax=$V ofs=($OX,$OY) harita=${MX}x${MY}" >> parkur_sonuclari/cs_vis.log
rivals/visplanner/konteyner_baslat.sh $H $V $OX $OY $MX $MY > /dev/null; sleep 16
if [ "$H" = dis ]; then      # Elastic-Tracker dedektorlu koluyla AYNI yayinci (bizim dedektor, UDP kutu)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DVD_DETECTOR_GPU:-0} PYTHONPATH=${COLOSSEUM_PYTHONCLIENT:?set COLOSSEUM_PYTHONCLIENT to Colosseum/PythonClient} \
    timeout 1300 .venv-msgpack/bin/python rivals/elastic_tracker/dedektor_yayinci.py > parkur_sonuclari/cs_vis_dedektor_$P.out 2>&1 &
  sleep 10
fi
experiments/cs_harici_kos.sh $P
for q in $(pgrep -f "dedektor_yayinci[.]py"); do kill $q; done
docker exec vis_kosu bash -c 'top -bn1 | head -14; p=$(pgrep -f ego_planner_node_tracker | head -1); echo PID $p; which gdb >/dev/null && timeout 20 gdb -p $p -batch -ex "thread apply all bt 12" 2>/dev/null | grep -v "^\[New\|^$" | head -60' > parkur_sonuclari/cs_vis_tani.txt 2>&1
sleep 3; d=$(ls -td parkur_sonuclari/*_${P}_harici | head -1); echo "$H" > $d/rakip_hedef_kaynagi.txt; echo "visPlanner hedef_vmax=${VIS_HEDEF_VMAX:-5.0} hedef_amax=${VIS_HEDEF_AMAX:-5.0} vmax=$V ofs=($OX,$OY) harita=${MX}x${MY}" > $d/rakip_yontem.txt
sed 's/\x1b\[[0-9;]*m//g' rivals/visplanner/log_vis.txt | grep -av "^$" | tail -c 400000 > $d/vis_log.txt 2>/dev/null; cp rivals/visplanner/log_kopru.txt $d/kopru_log.txt 2>/dev/null
docker rm -f vis_kosu > /dev/null 2>&1
echo "VIS_BITTI $P $H $d" >> parkur_sonuclari/cs_vis.log

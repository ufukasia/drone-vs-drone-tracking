#!/bin/bash
# cs_et_kos.sh <parkur_id> <kahin|dis>: Elastic-Tracker konteyneri + (dis ise) ana makine dedektoru + parkur (harici takipci)
P=$1; H=${2:-dis}; cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p parkur_sonuclari; echo $$ > parkur_sonuclari/cs_et_pid.txt
rivals/elastic_tracker/konteyner_baslat.sh $H ${3:-6.0} > /dev/null; sleep 14
if [ "$H" = dis ]; then
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DVD_DETECTOR_GPU:-0} PYTHONPATH=${COLOSSEUM_PYTHONCLIENT:?set COLOSSEUM_PYTHONCLIENT to Colosseum/PythonClient} \
    timeout 1300 .venv-msgpack/bin/python rivals/elastic_tracker/dedektor_yayinci.py > parkur_sonuclari/cs_et_dedektor_$P.out 2>&1 &
  sleep 10
fi
experiments/cs_harici_kos.sh $P
for q in $(pgrep -f "dedektor_yayinci[.]py"); do kill $q; done   # gorev baslamadan biterse yayinci sonsuza bekliyordu
sleep 3; d=$(ls -td parkur_sonuclari/*_${P}_harici | head -1); echo "$H" > $d/rakip_hedef_kaynagi.txt
cp rivals/elastic_tracker/log_et.txt $d/elastic_log.txt 2>/dev/null; cp rivals/elastic_tracker/log_kopru.txt $d/kopru_log.txt 2>/dev/null
docker rm -f et_kosu > /dev/null 2>&1
echo "ET_BITTI $P $H $d" >> parkur_sonuclari/cs_et.log

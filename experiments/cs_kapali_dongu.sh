#!/bin/bash
# cs_kapali_dongu.sh <parkur_id> [kol: hbb|obb|poz_kutu|poz_pnp]: takip kodunu City Sample parkurunda kapali dongu kosar. YOLO/SuperGlue 4060 Ti'de, simulator 3090'da.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p parkur_sonuclari; echo $$ > parkur_sonuclari/cs_kapali_pid.txt
export CS_DEDEKTOR_KOLU=${2:-} PYTHONPATH=${COLOSSEUM_PYTHONCLIENT:?set COLOSSEUM_PYTHONCLIENT to Colosseum/PythonClient} PARKUR_KEEP_RUNS=1000000 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DVD_DETECTOR_GPU:-0} YOLO_OFFLINE=1 MPLBACKEND=Agg
timeout 1500 .venv-msgpack/bin/python parkur_sistemi/run_parkur.py --parkur "$1" --no-plot-show --fast-msgpack > "parkur_sonuclari/cs_kapali_$1${2:+_$2}.out" 2>&1
echo "KAPALI_DONGU_BITTI $1 $2 cikis=$?" >> "parkur_sonuclari/cs_kapali_$1${2:+_$2}.out"

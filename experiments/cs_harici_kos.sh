#!/bin/bash
# cs_harici_kos.sh <parkur_id>: hedef parkuru ucar, takipciyi Elastic-Tracker koprusu surer (konteyner onceden baslatilmis olmali)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p parkur_sonuclari; echo $$ > parkur_sonuclari/cs_harici_pid.txt
export PYTHONPATH=${COLOSSEUM_PYTHONCLIENT:?set COLOSSEUM_PYTHONCLIENT to Colosseum/PythonClient} PARKUR_KEEP_RUNS=1000000
timeout 1200 .venv-msgpack/bin/python parkur_sistemi/run_parkur.py --parkur "$1" --harici-takipci --no-plot-show --fast-msgpack > "parkur_sonuclari/cs_harici_$1.out" 2>&1
echo "HARICI_BITTI $1 cikis=$?" >> "parkur_sonuclari/cs_harici_$1.out"

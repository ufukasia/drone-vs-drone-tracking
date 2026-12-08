#!/bin/bash
# cs_et_bizim_kos.sh <parkur_id> [vmax=11.0]: E2 CAPRAZ ZINCIR (hakem, 08.12.2026). Elastic-Tracker planlayicisi + BIZIM algi/kestirim zincirimizin
# (Y7) hedef durumu. Konteyner: kopru.py --hedef bizim (ekf:=false; konteyner_baslat.sh bizim -> zaten ekf false). Ana makine:
# parkur_sistemi/cs_kestirimci_sarmal.py hedef parkurunu ucurur (cs_harici_kos.sh/run_parkur --harici-takipci'nin yerine; ayni execute()),
# takip kodunu Y7 ayarlariyla YALNIZ algi+kestirim icin calistirir (drone1'e komut GITMEZ) ve kestirimi UDP ile kopruye yollar.
# Ortam (verilmezse Y7 varsayilani): FUSION_NIS_GATE=0 CTRL_SET=Y7 CS_ZNCC_BASLANGIC=0.60 CS_ASL_KOK=asl_v2; KOPRU_EK / ET_LAUNCH_EK konteynere gecer
# (or. KOPRU_EK="--hedef-kayit": <kosu>/rakip_hedef_kestirim.csv = planlayicinin aldigi kestirim + GT).
P=$1; V=${2:-11.0}; cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; mkdir -p parkur_sonuclari; echo $$ > parkur_sonuclari/cs_et_bizim_pid.txt
[ -n "$P" ] || { echo "kullanim: $0 <parkur_id> [vmax]"; exit 2; }
grep -q '"kahin", "dis", "bizim"' rivals/elastic_tracker/kopru.py || {   # kopru --hedef bizim bilmiyorsa konteyner hemen biter
  echo "$(date '+%m-%d %H:%M:%S') HATA kopru.py --hedef bizim desteklemiyor (kopru.py.e2_hazir yerine konmali)" | tee -a parkur_sonuclari/cs_et.log; exit 3; }
: "${FUSION_NIS_GATE=0}"; : "${CTRL_SET=MONO_PLAUSIBILITY_GATE=0,GAP_D0_SLOW_M=10,VEL_SLEW_RATE=8}"
: "${CS_ZNCC_BASLANGIC=0.60}"; : "${CS_ASL_KOK=${DVD_DATA:-data}/asl_v2}"
export FUSION_NIS_GATE CTRL_SET CS_ZNCC_BASLANGIC CS_ASL_KOK
T0=$(date +%s)
rivals/elastic_tracker/konteyner_baslat.sh bizim $V > /dev/null; sleep 14
O="parkur_sonuclari/cs_et_bizim_$P.out"
CS_DEDEKTOR_KOLU=hbb PYTHONPATH=${COLOSSEUM_PYTHONCLIENT:?set COLOSSEUM_PYTHONCLIENT to Colosseum/PythonClient} PARKUR_KEEP_RUNS=1000000 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=${DVD_DETECTOR_GPU:-0} YOLO_OFFLINE=1 MPLBACKEND=Agg \
  timeout 1500 .venv-msgpack/bin/python parkur_sistemi/cs_kestirimci_sarmal.py --parkur "$P" --no-plot-show --fast-msgpack > "$O" 2>&1
echo "BIZIM_KESTIRIMCI_BITTI $P cikis=$?" >> "$O"
sleep 3; d=$(ls -td parkur_sonuclari/*_${P}_harici 2>/dev/null | head -1)
if [ -n "$d" ] && [ -n "$(find "$d" -maxdepth 0 -newermt "@$T0")" ]; then
  echo bizim > "$d/rakip_hedef_kaynagi.txt"; cp "$O" "$d/kestirimci_log.txt"
  cp rivals/elastic_tracker/log_et.txt "$d/elastic_log.txt" 2>/dev/null; cp rivals/elastic_tracker/log_kopru.txt "$d/kopru_log.txt" 2>/dev/null
else
  d="(kosu dizini olusmadi)"
fi
docker rm -f et_kosu > /dev/null 2>&1
echo "ET_BITTI $P bizim $d" >> parkur_sonuclari/cs_et.log

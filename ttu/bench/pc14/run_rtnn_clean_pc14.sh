#!/bin/bash
# RTNN real against stub, CLEAN builds (no probe code), RTX 5090 (pc14), OptiX only. Predictions: model/predictions_5090_batch11.md part 1.
# usage: run_rtnn_clean_pc14.sh REPS   raw to notes/pc14_workloads (noclobber, timestamped); gpucheck before every run; stop at first failure.
set -C; P=/scratch/tgrogers-pc14-disk01/cashman3; source $P/cuda128.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 RTNN_DRAM_GB=11.5958 TMPDIR=$P/tmp
E=$P/eoss; O=$E/notes/pc14_workloads; ts=$(date +%Y%m%dT%H%M%S); D=$P/thirdparty/div1_sm120
for i in $(seq $1); do for r in 0.025 0.05; do for k in real stub; do
  d=$D/rtnn_clean/src/build/bin; [ $k = stub ] && d=$D/rtnn_clean_stub/src/build/bin
  bash $E/notes/pc14_gpucheck.sh >/dev/null || { echo "GPU busy, stop"; exit 3; }; b=$O/clean_${k}_r${r}_${ts}_$i
  (cd $d && timeout -k 2 60 ./optixNSearch -f $D/data/u100000.csv -r $r -k 50 -p 0 -s 0 -m 0 -d 0 > $b.txt 2>&1); rc=$?
  echo "$k r $r rep $i rc $rc $(grep -E 'search compute' $b.txt | tr '\n' ' ')"; [ $rc -eq 0 ] || exit 4
done; done; done
# ncu kernel durations, 3 reps per cell
for i in $(seq $1); do for r in 0.025 0.05; do for k in real stub; do
  d=$D/rtnn_clean/src/build/bin; [ $k = stub ] && d=$D/rtnn_clean_stub/src/build/bin
  bash $E/notes/pc14_gpucheck.sh >/dev/null || { echo "GPU busy, stop"; exit 3; }; b=$O/ncuclean_${k}_r${r}_${ts}_$i
  (cd $d && timeout -k 2 240 ncu --csv --clock-control none --cache-control none --metrics gpu__time_duration.sum ./optixNSearch -f $D/data/u100000.csv -r $r -k 50 -p 0 -s 0 -m 0 -d 0 > $b.csv 2> $b.err); rc=$?
  echo "ncu $k r $r rep $i rc $rc"; [ $rc -eq 0 ] || exit 5
done; done; done

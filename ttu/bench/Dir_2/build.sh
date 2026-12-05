#!/bin/bash
# Four copies of the TrueKNN port (+observer dump) differing only in the ray direction: /var/tmp/cashman3_tk/tkdir/bin/tk_d{0,1,2,3} = +x, +y, +z (the port's own), random.
set -euo pipefail
set +u; source ~/cuda128.sh; set -u
D=/var/tmp/cashman3_tk/tkdir; S=$D/src/s03-trueknn
mkdir -p $D/build $D/bin
for i in 0 1 2 3; do
  (echo "#define TKDIR $i"; cat $S/deviceCode.cu.in) > $S/deviceCode.cu
  if [ ! -f $D/build/Makefile ]; then
    cmake -S $D -B $D/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$HOME/thirdparty/div1/cxx.sh -DOptiX_INSTALL_DIR=$HOME/optix_sdk -DOptiX_ROOT_DIR=$HOME/optix_sdk > $D/cmake.log 2>&1
  fi
  touch $S/deviceCode.cu
  make -C $D/build -j16 sample03-trueknn > $D/make_$i.log 2>&1
  cp $(find $D/build -name sample03-trueknn -type f) $D/bin/tk_d$i
done
sha256sum $D/bin/*

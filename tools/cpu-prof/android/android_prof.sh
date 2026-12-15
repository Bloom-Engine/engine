#!/bin/bash
# usage: android_prof.sh <name> <seconds>   (the game must already be on screen, phone unlocked)
# GAME: the game's folder (required); PKG: the app to profile (required); LIBS: the folder with its
# unstripped library; PROF_OUT: where captures go
set -e
H=$(cd "$(dirname "$0")" && pwd)
S=${PROF_OUT:-$H/../../target/cpu-prof/android}   # captures land here
N=$HOME/Library/Android/sdk/ndk/30.0.14904198
R=${GAME:?set GAME to the game folder}   # the symbols: $R/build/android
export PATH=$HOME/Library/Android/sdk/platform-tools:$PATH
name=$1; secs=${2:-15}
mkdir -p $S/$name && cd $S/$name
python3 $N/simpleperf/app_profiler.py -p ${PKG:?set PKG to the app id} \
  -r "-e cpu-clock -f 1000 -g --duration $secs" -lib ${LIBS:-$R/build/android} -o perf.data > profiler.log 2>&1 || { tail -5 profiler.log; exit 1; }
python3 $N/simpleperf/report_sample.py -i perf.data --symfs binary_cache > samples.txt 2> report.err || true
wc -l samples.txt
python3 -I $H/android_attr.py samples.txt

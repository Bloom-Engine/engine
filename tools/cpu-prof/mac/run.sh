#!/bin/zsh
# usage: run.sh <binary> <name> <warm seconds> <sample seconds> <game args...>
# e.g.   run.sh ./build/game wolf 15 15 --scenario wolf --frames 2400
# Runs the game under the machine-wide game lock and takes a `sample` capture of it
# (build with PERRY_KEEP_SYMBOLS=1). GAME_DIR is where the game runs (its assets/), GAME_LOCK the lock
# file the machine's game runs share: both required.
# Then: attr.py, incl.py, ops.py <capture>.
H=${0:A:h}
S=${PROF_OUT:-$H/../../target/cpu-prof/mac}; mkdir -p $S; S=${S:A}
LOCK=${GAME_LOCK:?set GAME_LOCK to the shared game lock file}
bin=${1:A} name=$2 warm=$3 dur=$4; shift 4
cd ${GAME_DIR:?set GAME_DIR to the game folder} || exit 1
# The inner shell holds the lock, so sampling starts only once the game has it.
exec lockf -k $LOCK /bin/zsh -c '
  S=$1 name=$2 warm=$3 dur=$4 bin=$5; shift 5
  $bin "$@" --mute --perf > $S/$name.log 2>&1 & pid=$!
  sleep $warm
  echo "sample start $(date +%H:%M:%S) load $(sysctl -n vm.loadavg)"
  sample $pid $dur 1 -mayDie -file $S/$name.sample > /dev/null 2>&1
  wait $pid; echo "exit $?"
  grep -E PERF $S/$name.log | tail -3 | cut -c1-600
' run $S $name $warm $dur $bin "$@"

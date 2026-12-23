#!/usr/bin/env bash
# -----------------------------------------------------------------------------
#  build.sh -- build bf2d without CMake, only when something has changed.
#
#  A fingerprint of the code is kept beside the binaries: every source file and
#  header, this script, and the build mode and target.  When it
#  matches the last successful build, nothing is compiled and the script ends
#  in a second or two -- so running a case, or a VS Code task that builds
#  first, does not cost a rebuild.  The fingerprint is a hash of the file
#  CONTENTS, not of file times: restoring an older copy of the code (whose
#  files keep their old timestamps) still counts as a change.
#
#  When anything has changed, EVERY translation unit is rebuilt.  Partial
#  rebuilds are not offered on purpose: the solver passes structs such as
#  PlantPrediction by value across translation units, so recompiling only the
#  file whose header changed leaves the others reading the old layout.  That
#  failure mode is silent until it segfaults somewhere unrelated, which costs
#  far more than the minute a full rebuild takes.
#
#  Release builds go to build/, debug builds (--debug, what F5 uses) to
#  build-debug/.  Sharing one folder meant a debugging session left an -O0
#  bf2d_run.exe in build/, several times slower, for every run after it.
#
#  Usage:  ./build.sh [--debug] [--no-tests] [--force]
#            --debug     -O0 -g, into build-debug/
#            --no-tests  build the solver only
#            --force     rebuild even if nothing has changed
# -----------------------------------------------------------------------------
set -euo pipefail
export LC_ALL=C          # fixed file order in the fingerprint, whatever the locale

# Starting a process costs a quarter of a second or more on the Windows
# machines this runs on (security scanning), so the up-to-date check below
# starts as few as it can: the compiler once, then md5sum twice -- not a
# process per file, which made the check take 7-9 s instead of 1-2.

CXX="${CXX:-g++}"
STD="-std=c++17 -fopenmp"   # per-cell property loops run in parallel
WARN="-Wall -Wextra -Wpedantic"
OPT="-O2"
OUT="build"
BUILD_TESTS=1
FORCE=0

# Link the runtime statically.  A default MinGW link leaves the binary needing
# libstdc++-6.dll, libgcc_s_seh-1.dll and libwinpthread-1.dll from the
# toolchain's bin directory, so the executable dies with an access violation --
# and no error message -- the moment that directory is off PATH or the
# toolchain is uninstalled.  That is a miserable failure to diagnose from the
# symptom, and the binaries are small enough that there is no reason to accept
# it.  Statically linked, bf2d_run.exe is self-contained and runs anywhere.
LDFLAGS=""
MACHINE="$($CXX -dumpmachine 2>/dev/null || true)"
case "$MACHINE" in
  *mingw*|*msys*|*cygwin*)
    LDFLAGS="-static -static-libgcc -static-libstdc++" ;;
esac

for arg in "$@"; do
  case "$arg" in
    --debug)    OPT="-O0 -g"; OUT="build-debug" ;;
    --no-tests) BUILD_TESTS=0 ;;
    --force)    FORCE=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

case "$0" in */*) cd "${0%/*}" ;; esac
[ -d "$OUT" ] || mkdir -p "$OUT"
STAMP="$OUT/.build-stamp"

# ---- Is the last build still current? ---------------------------------------
# One hash per file (so a renamed, added or deleted file counts too), then one
# hash of that list together with the build mode and target.
HASH=md5sum
command -v md5sum >/dev/null 2>&1 || HASH=cksum
fingerprint() {
  { echo "flags: $STD $OPT $WARN $LDFLAGS target: $MACHINE"
    $HASH build.sh include/bf2d/*.hpp src/*.cpp apps/main.cpp tests/test_main.cpp
  } | $HASH
}
have() { [ -f "$OUT/$1" ] || [ -f "$OUT/$1.exe" ]; }

FP="$(fingerprint)"
FP="${FP%% *}"

up_to_date() {
  [ "$FORCE" -eq 0 ] || return 1
  [ -f "$STAMP" ] || return 1
  have bf2d_run || return 1
  local stamp_fp="" stamp_tests=""
  read -r stamp_fp stamp_tests < "$STAMP" || true
  [ "$stamp_fp" = "$FP" ] || return 1
  if [ "$BUILD_TESTS" -eq 1 ]; then
    [ "$stamp_tests" = "tests=1" ] || return 1
    have bf2d_tests || return 1
  fi
  return 0
}

if up_to_date; then
  echo "==> up to date: no source has changed since the last build in $OUT/"
  echo "    (./build.sh --force rebuilds anyway)"
  exit 0
fi

# ---- Full rebuild --------------------------------------------------------------
trap 'echo "==> build FAILED.  If the message above is \"Permission denied\" on a .exe,
    that program is still running (a solve in progress): Windows will not let a
    running executable be replaced.  Let it finish, or copy it elsewhere to run." >&2' ERR

rm -f "$STAMP" "$OUT"/*.o
# A solver-only build leaves no test binary of the old code lying around.
if [ "$BUILD_TESTS" -eq 0 ]; then rm -f "$OUT/bf2d_tests" "$OUT/bf2d_tests.exe"; fi

echo "==> compiling library (${OPT}) into $OUT/"
pids=()
for f in src/*.cpp; do   # one compiler per source file, side by side
  $CXX $STD $OPT $WARN -Iinclude -c "$f" -o "$OUT/$(basename "${f%.cpp}").o" & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done   # set -e: a failed file stops the build

echo "==> linking bf2d_run"
$CXX $STD $OPT $WARN -Iinclude apps/main.cpp "$OUT"/*.o $LDFLAGS -o "$OUT/bf2d_run"

if [ "$BUILD_TESTS" -eq 1 ]; then
  echo "==> linking bf2d_tests"
  $CXX $STD $OPT $WARN -Iinclude tests/test_main.cpp "$OUT"/*.o $LDFLAGS -o "$OUT/bf2d_tests"
fi

# Written last, so a build that failed part-way is never taken as current.
echo "$FP tests=$BUILD_TESTS" > "$STAMP"

echo "==> done in ${SECONDS} s"
ls -la "$OUT"/bf2d_* 2>/dev/null || true

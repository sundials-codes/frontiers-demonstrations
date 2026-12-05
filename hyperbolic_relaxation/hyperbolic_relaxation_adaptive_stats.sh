#!/bin/bash
# Regenerates the excel file for the adaptive runs of the hyperbolic relaxation example
# (reference solutions from statistics, or generated if not there or with --new-refs) and copies it into statistics/hyperbolic-relaxation (overriding the file there).
# Optional: --threads N (default 1), the number of runs at the same time (use 1 for meaningful runtimes).
# Optional: --new-refs, regenerate the reference solutions and copy them into statistics (overriding the files there).
# Run hyperbolic_relaxation_efficiency_plots.sh afterwards to make the efficiency plots.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/hyperbolic-relaxation"

REFS="hyperbolic_relaxation_reference_solution.out"

# --new-refs is handled here, the other options (e.g. --threads N) are passed to the python script
NEW_REFS=0
ARGS=()
for a in "$@"; do
  if [ "$a" = "--new-refs" ]; then NEW_REFS=1; else ARGS+=("$a"); fi
done

# the reference solution in statistics is used, unless --new-refs is given or it is not there;
# a generated reference solution is copied into statistics (overriding the files there)
HAVE_REFS=1
for f in $REFS; do
  if [ ! -f "$STATS_DIR/$f" ]; then HAVE_REFS=0; fi
done
if [ "$NEW_REFS" = 0 ] && [ "$HAVE_REFS" = 1 ]; then
  echo -e "Using the reference solution in $STATS_DIR \n"
  for f in $REFS; do cp "$STATS_DIR/$f" .; done
else
  echo -e "Generating reference solution for the hyperbolic equation with stiff relaxation. \n"
  python3 runtests_hyperbolic_relaxation_refSol.py
  mkdir -p "$STATS_DIR"
  for f in $REFS; do cp "$f" "$STATS_DIR/"; done
fi

echo -e "Generating stats for the adaptive runs. \n"
python3 runtests_hyperbolic_relaxation.py adaptive "${ARGS[@]}"

mkdir -p "$STATS_DIR"
cp hyperbolic_relaxation_stats_adaptive.xlsx "$STATS_DIR/"
echo -e "Excel file for the adaptive runs copied to $STATS_DIR \n"

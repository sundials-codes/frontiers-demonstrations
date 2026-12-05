#!/bin/bash
# Regenerates the excel files for the adaptive runs of the population density example and copies them
# into statistics/population (overriding the files there).
#   1. reference solutions from statistics (generated if not there or with --new-refs)
#   2. MODE = uncheckedSMOOTH (fixed and adaptive runs, bisection and final-time plots)
#   3. MODE = ssp for the adaptive runs only (no efficiency plots)
# Optional: --threads N (default 1), the number of cases run at the same time (use 1 for meaningful runtimes).
# Optional: --new-refs, regenerate the reference solutions and copy them into statistics (overriding the files there).
# Run population_efficiency_plots.sh afterwards to make the efficiency plots.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/population"

REFS="referenceSoln_population_diffk0.txt referenceSoln_population_diffk02.txt referenceSoln_population_diffk04.txt"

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
  echo -e "Generating reference solutions for each diffusion coefficient. \n"
  python3 runtests_population_refSol.py
  mkdir -p "$STATS_DIR"
  for f in $REFS; do cp "$f" "$STATS_DIR/"; done
fi

echo -e "Step 1: MODE = uncheckedSMOOTH (bisection runs and final-time plots). \n"
python3 runtests_population.py uncheckedSMOOTH "${ARGS[@]}"

# the fixed rows of bisection_ssp_final_brackets.xlsx are taken from statistics/population
if [ -f "$STATS_DIR/bisection_ssp_final_brackets.xlsx" ]; then
  cp "$STATS_DIR/bisection_ssp_final_brackets.xlsx" .
fi

echo -e "Step 2: MODE = ssp, adaptive runs only (uses the TAU values set in runtests_population.py). \n"
python3 runtests_population.py ssp adaptive "${ARGS[@]}"

mkdir -p "$STATS_DIR"
cp population_runs_with_bisection.xlsx bisection_initial_brackets.xlsx bisection_final_brackets.xlsx \
   population_ssp_runs_with_bisection_adaptive.xlsx bisection_ssp_final_brackets.xlsx "$STATS_DIR/"
echo -e "Excel files for the adaptive runs copied to $STATS_DIR \n"

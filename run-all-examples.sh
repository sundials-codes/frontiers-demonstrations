#!/bin/bash
# This script generates all results for examples: for each example, the stats for the fixed and adaptive runs
# (excel files), the efficiency plots and the other plots in the paper, using the reference solutions in the
# statistics folder (generated if they are not there or with --new-refs).
# The excel files are copied into the statistics folder, overwriting the files there.
# Optional: --threads N (default 1), the number of runs at the same time in the test scripts (use 1 for meaningful
# runtimes in the runtime efficiency plots). A failed run is recorded as failed in the excel files and does not stop
# this script; any other error (e.g. a missing executable or reference solution) stops it.
# Optional: --new-refs, regenerate the reference solutions and copy them into the statistics folder (overwriting the
# files there).
set -e
cd "$(dirname "$0")"

# --new-refs is handled here, the other options (e.g. --threads N) are passed to the python scripts
NEW_REFS=0
ARGS=()
for a in "$@"; do
  if [ "$a" = "--new-refs" ]; then NEW_REFS=1; else ARGS+=("$a"); fi
done

# the reference solutions in statistics are used, unless --new-refs is given or they are not there;
# generated reference solutions are copied into statistics (overwriting the files there)
#   $1: statistics folder, $2: python script that generates them, $3 ...: reference solution files
get_reference_solutions () {
  local dir="$1" script="$2" have=1 f
  shift 2
  for f in "$@"; do
    if [ ! -f "$dir/$f" ]; then have=0; fi
  done
  if [ "$NEW_REFS" = 0 ] && [ "$have" = 1 ]; then
    echo -e "Using the reference solution in $dir \n"
    for f in "$@"; do cp "$dir/$f" .; done
  else
    echo -e "Generating the reference solution ($script). \n"
    python3 "$script"
    mkdir -p "$dir"
    for f in "$@"; do cp "$f" "$dir/"; done
  fi
}

echo -e "Generating stats for the linear advection reaction example. \n"

echo -e "Reference solution for each sigma value. \n"
get_reference_solutions ../statistics/linear-advection-reaction runtests_linear_adv_rec_refSol.py \
  refSoln_linear_adv_rec_pulseP1.txt refSoln_linear_adv_rec_pulseP02.txt

echo -e "Generating all stats and saving in an excel file as well as plots.\n"
python3 runtests_linear_adv_rec.py "${ARGS[@]}"

echo -e "Copying the excel files to statistics/linear-advection-reaction. \n"
mkdir -p ../statistics/linear-advection-reaction
cp linear_adv_rec_stats_fixed.xlsx linear_adv_rec_stats_adaptive.xlsx ../statistics/linear-advection-reaction/

echo -e "Plotting the reference solution for sigma = 0.1 and sigma = 0.02. \n"
bash linear_adv_rec_refSol_plots.sh

echo -e "Run tests for the linear advection-reaction example completed!\n"

# ----------------------------------------------------------------------------
echo -e "Generating stats for the population density example. \n"

echo -e "Reference solutions for each diffusion coefficient. \n"
get_reference_solutions ../statistics/population runtests_population_refSol.py \
  referenceSoln_population_diffk0.txt referenceSoln_population_diffk02.txt referenceSoln_population_diffk04.txt

echo -e "Generating all stats and saving in an excel file. \n"
echo -e "  Step 1: MODE = uncheckedSMOOTH (bisection runs and final-time plots). \n"
python3 runtests_population.py uncheckedSMOOTH "${ARGS[@]}"

echo -e "  Step 2: MODE = ssp (uses the TAU values set in runtests_population.py). \n"
python3 runtests_population.py ssp "${ARGS[@]}"

echo -e "Copying the excel files to statistics/population. \n"
mkdir -p ../statistics/population
cp population_runs_with_bisection.xlsx bisection_initial_brackets.xlsx bisection_final_brackets.xlsx \
   population_ssp_runs_with_bisection_fixed.xlsx population_ssp_runs_with_bisection_adaptive.xlsx \
   bisection_ssp_final_brackets.xlsx ../statistics/population/

echo -e "Plotting the final-time solution of SSP423 (fixed time steps). \n"
bash population_finalSoln_plots.sh

echo -e "Run tests for the population density example completed!\n"

# ----------------------------------------------------------------------------
echo -e "Generating stats for the hyperbolic relaxation example. \n"

echo -e "Reference solution for the hyperbolic equation with stiff relaxation. \n"
get_reference_solutions ../statistics/hyperbolic-relaxation runtests_hyperbolic_relaxation_refSol.py \
  hyperbolic_relaxation_reference_solution.out

echo -e "Generating all stats and saving in an excel file as well as plots. \n"
python3 runtests_hyperbolic_relaxation.py "${ARGS[@]}"

echo -e "Copying the excel files to statistics/hyperbolic-relaxation. \n"
mkdir -p ../statistics/hyperbolic-relaxation
cp hyperbolic_relaxation_stats_fixed.xlsx hyperbolic_relaxation_stats_adaptive.xlsx ../statistics/hyperbolic-relaxation/

echo -e "Plotting the final-time solution of SSP423 (adaptive, rtol = 1e-8). \n"
bash hyperbolic_relaxation_finalSoln_plots.sh

echo -e "Plotting the step size history of SSP423 (needs hyperbolic_relaxation_logging). \n"
if [ -x hyperbolic_relaxation_logging ]; then
  bash hyperbolic_relaxation_stepsize_plots.sh
else
  echo -e "Skipping the step size history plots: hyperbolic_relaxation_logging not found in bin (see the README). \n"
fi

echo -e "Run tests for the hyperbolic relaxation example completed!\n"

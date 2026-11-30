#!/bin/bash
# Makes the efficiency plots of the population density example from the excel files in statistics/population:
#   population_ssp_runs_with_bisection_fixed.xlsx and population_ssp_runs_with_bisection_adaptive.xlsx
# These are either the provided files or the ones written by population_adaptive_stats.sh / population_fixed_stats.sh.
# Plots are made for d = 0.02 and d = 0.04 only.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/population"

for f in population_ssp_runs_with_bisection_fixed.xlsx population_ssp_runs_with_bisection_adaptive.xlsx; do
  if [ ! -f "$STATS_DIR/$f" ]; then
    echo "Error: $STATS_DIR/$f not found."
    exit 1
  fi
  cp "$STATS_DIR/$f" .
done

echo -e "Generating the efficiency plots for the population density example (d = 0.02 and d = 0.04). \n"
python3 runtests_population.py plots diffk02 diffk04
echo -e "Efficiency plots for the population density example completed!\n"

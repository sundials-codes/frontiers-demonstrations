#!/bin/bash
# Makes the efficiency plots of the population density example from the excel files in statistics/population:
#   population_ssp_runs_with_bisection_fixed.xlsx and population_ssp_runs_with_bisection_adaptive.xlsx
# These are either the provided files or the ones written by population_adaptive_stats.sh / population_fixed_stats.sh.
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

echo -e "Generating the efficiency plots for the population density example. \n"
python3 runtests_population.py plots
echo -e "Efficiency plots for the population density example completed!\n"

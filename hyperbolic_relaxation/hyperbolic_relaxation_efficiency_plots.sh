#!/bin/bash
# Makes the efficiency plots of the hyperbolic relaxation example from the excel files in
# statistics/hyperbolic-relaxation: hyperbolic_relaxation_stats_fixed.xlsx and hyperbolic_relaxation_stats_adaptive.xlsx
# These are either the provided files or the ones written by hyperbolic_relaxation_adaptive_stats.sh / hyperbolic_relaxation_fixed_stats.sh.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/hyperbolic-relaxation"

for f in hyperbolic_relaxation_stats_fixed.xlsx hyperbolic_relaxation_stats_adaptive.xlsx; do
  if [ ! -f "$STATS_DIR/$f" ]; then
    echo "Error: $STATS_DIR/$f not found."
    exit 1
  fi
  cp "$STATS_DIR/$f" .
done

echo -e "Generating the efficiency plots for the hyperbolic relaxation example. \n"
python3 runtests_hyperbolic_relaxation.py plots
echo -e "Efficiency plots for the hyperbolic relaxation example completed!\n"

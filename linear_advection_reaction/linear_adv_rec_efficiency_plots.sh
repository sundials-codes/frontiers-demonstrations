#!/bin/bash
# Makes the efficiency plots of the linear advection-reaction example from the excel files in
# statistics/linear-advection-reaction: linear_adv_rec_stats_fixed.xlsx and linear_adv_rec_stats_adaptive.xlsx
# These are either the provided files or the ones written by linear_adv_rec_adaptive_stats.sh / linear_adv_rec_fixed_stats.sh.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/linear-advection-reaction"

for f in linear_adv_rec_stats_fixed.xlsx linear_adv_rec_stats_adaptive.xlsx; do
  if [ ! -f "$STATS_DIR/$f" ]; then
    echo "Error: $STATS_DIR/$f not found."
    exit 1
  fi
  cp "$STATS_DIR/$f" .
done

echo -e "Generating the efficiency plots for the linear advection-reaction example. \n"
python3 runtests_linear_adv_rec.py plots
echo -e "Efficiency plots for the linear advection-reaction example completed!\n"

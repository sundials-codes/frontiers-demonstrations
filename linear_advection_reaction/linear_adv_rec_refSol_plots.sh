#!/bin/bash
# Plots the u-component of the reference solution at the initial and final time for sigma = 0.1 and sigma = 0.02:
#   linear-advection-reaction-u-ref-sol-sigma-p1.png and linear-advection-reaction-u-ref-sol-sigma-p02.png
# The reference solutions in statistics/linear-advection-reaction are used; they are generated first (and copied
# there) if they are not there.
set -e
cd "$(dirname "$0")"
STATS_DIR="../statistics/linear-advection-reaction"
REFS="refSoln_linear_adv_rec_pulseP1.txt refSoln_linear_adv_rec_pulseP02.txt"

HAVE_REFS=1
for f in $REFS; do
  if [ ! -f "$STATS_DIR/$f" ]; then HAVE_REFS=0; fi
done
if [ "$HAVE_REFS" = 1 ]; then
  echo -e "Using the reference solution in $STATS_DIR \n"
  for f in $REFS; do cp "$STATS_DIR/$f" .; done
else
  echo -e "Generating reference solution for each sigma value. \n"
  python3 runtests_linear_adv_rec_refSol.py
  mkdir -p "$STATS_DIR"
  for f in $REFS; do cp "$f" "$STATS_DIR/"; done
fi

echo -e "Plotting the reference solution for sigma = 0.1 and sigma = 0.02. \n"
python3 plot_linear_adv_rec.py refSoln_linear_adv_rec_pulseP1.txt  --plot linear-advection-reaction-u-ref-sol-sigma-p1.png
python3 plot_linear_adv_rec.py refSoln_linear_adv_rec_pulseP02.txt --plot linear-advection-reaction-u-ref-sol-sigma-p02.png
echo -e "Reference solution plots completed!\n"

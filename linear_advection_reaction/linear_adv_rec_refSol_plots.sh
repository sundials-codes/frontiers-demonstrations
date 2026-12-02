#!/bin/bash
# Plots the u-component of the reference solution at the initial and final time for sigma = 0.1 and sigma = 0.02:
#   linear-advection-reaction-u-ref-sol-sigma-p1.png and linear-advection-reaction-u-ref-sol-sigma-p02.png
# The reference solutions are generated first if they are not in bin.
set -e
cd "$(dirname "$0")"

if [ ! -f refSoln_linear_adv_rec_pulseP1.txt ] || [ ! -f refSoln_linear_adv_rec_pulseP02.txt ]; then
  echo -e "Generating reference solution for each sigma value. \n"
  python3 runtests_linear_adv_rec_refSol.py
fi

echo -e "Plotting the reference solution for sigma = 0.1 and sigma = 0.02. \n"
python3 plot_linear_adv_rec.py refSoln_linear_adv_rec_pulseP1.txt  --plot linear-advection-reaction-u-ref-sol-sigma-p1.png
python3 plot_linear_adv_rec.py refSoln_linear_adv_rec_pulseP02.txt --plot linear-advection-reaction-u-ref-sol-sigma-p02.png
echo -e "Reference solution plots completed!\n"

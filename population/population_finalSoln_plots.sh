#!/bin/bash
# Plots the solution at the final time t = 10 for SSP423 with fixed time steps:
#   d = 0.02: dt = 0.6665 (ssp-smooth) and dt = 0.8246 (positivity)
#   d = 0.04: dt = 0.6249 (ssp-smooth) and dt = 0.8911 (positivity)
# Saved as finalSoln_<kname>_fixed_SSP423_<dt>.png
# The reference solutions are generated first if they are not in bin.
set -e
cd "$(dirname "$0")"

if [ ! -f referenceSoln_population_diffk0.txt ] || [ ! -f referenceSoln_population_diffk02.txt ] || [ ! -f referenceSoln_population_diffk04.txt ]; then
  echo -e "Generating reference solutions for each diffusion coefficient. \n"
  python3 runtests_population_refSol.py
fi

SSP423="./population --dirk_table ARKODE_SSP_ESDIRK_4_2_3 --erk_table ARKODE_SSP_ERK_4_2_3"

# run SSP423 with a fixed step size and plot the final-time solution (same run options as runtests_population.py)
#   $1: diffusion coefficient name, $2: diffusion coefficient, $3: fixed step size
plot_final_solution () {
  rm -f population.txt
  echo "Running: $SSP423 --fixed_h $3 --k $2"
  $SSP423 --fixed_h "$3" --k "$2" > /dev/null
  python3 plot_population.py "finalSoln_$1_fixed_SSP423_$(printf '%.4e' "$3").png" "" "" notitle
}

plot_final_solution diffk02 2.000000e-02 6.665000e-01
plot_final_solution diffk02 2.000000e-02 8.246000e-01
plot_final_solution diffk04 4.000000e-02 6.249000e-01
plot_final_solution diffk04 4.000000e-02 8.911000e-01

echo -e "Final-time solution plots for SSP423 completed!\n"

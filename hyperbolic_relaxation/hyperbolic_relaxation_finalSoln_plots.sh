#!/bin/bash
# Plots density, velocity, pressure and internal energy difference at the final time t = 0.08 for SSP423 with
# adaptive time stepping, rtol = 1e-8, together with the reference solution (figure 10 of the paper):
#   hyperbolic_relaxation_final_density.png, hyperbolic_relaxation_final_velocity.png,
#   hyperbolic_relaxation_final_pressure.png, hyperbolic_relaxation_final_energy.png
# The reference solution is generated first if it is not in bin.
set -e
cd "$(dirname "$0")"

if [ ! -f hyperbolic_relaxation_reference_solution.out ]; then
  echo -e "Generating reference solution for the hyperbolic equation with stiff relaxation. \n"
  python3 runtests_hyperbolic_relaxation_refSol.py
fi

# same run options as runtests_hyperbolic_relaxation.py
SSP423="./hyperbolic_relaxation --dirk_table ARKODE_SSP_ESDIRK_4_2_3 --erk_table ARKODE_SSP_ERK_4_2_3 --output 2"

rm -f hyperbolic_relaxation.out
echo "Running: $SSP423 --rtol 1.000000e-08"
$SSP423 --rtol 1.000000e-08 > /dev/null

echo -e "Plotting the final-time solution with the reference solution. \n"
python3 plot_hyperbolic_relaxation.py hyperbolic_relaxation.out
echo -e "Final-time solution plots for SSP423 completed!\n"

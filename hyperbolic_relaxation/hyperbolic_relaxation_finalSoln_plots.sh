#!/bin/bash
# Plots density, velocity, pressure and internal energy difference at the final time t = 0.08 for SSP423 with
# adaptive time stepping, rtol = 1e-8, together with the reference solution (figure 10 of the paper):
#   hyperbolic_relaxation_final_density.png, hyperbolic_relaxation_final_velocity.png,
#   hyperbolic_relaxation_final_pressure.png, hyperbolic_relaxation_final_energy.png
# The reference solution in statistics/hyperbolic-relaxation is used; it is generated first (and copied there) if it
# is not there.
set -eo pipefail
cd "$(dirname "$0")"
STATS_DIR="../statistics/hyperbolic-relaxation"
REF="hyperbolic_relaxation_reference_solution.out"

if [ -f "$STATS_DIR/$REF" ]; then
  echo -e "Using the reference solution in $STATS_DIR \n"
  cp "$STATS_DIR/$REF" .
else
  echo -e "Generating reference solution for the hyperbolic equation with stiff relaxation. \n"
  python3 runtests_hyperbolic_relaxation_refSol.py
  mkdir -p "$STATS_DIR"
  cp "$REF" "$STATS_DIR/"
fi

# same run options as runtests_hyperbolic_relaxation.py
SSP423="./hyperbolic_relaxation --dirk_table ARKODE_SSP_ESDIRK_4_2_3 --erk_table ARKODE_SSP_ERK_4_2_3 --output 2"

# hyperbolic_relaxation prints the name of its solution file, which is kept in bin
echo "Running: $SSP423 --rtol 1.000000e-08"
OUTFILE=$($SSP423 --rtol 1.000000e-08 | sed -n 's/^Solution output file: //p')
if [ -z "$OUTFILE" ]; then
  echo "Error: hyperbolic_relaxation did not report its solution file."
  exit 1
fi

echo -e "Plotting the final-time solution with the reference solution. \n"
python3 plot_hyperbolic_relaxation.py "$OUTFILE" --plots
echo -e "Final-time solution plots for SSP423 completed!\n"

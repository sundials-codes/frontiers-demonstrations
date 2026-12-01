#!/bin/bash
# Plots the step size history of SSP423 with adaptive time stepping, rtol = 1e-8, compared with the fixed step
# size dt = 0.01/2^17 = 7.62939453e-8:
#   stepsize-history-SSP423.png            full run, step size vs time
#   stepsize-history-zoomed-in-SSP423.png  0.007 <= t <= 0.0075, step size vs step number
# Uses log_example.py from this repository (installed in bin) and the suntools package from SUNDIALS
# (default: deps/sundials/tools; set SUNTOOLS_DIR to use another SUNDIALS tools folder).
#
# NOTE: these plots need hyperbolic_relaxation_logging, which is built only when this repository is built
# against a SUNDIALS install with logging level 3 (info) or higher (see the README). The timing runs use
# hyperbolic_relaxation, built against a SUNDIALS install without logging.
set -e
cd "$(dirname "$0")"

SUNTOOLS_DIR="${SUNTOOLS_DIR:-../deps/sundials/tools}"
if [ ! -d "$SUNTOOLS_DIR/suntools" ]; then
  echo "Error: suntools not found in $SUNTOOLS_DIR. Set SUNTOOLS_DIR to the tools folder of your SUNDIALS source."
  exit 1
fi

if [ ! -x hyperbolic_relaxation_logging ]; then
  echo "Error: hyperbolic_relaxation_logging not found in bin. Build this repository against a SUNDIALS install"
  echo "       with -DSUNDIALS_LOGGING_LEVEL=3 (see the README)."
  exit 1
fi

# run SSP423 with the SUNDIALS logger writing to sun.log
rm -f sun.log
echo "Running: SUNLOGGER_INFO_FILENAME=sun.log ./hyperbolic_relaxation_logging --dirk_table ARKODE_SSP_ESDIRK_4_2_3 --erk_table ARKODE_SSP_ERK_4_2_3 --rtol 1e-8 --output 2"
SUNLOGGER_INFO_FILENAME=sun.log ./hyperbolic_relaxation_logging --dirk_table ARKODE_SSP_ESDIRK_4_2_3 --erk_table ARKODE_SSP_ERK_4_2_3 --rtol 1e-8 --output 2 > /dev/null

if [ ! -s sun.log ]; then
  echo "Error: sun.log was not written. hyperbolic_relaxation_logging must be built against a SUNDIALS install"
  echo "       with -DSUNDIALS_LOGGING_LEVEL=3 (or higher)."
  exit 1
fi

echo -e "Plotting the step size history. \n"
PYTHONPATH="$SUNTOOLS_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 log_example.py sun.log --fixed-dt 7.62939453e-8 --logy \
  --save stepsize-history-SSP423.png
PYTHONPATH="$SUNTOOLS_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 log_example.py sun.log --step-number --time-range 0.007 0.0075 \
  --fixed-dt 7.62939453e-8 --logy --save stepsize-history-zoomed-in-SSP423.png
echo -e "Step size history plots for SSP423 completed!\n"

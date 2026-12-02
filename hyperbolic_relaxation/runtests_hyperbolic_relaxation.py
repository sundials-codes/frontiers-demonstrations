#!/usr/bin/env python
#------------------------------------------------------------------------------------------------------------------------------------
# Programmer(s):  Sylvia Amihere @ UMBC
#------------------------------------------------------------------------------------------------------------------------------------
# ReadME: This scripts runs the different imex schemes, using either adaptive or fixed time stepping.
#         The stats for the fixed runs and the adaptive runs are stored in two separate excel files.
#         Optional argument: "adaptive" (adaptive runs only), "fixed" (fixed runs only) or "plots" (efficiency plots only,
#         from the two excel files). With no argument, everything is run.
#         Optional "--threads N" (default 1): number of runs at the same time. The runtimes (used in the runtime
#         efficiency plots) are only meaningful with one thread, since runs at the same time compete for resources.
#-------------------------------------------------------------------------------------------------------------------------------------

# imports
import pandas as pd
import subprocess
import time
import shutil
import shlex
import sys, os
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
import itertools
from itertools import cycle
from matplotlib.gridspec import GridSpec
from math import log10, floor

# utility routine to run a test, storing the run options and solver statistics
def runtest(solver, modetype, runV):
    """
    This function runs the hyperbolic equation with relaxation using either fixed or adaptive time
    stepping with different parameters and returns the stats

    Input: solver:            imex scheme to run
           modetype (string): adaptive or fixed time stepping
           runV:              rtol (adaptive) or fixed_h (fixed)

    Output: returns the statistics. A failed run (nonzero exit code, SUNDIALS failure, or
            error computation failure) is recorded with ReturnCode = 1.
    """
    stats = {'Runtype': modetype,'ReturnCode': 0, 'IMEX_method': solver['name'], 'runVal': runV, 'runtime':0.0, 
             'Steps': 0, 'StepAttempts': 0, 'ErrTestFails': 0, 'Explicit_RHS': 0, 'Implicit_RHS': 0, 'Implicit_solves': 0, 
             'err_rho': 0.0, 'err_vel': 0.0, 'err_et': 0.0, 'err_prz': 0.0, 'avg_dt':0.0}

    if (modetype == "adaptive"):
        runcommand = " %s  --rtol %e  " % (solver['exe'], runV)
    elif (modetype == "fixed"):
        runcommand = " %s  --fixed_h %e  " % (solver['exe'], runV)
    
    start_time = time.time()
    result = subprocess.run(shlex.split(runcommand), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    end_time = time.time()
    length_time = end_time - start_time
    stats['Runtype']        = modetype
    stats['runtime']        = length_time

    stdout_lines = result.stdout.decode().split('\n')
    stderr_lines = result.stderr.decode().split('\n')

    # the executable prints the name of its output file
    solfile = None
    for line in stdout_lines:
        if line.startswith("Solution output file:"):
            solfile = line.split(':', 1)[1].strip()

    # If the run failed: nonzero exit code, SUNDIALS failure, or no output file
    sundials_failed = (result.returncode != 0) or (solfile is None)
    for line in stderr_lines:
        if (("test failed repeatedly" in line) or ("mxstep steps taken before reaching tout" in line)
            or ("ERROR: ARKodeEvolve" in line)):
            sundials_failed = True
    if sundials_failed == True:
        print("Running: " + runcommand + " FAILED (exit code %d)" % result.returncode)
        stats['ReturnCode']      = 1
        stats['runtime']         = 0     # runtime should be 0 is test failed

    # If SUNDIALS did not fail
    else:
        print("Running: " + runcommand + " SUCCESS")
        for line in stdout_lines:
            txt = line.split()
            if ("Steps" in txt):
                stats['Steps'] = int(txt[2])
            elif (("Step" in txt) and ("attempts" in txt)):
                stats['StepAttempts'] = int(txt[3])
            elif (("Error" in txt) and ("fails" in txt)):
                stats['ErrTestFails'] = float(txt[4])
            elif (("Explicit" in txt) and ("RHS" in txt)):
                stats['Explicit_RHS'] = int(txt[5])       #right hand side evaluations for explicit method
            elif (("Implicit" in txt) and ("RHS" in txt)):
                stats['Implicit_RHS'] = int(txt[5])       #right hand side evaluations for implicit method

        if stats['StepAttempts'] > 0:
            stats['avg_dt'] = (0.08 - 0.0) / stats['StepAttempts'] 

        # number of implicit solves for each method
        if (solver['name']== 'SSP212'):
            stats['Implicit_solves'] = 2 * stats['StepAttempts']
        elif (solver['name']== 'SSP312'):
            stats['Implicit_solves'] = 3 * stats['StepAttempts']
        elif (solver['name']== 'SSPL312'):
            stats['Implicit_solves'] = 3 * stats['StepAttempts']
        elif (solver['name']== 'SSP423'):
            stats['Implicit_solves'] = 3 * stats['StepAttempts']
        elif (solver['name']== 'SSP923'):
            stats['Implicit_solves'] = 4 * stats['StepAttempts']
        # end

        # errors at the final time, using the reference solution
        errcommand = [sys.executable, PLOT_SCRIPT, solfile]
        err_result = subprocess.run(errcommand, stdout=subprocess.PIPE, stderr=subprocess.PIPE) 
        if err_result.returncode != 0:
            print("Error computation FAILED for: " + runcommand)
            print(err_result.stderr.decode())
            stats['ReturnCode'] = 1

        err_stdout_lines = err_result.stdout.decode().split('\n')
        for line in err_stdout_lines:
            txt = line.split()
            if (("Lmax" in txt) and ("rho" in txt) and ("error" in txt) and ("reference" in txt) and ("solution" in txt)):
                stats['err_rho'] = float(txt[7])
            elif (("Lmax" in txt) and ("velocity" in txt) and ("error" in txt) and ("reference" in txt) and ("solution" in txt)):
                stats['err_vel'] = float(txt[7])
            elif (("Lmax" in txt) and ("energy" in txt) and ("error" in txt) and ("reference" in txt) and ("solution" in txt)):
                stats['err_et'] = float(txt[7])
            elif (("Lmax" in txt) and ("pressure" in txt) and ("error" in txt) and ("reference" in txt) and ("solution" in txt)):
                stats['err_prz'] = float(txt[7])

    # remove the output file of this run
    if solfile and os.path.exists(solfile):
        os.remove(solfile)

    return stats
## end of function


# runs runtest(*task) for every task in the list, nthreads at a time
def run_tasks(tasks, nthreads):
    """ returns the list of stats, in the same order as the tasks """
    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        return list(pool.map(lambda task: runtest(*task), tasks))


# shortcuts to executable/configuration of different embedded IMEX SSP methods
SSP212  = "  ./hyperbolic_relaxation  --dirk_table ARKODE_SSP_SDIRK_2_1_2        --erk_table ARKODE_SSP_ERK_2_1_2        --output 2" 
SSP312  = "  ./hyperbolic_relaxation  --dirk_table ARKODE_SSP_DIRK_3_1_2         --erk_table ARKODE_SSP_ERK_3_1_2        --output 2"           
SSPL312 = "  ./hyperbolic_relaxation  --dirk_table ARKODE_SSP_LSPUM_SDIRK_3_1_2  --erk_table ARKODE_SSP_LSPUM_ERK_3_1_2  --output 2"  
SSP423  = "  ./hyperbolic_relaxation  --dirk_table ARKODE_SSP_ESDIRK_4_2_3       --erk_table ARKODE_SSP_ERK_4_2_3        --output 2"   
SSP923  = "  ./hyperbolic_relaxation  --dirk_table ARKODE_SSP_ESDIRK_9_2_3       --erk_table ARKODE_SSP_ERK_9_2_3        --output 2"   

## common testing parameters
adaptive_params = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] 
fixed_params    = [] 
for i in range(18, -2, -1): 
    fixed_params.append(0.01/(2.0**i))

# script that computes the errors, and the reference solution (from runtests_hyperbolic_relaxation_refSol.py)
PLOT_SCRIPT = "plot_hyperbolic_relaxation.py"
REF_FILE    = "hyperbolic_relaxation_reference_solution.out"

## Integrator types
solvertype = [{'name': 'SSP212',  'exe': SSP212},
              {'name': 'SSP312',  'exe': SSP312},
              {'name': 'SSPL312', 'exe': SSPL312},
              {'name': 'SSP423',  'exe': SSP423},
              {'name': 'SSP923',  'exe': SSP923}]
              
# run tests and collect results as pandas data frames (one for fixed, one for adaptive)
fnameFixed    = 'hyperbolic_relaxation_stats_fixed'
fnameAdaptive = 'hyperbolic_relaxation_stats_adaptive'
RunStatsFixed    = []
RunStatsAdaptive = []

# what to run: "all" (default), "adaptive", "fixed" or "plots", and the number of runs at the same time
parser = argparse.ArgumentParser(description="Hyperbolic relaxation runs and efficiency plots")
parser.add_argument("run", nargs="?", default="all", choices=["all", "adaptive", "fixed", "plots"])
parser.add_argument("--threads", type=int, default=1,
                    help="number of runs at the same time (default 1; use 1 for meaningful runtimes)")
args = parser.parse_args()
RUN = args.run
if args.threads < 1:
    sys.exit("Error: --threads must be at least 1.")

# check the files needed by the runs before starting
if RUN != "plots":
    for f in [PLOT_SCRIPT, "hyperbolic_relaxation", REF_FILE]:
        if not os.path.isfile(f):
            sys.exit("Error: file " + f + " does not exist")

if RUN in ("all", "adaptive"):
    tasks = []
    for runvalue in adaptive_params:
        for solver_adapt in solvertype:
            tasks.append((solver_adapt, "adaptive", runvalue))
    RunStatsAdaptive = run_tasks(tasks, args.threads)

if RUN in ("all", "fixed"):
    tasks = []
    for runvalue in fixed_params:
        for solver_fixed in solvertype:
            tasks.append((solver_fixed, "fixed", runvalue))
    RunStatsFixed = run_tasks(tasks, args.threads)

if RUN != "plots":
    RunStatsFixedDf    = pd.DataFrame.from_records(RunStatsFixed)
    RunStatsAdaptiveDf = pd.DataFrame.from_records(RunStatsAdaptive)

    # save each dataframe as a separate Excel file
    print("RunStatsFixedDf object:")
    print(RunStatsFixedDf)
    print("RunStatsAdaptiveDf object:")
    print(RunStatsAdaptiveDf)
    print("Saving as Excel")
    if RUN in ("all", "fixed"):
        RunStatsFixedDf.to_excel(fnameFixed + '.xlsx', index=False)
    if RUN in ("all", "adaptive"):
        RunStatsAdaptiveDf.to_excel(fnameAdaptive + '.xlsx', index=False)

# the adaptive-only and fixed-only runs stop here (no plots)
if RUN in ("adaptive", "fixed"):
    sys.exit(0)


# ===============================================================================================================================
#  Generate plots to test the efficiency and accuracy of the IMEX SSP methods
# ===============================================================================================================================
df_fixed    = pd.read_excel('hyperbolic_relaxation_stats_fixed' + '.xlsx')    # excel file with the fixed step size runs
df_adaptive = pd.read_excel('hyperbolic_relaxation_stats_adaptive' + '.xlsx') # excel file with the adaptive runs
colors   = ['red', 'black', 'blue', 'green', 'orange'] 

x_metrics = [('StepAttempts', 'step-attempts','step_attempts'), 
             ('Implicit_solves', 'implicit-solves','implicit_solves'), 
             ('runtime', 'runtime','runtime')]

y_metrics = [('err_rho', 'err_rho','err_rho')]   # efficiency plots for the density error only

for x_metric, x_label, x_filename in x_metrics:
    for y_metric, y_label, y_filename in y_metrics:
        fig, ax = plt.subplots( figsize=(7, 6))

        # fixed run
        for i, SSPmethodFix in enumerate(df_fixed['IMEX_method'].unique()):
            SSPmethodFix_data = df_fixed[df_fixed['IMEX_method'] == SSPmethodFix]
            valid_data = SSPmethodFix_data[SSPmethodFix_data['ReturnCode'] != 1]
            x = valid_data[x_metric]
            y = valid_data[y_metric]
            ax.plot(x, y, color = colors[i], marker = 'o', markersize=5, linestyle='-', linewidth=2, label=f"{SSPmethodFix}-h")
    
        #adaptive run
        for i, SSPmethodAdapt in enumerate(df_adaptive['IMEX_method'].unique()):
            SSPmethodAdapt_data = df_adaptive[df_adaptive['IMEX_method'] == SSPmethodAdapt]
            valid_data = SSPmethodAdapt_data[SSPmethodAdapt_data['ReturnCode'] != 1]
            x = valid_data[x_metric]
            y = valid_data[y_metric]
            ax.plot(x, y, color = colors[i], marker = '*', markersize=5, linestyle='-.', linewidth=2, label=f"{SSPmethodAdapt}-rtol")

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.tick_params(axis='both', labelsize=20)

        #remove duplicates
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), borderaxespad=0., loc='upper left', fontsize=20)

        ax.set_xlabel(f'{x_label}', fontsize=20)
        ax.set_ylabel(f'{y_label}', fontsize=20)
        plt.savefig(f"{x_filename}_{y_filename}_hyperbolic.png", bbox_inches="tight")
        plt.close(fig)

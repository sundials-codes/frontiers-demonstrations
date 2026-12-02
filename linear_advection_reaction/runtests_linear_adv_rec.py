#!/usr/bin/env python
#------------------------------------------------------------------------------------------------------------------------------------
# Programmer(s):  Sylvia Amihere @ UMBC
#------------------------------------------------------------------------------------------------------------------------------------
# ReadME: This scripts runs the different imex schemes with different sigma values, 
#         using either adaptive or fixed time stepping, for the linear advection-reaction test problem.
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
import shlex
import sys, os
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib.pyplot as plt
import itertools
from itertools import cycle
from matplotlib.gridspec import GridSpec
from math import log10, floor, isnan

# utility routine to run a test, storing the run options and solver statistics
def runtest(solver, modetype, runV, k1Val, pulseVal, pulseName):
    """
    This function runs the linear advection-reaction problem using either fixed or adaptive time
    stepping with different parameters and returns the stats

    Input: solver           : imex scheme to run
           modetype (string): adaptive or fixed time stepping
           runV             : rtol (adaptive) or fixed_h (fixed)
           k1Val            : stiffness parameter
           pulseVal         : steepness of the pulse (sigma)
           pulseName        : name of the pulse, selects the reference solution

    Output: returns the statistics. A failed run (nonzero exit code, SUNDIALS failure, or
            error computation failure) is recorded with ReturnCode = 1.
    """

    k2Val = 2.0 * k1Val

    stats = {'Runtype': modetype,'ReturnCode': 0, 'IMEX_method': solver['name'], 'runVal': runV, 
             'k1': k1Val, 'k2': k2Val, 'sigma': pulseVal, 'Steps': 0,'StepAttempts': 0, 
             'ErrTestFails': 0, 'Implicit_solves': 0, 'Explicit_RHS': 0, 'Implicit_RHS': 0, 
             'erroru': 0.0, 'errorv': 0.0, 'erroruv': 0.0, 'avg_dt':0.0, 'runtime':0.0}

    if (modetype == "adaptive"):
        runcommand = "%s  --rtol %e  --k1 %e  --k2 %e  --sigma %e" % (solver['exe'], runV, k1Val, k2Val, pulseVal)
    elif (modetype == "fixed"):
        runcommand = "%s  --fixed_h %.16e  --k1 %e  --k2 %e  --sigma %e" % (solver['exe'], runV, k1Val, k2Val, pulseVal)

    start_time = time.time()
    result = subprocess.run(shlex.split(runcommand), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    end_time = time.time()
    length_time = end_time - start_time
    stats['Runtype']    = modetype
    stats['runtime']    = length_time

    stdout_lines = result.stdout.decode().splitlines()
    stderr_lines = result.stderr.decode().splitlines()

    # the executable prints the name of its output file (the mesh file has the same suffix)
    solfile = None
    for line in stdout_lines:
        if line.startswith("Solution output file:"):
            solfile = line.split(':', 1)[1].strip()
    meshfile = solfile.replace("linear_adv_rec_", "linear_adv_rec_mesh_", 1) if solfile else None

    # If the run failed: nonzero exit code, SUNDIALS failure, or no output file
    sundials_failed = (result.returncode != 0) or (solfile is None)
    for line in stderr_lines:
        if (("test failed repeatedly" in line) or ("SUNDIALS_ERROR" in line) or ("Solver failure" in line)):
            sundials_failed = True
    
    if sundials_failed == True:
        print("Running: " + runcommand + " FAILED (exit code %d)" % result.returncode)
        stats['ReturnCode']      = 1
        stats['runtime']         = 0     # runtime should be 0 if test failed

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
            stats['avg_dt'] = (1.0 - 0.0) / stats['StepAttempts']  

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

        ## errors at the final time, using the reference solution for this pulse
        errcommand = [sys.executable, PLOT_SCRIPT, solfile, "--ref", REF_FILES[pulseName]]
        err_result = subprocess.run(errcommand, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if err_result.returncode != 0:
            print("Error computation FAILED for: " + runcommand)
            print(err_result.stderr.decode())
            stats['ReturnCode'] = 1
        err_stdout_lines = err_result.stdout.decode('utf-8').splitlines()

        for line in err_stdout_lines:
            txt = line.split()
            if (("Lmax" in txt) and ("reference" in txt) and ("solution" in txt) and ("for" in txt) and ("u" in txt)):
                stats['erroru'] = float(line.split('=')[-1].strip())
            elif (("Lmax" in txt) and ("reference" in txt) and ("solution" in txt) and ("for" in txt) and ("v" in txt)):
                stats['errorv'] = float(line.split('=')[-1].strip())
            elif (("Lmax" in txt) and ("reference" in txt) and ("solution" in txt) and ("for" in txt) and ("uv" in txt)):
                stats['erroruv'] = float(line.split('=')[-1].strip())

        # ignore errors greater than 10   
        if (stats['erroru'] > 10.0 or isnan(stats['erroru'])):
            stats['ReturnCode'] = 1
        elif (stats['errorv'] > 10.0 or isnan(stats['errorv'])):
            stats['ReturnCode'] = 1
        elif (stats['erroruv'] > 10.0 or isnan(stats['erroruv'])):
            stats['ReturnCode'] = 1

    # remove the output files of this run (they can be large)
    for f in (solfile, meshfile):
        if f and os.path.exists(f):
            os.remove(f)
        
    return stats
## end of function


# runs runtest(*task) for every task in the list, nthreads at a time
def run_tasks(tasks, nthreads):
    """ returns the list of stats, in the same order as the tasks """
    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        return list(pool.map(lambda task: runtest(*task), tasks))


# shortcuts to executable/configuration of different embedded IMEX SSP methods
SSP212  = "./linear_adv_rec --dirk_table ARKODE_SSP_SDIRK_2_1_2       --erk_table ARKODE_SSP_ERK_2_1_2" 
SSP312  = "./linear_adv_rec --dirk_table ARKODE_SSP_DIRK_3_1_2        --erk_table ARKODE_SSP_ERK_3_1_2"           
SSPL312 = "./linear_adv_rec --dirk_table ARKODE_SSP_LSPUM_SDIRK_3_1_2 --erk_table ARKODE_SSP_LSPUM_ERK_3_1_2"  
SSP423  = "./linear_adv_rec --dirk_table ARKODE_SSP_ESDIRK_4_2_3      --erk_table ARKODE_SSP_ERK_4_2_3"  
SSP923  = "./linear_adv_rec --dirk_table ARKODE_SSP_ESDIRK_9_2_3      --erk_table ARKODE_SSP_ERK_9_2_3"    

adaptive_params = [1e-8, 1e-7, 1e-6,1e-5, 1e-4, 1e-3, 1e-2]          # relative tolerances
fixed_params = [] # fixed time step sizes
for i in range(10,-2,-1): 
    fixed_params.append(0.005/(2.0**i))

k1values = [1e4]
pulse_steepness = {"pulseP1": 0.1, "pulseP02": 0.02} # steepness of the pulse

# script that computes the errors, and the reference solution for each pulse (from runtests_linear_adv_rec_refSol.py)
PLOT_SCRIPT = "plot_linear_adv_rec.py"
REF_FILES   = {"pulseP1": "refSoln_linear_adv_rec_pulseP1.txt", "pulseP02": "refSoln_linear_adv_rec_pulseP02.txt"}


# ----------------------------------------------------------------------------------------------------
# # This section generates the data for each method with different fixed step sizes and rtols
# # ----------------------------------------------------------------------------------------------------
# Integrator types
solvertype = [{'name': 'SSP212',  'exe': SSP212},
              {'name': 'SSP312',  'exe': SSP312},
              {'name': 'SSPL312', 'exe': SSPL312},
              {'name': 'SSP423',  'exe': SSP423},
              {'name': 'SSP923',  'exe': SSP923}]
              

# run tests and collect results as pandas data frames (one for fixed, one for adaptive)
fnameFixed    = 'linear_adv_rec_stats_fixed'
fnameAdaptive = 'linear_adv_rec_stats_adaptive'
RunStatsFixed    = []
RunStatsAdaptive = []

# what to run: "all" (default), "adaptive", "fixed" or "plots", and the number of runs at the same time
parser = argparse.ArgumentParser(description="Linear advection-reaction runs and efficiency plots")
parser.add_argument("run", nargs="?", default="all", choices=["all", "adaptive", "fixed", "plots"])
parser.add_argument("--threads", type=int, default=1,
                    help="number of runs at the same time (default 1; use 1 for meaningful runtimes)")
args = parser.parse_args()
RUN = args.run
if args.threads < 1:
    sys.exit("Error: --threads must be at least 1.")

# check the files needed by the runs before starting
if RUN != "plots":
    for f in [PLOT_SCRIPT, "linear_adv_rec"] + list(REF_FILES.values()):
        if not os.path.isfile(f):
            sys.exit("Error: file " + f + " does not exist")

if RUN in ("all", "adaptive"):
    tasks = []
    for runvalue in adaptive_params:
        for k1_val in k1values:
            for pulse_name, pulse_val in pulse_steepness.items():
                for solver_adapt in solvertype:
                    tasks.append((solver_adapt, "adaptive", runvalue, k1_val, pulse_val, pulse_name))
    RunStatsAdaptive = run_tasks(tasks, args.threads)

if RUN in ("all", "fixed"):
    tasks = []
    for runvalue in fixed_params:
        for k1_val in k1values:
            for pulse_name, pulse_val in pulse_steepness.items():
                for solver_fixed in solvertype:
                    tasks.append((solver_fixed, "fixed", runvalue, k1_val, pulse_val, pulse_name))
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
df_fixed    = pd.read_excel('linear_adv_rec_stats_fixed' + '.xlsx')    # excel file with the fixed step size runs
df_adaptive = pd.read_excel('linear_adv_rec_stats_adaptive' + '.xlsx') # excel file with the adaptive runs

colors   = ['red', 'black', 'blue', 'green', 'orange'] 

x_metrics = [('StepAttempts', 'step-attempts','step_attempts'), 
             ('Implicit_solves', 'implicit-solves','implicit_solves'), 
             ('runtime', 'runtime','runtime')]

y_metrics = [('erroruv', 'erroruv','erroruv')]

for pulse_name, pulse_val in pulse_steepness.items():
    for x_metric, x_label, x_filename in x_metrics:
        for y_metric, y_label, y_filename in y_metrics:
            fig, ax = plt.subplots(figsize=(7, 6))
            for col_ind, k1Val in enumerate(k1values):
                k2Val = 2.0 * k1Val

                #filter data by fixed and adaptive tests
                data_fixed    = df_fixed[(df_fixed["k1"] == k1Val) & (df_fixed["k2"] == k2Val) & (df_fixed["sigma"] == pulse_val)]
                data_adaptive = df_adaptive[(df_adaptive["k1"] == k1Val) & (df_adaptive["k2"] == k2Val) & (df_adaptive["sigma"] == pulse_val)]

                # fixed run
                for i, SSPmethodFix in enumerate(data_fixed['IMEX_method'].unique()):
                    SSPmethodFix_data = data_fixed[data_fixed['IMEX_method'] == SSPmethodFix]
                    valid_data = SSPmethodFix_data[SSPmethodFix_data['ReturnCode'] != 1]
                    x = valid_data[x_metric]
                    y = valid_data[y_metric]
                    ax.plot(x, y, color = colors[i], marker = 'o', markersize=5, linestyle='-', linewidth=2, label=f"{SSPmethodFix}-h")

                #adaptive run
                for i, SSPmethodAdapt in enumerate(data_adaptive['IMEX_method'].unique()):
                    SSPmethodAdapt_data = data_adaptive[data_adaptive['IMEX_method'] == SSPmethodAdapt]
                    valid_data = SSPmethodAdapt_data[SSPmethodAdapt_data['ReturnCode'] != 1]
                    x = valid_data[x_metric]
                    y = valid_data[y_metric]
                    ax.plot(x, y, color = colors[i], marker = '*', markersize=5, linestyle='-.', linewidth=2, label=f"{SSPmethodAdapt}-rtol")

                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.tick_params(axis='both', labelsize=20)
            #end

            #remove duplicates
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), borderaxespad=0., loc='upper left', fontsize=20)

            ax.set_xlabel(f'{x_label}', fontsize=20)
            ax.set_ylabel(rf'error ($\sigma = {pulse_val}$)', fontsize=20)
            plt.savefig(f"{x_filename}_{y_filename}_LAR_{pulse_name}.png", bbox_inches="tight")
            plt.close(fig)

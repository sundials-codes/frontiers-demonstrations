#!/usr/bin/env python3
# --------------------------------------------------------------------------------------------------------------------------------
# Programmer(s): Sylvia Amihere @ UMBC
#----------------------------------------------------------------------------------------------------------------------------------
# matplotlib-based plotting script for the serial linear advection-reaction example
#-----------------------------------------------------------------------------------------------------------------------------------

# imports
import sys, os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# arguments: the solution file, and either
#   --ref <reference solution file>: prints the errors at the final time (as used by runtests_linear_adv_rec.py), e.g.
#     python3 plot_linear_adv_rec.py linear_adv_rec_<run>.txt --ref refSoln_linear_adv_rec_pulseP1.txt
#   --plot <plot file>: plots the u-component at the initial and final time (no error computation), e.g.
#     python3 plot_linear_adv_rec.py refSoln_linear_adv_rec_pulseP1.txt --plot linear-advection-reaction-u-ref-sol-sigma-p1.png
parser = argparse.ArgumentParser(description="Errors or plot of a linear advection-reaction solution file")
parser.add_argument("datafile", help="solution file written by linear_adv_rec or linear_adv_rec_refSol")
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--ref", help="reference solution file: print the errors at the final time")
mode.add_argument("--plot", help="plot file: plot the u-component at the initial and final time")
args = parser.parse_args()
datafile = args.datafile
plotfile = args.plot

# return with an error if the file does not exist
if not os.path.isfile(datafile):
    msg = "Error: file " + datafile + " does not exist"
    sys.exit(msg)

# read solution file, storing each line as a string in a list
with open(datafile, "r") as file:
    lines = file.readlines()

    # extract header information
    title  = lines.pop(0)  # Title
    T0     = float(lines.pop(0).split()[2])   # initial time
    Tf     = float(lines.pop(0).split()[2])   # final time
    N      = int(lines.pop(0).split()[2])     # spatial dimension
    xl     = float(lines.pop(0).split()[2])   # left endpoint on spatial grid
    xr     = float(lines.pop(0).split()[2])   # right endpoint on spatial grid
    dx     = (xr - xl)/(N)                    # spatial step size
    x      = np.linspace(xl + dx, xr, N)

    lastline  = (lines[-1])
    num_steps = lastline.split(':')
    nsteps    = int(num_steps[1].strip()) # total number of steps taken

    dt = (Tf-T0)/nsteps                   # temporal step size
   
    # allocate solution data as 2D Python arrays
    t    = np.zeros((nsteps), dtype=float)
    uSol = np.zeros((nsteps, N), dtype=float)
    vSol = np.zeros((nsteps, N), dtype=float)
    fullSol = np.zeros((nsteps, 2*N), dtype=float)

    # store remaining data into numpy arrays
    it = 0
    for i in range(len(lines)):
        if "Time step" in lines[i]:
            # Extract the time value
            get_t = lines[i].split(':')
            t[it] = float(get_t[1].strip())
            
            # the solution at each time step contains the 200 numbers (stored as [u0,v0,u1,v1,u2,v2,...,u99,v99])
            sols = lines[i+1].split()
            full_sol = np.array(sols, dtype=float)
            
            # extract only the solution u and v (stored as [u0,v0,u1,v1,u2,v2,...,u99,v99])
            u_only = full_sol[0::2]
            v_only = full_sol[1::2]
            
            uSol[it, :] = u_only
            vSol[it, :] = v_only
            fullSol[it, :] = full_sol
            it = it + 1

    print("last time read =", t[nsteps-1], " tf should be 1.0")
    ## Extract solution u at the last time step
    uSol_lastStep = np.zeros((N), dtype=float)
    for i in range(len(uSol[nsteps-1, :])):
        uSol_lastStep[i] = uSol[nsteps-1, i] 

    ## Extract solution v at the last time step
    vSol_lastStep = np.zeros((N), dtype=float)
    for i in range(len(vSol[nsteps-1, :])):
        vSol_lastStep[i] = vSol[nsteps-1, i]

    ## Extract entire solution at the last time step
    fullSol_lastStep = np.zeros((2*N), dtype=float)
    for i in range(len(fullSol[nsteps-1, :])):
        fullSol_lastStep[i] = fullSol[nsteps-1, i]

    ## plot the initial and final solution for u component only (only when a plot file name is given, see above)
    ## you can modify the code to plot the initial and final solution for v component only 
    if plotfile is not None:
        # initial condition: the first line after the header (it has no "Time step" line, so it is not in uSol)
        uSol_initial = np.array(lines[0].split(), dtype=float)[0::2]
        fig, (ax1) = plt.subplots(1, 1, figsize=(5, 5))
        ax1.plot(x, uSol_initial, color = 'r', linestyle = '--', label = "initial solution")
        ax1.plot(x, uSol[-1, :], color = 'b', linestyle = '-', label = "final solution")
        ax1.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax1.text(0.3, 1.8, "u-component", fontsize=15)
        ax1.grid(True)
        plt.savefig(plotfile)
        plt.close()
        print("plot saved as:", plotfile)
        sys.exit(0)

## ------------------ Extract Reference Solution at Final Time Step -----------------------
def read_ref_solution(filename):
    """
    This script extract the solution at the final time step of the reference solution 
    required to compute the error norm at the final time step.

    Input: filename: reference solution filename

    Output: returns the solution vector at the final time step
    """
    if not os.path.isfile(filename):
        msg = "Error: file " + filename + " does not exist"
        sys.exit(msg)
    
    # read solution file, storing each line as a string in a list
    with open(filename, "r") as file_ref:

        # extract header information
        title_ref = file_ref.readline()
        T0_ref    = float((file_ref.readline().split())[2])
        Tf_ref    = float((file_ref.readline().split())[2])
        N_ref     = int((file_ref.readline().split())[2])
        xl_ref    = float((file_ref.readline().split())[2])
        xr_ref    = float((file_ref.readline().split())[2])

        last_line = ""
        for line in file_ref:
            if "Number of Time Steps" in line:
                nsteps_ref = int(line.split(':')[1].strip()) # extract total number of steps taken
                break
            # track the last non-empty solution, every nonempty line overwrites the last line
            if line.strip():
                last_line = line

    # store only solution at the final step
    last_data = last_line.split()

    uSolRefFinal = np.zeros((N_ref), dtype=float)
    vSolRefFinal = np.zeros((N_ref), dtype=float)
    uvSolRefFinal = np.zeros((2*N_ref), dtype=float)
        
    uSolRefFinal = np.array(last_data[0::2], dtype=float)
    vSolRefFinal = np.array(last_data[1::2], dtype=float)
    uvSolRefFinal = np.array(last_data[:], dtype=float)
    
    return uSolRefFinal, vSolRefFinal, uvSolRefFinal

## -------------------- Compute L-infinty norm using the reference solution -----------------------
uSol_ref, vSol_ref, uvSol_ref = read_ref_solution(args.ref)

elmaxu = 0.0 
elmaxv = 0.0 
elmaxuv = 0.0 
  
elmaxu = np.max(np.abs(uSol_ref - uSol_lastStep))
elmaxv = np.max(np.abs(vSol_ref - vSol_lastStep))
elmaxuv = np.max(np.abs(uvSol_ref - fullSol_lastStep))

print("Lmax error using reference solution for u = %.4e" %elmaxu)
print("Lmax error using reference solution for v = %.4e" %elmaxv)
print("Lmax error using reference solution for uv = %.4e" %elmaxuv)

##### end of script #####

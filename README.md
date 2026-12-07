# FRONTIERS Demonstration Codes

[Note: this project is in active development.]

This is a repository of [SUNDIALS](https://github.com/LLNL/sundials)-based applications to assess and demonstrate the parallel performance of new capabilities that have been added to SUNDIALS as part of the [FRONTIERS SciDAC project](https://www.scidac.gov/projects/2023/fusion-energy-sciences/project_2023_006.html).


## Installation

The following steps describe how to build the demonstration code in a Linux or MacOS environment.


### Getting the Code

To obtain the code, clone this repository with Git:

```bash
  git clone https://github.com/sundials-codes/frontiers-demonstrations.git
```

The results in the paper on embedded IMEX SSP methods were generated with the `embedded-imex-ssp` branch of this repository. To reproduce them, switch to that branch after cloning:

```bash
  cd frontiers-demonstrations
  git checkout embedded-imex-ssp
```


### Requirements

To compile the codes in this repository you will need:

* [CMake](https://cmake.org) 3.20 or newer (both for SUNDIALS and for this repository)

* C compiler (C99 standard) and C++ compiler (C++17 standard)

* [Python](https://www.python.org) 3.10 to 3.13, for the Python test and plotting scripts (the package versions pinned in `deps/python_requirements.txt` do not have prebuilt packages for Python 3.14 or newer)

The codes in this repository depend on one external library:

* [SUNDIALS](https://github.com/LLNL/sundials)

If this is not already available on your system, it may be cloned from GitHub as a submodule.  After cloning this repository using the command above, you can retrieve this submodule via:

```bash
  cd deps
  git submodule init
  git submodule update
  cd ..
```

We note that a particular benefit of retrieving dependencies using submodules is that they point to specific revisions of dependent libraries that are known to work correctly with the codes in this repository.

Additionally, the python postprocessing scripts in this repository require a number of additional python packages, including [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [Pandas](https://pandas.pydata.org/), and [openpyxl](https://openpyxl.readthedocs.io/) (used by Pandas to write the Excel files).


### Building the Dependencies

We recommend that users follow the posted instructions for installing SUNDIALS.

#### SUNDIALS

[The SUNDIALS build instructions are linked here](https://sundials.readthedocs.io/en/latest/sundials/Install_link.html#building-and-installing-with-cmake).  Note that of the many SUNDIALS build options, this repository requires only a minimal serial SUNDIALS build.

SUNDIALS is installed twice:

* **without logging**, used for all runs, including those whose run times are reported;
* **with logging** (`-DSUNDIALS_LOGGING_LEVEL=3`), used only for the step size history plots of the hyperbolic relaxation example (see [Hyperbolic relaxation](#hyperbolic-relaxation-compressible-euler)). Logging slows SUNDIALS down, so this install must not be used for timing runs.

From the top-level directory of this repository, the following steps build both installs:

```bash
mkdir deps/sundials/build
cd deps/sundials/build
cmake -DCMAKE_INSTALL_PREFIX=../../sundials-install -DSUNDIALS_INDEX_SIZE=32 ..
make -j install
cd ../../..

mkdir deps/sundials/build-logging
cd deps/sundials/build-logging
cmake -DCMAKE_INSTALL_PREFIX=../../sundials-install-logging -DSUNDIALS_INDEX_SIZE=32 -DSUNDIALS_LOGGING_LEVEL=3 ..
make -j install
cd ../../..
```

If you do not need the step size history plots, the second install can be skipped.

Instructions for building SUNDIALS with additional options [may be found here](https://sundials.readthedocs.io/en/latest/sundials/Install_link.html).

#### Python packages

Since each of NumPy, Matplotlib, and Pandas are widely used, it is likely that these are already installed on your system.  However, if those are missing or need to be updated, then we recommend that these be installed in a Python virtual environment. From the top-level directory of this repository, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
cd deps
pip install -r python_requirements.txt
cd ..
```

You may "deactivate" this Python environment from your current shell with the command

```bash
deactivate
```

and in the future you can "reactivate" the python environment in your shell by running from the top-level directory of this repository

```bash
source .venv/bin/activate
```


### Configuration Options

Once the necessary dependencies have been installed, the following CMake variables can be used to configure the build for this repository:

* `CMAKE_C_COMPILER` - the C compiler to use e.g., `gcc`. If not set, CMake will attempt to automatically detect the C compiler.

* `CMAKE_C_FLAGS` - the C compiler flags to use e.g., `-g -O2`.

* `CMAKE_C_STANDARD` - the C standard to use, defaults to `99`.

* `CMAKE_CXX_COMPILER` - the C++ compiler to use e.g., `g++`. If not set,
  CMake will attempt to automatically detect the C++ compiler.

* `CMAKE_CXX_FLAGS` - the C++ flags to use e.g., `-g -O2`.

* `CMAKE_CXX_STANDARD` - the C++ standard to use, defaults to `17`.

* `SUNDIALS_ROOT` - the root directory of the SUNDIALS installation, defaults to the value of the `SUNDIALS_ROOT` environment variable. If not set, CMake will attempt to automatically locate a SUNDIALS install on the system.

* `CMAKE_CUDA_COMPILER` - the CUDA compiler to use e.g., `nvcc`. If not set,
  CMake will attempt to automatically detect the CUDA compiler.

* `CMAKE_CUDA_FLAGS` - the CUDA compiler flags to use.

* `CMAKE_CUDA_ARCHITECTURES` - the CUDA architecture to target e.g., `70`.

* `USE_IMEX_SSP_TABLES` - compile the examples with the IMEX SSP Butcher tables in `imex_ssp_tables/imex_ssp_tables.hpp` (see [IMEX SSP Butcher Tables](#imex-ssp-butcher-tables) below), defaults to `ON`.


### Building

Like most CMake-based projects, in-source builds are not permitted, so the code should be configured and built from a separate build directory, e.g.,

```bash
  mkdir build
  cd build
  cmake -DSUNDIALS_ROOT="[sundials-path]" ..
  make -j install
```

where `[sundials-path]` is the path to the top-level folder containing the SUNDIALS installation.

What is built depends on the logging level of that SUNDIALS installation (CMake prints which case applies):

* **without logging** (level 2 or lower): all executables, the Python test and plotting scripts, `run-all-examples.sh` and the `.sh` run scripts of each example;
* **with logging** (level 3 or higher): only `hyperbolic_relaxation_logging`, which is used for the step size history plots.

This repository is therefore built twice, once against each SUNDIALS installation, in separate build directories. If SUNDIALS was installed using the submodule-based instructions above, then the following commands install everything into a new `frontiers-demonstrations/bin` directory:

```bash
  mkdir build
  cd build
  cmake -DSUNDIALS_ROOT=../deps/sundials-install ..
  make -j install
  cd ..

  mkdir build-logging
  cd build-logging
  cmake -DSUNDIALS_ROOT=../deps/sundials-install-logging ..
  make -j install
```

Both builds always install into the `bin` directory at the top level of this repository. After changing a source file, running `make -j install` again from each build directory recompiles and reinstalls.


### IMEX SSP Butcher Tables

The examples use the following embedded implicit-explicit strong-stability-preserving (IMEX SSP) methods:

| Method  | `--dirk_table`                 | `--erk_table`                |
|---------|--------------------------------|------------------------------|
| SSP212  | `ARKODE_SSP_SDIRK_2_1_2`       | `ARKODE_SSP_ERK_2_1_2`       |
| SSP312  | `ARKODE_SSP_DIRK_3_1_2`        | `ARKODE_SSP_ERK_3_1_2`       |
| SSPL312 | `ARKODE_SSP_LSPUM_SDIRK_3_1_2` | `ARKODE_SSP_LSPUM_ERK_3_1_2` |
| SSP423  | `ARKODE_SSP_ESDIRK_4_2_3`      | `ARKODE_SSP_ERK_4_2_3`       |
| SSP923  | `ARKODE_SSP_ESDIRK_9_2_3`      | `ARKODE_SSP_ERK_9_2_3`       |

The coefficients of these methods are stored in `imex_ssp_tables/imex_ssp_tables.hpp`. By default (`USE_IMEX_SSP_TABLES=ON`), the examples use the coefficients in this header, so the five methods do not need to be part of your SUNDIALS installation. When an example selects one of the methods above by name (through `ARKStepSetTableName`), the tables are built from the header and passed to SUNDIALS with `ARKStepSetTables`. Any other table name, e.g., the `ARKODE_ARK548L2SA_*` tables used for the reference solutions, is passed to SUNDIALS unchanged.

Results can differ slightly between SUNDIALS versions (e.g., due to changes in step-size control), so results that are compared with each other should be generated with the same SUNDIALS installation.


## Running the Examples

All scripts are run from the `bin` directory. If the Python packages were installed in a virtual environment, activate it first. Run the `.sh` scripts with `./` or `bash`.

There are two ways to run the examples:

1. **Run all examples** with one script (`run-all-examples.sh`).
2. **Run individual examples**, and choose what to regenerate (fixed runs, adaptive runs, efficiency plots, other plots).

### The `statistics` folder

The `statistics` folder (at the top level) already contains the Excel files with the results used in the paper, and the reference solutions used to compute them:

* `statistics/linear-advection-reaction` - `linear_adv_rec_stats_fixed.xlsx`, `linear_adv_rec_stats_adaptive.xlsx` (sigma = 0.1 and 0.02); reference solutions `refSoln_linear_adv_rec_pulseP1.txt`, `refSoln_linear_adv_rec_pulseP02.txt`.
* `statistics/population` - `population_ssp_runs_with_bisection_fixed.xlsx`, `population_ssp_runs_with_bisection_adaptive.xlsx`, `population_runs_with_bisection.xlsx`, `bisection_initial_brackets.xlsx`, `bisection_final_brackets.xlsx`, `bisection_ssp_final_brackets.xlsx`; reference solutions `referenceSoln_population_diffk0.txt`, `referenceSoln_population_diffk02.txt`, `referenceSoln_population_diffk04.txt`.
* `statistics/hyperbolic-relaxation` - `hyperbolic_relaxation_stats_fixed.xlsx`, `hyperbolic_relaxation_stats_adaptive.xlsx`; reference solution `hyperbolic_relaxation_reference_solution.out`.

The efficiency plots can be made from these files without running any example (see the `*_efficiency_plots.sh` scripts below). You can also regenerate these files: every script that regenerates Excel files copies them into `statistics`, **overwriting the files there**.

**Reference solutions:** by default, the `.sh` scripts copy the reference solutions from `statistics` into `bin` and use them, so they are not regenerated. To regenerate them, add `--new-refs` to `run-all-examples.sh` or to a `*_fixed_stats.sh` or `*_adaptive_stats.sh` script; the new reference solutions are copied into `statistics`, **overwriting the files there**. If the reference solutions of an example are not in `statistics`, they are generated (and copied there) even without `--new-refs`. After regenerating the reference solutions of an example, regenerate both its fixed and adaptive runs, so that all its Excel files are computed with the same reference solutions.

**Efficiency plots only:** to make the efficiency plots from the provided Excel files, only the [Python packages](#python-packages) are needed; SUNDIALS and this repository do not need to be built. From the top-level directory of this repository, run

```bash
  bash linear_advection_reaction/linear_adv_rec_efficiency_plots.sh
  bash population/population_efficiency_plots.sh
  bash hyperbolic_relaxation/hyperbolic_relaxation_efficiency_plots.sh
```

The plots are saved in the folder of each example. The other plots in the paper (reference solutions, final-time solutions, step size histories) require building and running the examples.

### Option 1: run all examples

```bash
  cd frontiers-demonstrations/bin
  ./run-all-examples.sh [--threads N] [--new-refs]
```

For each example (linear advection-reaction, population density, hyperbolic relaxation) this script:

* uses the reference solutions in `statistics` (with `--new-refs`, or if they are not there, generates them and copies them into `statistics`, **overwriting the files there**),
* runs all fixed and adaptive tests and writes the Excel files,
* makes the efficiency plots and the other plots in the paper,
* copies all Excel files into `statistics`, **overwriting the files there**.

A run that fails (e.g., a SUNDIALS solver failure) is recorded as failed (`ReturnCode = 1`) in the Excel files and left out of the efficiency plots; it does not stop the script. Any other error (e.g., a missing executable or reference solution) stops the script.

**Threads:** `--threads N` (default 1) runs up to `N` tests at the same time, as separate processes (for the population example, `N` cases of method, diffusion coefficient and run type at the same time; the runs of each case are sequential). This shortens the total time considerably on a multicore machine, and all results except the runtimes are the same for any `N`. The runtimes, used in the runtime efficiency plots (`runtime_*.png`), are most meaningful with `--threads 1`, since tests run at the same time compete for memory bandwidth and caches. The same option is accepted by the `*_fixed_stats.sh` and `*_adaptive_stats.sh` scripts below and by the Python test scripts.

Running all examples takes several hours, mostly because of the hyperbolic relaxation example: the problem is stiff, so its fixed step runs only complete for step sizes below 1e-6, which means several time steps. The step size history plots of the hyperbolic relaxation example need `hyperbolic_relaxation_logging` (see [Hyperbolic relaxation](#hyperbolic-relaxation-compressible-euler) below); if it was not built, that step is skipped with a message and the script continues.

### Option 2: run individual examples

Each example has its own `.sh` scripts. The scripts for the fixed and adaptive runs:

* use the reference solutions in `statistics` (with `--new-refs`, or if they are not there, generate them and copy them into `statistics`, **overwriting the files there**; so after the fixed runs regenerate them, the adaptive runs use the new ones, and vice versa),
* run only that run type, and copy its Excel file(s) into `statistics`, overwriting only those files.

The `*_efficiency_plots.sh` script of each example makes the efficiency plots from the fixed **and** adaptive Excel files in `statistics`, i.e., the provided files, or the ones you regenerated. For example, if you regenerate only the adaptive runs, the plots use your new adaptive file and the provided fixed file.

A typical sequence for one example is (any step can be skipped):

```bash
  cd frontiers-demonstrations/bin
  ./linear_adv_rec_fixed_stats.sh        # optional: regenerate the fixed runs (accepts --threads N and --new-refs)
  ./linear_adv_rec_adaptive_stats.sh     # optional: regenerate the adaptive runs (accepts --threads N and --new-refs)
  ./linear_adv_rec_efficiency_plots.sh   # efficiency plots from the Excel files in statistics
```

All plots are saved in `bin`.

#### Linear advection-reaction

| Script | What it does |
|--------|--------------|
| `linear_adv_rec_fixed_stats.sh` | fixed step runs, writes `linear_adv_rec_stats_fixed.xlsx` |
| `linear_adv_rec_adaptive_stats.sh` | adaptive runs, writes `linear_adv_rec_stats_adaptive.xlsx` |
| `linear_adv_rec_efficiency_plots.sh` | efficiency plots: `<x>_rel_err_advection_<sigma>.png` |
| `linear_adv_rec_refSol_plots.sh` | u-component of the reference solution at the initial and final time for sigma = 0.1 and 0.02: `linear-advection-reaction-u-ref-sol-sigma-p1.png`, `linear-advection-reaction-u-ref-sol-sigma-p02.png` |

#### Population density

| Script | What it does |
|--------|--------------|
| `population_fixed_stats.sh` | runs `uncheckedSMOOTH` (fixed and adaptive), then `ssp` for the fixed runs only; writes `population_ssp_runs_with_bisection_fixed.xlsx` |
| `population_adaptive_stats.sh` | runs `uncheckedSMOOTH` (fixed and adaptive), then `ssp` for the adaptive runs only; writes `population_ssp_runs_with_bisection_adaptive.xlsx` |
| `population_efficiency_plots.sh` | efficiency plots for d = 0.02 and d = 0.04: `<x>_rel_err_population_<d>.png` |
| `population_finalSoln_plots.sh` | final-time solution of SSP423 with fixed steps for d = 0.02 (dt = 0.6665, 0.8246) and d = 0.04 (dt = 0.6249, 0.8911): `finalSoln_<d>_fixed_SSP423_<dt>.png` |

Notes:

* The population test has two modes that must be run in this order: `uncheckedSMOOTH` runs every method, finds the largest step size or tolerance with a nonnegative solution (search and bisection), and saves the final-time plot of each run in `finalSoln_plots/` (used to choose the smoothness tolerances `TAU`); `ssp` uses the `TAU` values set in `runtests_population.py` to find the largest ssp-smooth step size or tolerance for d = 0.02 and d = 0.04 (d = 0 is used in `uncheckedSMOOTH` only).
* The fixed and adaptive scripts always run `uncheckedSMOOTH` for both run types, so they also copy `population_runs_with_bisection.xlsx`, `bisection_initial_brackets.xlsx` and `bisection_final_brackets.xlsx` into `statistics`. In `bisection_ssp_final_brackets.xlsx`, only the rows of the run type that was rerun are replaced.

#### Hyperbolic relaxation (compressible Euler)

| Script | What it does |
|--------|--------------|
| `hyperbolic_relaxation_fixed_stats.sh` | fixed step runs, writes `hyperbolic_relaxation_stats_fixed.xlsx` |
| `hyperbolic_relaxation_adaptive_stats.sh` | adaptive runs, writes `hyperbolic_relaxation_stats_adaptive.xlsx` |
| `hyperbolic_relaxation_efficiency_plots.sh` | efficiency plots: `<x>_rel_err_hyperbolic.png` |
| `hyperbolic_relaxation_finalSoln_plots.sh` | density, velocity, pressure and internal energy difference at the final time for SSP423, adaptive, rtol = 1e-8, with the reference solution: `hyperbolic_relaxation_final_<variable>.png` |
| `hyperbolic_relaxation_stepsize_plots.sh` | step size history of SSP423, adaptive, rtol = 1e-8, compared with the fixed step size 0.01/2^17: `stepsize-history-SSP423.png`, `stepsize-history-zoomed-in-SSP423.png` |

**Logging (needed only for the step size history plots):** these plots are made with `hyperbolic_relaxation_logging`, which is built only when this repository is built against a SUNDIALS installation with logging level 3 (info) or higher (see [SUNDIALS](#sundials) and [Building](#building) above). All other runs, including the timing runs, use `hyperbolic_relaxation`, built against the SUNDIALS installation without logging. The plots are made with `log_example.py` (installed in `bin`), which uses the `suntools` Python package from the SUNDIALS source in `deps/sundials/tools`; if your SUNDIALS source is elsewhere, run the script as `SUNTOOLS_DIR=<path-to-sundials>/tools ./hyperbolic_relaxation_stepsize_plots.sh`.

### Running the Python scripts directly

The `.sh` scripts call the following Python scripts, which can also be run directly from `bin`. Without an option, `runtests_linear_adv_rec.py` and `runtests_hyperbolic_relaxation.py` run everything (fixed runs, adaptive runs and efficiency plots), and `python3 runtests_population.py ssp` runs `ssp` for both run types and makes the efficiency plots.

```bash
  # reference solutions (run before the test scripts, or copy the reference solutions from statistics into bin)
  python3 runtests_linear_adv_rec_refSol.py
  python3 runtests_population_refSol.py
  python3 runtests_hyperbolic_relaxation_refSol.py

  # test scripts
  python3 runtests_linear_adv_rec.py [adaptive | fixed | plots] [--threads N]
  python3 runtests_population.py uncheckedSMOOTH [--threads N]
  python3 runtests_population.py ssp [adaptive | fixed] [--threads N]
  python3 runtests_population.py plots [diffk02 diffk04]
  python3 runtests_hyperbolic_relaxation.py [adaptive | fixed | plots] [--threads N]
```

Each test run writes its solution to a file whose name includes the method, the step size or tolerance, and sigma or the diffusion coefficient (e.g., `linear_adv_rec_ARKODE_SSP_ESDIRK_4_2_3_rtol_1e-08_sigma_0.1.txt`), so that tests can be run simultaneously; the test scripts delete these files once their results are recorded.

`plots` only makes the efficiency plots from the Excel files in `bin`. When run directly, the Python scripts read and write files in `bin` only; copying the Excel files and the reference solutions to and from `statistics` is done by the `.sh` scripts.

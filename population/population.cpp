/*---------------------------------------------------------------
 * Programmer(s): Sylvia Amihere and Daniel R. Reynolds @ UMBC
 *---------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * Copyright (c) 2013-2025, Lawrence Livermore National Security
 * and Southern Methodist University.
 * Copyright (c) 2002-2013, Lawrence Livermore National Security.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 *---------------------------------------------------------------
 * Example problem:
 *
 * The following test simulates a simple 1D Population Density equation,
 *    P_t = b(x,P)P - r_d*P + kP_xx
 * for t in [0, 10], x in [0, 1], with initial condition
 *    P(0,x) =  0, periodic boundary conditions, and a point-source term,
 * 
 * r_d = 1, b = r_b*(e/(e+P)), e = 0.005
 * r_b = 1*(1 + alpha*t), for 0<=x<=0.5
 * r_b = 100*(1 + alpha*t), for 0.5<x<=1
 * alpha = 0.001 (negative for declining birth rate)
 * k = 0.0,0.02, 0.04 (with diffusion) or 0(without diffusion)
 * 
 * The initial condition is set to a random value between 0.8 and 1.2, 
 * with a fixed random seed.
 *
 * The spatial derivatives are computed using second-order
 * centered differences, with the data distributed over N points
 * on a uniform spatial grid.
 *
 * The system is advanced in time using one of implicit-explicit 
 * strong-stability-preserving (IMEX SSP) Runge--Kutta methods. 
 * The following options are available:
 *
 *   SSP-ARK-2-1-2:       ARKODE_SSP_SDIRK_2_1_2       + ARKODE_SSP_SDIRK_2_1_2
 *   SSP-ARK-3-1-2:       ARKODE_SSP_DIRK_3_1_2        + ARKODE_SSP_DIRK_3_1_2
 *   SSP-LSPUM-ARK-3-1-2: ARKODE_SSP_LSPUM_SDIRK_3_1_2 + ARKODE_SSP_LSPUM_SDIRK_3_1_2
 *   SSP-ARK-4-2-3:       ARKODE_SSP_ESDIRK_4_2_3      + ARKODE_SSP_ESDIRK_4_2_3 
 *
 * Several additional command line options are available to change the
 * and integrator settings. Use the flag --help for more information.
 *---------------------------------------------------------------*/

 #include <algorithm>
 #include <chrono>
 #include <cmath>
 #include <cstdio>
 #include <fstream>
 #include <iomanip>
 #include <iostream>
 #include <cstdint>
 #include <limits>
 #include <random>
 #include <sstream>
 #include <string>
 #include <vector>


/* Header files */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <nvector/nvector_serial.h> /* serial N_Vector types, fcts., macros */
#include "nvector/nvector_manyvector.h"
#include <arkode/arkode_arkstep.h> 
#include "sundials/sundials_core.hpp"
#include <sundials/sundials_types.h> /* defs. of sunrealtype, sunindextype, etc */
#include <sunlinsol/sunlinsol_pcg.h> /* access to PCG SUNLinearSolver        */
#include <sunlinsol/sunlinsol_spgmr.h> /* access to GMRES SUNLinearSolver        */
#include <sundials/sundials_logger.h>

using namespace std;

#if defined(SUNDIALS_EXTENDED_PRECISION)
#define GSYM "Lg"
#define ESYM "Le"
#define FSYM "Lf"
#else
#define GSYM "g"
#define ESYM "e"
#define FSYM "f"
#endif

#define ZERO SUN_RCONST(0.0)

  class UserData
  {
  public:
    sunindextype N; /* number of intervals   */
    sunrealtype dx; /* mesh spacing          */
    sunrealtype k;  /* diffusion coefficient */
    sunrealtype xstart;  /* left endpoint on spatial grid */
    sunrealtype xend;  /* right endpoint on spatial grid */
    long int seed; /* random seed for initial conditions, the same for all runs */
    void*       arkode_mem;     /* integrator memory, to read the attempt count in check_stage */
    long int    stage_attempt;  /* attempt number of the stages currently stored */
    sunrealtype stage_min;      /* smallest stage value in the current attempt */

  // constructor (with default values)
  UserData()
  : N(100),
    dx(ZERO),
    k(0.02),
    xstart(ZERO),
    xend(1.0),
    seed(2026){};
  };

class ARKODEParameters
{
public:
   // Integration method
   std::string dirk_table;
   std::string erk_table;
 
   // Relative and absolute tolerances
   sunrealtype rtol;
   sunrealtype atol;
 
   // Step size selection (ZERO = adaptive steps)
   sunrealtype fixed_h;
 
   // Maximum number of time steps between outputs
   int maxsteps;

   // Time Parameters
   sunrealtype T0;           // initial time
   sunrealtype Tf;           // end time
   
   // Output-related information
   int output;         // 0 = none, 1 = stats, 2 = disk, 3 = disk with tstop
   std::ofstream uout; // output file stream
 
   // constructor (with default values)
   ARKODEParameters()
    : dirk_table("ARKODE_SSP_DIRK_3_1_2"),
      erk_table("ARKODE_SSP_ERK_3_1_2"),
      rtol(SUN_RCONST(1.e-4)),
      atol(SUN_RCONST(1.e-14)),
      fixed_h(ZERO),
      maxsteps(10000),
      output(1),
      T0(ZERO),
      Tf(10.0){};
 
  }; // end ARKODEParameters

/* User-supplied Functions Called by the Solver */
static int fe(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data); //Explicit RHS
static int f(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data); //Implicit RHS
static int Jac(N_Vector v, N_Vector Jv, sunrealtype t, N_Vector y, N_Vector fy, void* user_data, N_Vector tmp);
static int ReadInputs(std::vector<std::string>& args, UserData& udata, ARKODEParameters& uopts, SUNContext ctx);
static void InputHelp();
static int PrintSetup(UserData& udata,ARKODEParameters& uopts);
static int check_stage(sunrealtype t, N_Vector z, void* user_data); //to read nonnegative values of the solution vector at each stage of the method

/* Private function to check function return values */
static int check_flag(void* flagvalue, const char* funcname, int opt);

/* Main Program */
int main(int argc, char* argv[])
{
  sunrealtype* ydata; //in order to extract the minimum element of the solution vector y

  // SUNDIALS context object for this simulation
  sundials::Context ctx;

  UserData udata;
  ARKODEParameters uopts;

  vector<string> args(argv + 1, argv + argc);

  int flag = ReadInputs(args, udata, uopts, ctx);
  if (check_flag(&flag, "ReadInputs", 1)) { return 1; }
  if (flag > 0) { return 0; }

  /* Initial problem output */
  printf("\n1D Population Density test problem:\n");
  printf("  N = %li\n", (long int)udata.N);
  printf("  diffusion coefficient:  k = %" GSYM "\n", udata.k);

  flag = PrintSetup(udata, uopts);
  if (check_flag(&flag, "PrintSetup", 1)) { return 1;}

  /* Initialize data structures */
  N_Vector y = N_VNew_Serial(udata.N, ctx); /* Create serial vector for solution */
  if (check_flag((void*)y, "N_VNew_Serial", 0)) { return 1; }
  N_VConst(0.0, y); /* Set initial conditions */
  sunrealtype* y0 = N_VGetArrayPointer(y); /* access data array for initial conditions */
  /* std::mt19937 gives the same sequence on every platform (random() does not). With k = rng()
     and M = 2^32 - 1, the value 0.8 + 0.4*k/M is formed with one division, (2*M + k)/(2.5*M). */
  std::mt19937 rng((std::uint32_t)udata.seed);
  for (int i = 0; i < udata.N; i++){
    y0[i] = (sunrealtype)(UINT64_C(8589934590) + rng()) / SUN_RCONST(10737418237.5);
  }

  /* The following lines is to check if the random number generated in this 
      file is the same as the one generated in the reference solution. 
      The lines are not required and can therefore be commented. */
  sunrealtype lo_val = y0[0], hi_val = y0[0], sum = ZERO;
  for (int i = 0; i < udata.N; i++){
    if (y0[i] < lo_val) lo_val = y0[i];
    if (y0[i] > hi_val) hi_val = y0[i];
    sum += y0[i];
  }
  printf("Initial condition: min = %.16" ESYM ", max = %.16" ESYM ", checksum = %.16" ESYM "\n", lo_val, hi_val, sum);


  /* Call ARKStepCreate to initialize the ARK timestepper module and
     specify the right-hand side function in y'=f(t,y), the initial time
     T0, and the initial dependent variable vector y. */
  void* arkode_mem = ARKStepCreate(fe, f, uopts.T0, y, ctx);
  if (check_flag((void*)arkode_mem, "ARKStepCreate", 0)) { return 1; }
  udata.arkode_mem    = arkode_mem;
  udata.stage_attempt = -1;
  udata.stage_min     = ZERO;

  /* Set routines */
  flag = ARKodeSetUserData(arkode_mem, &udata);
  if (check_flag(&flag, "ARKodeSetUserData", 1)) { return 1; }
  flag = ARKodeSetMaxNumSteps(arkode_mem, uopts.maxsteps);
  if (check_flag(&flag, "ARKodeSetMaxNumSteps", 1)) { return 1; }
  flag = ARKodeSStolerances(arkode_mem, uopts.rtol, uopts.atol);
  if (check_flag(&flag, "ARKodeSStolerances", 1)) { return 1; }
  /* Tighten nonlinear solver tolerance */
  flag = ARKodeSetNonlinConvCoef(arkode_mem, SUN_RCONST(0.01));
  if (check_flag(&flag, "ARKodeSetNonlinConvCoef", 1)) { return 1; }
  flag = ARKodeSetPostprocessStageFn(arkode_mem, check_stage);
  if (check_flag(&flag, "ARKodeSetPostprocessStageFn", 1)) { return 1; }

  /*Keep original butcher tableau or swap b-vectors of method and its embedding*/
  flag = ARKStepSetTableName(arkode_mem, uopts.dirk_table.c_str(), uopts.erk_table.c_str()); 
  if (check_flag(&flag, "ARKStepSetTableName", 1)) { return 1; } 

  if (uopts.fixed_h > ZERO)
  {
    flag = ARKodeSetFixedStep(arkode_mem, uopts.fixed_h);
    if (check_flag(&flag, "ARKodeSetFixedStep", 1)) { return 1; }
  }

  flag = ARKodeSetStopTime(arkode_mem, uopts.Tf);
  if (check_flag(&flag, "ARKodeSetStopTime", 1)) { return 1; }

  /* Specifies that the implicit portion of the problem is linear. */
  flag = ARKodeSetLinear(arkode_mem, 0);
  if (check_flag(&flag, "ARKodeSetLinear", 1)) { return 1; }
  
  /* Initialize GMRES solver -- no preconditioning, with up to N iterations  */
  SUNLinearSolver LS = SUNLinSol_SPGMR(y, SUN_PREC_NONE, udata.N, ctx);
  if (check_flag((void*)LS, "SUNLinSol_SPGMR", 0)) { return 1; }

  /* Linear solver interface */
  flag = ARKodeSetLinearSolver(arkode_mem, LS, NULL);
  if (check_flag(&flag, "ARKodeSetLinearSolver", 1)) { return 1; }

  /* Output file names include the method, the time step control (fixed step size or
     relative tolerance) and the diffusion coefficient k, so that runs with different
     options can run at the same time in the same folder. The name is printed for the
     run scripts. */
  std::ostringstream run_label;
  run_label << std::setprecision(std::numeric_limits<sunrealtype>::digits10) << uopts.dirk_table;
  if (uopts.fixed_h > ZERO) { run_label << "_h_" << uopts.fixed_h; }
  else { run_label << "_rtol_" << uopts.rtol; }
  run_label << "_k_" << udata.k;
  const std::string mesh_file = "population_mesh_" + run_label.str() + ".txt";
  const std::string sol_file  = "population_" + run_label.str() + ".txt";
  printf("Solution output file: %s\n", sol_file.c_str());

  /* output mesh to disk */
  FILE* FID = fopen(mesh_file.c_str(), "w");
  if (FID == NULL)
  {
    fprintf(stderr, "Error: cannot open %s\n", mesh_file.c_str());
    return 1;
  }
  for (int i = 0; i < udata.N; i++) { fprintf(FID, "  %.16" ESYM "\n", udata.dx * i); }
  fclose(FID);

  /* Open output stream for results, access data array */
  FILE* UFID = fopen(sol_file.c_str(), "w");
  if (UFID == NULL)
  {
    fprintf(stderr, "Error: cannot open %s\n", sol_file.c_str());
    return 1;
  }
  fprintf(UFID, "Title: Population Model \n");
  fprintf(UFID, "Initial Time %f \n", uopts.T0);
  fprintf(UFID, "Final Time %f \n", uopts.Tf);
  fprintf(UFID, "Spatial Dimension %d \n", udata.N);
  fprintf(UFID, "Left endpoint %f \n", udata.xstart);
  fprintf(UFID, "Right endpoint %f \n", udata.xend);
  fprintf(UFID, "Diffusion Coefficient %.2f \n", udata.k);
  sunrealtype* data = N_VGetArrayPointer(y);

  /* output initial condition to disk */
  for (int i = 0; i < udata.N; i++) { fprintf(UFID, " %.16" ESYM "", data[i]); }
  fprintf(UFID, "\n");

  /* Main time-stepping loop: calls ARKodeEvolve to perform the integration, then
     prints results.  Stops when the final time has been reached */
  sunrealtype t = uopts.T0;

  ydata = N_VGetArrayPointer(y); //in order to extract the minimum element of the solution vector y

  sunrealtype sumIntStep = 0.0, hcur;
  long int nsteps;

  double runtime = 0.0; /* time integration runtime (seconds) */
  int nout = 10;        /* number of output times */
  sunrealtype dTout = (uopts.Tf - uopts.T0) / nout;
  sunrealtype tout  = uopts.T0 + dTout;
  while (t < uopts.Tf)
  {
    auto start = std::chrono::steady_clock::now();
    flag = ARKodeEvolve(arkode_mem, uopts.Tf, y, &t, ARK_ONE_STEP); /* call integrator */
    runtime += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (check_flag(&flag, "ARKodeEvolve", 1)) { break; }
    if (flag < 0)
    { /* unsuccessful solve: break */
      fprintf(stderr, "Solver failure, stopping integration\n");
      break;
    }
    flag = ARKodeGetCurrentStep(arkode_mem, &hcur);
    if (check_flag(&flag, "ARKodeGetCurrentStep", 1)) {return 1; }

    sunrealtype minVal = ydata[0];
    for (int i = 0; i<udata.N; i++){
      if (ydata[i] < minVal){
        minVal = ydata[i];
      }
    }
    if (minVal < 0.0){
      printf("Model has a negative (min) value of %.14f at time step t = %.2f \n", minVal, t);
    }
    if (udata.stage_min < 0.0){
      printf("Stage has a negative (min) value of %.14e at time step t = %.6f \n", udata.stage_min, t);
    }
    udata.stage_min = ZERO;

    /* output results to disk at nout evenly spaced times and the final time */
    if (t >= tout || t >= uopts.Tf)
    {
      fprintf(UFID, "Time step: %.16" FSYM "\n", t); 
      for (int i = 0; i < udata.N; i++) { fprintf(UFID, " %.16" ESYM "", data[i]); }
      fprintf(UFID, "\n \n");
      tout += dTout;
    }
  }

  printf("Runtime = %e seconds\n", runtime);

  /* use the number of steps taken in the python plot */
  ARKodeGetNumSteps(arkode_mem, &nsteps);
  fprintf(UFID, "Number of Time Steps Taken: %ld \n", nsteps);

  printf("   -------------------------\n \n");
  fclose(UFID);

  /* Print final statistics */
  flag = ARKodePrintAllStats(arkode_mem, stdout, SUN_OUTPUTFORMAT_TABLE);
  if (check_flag(&flag, "ARKodePrintAllStats", 1)) { return 1; }

  /* Clean up and return with successful completion */
  N_VDestroy(y);           /* Free vectors */
  ARKodeFree(&arkode_mem); /* Free integrator memory */
  SUNLinSolFree(LS);       /* Free linear solver */

  return 0;
}

/*--------------------------------
 * Functions called by the solver
 *--------------------------------*/

/* f routine to compute the ODE explicitRHS function f(t,y). */
static int fe(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  UserData* udata = (UserData*)user_data; /* access problem data */
  sunrealtype *Y = NULL, *Ydot = NULL;
  Y = N_VGetArrayPointer(y); /* access data arrays */
  if (check_flag((void*)Y, "N_VGetArrayPointer", 0)) { return 1; }
  Ydot = N_VGetArrayPointer(ydot);
  if (check_flag((void*)Ydot, "N_VGetArrayPointer", 0)) { return 1; }
  N_VConst(0.0, ydot); /* Initialize ydot to zero */

  /* set parameters */
  const sunindextype N = udata->N;
  const sunrealtype dx = udata->dx;
  const sunrealtype rd = 1.0;
  const sunrealtype epsb = 0.005;
  const sunrealtype bRate = 1.0;//0.001; // neg for decline and pos for increase in birth rate
  const sunrealtype bRateE = 1.0;// + bRate * t;

  /* iterate over domain, computing all equations */
  for (int i = 0; i < N; i++) {
      sunrealtype rb = (dx*i <= 0.5) ? bRateE : 100.0*bRateE;
      Ydot[i] = rb * (epsb / (epsb + Y[i]))*Y[i] - rd * Y[i];
    }

  return 0; /* Return with success */
}


/* f routine to compute the ODE implicit RHS function f(t,y). */
static int f(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data)
{
  UserData* udata = (UserData*)user_data; /* access problem data */
  sunrealtype *Y = NULL, *Ydot = NULL;
  Y = N_VGetArrayPointer(y); /* access data arrays */
  if (check_flag((void*)Y, "N_VGetArrayPointer", 0)) { return 1; }
  Ydot = N_VGetArrayPointer(ydot);
  if (check_flag((void*)Ydot, "N_VGetArrayPointer", 0)) { return 1; }
  N_VConst(0.0, ydot); /* Initialize ydot to zero */

  /* set parameters */
  const sunindextype N = udata->N;
  const sunrealtype k  = udata->k;
  const sunrealtype dx = udata->dx;
  const sunrealtype c1 = k / dx / dx;
  const sunrealtype c2 = -2.0 * k / dx / dx;

  /* iterate over domain, computing all equations */
  for (int i = 0; i < N; i++) 
  {
    sunrealtype Yleft = (i > 0) ? Y[i - 1] : Y[N - 1];
    sunrealtype Yright = (i < N - 1) ? Y[i + 1] : Y[0];
    Ydot[i] = c1 * Yleft + c2 * Y[i] + c1 * Yright;
  }

  return 0; /* Return with success */
}

/* called by ARKODE after each internal stage; reports a negative stage value */
static int check_stage(sunrealtype t, N_Vector z, void* user_data)
{
  UserData* udata = (UserData*)user_data;
  long int nattempts, ncfails;
  ARKodeGetNumStepAttempts(udata->arkode_mem, &nattempts);
  ARKodeGetNumNonlinSolvConvFails(udata->arkode_mem, &ncfails);
  if (nattempts + ncfails != udata->stage_attempt) {   /* new attempt or retry: forget the stored stages */
    udata->stage_attempt = nattempts + ncfails;
    udata->stage_min     = ZERO;
  }
  sunrealtype* zdata = N_VGetArrayPointer(z);
  for (int i = 0; i < udata->N; i++) {
    if (zdata[i] < udata->stage_min) udata->stage_min = zdata[i];
  }
  return 0;
}


inline void find_arg(std::vector<std::string>& args, const std::string key,
  sunrealtype& dest)
{
  auto it = find(args.begin(), args.end(), key);
  if (it != args.end())
  {
#if defined(SUNDIALS_SINGLE_PRECISION)
    dest = stof(*(it + 1));
#elif defined(SUNDIALS_DOUBLE_PRECISION)
    dest = stod(*(it + 1));
#elif defined(SUNDIALS_EXTENDED_PRECISION)
    dest = stold(*(it + 1));
#endif
    args.erase(it, it + 2);
  }
}


inline void find_arg(std::vector<std::string>& args, const std::string key,
  long long& dest)
{
auto it = find(args.begin(), args.end(), key);
if (it != args.end())
{
dest = stoll(*(it + 1));
args.erase(it, it + 2);
}
}

inline void find_arg(std::vector<std::string>& args, const std::string key,
  long int& dest)
{
auto it = find(args.begin(), args.end(), key);
if (it != args.end())
{
dest = stoll(*(it + 1));
args.erase(it, it + 2);
}
}

inline void find_arg(std::vector<std::string>& args, const std::string key,
  int& dest)
{
  auto it = find(args.begin(), args.end(), key);
  if (it != args.end())
  {
   dest = stoi(*(it + 1));
   args.erase(it, it + 2);
  }
}

inline void find_arg(std::vector<std::string>& args, const std::string key,
  std::string& dest)
{
  auto it = find(args.begin(), args.end(), key);
  if (it != args.end())
  {
    dest = *(it + 1);
    args.erase(it, it + 2);
  }
}

inline void find_arg(std::vector<std::string>& args, const std::string key,
  bool& dest, bool store = true)
{
  auto it = find(args.begin(), args.end(), key);
  if (it != args.end())
  {
    dest = store;
    args.erase(it);
  }
}


static int ReadInputs(std::vector<std::string>& args, UserData& udata,
  ARKODEParameters& uopts, SUNContext ctx)
{
  if (find(args.begin(), args.end(), "--help") != args.end())
  {
  InputHelp();
  return 1;
  }

// Problem parameters
 find_arg(args, "--N", udata.N);
 find_arg(args, "--k", udata.k);
 find_arg(args, "--xstart", udata.xstart);
 find_arg(args, "--xend", udata.xend);
 find_arg(args, "--seed", udata.seed);

// Integrator options
 find_arg(args, "--dirk_table", uopts.dirk_table);
 find_arg(args, "--erk_table", uopts.erk_table);
 find_arg(args, "--rtol", uopts.rtol);
 find_arg(args, "--atol", uopts.atol);
 find_arg(args,  "--fixed_h", uopts.fixed_h);
 find_arg(args,  "--maxsteps", uopts.maxsteps);
 find_arg(args,  "--output", uopts.output);
 find_arg(args,  "--T0", uopts.T0);
 find_arg(args,  "--Tf", uopts.Tf);

 // Recompute mesh spacing and [re]allocate flux array
 udata.dx = (udata.xend - udata.xstart) / (udata.N);

return 0;
}


static void InputHelp()
 {
   std::cout << std::endl;
   std::cout << "Command line options:" << std::endl;
   std::cout << "  --dirk_table <str> : method (ARKODE_SSP_SDIRK_2_1_2, "
                "ARKODE_SSP_DIRK_3_1_2, " 
                "ARKODE_SSP_LSPUM_SDIRK_3_1_2, or ARKODE_SSP_ESDIRK_4_2_3)\n";
   std::cout << "  --erk_table <str> : method (ARKODE_SSP_ERK_2_1_2, "
                "ARKODE_SSP_ERK_3_1_2, " 
                "ARKODE_SSP_LSPUM_ERK_3_1_2, or ARKODE_SSP_ERK_4_2_3)\n";
   std::cout << "  --seed <int>      : random seed for initial conditions\n";
   std::cout << "  --N <int>         : dimension\n";
   std::cout << "  --k <real>        : diffusion coefficient: (0.0, 0.02 or 0.04)\n";
   std::cout << "  --rtol <real>     : relative tolerance\n";
   std::cout << "  --atol <real>     : absolute tolerance\n";
   std::cout << "  --fixed_h <real>  : fixed step size\n";
   std::cout << "  --maxsteps <int>  : max steps between outputs\n";
   std::cout << "  --output <int>    : output level\n";
   std::cout << "  --xstart <real>   : left spatial end point  \n";
   std::cout << "  --xend <real>     : right spatial end point  \n";
   std::cout << "  --T0 <real>       : initial time \n";
   std::cout << "  --Tf <real>       : end time\n";
   std::cout << "  --help            : print options and exit\n";
 }


 // Print user data
static int PrintSetup(UserData& udata, ARKODEParameters& uopts)
{
  std::cout << std::endl;
  std::cout << "Problem parameters and options:" << std::endl;
  std::cout << " --------------------------------- " << std::endl;
  std::cout << "  N            = " << udata.N << std::endl;
  std::cout << "  k            = " << udata.k << std::endl;
  std::cout << "  dx           = " << udata.dx << std::endl;
  std::cout << "  xstart       = " << udata.xstart << std::endl;
  std::cout << "  xend         = " << udata.xend << std::endl;
  std::cout << "  seed         = " << udata.seed << std::endl;
  std::cout << " --------------------------------- " << std::endl;
  std::cout << "  dirk_table = " << uopts.dirk_table << std::endl;
  std::cout << "  erk_table = " << uopts.erk_table << std::endl;
  std::cout << "  rtol         = " << uopts.rtol << std::endl;
  std::cout << "  atol         = " << uopts.atol << std::endl;
  std::cout << "  fixed h      = " << uopts.fixed_h << std::endl;
  std::cout << "  maxsteps     = " << uopts.maxsteps << std::endl;
  std::cout << "  T0           = " << uopts.T0 << std::endl;
  std::cout << "  Tf           = " << uopts.Tf << std::endl;
  std::cout << " --------------------------------- " << std::endl;
  std::cout << "  output       = " << uopts.output << std::endl;
  std::cout << " --------------------------------- " << std::endl;
  std::cout << std::endl;

  return 0;
}


 


/*-------------------------------
 * Private helper functions
 *-------------------------------*/

/* Check function return value...
    opt == 0 means SUNDIALS function allocates memory so check if
             returned NULL pointer
    opt == 1 means SUNDIALS function returns a flag so check if
             flag >= 0
    opt == 2 means function allocates memory so check if returned
             NULL pointer
*/
static int check_flag(void* flagvalue, const char* funcname, int opt)
{
  int* errflag;

  /* Check if SUNDIALS function returned NULL pointer - no memory allocated */
  if (opt == 0 && flagvalue == NULL)
  {
    fprintf(stderr, "\nSUNDIALS_ERROR: %s() failed - returned NULL pointer\n\n",
            funcname);
    return 1;
  }

  /* Check if flag < 0 */
  else if (opt == 1)
  {
    errflag = (int*)flagvalue;
    if (*errflag < 0)
    {
      fprintf(stderr, "\nSUNDIALS_ERROR: %s() failed with flag = %d\n\n",
              funcname, *errflag);
      return 1;
    }
  }

  /* Check if function returned NULL pointer - no memory allocated */
  else if (opt == 2 && flagvalue == NULL)
  {
    fprintf(stderr, "\nMEMORY_ERROR: %s() failed - returned NULL pointer\n\n",
            funcname);
    return 1;
  }

  return 0;
}

/*---- end of file ----*/

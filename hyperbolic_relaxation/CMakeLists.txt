###
# Hyperbolic Relaxation problem

#   with a logging SUNDIALS install (see the top-level CMakeLists.txt), build
#   only hyperbolic_relaxation_logging, used for the step size history plots
if(SUNDIALS_LOGGING_BUILD)
  add_executable(hyperbolic_relaxation_logging hyperbolic_relaxation.cpp)
  target_link_libraries(hyperbolic_relaxation_logging PRIVATE
    SUNDIALS::arkode SUNDIALS::nvecserial SUNDIALS::nvecmanyvector)
  install(TARGETS hyperbolic_relaxation_logging DESTINATION ${demonstration_bin})
  return()
endif()

#   source files
set(source_main hyperbolic_relaxation.cpp)

set(source_ref hyperbolic_relaxation_refSol.cpp)

#   extra installation files
set(extras 
    plot_hyperbolic_relaxation.py
    runtests_hyperbolic_relaxation.py
    runtests_hyperbolic_relaxation_refSol.py
    log_example.py)

#   set the target name
set(target_main hyperbolic_relaxation)

set(target_ref hyperbolic_relaxation_refSol)

#   set the executable, listing the source files on which it depends
add_executable(${target_main} ${source_main})
add_executable(${target_ref} ${source_ref})

#   set the include directories
target_include_directories(${target_main} PRIVATE)
target_include_directories(${target_ref} PRIVATE)

#   set the include libraries to link against
target_link_libraries(${target_main} PRIVATE
  SUNDIALS::arkode SUNDIALS::nvecserial SUNDIALS::nvecmanyvector)

target_link_libraries(${target_ref} PRIVATE
  SUNDIALS::arkode SUNDIALS::nvecserial SUNDIALS::nvecmanyvector)

#   request installation of the target into the overall "bin" folder
install(TARGETS ${target_main} DESTINATION ${demonstration_bin})
install(TARGETS ${target_ref} DESTINATION ${demonstration_bin})

#   request installation of the extra files in the overall "bin" folder
install(FILES ${extras} DESTINATION ${demonstration_bin})

#   run scripts (adaptive stats, fixed stats, efficiency plots, final-time solution plots, step size history plots) installed in the overall "bin" folder
set(scripts
    hyperbolic_relaxation_adaptive_stats.sh
    hyperbolic_relaxation_fixed_stats.sh
    hyperbolic_relaxation_efficiency_plots.sh
    hyperbolic_relaxation_finalSoln_plots.sh
    hyperbolic_relaxation_stepsize_plots.sh)

install(PROGRAMS ${scripts} DESTINATION ${demonstration_bin})

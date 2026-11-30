###
# Linear Advection Reaction problem

#   source files
set(source_main 
    linear_adv_rec.cpp)

set(source_ref 
    linear_adv_rec_refSol.cpp )

#   extra installation files
set(extras
    runtests_linear_adv_rec.py
    plot_linear_adv_rec.py
    runtests_linear_adv_rec_refSol.py)

#   set the target name for main function
set(target_main linear_adv_rec)

#   set the target name for reference solution 
set(target_ref linear_adv_rec_refSol)

#   set the executable, listing the source files on which it depends
add_executable(${target_main} ${source_main})
add_executable(${target_ref} ${source_ref})

#   set the include directories
target_include_directories(${target_main} PRIVATE)

target_include_directories(${target_ref} PRIVATE)

#   set the include libraries to link against
target_link_libraries(${target_main} PRIVATE
  SUNDIALS::arkode SUNDIALS::nvecserial)

target_link_libraries(${target_ref} PRIVATE
  SUNDIALS::arkode SUNDIALS::nvecserial)

#   request installation of the target into the overall "bin" folder
install(TARGETS ${target_main} DESTINATION ${demonstration_bin})
install(TARGETS ${target_ref} DESTINATION ${demonstration_bin})

#   request installation of the extra files in the overall "bin" folder
install(FILES ${extras} DESTINATION ${demonstration_bin})

#   run scripts (adaptive stats, fixed stats, efficiency plots, reference solution plots) installed in the overall "bin" folder
set(scripts
    linear_adv_rec_adaptive_stats.sh
    linear_adv_rec_fixed_stats.sh
    linear_adv_rec_efficiency_plots.sh
    linear_adv_rec_refSol_plots.sh)

install(PROGRAMS ${scripts} DESTINATION ${demonstration_bin})

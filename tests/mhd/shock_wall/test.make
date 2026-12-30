TESTS := parallel.log oblique.log perpendicular.log shock_init.log amr.log \
	wave_fast.log wave_alfven.log wave_slow.log wave_entropy.log wave_pair.log \
	turbulence.log turbulence_list.log

include ../../test_rules.make

clean: clean-turb
.PHONY: clean-turb
clean-turb:
	$(RM) *_turb.txt

# Generate dependency rules for the tests. All share one build of ./agile;
# each run also checks itself at time_max and stops (no final log line, so
# the test fails) if the check is off. Without a wave: against the exact
# Rankine-Hugoniot solution (to rh_tol) and for conservation of mass and
# energy (to 1e-10); amr.log is oblique.log on an AMR mesh that follows the
# shock. With waves in the inflow (wave_*): the upstream perturbation must
# have the shape of the incident eigenmodes (to wave_tol) and stay within 0.5
# of the exact waves (check_wave); wave_pair.log has two at once and
# turbulence.log 40 (check_turbulence). turbulence_list.log has the same 40, from
# the list that turbulence.log leaves.
parallel.log: parallel.par
oblique.log: oblique.par
perpendicular.log: perpendicular.par
shock_init.log: shock_init.par
amr.log: amr.par
wave_fast.log: wave_fast.par
wave_alfven.log: wave_alfven.par
wave_slow.log: wave_slow.par
wave_entropy.log: wave_entropy.par
wave_pair.log: wave_pair.par
turbulence.log: turbulence.par
turbulence_list.log: turbulence_list.par turbulence.log

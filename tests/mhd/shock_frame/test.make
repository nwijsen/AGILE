TESTS := oblique.log oblique_blend.log wave_fast.log wave_entropy.log \
         wave_alfven.log wave_pair.log

include ../../test_rules.make

# Generate dependency rules for the tests. All share one build of ./agile;
# each run also checks itself at time_max and stops (no final log line, so
# the test fails) if the check is off. oblique.log: the steady shock, every
# cell against the exact Rankine-Hugoniot state once the start-up error has
# left through the sponge layer, and the shock still at x_shock0;
# oblique_blend.log is the same with flux_scheme 'hlld_blend'. With a wave
# in the inflow (wave_*; two in wave_pair.log): the upstream perturbation
# must have the shape of the incident eigenmodes (to wave_tol) and stay within
# 0.5 of the exact waves, and the shock must be where it should be
# (wave_entropy.log moves it, with shock_speed). wave_alfven.log: an Alfven
# wave varying along z, where B has no z component, so that B_n swings
# through zero on the z-faces.
oblique.log: oblique.par
oblique_blend.log: oblique_blend.par
wave_fast.log: wave_fast.par
wave_entropy.log: wave_entropy.par
wave_alfven.log: wave_alfven.par
wave_pair.log: wave_pair.par

TESTS := blend.log

include ../../test_rules.make

# Generate dependency rules for the tests. blend.log: a parallel shock with
# density noise in the inflow, under hlld_blend; check_stripes stops the run
# at time_max (no final log line, so the test fails) if density streaks form
# behind the shock.
blend.log: blend.par

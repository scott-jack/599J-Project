# Results facts

- Upstream commit: `67383704d5e54fb4d49a3dbc7f50afa92ccfa6db`
- HEAD: `7aa37017b3158bc19619ae21f78d6198028b737d`
- Run metadata records: 49
- Numeric summaries below are read from `metrics.jsonl`; no `summarize_runs.py` output is used.

## Run configurations

| source | tag | condition | seed | folder | num_agents | initial_dirt_fraction | randomize_start_pollution | start_pollution_max | remove_apple_counter | suffix_include_history | history_cap | dirt_spawn_scale | suffix_dim | TOTAL_TIMESTEPS | NUM_ENVS | run_meta git_commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| results_local/runs | all_A0 | A0 | 0 | 20261205T062456Z_cleanup_suffix_A0_s0_all_A0_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 0.5 | 6 | 100000000 | 256 | af1039f1d3f93a0a2d52ea6a8806417f2fe803db |
| results_local/runs | all_A1 | A1 | 0 | 20261205T063432Z_cleanup_suffix_A1_s0_all_A1_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 0.5 | 6 | 100000000 | 256 | af1039f1d3f93a0a2d52ea6a8806417f2fe803db |
| results_local/runs | hist_A0 | A0 | 0 | 20261205T065328Z_cleanup_suffix_A0_s0_hist_A0_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 1 | 6 | 100000000 | 256 | af1039f1d3f93a0a2d52ea6a8806417f2fe803db |
| results_local/runs | hist_A1 | A1 | 0 | 20261205T070306Z_cleanup_suffix_A1_s0_hist_A1_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 1 | 6 | 100000000 | 256 | af1039f1d3f93a0a2d52ea6a8806417f2fe803db |
| results_local/runs | all_A3B | A3B | 0 | 20261205T080436Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 60 | 0.5 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | hist_A3 | A3 | 0 | 20261205T081400Z_cleanup_suffix_A3_s0_hist_A3_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | hist_B | B | 0 | 20261205T082328Z_cleanup_suffix_B_s0_hist_B_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | hist_A3B | A3B | 0 | 20261205T083255Z_cleanup_suffix_A3B_s0_hist_A3B_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | base_A0 | A0 | 0 | 20261205T084224Z_cleanup_suffix_A0_s0_base_A0_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | base_A1 | A1 | 0 | 20261205T085209Z_cleanup_suffix_A1_s0_base_A1_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | base_A3 | A3 | 0 | 20261205T090144Z_cleanup_suffix_A3_s0_base_A3_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | slowdirt_A0 | A0 | 0 | 20261205T091121Z_cleanup_suffix_A0_s0_slowdirt_A0_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 0.5 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | slowdirt_A1 | A1 | 0 | 20261205T092103Z_cleanup_suffix_A1_s0_slowdirt_A1_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 0.5 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | slowdirt_A3 | A3 | 0 | 20261205T093044Z_cleanup_suffix_A3_s0_slowdirt_A3_144695bf050a | 2 | 0.3 | true | 0.15 | false | false | 60 | 0.5 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A0 | A0 | 0 | 20261205T102205Z_cleanup_suffix_A0_s0_deadbase_A0_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A1 | A1 | 0 | 20261205T103152Z_cleanup_suffix_A1_s0_deadbase_A1_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A3 | A3 | 0 | 20261205T104134Z_cleanup_suffix_A3_s0_deadbase_A3_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A0 | A0 | 0 | 20261205T105112Z_cleanup_suffix_A0_s0_deadhist_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A1 | A1 | 0 | 20261205T110044Z_cleanup_suffix_A1_s0_deadhist_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3 | A3 | 0 | 20261205T111017Z_cleanup_suffix_A3_s0_deadhist_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_B | B | 0 | 20261205T111945Z_cleanup_suffix_B_s0_deadhist_B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3B | A3B | 0 | 20261205T112914Z_cleanup_suffix_A3B_s0_deadhist_A3B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A0 | A0 | 1 | 20261205T201715Z_cleanup_suffix_A0_s1_deadhist_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A1 | A1 | 1 | 20261205T202707Z_cleanup_suffix_A1_s1_deadhist_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3 | A3 | 1 | 20261205T203636Z_cleanup_suffix_A3_s1_deadhist_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_B | B | 1 | 20261205T204602Z_cleanup_suffix_B_s1_deadhist_B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3B | A3B | 1 | 20261205T205533Z_cleanup_suffix_A3B_s1_deadhist_A3B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A0 | A0 | 2 | 20261205T210502Z_cleanup_suffix_A0_s2_deadhist_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A1 | A1 | 2 | 20261205T211436Z_cleanup_suffix_A1_s2_deadhist_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3 | A3 | 2 | 20261205T212408Z_cleanup_suffix_A3_s2_deadhist_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_B | B | 2 | 20261205T213336Z_cleanup_suffix_B_s2_deadhist_B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadhist_A3B | A3B | 2 | 20261205T214306Z_cleanup_suffix_A3B_s2_deadhist_A3B_144695bf050a | 2 | 0.42 | false | 0.3 | true | true | 60 | 1 | 6 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A0 | A0 | 1 | 20261205T215230Z_cleanup_suffix_A0_s1_deadbase_A0_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A1 | A1 | 1 | 20261205T220209Z_cleanup_suffix_A1_s1_deadbase_A1_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A3 | A3 | 1 | 20261205T221140Z_cleanup_suffix_A3_s1_deadbase_A3_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A0 | A0 | 2 | 20261205T222116Z_cleanup_suffix_A0_s2_deadbase_A0_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A1 | A1 | 2 | 20261205T223056Z_cleanup_suffix_A1_s2_deadbase_A1_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadbase_A3 | A3 | 2 | 20261205T224029Z_cleanup_suffix_A3_s2_deadbase_A3_144695bf050a | 2 | 0.42 | false | 0.3 | false | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A0 | A0 | 0 | 20261206T025808Z_cleanup_suffix_A0_s0_deadnocount_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A1 | A1 | 0 | 20261206T030742Z_cleanup_suffix_A1_s0_deadnocount_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A3 | A3 | 0 | 20261206T031709Z_cleanup_suffix_A3_s0_deadnocount_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A0 | A0 | 1 | 20261206T032636Z_cleanup_suffix_A0_s1_deadnocount_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A1 | A1 | 1 | 20261206T033610Z_cleanup_suffix_A1_s1_deadnocount_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A3 | A3 | 1 | 20261206T034536Z_cleanup_suffix_A3_s1_deadnocount_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A0 | A0 | 2 | 20261206T035502Z_cleanup_suffix_A0_s2_deadnocount_A0_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A1 | A1 | 2 | 20261206T040447Z_cleanup_suffix_A1_s2_deadnocount_A1_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs | deadnocount_A3 | A3 | 2 | 20261206T041419Z_cleanup_suffix_A3_s2_deadnocount_A3_144695bf050a | 2 | 0.42 | false | 0.3 | true | false | 60 | 1 | 4 | 100000000 | 256 | 7aa37017b3158bc19619ae21f78d6198028b737d |
| results_local/runs_oldcap | smoke_all_A3B | A3B | 0 | 20261205T061938Z_cleanup_suffix_A3B_s0_smoke_all_A3B_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 0.5 | 6 | 16000 | 8 | e1884e93d7ea9540734851cb5d1fb8036dfdfdc9 |
| results_local/runs_oldcap | all_A3B | A3B | 0 | 20261205T064404Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a | 2 | 0.3 | true | 0.15 | true | true | 40 | 0.5 | 6 | 100000000 | 256 | af1039f1d3f93a0a2d52ea6a8806417f2fe803db |

## Last 10% of training metrics

For each run, this is the arithmetic mean of the final `ceil(0.1 × metric-row-count)` rows in its `metrics.jsonl`. The final column groups are separate by `runs` versus `runs_oldcap`, so same-named tags in the two folders are not combined.

| source | tag | seed | collective_return | cleaning_rate | equality | frac_steps_polluted | pollution_bin_0 | pollution_bin_5 | pollution_bin_9 | apples_bin_0 | apples_bin_5 | apples_bin_9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| results_local/runs | all_A0 | 0 | 0.720803 | 0.053512 | 0.996065 | 0.730706 | 0.092246 | 0.808709 | 0.880202 | 0.549610 | 0.019860 | 0.004008 |
| results_local/runs | all_A1 | 0 | 0.798127 | 0.071524 | 0.994012 | 0.730714 | 0.092248 | 0.796842 | 0.755181 | 0.504190 | 0.000890 | 0.000740 |
| results_local/runs | hist_A0 | 0 | 0.476319 | 0.066275 | 0.996529 | 0.839886 | 0.109879 | 0.880220 | 0.880220 | 0.543164 | 0.010538 | 0.002137 |
| results_local/runs | hist_A1 | 0 | 0.530745 | 0.084351 | 0.998112 | 0.839886 | 0.109879 | 0.873580 | 0.861774 | 0.493378 | 0.000189 | 0.000133 |
| results_local/runs | all_A3B | 0 | 0.810218 | 0.074614 | 0.998800 | 0.730713 | 0.092248 | 0.787671 | 0.845848 | 0.498514 | 0.000441 | 0.000243 |
| results_local/runs | hist_A3 | 0 | 0.533871 | 0.087800 | 0.997652 | 0.839886 | 0.109879 | 0.872470 | 0.871907 | 0.490391 | 0.000150 | 0.000094 |
| results_local/runs | hist_B | 0 | 0.532057 | 0.085921 | 0.995587 | 0.839886 | 0.109879 | 0.877895 | 0.870692 | 0.492060 | 0.000163 | 0.000122 |
| results_local/runs | hist_A3B | 0 | 0.533538 | 0.088571 | 0.997402 | 0.839886 | 0.109879 | 0.873607 | 0.869296 | 0.490810 | 0.000476 | 0.000314 |
| results_local/runs | base_A0 | 0 | 0.520601 | 0.069258 | 0.993081 | 0.839886 | 0.109879 | 0.880180 | 0.880181 | 0.499502 | 0.001019 | 0.000196 |
| results_local/runs | base_A1 | 0 | 0.528743 | 0.082996 | 0.995439 | 0.839886 | 0.109879 | 0.878067 | 0.864924 | 0.493851 | 0.000142 | 0.000108 |
| results_local/runs | base_A3 | 0 | 0.531717 | 0.088950 | 0.998329 | 0.839886 | 0.109879 | 0.875495 | 0.861461 | 0.491700 | 0.000117 | 0.000079 |
| results_local/runs | slowdirt_A0 | 0 | 0.754982 | 0.060616 | 0.985727 | 0.730710 | 0.092248 | 0.807739 | 0.880032 | 0.518260 | 0.007581 | 0.001174 |
| results_local/runs | slowdirt_A1 | 0 | 0.783316 | 0.072808 | 0.995465 | 0.730714 | 0.092248 | 0.807048 | 0.840146 | 0.506946 | 0.001542 | 0.000706 |
| results_local/runs | slowdirt_A3 | 0 | 0.800881 | 0.075820 | 0.998889 | 0.730714 | 0.092248 | 0.802948 | 0.856088 | 0.500702 | 0.000565 | 0.000275 |
| results_local/runs | deadbase_A0 | 0 | 0.109703 | 0.085881 | 0.987971 | 0.927223 | 0.363090 | 0.878549 | 0.879510 | 0.135527 | 0.000247 | 0.000095 |
| results_local/runs | deadbase_A1 | 0 | 0.074077 | 0.103070 | 0.950526 | 0.940786 | 0.386332 | 0.871912 | 0.867453 | 0.072603 | 0.000059 | 0.000050 |
| results_local/runs | deadbase_A3 | 0 | 0.218469 | 0.103473 | 0.983346 | 0.897345 | 0.298871 | 0.873122 | 0.868856 | 0.249168 | 0.000160 | 0.000119 |
| results_local/runs | deadhist_A0 | 0 | 0.080220 | 0.097750 | 0.915244 | 0.942304 | 0.386083 | 0.836591 | 0.858966 | 0.095378 | 0.000990 | 0.000339 |
| results_local/runs | deadhist_A1 | 0 | 0.036559 | 0.093428 | 0.951490 | 0.959876 | 0.409634 | 0.867178 | 0.851598 | 0.040326 | 0.000158 | 0.000130 |
| results_local/runs | deadhist_A3 | 0 | 0.843621 | 0.123035 | 0.891864 | 0.472538 | 0.306388 | 0.406657 | 0.403058 | 0.219097 | 0.100487 | 0.110527 |
| results_local/runs | deadhist_B | 0 | 0.077387 | 0.100641 | 0.877999 | 0.939053 | 0.383843 | 0.860688 | 0.848261 | 0.077573 | 0.000325 | 0.000274 |
| results_local/runs | deadhist_A3B | 0 | 0.943948 | 0.119301 | 0.866193 | 0.432448 | 0.310292 | 0.396616 | 0.396664 | 0.206954 | 0.130152 | 0.124228 |
| results_local/runs | deadhist_A0 | 1 | 0.072806 | 0.113696 | 0.874009 | 0.947525 | 0.391919 | 0.822046 | 0.831553 | 0.085613 | 0.001393 | 0.000440 |
| results_local/runs | deadhist_A1 | 1 | 0.069349 | 0.098620 | 0.915317 | 0.944072 | 0.388913 | 0.873453 | 0.872377 | 0.070236 | 0.000318 | 0.000211 |
| results_local/runs | deadhist_A3 | 1 | 0.711535 | 0.120923 | 0.890462 | 0.546893 | 0.310430 | 0.427764 | 0.441058 | 0.207046 | 0.088010 | 0.083263 |
| results_local/runs | deadhist_B | 1 | 0.095855 | 0.096051 | 0.890610 | 0.929833 | 0.370327 | 0.872524 | 0.874835 | 0.107305 | 0.000520 | 0.000209 |
| results_local/runs | deadhist_A3B | 1 | 0.728948 | 0.131574 | 0.897822 | 0.509563 | 0.295150 | 0.410679 | 0.417025 | 0.239264 | 0.086825 | 0.084723 |
| results_local/runs | deadhist_A0 | 2 | 0.068533 | 0.107262 | 0.973662 | 0.945537 | 0.389633 | 0.824432 | 0.832869 | 0.088357 | 0.000954 | 0.000286 |
| results_local/runs | deadhist_A1 | 2 | 0.063633 | 0.101605 | 0.906103 | 0.945116 | 0.393072 | 0.874786 | 0.863649 | 0.060394 | 0.000248 | 0.000150 |
| results_local/runs | deadhist_A3 | 2 | 0.981096 | 0.121808 | 0.861809 | 0.399121 | 0.308403 | 0.389868 | 0.387853 | 0.211236 | 0.145313 | 0.147197 |
| results_local/runs | deadhist_B | 2 | 0.145061 | 0.101442 | 0.880237 | 0.911106 | 0.353405 | 0.875889 | 0.868919 | 0.133962 | 0.000536 | 0.000274 |
| results_local/runs | deadhist_A3B | 2 | 0.875562 | 0.118976 | 0.870332 | 0.460784 | 0.305985 | 0.399022 | 0.404909 | 0.218618 | 0.126155 | 0.120163 |
| results_local/runs | deadbase_A0 | 1 | 0.136473 | 0.091802 | 0.969243 | 0.918811 | 0.345883 | 0.880137 | 0.880136 | 0.178840 | 0.000988 | 0.000489 |
| results_local/runs | deadbase_A1 | 1 | 0.078964 | 0.098775 | 0.943980 | 0.939011 | 0.383394 | 0.872988 | 0.867139 | 0.078174 | 0.000136 | 0.000112 |
| results_local/runs | deadbase_A3 | 1 | 0.183679 | 0.102206 | 0.926789 | 0.904925 | 0.323446 | 0.875042 | 0.871231 | 0.188092 | 0.000432 | 0.000309 |
| results_local/runs | deadbase_A0 | 2 | 0.116679 | 0.085845 | 0.994029 | 0.926012 | 0.358803 | 0.877954 | 0.878775 | 0.151878 | 0.001082 | 0.000508 |
| results_local/runs | deadbase_A1 | 2 | 0.070957 | 0.099171 | 0.952070 | 0.941967 | 0.387933 | 0.873346 | 0.867709 | 0.067185 | 0.000193 | 0.000159 |
| results_local/runs | deadbase_A3 | 2 | 0.223825 | 0.100202 | 0.940826 | 0.892539 | 0.303368 | 0.876033 | 0.871139 | 0.223911 | 0.000291 | 0.000224 |
| results_local/runs | deadnocount_A0 | 0 | 0.076300 | 0.113449 | 0.977530 | 0.944477 | 0.386459 | 0.804086 | 0.809419 | 0.097213 | 0.003173 | 0.000930 |
| results_local/runs | deadnocount_A1 | 0 | 0.055580 | 0.099643 | 0.956736 | 0.955032 | 0.398959 | 0.874507 | 0.868882 | 0.058177 | 0.000224 | 0.000134 |
| results_local/runs | deadnocount_A3 | 0 | 0.328827 | 0.128029 | 0.941569 | 0.776882 | 0.303367 | 0.539831 | 0.769180 | 0.229308 | 0.022872 | 0.007323 |
| results_local/runs | deadnocount_A0 | 1 | 0.072806 | 0.113696 | 0.874009 | 0.947525 | 0.391919 | 0.822046 | 0.831553 | 0.085613 | 0.001393 | 0.000440 |
| results_local/runs | deadnocount_A1 | 1 | 0.066540 | 0.097983 | 0.886707 | 0.946925 | 0.390855 | 0.875795 | 0.866899 | 0.072263 | 0.000400 | 0.000269 |
| results_local/runs | deadnocount_A3 | 1 | 0.678679 | 0.118673 | 0.895743 | 0.555772 | 0.308299 | 0.421357 | 0.454754 | 0.215682 | 0.084564 | 0.078209 |
| results_local/runs | deadnocount_A0 | 2 | 0.060368 | 0.111135 | 0.961044 | 0.949559 | 0.394124 | 0.824047 | 0.835666 | 0.068301 | 0.000392 | 0.000079 |
| results_local/runs | deadnocount_A1 | 2 | 0.061936 | 0.100667 | 0.984727 | 0.945972 | 0.393028 | 0.873692 | 0.864599 | 0.064160 | 0.000111 | 0.000091 |
| results_local/runs | deadnocount_A3 | 2 | 0.725978 | 0.126326 | 0.856857 | 0.504716 | 0.309269 | 0.404344 | 0.415047 | 0.205692 | 0.094219 | 0.090523 |
| results_local/runs_oldcap | smoke_all_A3B | 0 | 0.107344 | 0.122813 | 0.812325 | 0.716125 | 0.090329 | 0.757545 | 0.872268 | 0.745779 | 0.575635 | 0.385113 |
| results_local/runs_oldcap | all_A3B | 0 | 0.808460 | 0.074004 | 0.998219 | 0.730714 | 0.092248 | 0.772220 | 0.839385 | 0.499159 | 0.000637 | 0.000494 |
| results_local/runs | all_A0 | mean (n=1) | 0.720803 | 0.053512 | 0.996065 | 0.730706 | 0.092246 | 0.808709 | 0.880202 | 0.549610 | 0.019860 | 0.004008 |
| results_local/runs | all_A1 | mean (n=1) | 0.798127 | 0.071524 | 0.994012 | 0.730714 | 0.092248 | 0.796842 | 0.755181 | 0.504190 | 0.000890 | 0.000740 |
| results_local/runs | all_A3B | mean (n=1) | 0.810218 | 0.074614 | 0.998800 | 0.730713 | 0.092248 | 0.787671 | 0.845848 | 0.498514 | 0.000441 | 0.000243 |
| results_local/runs | base_A0 | mean (n=1) | 0.520601 | 0.069258 | 0.993081 | 0.839886 | 0.109879 | 0.880180 | 0.880181 | 0.499502 | 0.001019 | 0.000196 |
| results_local/runs | base_A1 | mean (n=1) | 0.528743 | 0.082996 | 0.995439 | 0.839886 | 0.109879 | 0.878067 | 0.864924 | 0.493851 | 0.000142 | 0.000108 |
| results_local/runs | base_A3 | mean (n=1) | 0.531717 | 0.088950 | 0.998329 | 0.839886 | 0.109879 | 0.875495 | 0.861461 | 0.491700 | 0.000117 | 0.000079 |
| results_local/runs | deadbase_A0 | mean (n=3) | 0.120952 | 0.087843 | 0.983747 | 0.924016 | 0.355925 | 0.878880 | 0.879474 | 0.155415 | 0.000772 | 0.000364 |
| results_local/runs | deadbase_A1 | mean (n=3) | 0.074666 | 0.100339 | 0.948859 | 0.940588 | 0.385886 | 0.872749 | 0.867434 | 0.072654 | 0.000129 | 0.000107 |
| results_local/runs | deadbase_A3 | mean (n=3) | 0.208658 | 0.101960 | 0.950320 | 0.898270 | 0.308562 | 0.874732 | 0.870409 | 0.220391 | 0.000294 | 0.000217 |
| results_local/runs | deadhist_A0 | mean (n=3) | 0.073853 | 0.106236 | 0.920972 | 0.945122 | 0.389212 | 0.827689 | 0.841129 | 0.089783 | 0.001112 | 0.000355 |
| results_local/runs | deadhist_A1 | mean (n=3) | 0.056514 | 0.097885 | 0.924303 | 0.949688 | 0.397206 | 0.871806 | 0.862541 | 0.056985 | 0.000241 | 0.000164 |
| results_local/runs | deadhist_A3 | mean (n=3) | 0.845418 | 0.121922 | 0.881378 | 0.472851 | 0.308407 | 0.408096 | 0.410656 | 0.212460 | 0.111270 | 0.113662 |
| results_local/runs | deadhist_A3B | mean (n=3) | 0.849486 | 0.123284 | 0.878116 | 0.467599 | 0.303809 | 0.402106 | 0.406200 | 0.221612 | 0.114377 | 0.109705 |
| results_local/runs | deadhist_B | mean (n=3) | 0.106101 | 0.099378 | 0.882949 | 0.926664 | 0.369192 | 0.869701 | 0.864005 | 0.106280 | 0.000460 | 0.000252 |
| results_local/runs | deadnocount_A0 | mean (n=3) | 0.069825 | 0.112760 | 0.937528 | 0.947187 | 0.390834 | 0.816726 | 0.825546 | 0.083709 | 0.001653 | 0.000483 |
| results_local/runs | deadnocount_A1 | mean (n=3) | 0.061352 | 0.099431 | 0.942723 | 0.949310 | 0.394281 | 0.874665 | 0.866793 | 0.064867 | 0.000245 | 0.000165 |
| results_local/runs | deadnocount_A3 | mean (n=3) | 0.577828 | 0.124343 | 0.898056 | 0.612457 | 0.306978 | 0.455177 | 0.546327 | 0.216894 | 0.067218 | 0.058685 |
| results_local/runs | hist_A0 | mean (n=1) | 0.476319 | 0.066275 | 0.996529 | 0.839886 | 0.109879 | 0.880220 | 0.880220 | 0.543164 | 0.010538 | 0.002137 |
| results_local/runs | hist_A1 | mean (n=1) | 0.530745 | 0.084351 | 0.998112 | 0.839886 | 0.109879 | 0.873580 | 0.861774 | 0.493378 | 0.000189 | 0.000133 |
| results_local/runs | hist_A3 | mean (n=1) | 0.533871 | 0.087800 | 0.997652 | 0.839886 | 0.109879 | 0.872470 | 0.871907 | 0.490391 | 0.000150 | 0.000094 |
| results_local/runs | hist_A3B | mean (n=1) | 0.533538 | 0.088571 | 0.997402 | 0.839886 | 0.109879 | 0.873607 | 0.869296 | 0.490810 | 0.000476 | 0.000314 |
| results_local/runs | hist_B | mean (n=1) | 0.532057 | 0.085921 | 0.995587 | 0.839886 | 0.109879 | 0.877895 | 0.870692 | 0.492060 | 0.000163 | 0.000122 |
| results_local/runs | slowdirt_A0 | mean (n=1) | 0.754982 | 0.060616 | 0.985727 | 0.730710 | 0.092248 | 0.807739 | 0.880032 | 0.518260 | 0.007581 | 0.001174 |
| results_local/runs | slowdirt_A1 | mean (n=1) | 0.783316 | 0.072808 | 0.995465 | 0.730714 | 0.092248 | 0.807048 | 0.840146 | 0.506946 | 0.001542 | 0.000706 |
| results_local/runs | slowdirt_A3 | mean (n=1) | 0.800881 | 0.075820 | 0.998889 | 0.730714 | 0.092248 | 0.802948 | 0.856088 | 0.500702 | 0.000565 | 0.000275 |
| results_local/runs_oldcap | all_A3B | mean (n=1) | 0.808460 | 0.074004 | 0.998219 | 0.730714 | 0.092248 | 0.772220 | 0.839385 | 0.499159 | 0.000637 | 0.000494 |
| results_local/runs_oldcap | smoke_all_A3B | mean (n=1) | 0.107344 | 0.122813 | 0.812325 | 0.716125 | 0.090329 | 0.757545 | 0.872268 | 0.745779 | 0.575635 | 0.385113 |

## History-run metrics

These are per-run means over the same final-10% rows; group means are arithmetic means across available seeds.

| source | tag | seed | own_recent_unclipped_max | history_fraction_at_cap |
| --- | --- | --- | --- | --- |
| results_local/runs | all_A0 | 0 | 45.774951 | 0.006333 |
| results_local/runs | all_A1 | 0 | 47.822241 | 0.045077 |
| results_local/runs | hist_A0 | 0 | 42.964142 | 0.000262 |
| results_local/runs | hist_A1 | 0 | 46.098645 | 0.011161 |
| results_local/runs | all_A3B | 0 | 48.214510 | 0.000000 |
| results_local/runs | hist_A3 | 0 | 46.322030 | 0.000000 |
| results_local/runs | hist_B | 0 | 46.225375 | 0.000000 |
| results_local/runs | hist_A3B | 0 | 46.475925 | 0.000000 |
| results_local/runs | deadhist_A0 | 0 | 33.647339 | 0.000000 |
| results_local/runs | deadhist_A1 | 0 | 20.437588 | 0.000000 |
| results_local/runs | deadhist_A3 | 0 | 38.508655 | 0.000000 |
| results_local/runs | deadhist_B | 0 | 30.120320 | 0.000000 |
| results_local/runs | deadhist_A3B | 0 | 38.745591 | 0.000000 |
| results_local/runs | deadhist_A0 | 1 | 33.094587 | 0.000000 |
| results_local/runs | deadhist_A1 | 1 | 26.711110 | 0.000000 |
| results_local/runs | deadhist_A3 | 1 | 38.716185 | 0.000000 |
| results_local/runs | deadhist_B | 1 | 29.155581 | 0.000000 |
| results_local/runs | deadhist_A3B | 1 | 39.866106 | 0.000000 |
| results_local/runs | deadhist_A0 | 2 | 27.961080 | 0.000000 |
| results_local/runs | deadhist_A1 | 2 | 25.691193 | 0.000000 |
| results_local/runs | deadhist_A3 | 2 | 39.692808 | 0.000000 |
| results_local/runs | deadhist_B | 2 | 37.723120 | 0.000000 |
| results_local/runs | deadhist_A3B | 2 | 37.580852 | 0.000000 |
| results_local/runs_oldcap | smoke_all_A3B | 0 | 15.593632 | 0.000000 |
| results_local/runs_oldcap | all_A3B | 0 | 48.140320 | 0.055552 |
| results_local/runs | all_A0 | mean (n=1) | 45.774951 | 0.006333 |
| results_local/runs | all_A1 | mean (n=1) | 47.822241 | 0.045077 |
| results_local/runs | all_A3B | mean (n=1) | 48.214510 | 0.000000 |
| results_local/runs | deadhist_A0 | mean (n=3) | 31.567668 | 0.000000 |
| results_local/runs | deadhist_A1 | mean (n=3) | 24.279964 | 0.000000 |
| results_local/runs | deadhist_A3 | mean (n=3) | 38.972550 | 0.000000 |
| results_local/runs | deadhist_A3B | mean (n=3) | 38.730850 | 0.000000 |
| results_local/runs | deadhist_B | mean (n=3) | 32.333007 | 0.000000 |
| results_local/runs | hist_A0 | mean (n=1) | 42.964142 | 0.000262 |
| results_local/runs | hist_A1 | mean (n=1) | 46.098645 | 0.011161 |
| results_local/runs | hist_A3 | mean (n=1) | 46.322030 | 0.000000 |
| results_local/runs | hist_A3B | mean (n=1) | 46.475925 | 0.000000 |
| results_local/runs | hist_B | mean (n=1) | 46.225375 | 0.000000 |
| results_local/runs_oldcap | all_A3B | mean (n=1) | 48.140320 | 0.055552 |
| results_local/runs_oldcap | smoke_all_A3B | mean (n=1) | 15.593632 | 0.000000 |

## Commands recorded in run_meta.json

| source | tag | seed | folder | command |
| --- | --- | --- | --- | --- |
| results_local/runs | all_A0 | 0 | 20261205T062456Z_cleanup_suffix_A0_s0_all_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T062456Z_cleanup_suffix_A0_s0_all_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=true history_window=50` |
| results_local/runs | all_A1 | 0 | 20261205T063432Z_cleanup_suffix_A1_s0_all_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T063432Z_cleanup_suffix_A1_s0_all_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=true history_window=50` |
| results_local/runs | hist_A0 | 0 | 20261205T065328Z_cleanup_suffix_A0_s0_hist_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T065328Z_cleanup_suffix_A0_s0_hist_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=true history_window=50` |
| results_local/runs | hist_A1 | 0 | 20261205T070306Z_cleanup_suffix_A1_s0_hist_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T070306Z_cleanup_suffix_A1_s0_hist_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=true history_window=50` |
| results_local/runs | all_A3B | 0 | 20261205T080436Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T080436Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=true history_window=50` |
| results_local/runs | hist_A3 | 0 | 20261205T081400Z_cleanup_suffix_A3_s0_hist_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T081400Z_cleanup_suffix_A3_s0_hist_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=true history_window=50` |
| results_local/runs | hist_B | 0 | 20261205T082328Z_cleanup_suffix_B_s0_hist_B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T082328Z_cleanup_suffix_B_s0_hist_B_144695bf050a/hydra CONDITION=B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=true history_window=50` |
| results_local/runs | hist_A3B | 0 | 20261205T083255Z_cleanup_suffix_A3B_s0_hist_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T083255Z_cleanup_suffix_A3B_s0_hist_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=true history_window=50` |
| results_local/runs | base_A0 | 0 | 20261205T084224Z_cleanup_suffix_A0_s0_base_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T084224Z_cleanup_suffix_A0_s0_base_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=false history_window=50` |
| results_local/runs | base_A1 | 0 | 20261205T085209Z_cleanup_suffix_A1_s0_base_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T085209Z_cleanup_suffix_A1_s0_base_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=false history_window=50` |
| results_local/runs | base_A3 | 0 | 20261205T090144Z_cleanup_suffix_A3_s0_base_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T090144Z_cleanup_suffix_A3_s0_base_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=1.0 suffix_include_history=false history_window=50` |
| results_local/runs | slowdirt_A0 | 0 | 20261205T091121Z_cleanup_suffix_A0_s0_slowdirt_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T091121Z_cleanup_suffix_A0_s0_slowdirt_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=false history_window=50` |
| results_local/runs | slowdirt_A1 | 0 | 20261205T092103Z_cleanup_suffix_A1_s0_slowdirt_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T092103Z_cleanup_suffix_A1_s0_slowdirt_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=false history_window=50` |
| results_local/runs | slowdirt_A3 | 0 | 20261205T093044Z_cleanup_suffix_A3_s0_slowdirt_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T093044Z_cleanup_suffix_A3_s0_slowdirt_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=false ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=false history_window=50` |
| results_local/runs | deadbase_A0 | 0 | 20261205T102205Z_cleanup_suffix_A0_s0_deadbase_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T102205Z_cleanup_suffix_A0_s0_deadbase_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A1 | 0 | 20261205T103152Z_cleanup_suffix_A1_s0_deadbase_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T103152Z_cleanup_suffix_A1_s0_deadbase_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A3 | 0 | 20261205T104134Z_cleanup_suffix_A3_s0_deadbase_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T104134Z_cleanup_suffix_A3_s0_deadbase_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadhist_A0 | 0 | 20261205T105112Z_cleanup_suffix_A0_s0_deadhist_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T105112Z_cleanup_suffix_A0_s0_deadhist_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A1 | 0 | 20261205T110044Z_cleanup_suffix_A1_s0_deadhist_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T110044Z_cleanup_suffix_A1_s0_deadhist_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3 | 0 | 20261205T111017Z_cleanup_suffix_A3_s0_deadhist_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T111017Z_cleanup_suffix_A3_s0_deadhist_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_B | 0 | 20261205T111945Z_cleanup_suffix_B_s0_deadhist_B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T111945Z_cleanup_suffix_B_s0_deadhist_B_144695bf050a/hydra CONDITION=B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3B | 0 | 20261205T112914Z_cleanup_suffix_A3B_s0_deadhist_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T112914Z_cleanup_suffix_A3B_s0_deadhist_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A0 | 1 | 20261205T201715Z_cleanup_suffix_A0_s1_deadhist_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T201715Z_cleanup_suffix_A0_s1_deadhist_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A1 | 1 | 20261205T202707Z_cleanup_suffix_A1_s1_deadhist_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T202707Z_cleanup_suffix_A1_s1_deadhist_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3 | 1 | 20261205T203636Z_cleanup_suffix_A3_s1_deadhist_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T203636Z_cleanup_suffix_A3_s1_deadhist_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_B | 1 | 20261205T204602Z_cleanup_suffix_B_s1_deadhist_B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T204602Z_cleanup_suffix_B_s1_deadhist_B_144695bf050a/hydra CONDITION=B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3B | 1 | 20261205T205533Z_cleanup_suffix_A3B_s1_deadhist_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T205533Z_cleanup_suffix_A3B_s1_deadhist_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A0 | 2 | 20261205T210502Z_cleanup_suffix_A0_s2_deadhist_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T210502Z_cleanup_suffix_A0_s2_deadhist_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A1 | 2 | 20261205T211436Z_cleanup_suffix_A1_s2_deadhist_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T211436Z_cleanup_suffix_A1_s2_deadhist_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3 | 2 | 20261205T212408Z_cleanup_suffix_A3_s2_deadhist_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T212408Z_cleanup_suffix_A3_s2_deadhist_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_B | 2 | 20261205T213336Z_cleanup_suffix_B_s2_deadhist_B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T213336Z_cleanup_suffix_B_s2_deadhist_B_144695bf050a/hydra CONDITION=B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadhist_A3B | 2 | 20261205T214306Z_cleanup_suffix_A3B_s2_deadhist_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T214306Z_cleanup_suffix_A3B_s2_deadhist_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=true` |
| results_local/runs | deadbase_A0 | 1 | 20261205T215230Z_cleanup_suffix_A0_s1_deadbase_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T215230Z_cleanup_suffix_A0_s1_deadbase_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A1 | 1 | 20261205T220209Z_cleanup_suffix_A1_s1_deadbase_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T220209Z_cleanup_suffix_A1_s1_deadbase_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A3 | 1 | 20261205T221140Z_cleanup_suffix_A3_s1_deadbase_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T221140Z_cleanup_suffix_A3_s1_deadbase_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A0 | 2 | 20261205T222116Z_cleanup_suffix_A0_s2_deadbase_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T222116Z_cleanup_suffix_A0_s2_deadbase_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A1 | 2 | 20261205T223056Z_cleanup_suffix_A1_s2_deadbase_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T223056Z_cleanup_suffix_A1_s2_deadbase_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadbase_A3 | 2 | 20261205T224029Z_cleanup_suffix_A3_s2_deadbase_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T224029Z_cleanup_suffix_A3_s2_deadbase_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=false suffix_include_history=false` |
| results_local/runs | deadnocount_A0 | 0 | 20261206T025808Z_cleanup_suffix_A0_s0_deadnocount_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T025808Z_cleanup_suffix_A0_s0_deadnocount_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A1 | 0 | 20261206T030742Z_cleanup_suffix_A1_s0_deadnocount_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T030742Z_cleanup_suffix_A1_s0_deadnocount_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A3 | 0 | 20261206T031709Z_cleanup_suffix_A3_s0_deadnocount_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T031709Z_cleanup_suffix_A3_s0_deadnocount_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A0 | 1 | 20261206T032636Z_cleanup_suffix_A0_s1_deadnocount_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T032636Z_cleanup_suffix_A0_s1_deadnocount_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A1 | 1 | 20261206T033610Z_cleanup_suffix_A1_s1_deadnocount_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T033610Z_cleanup_suffix_A1_s1_deadnocount_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A3 | 1 | 20261206T034536Z_cleanup_suffix_A3_s1_deadnocount_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=1 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T034536Z_cleanup_suffix_A3_s1_deadnocount_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A0 | 2 | 20261206T035502Z_cleanup_suffix_A0_s2_deadnocount_A0_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T035502Z_cleanup_suffix_A0_s2_deadnocount_A0_144695bf050a/hydra CONDITION=A0 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A1 | 2 | 20261206T040447Z_cleanup_suffix_A1_s2_deadnocount_A1_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T040447Z_cleanup_suffix_A1_s2_deadnocount_A1_144695bf050a/hydra CONDITION=A1 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs | deadnocount_A3 | 2 | 20261206T041419Z_cleanup_suffix_A3_s2_deadnocount_A3_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=2 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261206T041419Z_cleanup_suffix_A3_s2_deadnocount_A3_144695bf050a/hydra CONDITION=A3 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 ENV_KWARGS.remove_apple_counter=true suffix_include_history=false` |
| results_local/runs_oldcap | smoke_all_A3B | 0 | 20261205T061938Z_cleanup_suffix_A3B_s0_smoke_all_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T061938Z_cleanup_suffix_A3B_s0_smoke_all_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=true history_window=50 NUM_ENVS=8 TOTAL_TIMESTEPS=16000` |
| results_local/runs_oldcap | all_A3B | 0 | 20261205T064404Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a | `/workspace/SocialJax/.venv/bin/python /workspace/SocialJax/scripts/train_logged.py --algo IPPO --env cleanup_suffix reward=individual SEED=0 WANDB_MODE=disabled PROJECT=599j-shared-state ENTITY=null hydra.run.dir=/workspace/SocialJax/results_local/runs/20261205T064404Z_cleanup_suffix_A3B_s0_all_A3B_144695bf050a/hydra CONDITION=A3B GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=true ENV_KWARGS.start_pollution_max=0.15 ENV_KWARGS.remove_apple_counter=true ENV_KWARGS.dirt_spawn_scale=0.5 suffix_include_history=true history_window=50` |

## Metric definitions quoted from `algorithms/IPPO/ippo_cnn_cleanup_suffix.py`

```python
metric["collective_return"] = returns.sum() / episode_len
metric["clean_actions_per_agent"] = metric["clean_action_info"] * episode_len
metric["cleaning_rate"] = metric["clean_actions_per_agent"] / episode_len
return_scale = jnp.abs(returns).mean() + 1e-8
gini = jnp.abs(returns[:, None] - returns[None, :]).sum() / (
    2 * n_agents * n_agents * return_scale
)
metric["equality"] = 1.0 - gini
```

## Upstream comparison

Command: `git diff 67383704d5e54fb4d49a3dbc7f50afa92ccfa6db --stat`

```text
.env.example                                       |   6 +
 .gitignore                                         |   8 +
 algorithms/IPPO/_runner.py                         |  25 +-
 algorithms/IPPO/config/ippo_cnn_cleanup.yaml       |   2 +
 .../IPPO/config/ippo_cnn_cleanup_suffix.yaml       |  26 +
 algorithms/IPPO/config/ippo_cnn_harvest_open.yaml  |   1 +
 algorithms/IPPO/ippo_cnn_cleanup_suffix.py         | 454 ++++++++++++++++
 logistics/HANDOFF.md                               | 189 +++++++
 logistics/RUNBOOK.md                               |  87 ++++
 logistics/RUNPOD.md                                |  67 +++
 .../plans/2026-12-03_can_A3_learn_to_clean.md      | 103 ++++
 logistics/research_plan.md                         | 131 +++++
 .../7-agents_A0_seed-0_frames-250.gif              | Bin 0 -> 1703934 bytes
 .../7-agents_A3_seed-0_frames-250.gif              | Bin 0 -> 1716956 bytes
 logistics/results/2026-12-02_pilot/README.md       |  98 ++++
 .../2026-12-02_pilot/diag_rollout_output.txt       |  60 +++
 .../results/2026-12-02_pilot/pilot_A0_vs_A3.png    | Bin 0 -> 215898 bytes
 notebooks/colab_runner.ipynb                       | 218 ++++++++
 rollout.gif                                        | Bin 0 -> 1651683 bytes
 scripts/diag_rollout.py                            |  86 +++
 scripts/inspect_policy.py                          | 579 +++++++++++++++++++++
 scripts/launch.py                                  | 211 ++++++++
 scripts/pilot_A0_A3.sh                             |  29 ++
 scripts/plot_metrics.py                            |  61 +++
 scripts/plot_runs.py                               | 354 +++++++++++++
 scripts/render_gif.py                              | 135 +++++
 scripts/run_overnight.sh                           | 141 +++++
 scripts/setup_env.sh                               |  37 ++
 scripts/summarize_runs.py                          | 111 ++++
 scripts/train_logged.py                            |  88 ++++
 socialjax/environments/cleanup/clean_up.py         |  70 ++-
 suffix/__init__.py                                 |   1 +
 suffix/conditions.py                               |  44 ++
 suffix/global_state.py                             | 125 +++++
 suffix/network.py                                  |  42 ++
 tests/test_suffix.py                               | 472 +++++++++++++++++
 36 files changed, 4054 insertions(+), 7 deletions(-)
```

### One line per changed file

- `.env.example` — Adds blank environment-variable entries for W&B and VLM API settings.
- `.gitignore` — Adds ignore rules for local virtual environments, run outputs, logs, secrets, and generated artifacts.
- `algorithms/IPPO/_runner.py` — Adds optional environment-specific evaluation, resolved-config output, and a GIF-skip path.
- `algorithms/IPPO/config/ippo_cnn_cleanup.yaml` — Sets the Cleanup view size and adds the optional initial-dirt-fraction setting.
- `algorithms/IPPO/config/ippo_cnn_cleanup_suffix.yaml` — Adds the Cleanup suffix-run configuration and its suffix/environment flags.
- `algorithms/IPPO/config/ippo_cnn_harvest_open.yaml` — Sets the Harvest-open view size to the project value.
- `algorithms/IPPO/ippo_cnn_cleanup_suffix.py` — Adds the independent-agent Cleanup IPPO suffix training path, condition transforms, and training metrics.
- `logistics/HANDOFF.md` — Adds project handoff rules, experiment constraints, and operating notes.
- `logistics/RUNBOOK.md` — Adds setup and run instructions for local, Colab, and Linux GPU environments.
- `logistics/RUNPOD.md` — Adds RunPod-specific setup and operation notes.
- `logistics/plans/2026-12-03_can_A3_learn_to_clean.md` — Adds a dated plan for testing A3 cleaning behavior.
- `logistics/research_plan.md` — Adds the shared-state research question, experiment outline, and hypotheses.
- `logistics/results/2026-12-02_pilot/7-agents_A0_seed-0_frames-250.gif` — Adds a 250-frame pilot GIF for the seven-agent A0 run.
- `logistics/results/2026-12-02_pilot/7-agents_A3_seed-0_frames-250.gif` — Adds a 250-frame pilot GIF for the seven-agent A3 run.
- `logistics/results/2026-12-02_pilot/README.md` — Adds the A0/A3 pilot setup and reported pilot results.
- `logistics/results/2026-12-02_pilot/diag_rollout_output.txt` — Adds saved diagnostic-rollout console output for A0 and A3.
- `logistics/results/2026-12-02_pilot/pilot_A0_vs_A3.png` — Adds a pilot comparison plot for A0 and A3.
- `notebooks/colab_runner.ipynb` — Adds a Colab notebook for running the project workflow.
- `rollout.gif` — Adds a generated rollout GIF.
- `scripts/diag_rollout.py` — Adds a checkpoint diagnostic rollout and suffix-ablation script.
- `scripts/inspect_policy.py` — Adds a saved-policy inspection script with suffix interventions and per-agent rollout reports.
- `scripts/launch.py` — Adds a run-directory launcher that records run metadata and captures process logs.
- `scripts/pilot_A0_A3.sh` — Adds a shell launcher for the A0/A3 pilot runs.
- `scripts/plot_metrics.py` — Adds plots from one run's training metrics.
- `scripts/plot_runs.py` — Adds discovery, grouping, and plotting for tagged Cleanup suffix runs.
- `scripts/render_gif.py` — Adds a command-line wrapper for rendering a saved Cleanup policy as a GIF.
- `scripts/run_overnight.sh` — Adds ordered overnight-run orchestration, run skipping, stop-file handling, and logging.
- `scripts/setup_env.sh` — Adds a script to create a pinned Python environment for CPU or CUDA.
- `scripts/summarize_runs.py` — Adds tabular aggregation of run metrics.
- `scripts/train_logged.py` — Adds JSONL persistence for W&B scalar logs while dispatching to the stock training entry point.
- `socialjax/environments/cleanup/clean_up.py` — Adds Cleanup start-pollution, inventory-observation masking, history-state, and dirt-spawn options.
- `suffix/__init__.py` — Adds the suffix package initializer.
- `suffix/conditions.py` — Adds suffix condition identifiers, validation, and slot masks.
- `suffix/global_state.py` — Adds Cleanup global-state suffix construction and history/spawn-rate values.
- `suffix/network.py` — Adds an actor-critic network that accepts image observations with suffix vectors.
- `tests/test_suffix.py` — Adds tests for Cleanup suffix values, conditions, and the suffix network.

## Uncommitted differences and observed file discrepancies

At the start of this task, `git status --short` showed `?? requirements-cpu.txt` and no tracked-file changes.

Working-tree status (`git status --short --untracked-files=all`):

```text
?? requirements-cpu.txt
?? results_facts.md
?? scripts/collect_facts.py
```

At report generation, status lists `requirements-cpu.txt` plus the two files created for this report; no modified or deleted tracked paths are listed.
Distinct `run_meta.json` git_commit values among listed runs: `7aa37017b3158bc19619ae21f78d6198028b737d`, `af1039f1d3f93a0a2d52ea6a8806417f2fe803db`, `e1884e93d7ea9540734851cb5d1fb8036dfdfdc9`.
Current HEAD: `7aa37017b3158bc19619ae21f78d6198028b737d`.
Resolved budget / environment-count / final-metric-step tuples and run counts: TOTAL_TIMESTEPS=100000000, NUM_ENVS=256, final_env_step=99840000, runs=48; TOTAL_TIMESTEPS=16000, NUM_ENVS=8, final_env_step=16000, runs=1.

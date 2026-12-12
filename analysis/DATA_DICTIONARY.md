# Source Data

Inferring Failure Patterns of Autonomous Driving Algorithms from Cross-Model Behavioral Responses

One UTF-8 CSV per quantitative figure or table. Fig. 1 illustrates the workflow. Its symbols and example cells are schematic. Raw observations and selection order are retained in the accompanying data repository. Rows with different panel identifiers use the columns relevant to that panel. Empty fields denote inapplicable, masked or unavailable quantities. Zero denotes a measured zero. Percentages use 0–100. The suffix pp denotes percentage points. Counts refer to scenarios unless specified. Scenario indices in the plotted grids start at one.

## Study design

TJ-iCity contains 500 scenarios. Each target, objective and method has its own path of 20 initial observations and ten additions of eight. The initial set is shared. Tests include all attempted scenarios. Only finite outcomes can be failures. Valid denominators exclude missing observations. Coverage equals 100 times cumulative failures divided by failures among valid scenes in the candidate pool. Coverage is undefined if there are no pool failures. Pool tested equals 100 times tests divided by 500. Proposed denotes TabPFN (TabPFN-3.5 for nuPlan), Low-rank denotes SVD and Random denotes the recorded uniform continuation without replacement. DriveRL-2400 is the recorded checkpoint label for DriveRL, the reinforcement learning policy in DriveZero. The target for both datasets is Pluto Hybrid, with Rule Expert and DriveRL also evaluated on TJ-iCity.

The TJ-iCity score is on [0,1]. Overall failure means a score strictly below 0.50. Insufficient route progress means ego_progress_along_expert_route strictly below 0.95. Zero arrival efficiency identifies non-arrival in the recorded protocol. A zero indicates failure for every remaining binary criterion. TTC means time to collision. The binary collision criterion refers to at-fault collisions.

## Main figures

- Fig2.csv gives the valid-case mean for each model and metric, multiplied by 100. P and C identifiers are display ranks within family. The original case_id is the join key.
- Fig3.csv contains the three cumulative paths for each panel. a uses coverage. b–d use failures. For a the random expectation and equal-tail 95% reference interval condition on five failures in the shared first 20. At budget b the additional count is hypergeometric with population 480, successes 61 and draws b minus 20. This interval describes the random design. The random polyline is the recorded sequence.
- Fig4.csv gives cumulative counts for three nuPlan objectives. Each objective starts with 50 common observations, followed by 18 additions of 25 from 9,599 eligible scenarios. Unknown results consume budget. nuPlan uses collision and offroad equal to one, score below 0.50, and zero for completion, ttc_strict or comfort_strict. No full-pool target recall is inferred.
- Fig5.csv gives coverage differences from the recorded random continuation. In c–e, only scenarios with three valid outcomes and exactly one failing target qualify. pool_failures refers to that target-specific subset. Empty gains denote a zero denominator. Additional SVD comparisons are identified by method.
- Fig6.csv partitions scenarios failing the TTC criterion by the presence of an at-fault collision. a selects for collision avoidance and b selects for TTC.
- Fig7.csv reports a, failure priority (one minus predicted pass score) for each untested scene before each batch and binary selection marks. b gives measured collision outcomes. c gives cumulative discovery. Frozen ranking reuses the first ordering. Historical propensity orders by failure frequency among valid reference models. d compares average precision (AP) immediately before and after each update on the same remaining scenarios. Only nine consecutive pairs of predictions exist.
- Fig8.csv contains a, distances to the goal in metres at each replay frame, b, four normalized scores of each planner, and c,d, measured actor poses through collision. Route completion refers to the target. In c, Pluto Hybrid did not complete the route (east500-0234). In d, it completed the route (east500-0190). final_second selects the final second. Times are seconds from replay start or relative to collision. Poses use metric coordinates and heading in radians. Contact times come from recorded events.
- Fig9.csv distinguishes the primary S218 trace, the S134 paired trace and eight review outcomes. The contact times are 19.2 s in S218 and 5.6 s (target) and 3.3 s (reference) in S134. The reference in S134 is the PLUTO-derived model identified in the model column. Speed is displacement of consecutive ego centres divided by elapsed seconds. Distance is between actor centres in metres. Contact refers to the identified interaction partner. The time series include surrounding frames. The review subset has one row per contact scenario. Counts are independent of the wording of agent narratives.

## Supplementary information

- Fig_S1.csv extends Fig. 4 to all six nuPlan objectives.
- Fig_S2.csv contains nine cumulative paths per method. Panel e uses counts because there are no observed wrong-way failures.
- Fig_S3.csv contains SVD risk, selection, masking and measured outcome as in Fig. 7a.
- Fig_S4.csv gives the nine paired AP changes in percentage points.
- Fig_S5.csv gives the S134 trajectory from the initial batch through collision with the same units as Fig. 8.
- Table_S1.csv gives both numerators and denominators for historical propensity and TabPFN at 100 tests.
- Table_S2.csv gives one matched pair per scenario. Cross-tabulate target_failure by reference_failure, with one indicating failure and zero indicating pass.
- Table_S3.csv records numerical and algorithmic settings for TJ-iCity. These are configuration values.
- Table_S4.csv gives failures and valid counts by target and criterion.

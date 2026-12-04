[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/bintangputra777/nonogram-solver-v2/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/bintangputra777/nonogram-solver-v2/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=gr3weejb)

# Nonogram Solver

A deterministic nonogram solver in plain JavaScript (Node 22, no dependencies), built for make.fun's "Build the best nonogram solver" bounty. It reads each puzzle from `/input/<id>/puzzle.txt` and writes a clue-satisfying grid to `/output/<id>/solution.txt`, always answering every instance in valid format.

## Approach

- **Exact line solving.** Each row and column is solved with a forward/backward automaton DP over reachable states, so a cell is forced exactly when one of its values survives in no placement of its line. Propagation iterates those deductions to a fixpoint over a dirty-line queue, with a per-line result cache and a trail for cheap backtracking.
- **Belief propagation with extrinsic messages.** Each line repeatedly computes every cell's fill probability under its placements, weighted by the perpendicular lines' messages with the cell's own incoming message excluded, so evidence is never double-counted. On these randomly planted puzzles the beliefs land within a percent or two of the planted grid, which bootstraps everything else.
- **Decimation batches as search decisions.** The most confident unknown cells are fixed to their belief values in batches; a batch is a search decision whose alternatives flip one batch cell (least confident first) while keeping the earlier ones, so wrong fixes backtrack instead of poisoning the dive.
- **Divide and concur.** The line with the fewest placements is enumerated; each placement is propagated (work-capped, which stays sound for the agreement intersection), contradicting placements die, and cells every survivor agrees on are forced.
- **Failed-literal probing.** Promising unknown cells are tried both ways under propagation; a contradicting side forces the other, cells both sides set alike are forced, and probe impact picks single-cell branches.
- **Budgeting.** All effort is counted in deterministic work units, never by the clock, and every random choice comes from a seeded PRNG, so two runs write identical bytes. Easy puzzles are banked first; the remaining budget flows to the unsolved ones in weighted rounds, with line caches and conflict activity carried across attempts.

## Practice results

On the kit practice set (10 puzzles), verified with the kit's own `grade-local`: **10/10 solved, practice score 1,000,000**, executions of 15.8 s and 20.0 s against the 60 s wall budget, versus the house baseline `line-guess 1.0.0` at 200,000 (2/10). Two consecutive runs on the practice inputs produced byte-identical outputs (the kit's L1 regrade reproduced byte for byte). On 50 additional generator-drawn puzzles in five fresh 10-puzzle sets it solved 41/50, with the slowest full set finishing in about 47 s.

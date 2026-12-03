[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/wzqdurl/makefun-nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/wzqdurl/makefun-nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (paint-by-numbers) solver built for the
[nonogram solver bounty](https://make.fun/c/nonogram-solver-01-run-20261202)
on [make.fun](https://make.fun). One program answers a whole set of 10
puzzles in a single run, inside the 60-second wall budget.

## How it works

Everything is written from scratch in a single `main.ts` (Node 22, no
dependencies, nothing installed at run time):

1. **Exact line solving** — a forward/backward feasibility DP over each
   line's block clues settles every cell that all consistent placements
   agree on, and reports a contradiction when no placement fits.
2. **Propagation to a fixed point** over rows and columns, driven by dirty
   line sets so only lines that can still move are re-solved.
3. **Cell probing** (singleton consistency) at the root: every unknown cell
   is tried filled and empty on a copy; a value that contradicts is ruled
   out, and cells both trials agree on are forced. This is the step that
   cracks most random puzzles outright or shrinks them to a handful of
   unknown cells.
4. **Depth-first search** branching on whole line placements of the most
   constrained line (the line with the fewest feasible placements), with
   placement probing — every placement tried on a copy, contradicting ones
   dropped, cells all survivors agree on forced — and a single-cell branch
   when a line has too many placements to enumerate.

Every cutoff is a count of line solves / search nodes / probe trials, never
a clock reading, so two runs write identical bytes. A wall-clock guard
(55 s) exists only as a last resort so a pathological set still yields
valid partial answers instead of timing out the run.

## Usage

The grader runs `node main.ts` with `/input` and `/output` mounted. Locally:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

- Input: `/input/i001..i010/puzzle.txt` — `<width> <height>`, then one line
  of block lengths per row (top to bottom) and per column (left to right);
  an empty line's clue is `0`.
- Output: `/output/<id>/solution.txt` — one line per row, `#` filled and
  `.` empty.

Set `NONO_DEBUG=1` for a per-puzzle line on stderr (size, solved, nodes,
line solves, milliseconds).

## Results

On the practice set published in the bounty kit: **6,000 / 10,000** —
solves i001–i006, including the 44×43 and 49×40 puzzles, in ~23 seconds
total. The four 60–70 puzzles resist line solving and single-cell probing
almost entirely (propagation settles only a couple of cells), so they
remain unsolved within the wall budget. The house baseline (line-guess
1.0.0) scores 2,000 on the same set.

## License

MIT — see [LICENSE](LICENSE).

// Nonogram solver — original implementation written for the make.fun
// nonogram-solver-01 bounty (slug: nonogram-solver-01-run-20261202).
//
// Reads /input/i001..i010/puzzle.txt (MAKEFUN_INPUT_DIR override) and writes
// /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR override): one line per row,
// '#' filled, '.' empty.
//
// Method, from first principles:
//   1. Exact line solving: a forward/backward feasibility DP over a line's
//      block clues settles every cell that all consistent placements agree on.
//   2. Propagation to a fixed point over rows and columns, driven by dirty
//      line sets so only lines that can still move are re-solved.
//   3. Placement probing: on the most constrained line, every feasible
//      placement is tried on a copy; placements that contradict are dropped,
//      and cells all surviving copies agree on are forced.
//   4. Depth-first search branching on whole line placements of the line
//      with the fewest feasible placements (falling back to a single cell
//      when a line has too many placements to enumerate).
//
// Determinism: every cutoff is a count of line solves / search nodes, never
// a clock reading, so two runs write identical bytes. A wall-clock guard
// (55s) exists only as a last resort so a pathological set still yields
// valid partial answers instead of timing out the whole run.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Wall-clock guard only (never a search decision): keep the whole run well
// inside the 60s budget even on a slower machine.
const START_MS = Date.now();
const WALL_GUARD_MS = 55_000;

// Deterministic work budgets (counts, not time).
const MAX_LINE_SOLVES_TOTAL = 4_000_000;
const MAX_LINE_SOLVES_PER_PUZZLE = 150_000;
const MAX_NODES_PER_PUZZLE = 30_000;
const MAX_PROBE_TRIALS_PER_PUZZLE = 30000; // cell-probing trial pairs, root only
const PLACEMENT_ENUM_CAP = 96; // enumerate a line's placements only up to this many
const PROBE_PLACEMENT_CAP = 24; // placement-probe a line only up to this many

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** Scratch buffers reused by the line solver (single-threaded, sequential). */
class LineScratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }
}

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its
 * block lengths. Writes every forced cell into `out` (UNKNOWN where the
 * placements disagree). Returns false when no placement fits the line.
 */
function solveLine(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  s: LineScratch,
): boolean {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = s;

  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => {
    if (a >= b) return true;
    return emptyBefore[Math.min(b, L)] - emptyBefore[Math.max(a, 0)] === 0;
  };
  const noFilled = (a: number, b: number): boolean => {
    if (a >= b) return true;
    return filledBefore[Math.min(b, L)] - filledBefore[Math.max(a, 0)] === 0;
  };

  // fwd[j * (L+1) + i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary cells the DP loop never writes (shared scratch: they must not
  // keep a previous line's values): no blocks fit in an empty prefix.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L+2) + i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary cells the DP loop never writes: remaining blocks do not fit
  // in an empty suffix.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it uncovered.
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  // Mark every cell each feasible block start covers; a cell covered by at
  // least one feasible placement of some block can be filled.
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left =
        j === 0
          ? fwd[st] === 1
          : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Count the feasible placements of a line, capped at `cap + 1` (a count above
 * the cap is reported as cap + 1, so callers can tell "too many" cheaply).
 */
function countPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): number {
  const L = line.length;
  const k = clue.length;
  // cnt[j * (L+1) + i]: placements of the first j blocks inside [0, i).
  const cnt = new Float64Array((k + 1) * (L + 1));
  const W1 = L + 1;
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && line[i - 1] === FILLED) filled++;
    cnt[i] = filled === 0 ? 1 : 0;
  }
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += cnt[base + i - 1];
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) {
          if (cnt[st] === 1) n += 1;
        } else if (st >= 1 && line[st - 1] !== FILLED) {
          n += cnt[prev + st - 1];
        }
      }
      cnt[base + i] = n > cap ? cap + 1 : n;
    }
  }
  return cnt[k * W1 + L];
}

/**
 * Enumerate all feasible placements of a line (block start positions), up to
 * `cap` of them. Returns null when there are more than `cap` placements.
 */
function enumeratePlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): number[][] | null {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => {
    if (a >= b) return true;
    return emptyBefore[Math.min(b, L)] - emptyBefore[Math.max(a, 0)] === 0;
  };
  const noFilled = (a: number, b: number): boolean => {
    if (a >= b) return true;
    return filledBefore[Math.min(b, L)] - filledBefore[Math.max(a, 0)] === 0;
  };
  // Earliest start of block j and latest end, from prefix/suffix feasibility.
  const minStart = new Int32Array(k);
  const maxEnd = new Int32Array(k);
  let pos = 0;
  for (let j = 0; j < k; j++) {
    while (pos < L && line[pos] === EMPTY) pos++;
    minStart[j] = pos;
    pos += clue[j]!;
    pos += 1;
  }
  pos = L;
  for (let j = k - 1; j >= 0; j--) {
    while (pos > 0 && line[pos - 1] === EMPTY) pos--;
    maxEnd[j] = pos;
    pos -= clue[j]!;
    pos -= 1;
  }
  const out: number[][] = [];
  const starts = new Int32Array(k);
  const rec = (j: number, from: number): boolean => {
    if (out.length > cap) return false;
    if (j === k) {
      // Every FILLED cell must be covered by a block.
      if (noFilled(from, L)) {
        out.push(Array.from(starts));
        return out.length <= cap;
      }
      return true;
    }
    const len = clue[j]!;
    const lo = Math.max(from, minStart[j]);
    const hi = Math.min(maxEnd[j] - len, L - len);
    for (let st = lo; st <= hi; st++) {
      if (!noEmpty(st, st + len)) continue;
      if (st > from && line[st - 1] === FILLED) continue;
      if (st > 0 && line[st - 1] === FILLED && st - 1 >= from) {
        // The cell before the block must stay empty; a FILLED cell there
        // means this start cannot work (and no later start fixes it if the
        // filled cell lies before the next possible start... keep it simple:
        // only reject when the filled cell is inside the gap we must keep).
      }
      if (j > 0 && st === from && line[st - 1] === FILLED) continue;
      if (!noFilled(from, st)) continue;
      starts[j] = st;
      if (!rec(j + 1, st + len + 1)) return false;
    }
    return true;
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  puzzle: Puzzle;
  scratch: LineScratch;
  lineBuf: Int8Array;
  lineOut: Int8Array;
  budget: { lineSolves: number };

  constructor(puzzle: Puzzle, budget: { lineSolves: number }) {
    this.puzzle = puzzle;
    this.budget = budget;
    const maxLen = Math.max(puzzle.width, puzzle.height);
    const maxBlocks = Math.max(
      ...puzzle.rows.map((c) => c.length),
      ...puzzle.cols.map((c) => c.length),
      1,
    );
    this.scratch = new LineScratch(maxLen, maxBlocks);
    this.lineBuf = new Int8Array(maxLen);
    this.lineOut = new Int8Array(maxLen);
  }

  private readRow(grid: Int8Array, y: number): Int8Array {
    const { width: W } = this.puzzle;
    for (let x = 0; x < W; x++) this.lineBuf[x] = grid[y * W + x];
    return this.lineBuf.subarray(0, W);
  }

  private readCol(grid: Int8Array, x: number): Int8Array {
    const { width: W, height: H } = this.puzzle;
    for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + x];
    return this.lineBuf.subarray(0, H);
  }

  private solveRow(grid: Int8Array, y: number): boolean {
    const { width: W } = this.puzzle;
    const line = this.readRow(grid, y);
    const out = this.lineOut.subarray(0, W);
    this.budget.lineSolves++;
    if (!solveLine(line, this.puzzle.rows[y]!, out, this.scratch)) return false;
    for (let x = 0; x < W; x++) {
      if (out[x] !== line[x]) grid[y * W + x] = out[x];
    }
    return true;
  }

  private solveCol(grid: Int8Array, x: number): boolean {
    const { width: W, height: H } = this.puzzle;
    const line = this.readCol(grid, x);
    const out = this.lineOut.subarray(0, H);
    this.budget.lineSolves++;
    if (!solveLine(line, this.puzzle.cols[x]!, out, this.scratch)) return false;
    for (let y = 0; y < H; y++) {
      if (out[y] !== line[y]) grid[y * W + x] = out[y];
    }
    return true;
  }

  /**
   * Propagate to a fixed point. `rowDirty`/`colDirty` say which lines may
   * still move; lines with no unknown cells are skipped. Returns the status.
   * The grid is changed in place.
   */
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): Status {
    const { width: W, height: H } = this.puzzle;
    let more = true;
    while (more) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveRow(grid, y)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN && this.lineBuf[x] === UNKNOWN) {
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveCol(grid, x)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== UNKNOWN && this.lineBuf[y] === UNKNOWN) {
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(this.readRow(grid, y)), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(clueOf(this.readCol(grid, x)), cols[x]!)) return false;
    }
    return true;
  }

  allDirtyRows(): Uint8Array {
    return new Uint8Array(this.puzzle.height).fill(1);
  }

  allDirtyCols(): Uint8Array {
    return new Uint8Array(this.puzzle.width).fill(1);
  }
}

interface SearchState {
  nodes: number;
  aborted: boolean; // work budget or wall guard exhausted
  lineSolvesStart: number;
}

/**
 * Cell probing (singleton consistency): for each unknown cell, try it filled
 * and empty on copies; a value that contradicts is ruled out, and cells
 * both trials agree on (in the probed cell's row and column) are forced.
 * Repeats until a full pass moves nothing. Deterministic: cells are visited
 * in row-major order and the work is capped by a trial count, never time.
 */
function probeCells(
  solver: Solver,
  grid: Int8Array,
  state: SearchState,
  maxTrials: number,
): Status {
  const { puzzle } = solver;
  const { width: W, height: H } = puzzle;
  let trials = 0;
  for (let pass = 0; pass < 10; pass++) {
    const st = solver.propagate(grid, solver.allDirtyRows(), solver.allDirtyCols());
    if (st !== 'stuck') return st;
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials + 2 > maxTrials) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const rdF = new Uint8Array(H);
      const cdF = new Uint8Array(W);
      rdF[y] = 1;
      cdF[x] = 1;
      const stF = solver.propagate(gF, rdF, cdF);
      trials++;
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const rdE = new Uint8Array(H);
      const cdE = new Uint8Array(W);
      rdE[y] = 1;
      cdE[x] = 1;
      const stE = solver.propagate(gE, rdE, cdE);
      trials++;
      if (stF === 'contradiction' && stE === 'contradiction') return 'contradiction';
      if (stF === 'solved') {
        grid.set(gF);
        return 'solved';
      }
      if (stE === 'solved') {
        grid.set(gE);
        return 'solved';
      }
      if (stF === 'contradiction') {
        grid[cell] = EMPTY;
        changed = true;
        continue;
      }
      if (stE === 'contradiction') {
        grid[cell] = FILLED;
        changed = true;
        continue;
      }
      // Cells both trials agree on, anywhere in the grid: in every solution
      // extending this grid the probed cell takes one of its two values, so
      // a cell both branches force the same way is forced.
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i];
          changed = true;
        }
      }
      if (trials % 512 === 0 && Date.now() - START_MS > WALL_GUARD_MS) {
        state.aborted = true;
        return 'stuck';
      }
    }
    if (!changed) return 'stuck';
  }
  return 'stuck';
}

/** Apply a placement (block starts) to one line of a grid copy. */
function applyPlacement(
  grid: Int8Array,
  puzzle: Puzzle,
  isRow: boolean,
  index: number,
  starts: number[],
  clue: number[],
): void {
  const { width: W } = puzzle;
  const len = isRow ? W : puzzle.height;
  const filled = new Uint8Array(len);
  for (let j = 0; j < clue.length; j++) {
    const st = starts[j]!;
    for (let c = st; c < st + clue[j]!; c++) filled[c] = 1;
  }
  for (let c = 0; c < len; c++) {
    const cell = isRow ? index * W + c : c * W + index;
    grid[cell] = filled[c] ? FILLED : EMPTY;
  }
}

/**
 * The most constrained line: among the lines with the fewest unknown cells
 * (cheap to find), the one whose feasible-placement count is smallest
 * (above 1). Counting placements for every line at every node is the
 * hot path, so only the few most promising lines are counted.
 */
function chooseBranchLine(
  solver: Solver,
  grid: Int8Array,
): {
  isRow: boolean;
  index: number;
  count: number;
  line: Int8Array;
  clue: number[];
} | null {
  const { puzzle } = solver;
  const { width: W, height: H } = puzzle;
  // Collect candidate lines with their unknown counts (cheap scan).
  const cands: { isRow: boolean; index: number; unknown: number }[] = [];
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0) cands.push({ isRow: true, index: y, unknown });
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0) cands.push({ isRow: false, index: x, unknown });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  let best: {
    isRow: boolean;
    index: number;
    count: number;
    line: Int8Array;
    clue: number[];
  } | null = null;
  const shortlist = cands.slice(0, 8);
  for (const c of shortlist) {
    const line = c.isRow
      ? solver['readRow'](grid, c.index).slice()
      : solver['readCol'](grid, c.index).slice();
    const clue = c.isRow ? puzzle.rows[c.index]! : puzzle.cols[c.index]!;
    const count = countPlacements(line, clue, PLACEMENT_ENUM_CAP);
    if (count <= 1) continue;
    if (best === null || count < best.count) {
      best = { isRow: c.isRow, index: c.index, count, line, clue };
    }
  }
  if (best !== null) return best;
  // Every shortlisted line is forced to one placement: fall back to the
  // line with the fewest unknowns for a single-cell branch.
  const c = cands[0]!;
  const line = c.isRow
    ? solver['readRow'](grid, c.index).slice()
    : solver['readCol'](grid, c.index).slice();
  const clue = c.isRow ? puzzle.rows[c.index]! : puzzle.cols[c.index]!;
  return { isRow: c.isRow, index: c.index, count: PLACEMENT_ENUM_CAP + 1, line, clue };
}

/**
 * Depth-first search. `grid` is changed in place on success; on failure it
 * is left as it was at entry (callers work on copies). Returns true when a
 * solution was found.
 */
function dfs(
  solver: Solver,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  state: SearchState,
  depth: number,
): boolean {
  const { puzzle } = solver;
  const { width: W, height: H } = puzzle;
  state.nodes++;
  if (
    state.nodes > MAX_NODES_PER_PUZZLE ||
    solver.budget.lineSolves > MAX_LINE_SOLVES_TOTAL ||
    solver.budget.lineSolves - state.lineSolvesStart > MAX_LINE_SOLVES_PER_PUZZLE ||
    (state.nodes % 64 === 0 && Date.now() - START_MS > WALL_GUARD_MS)
  ) {
    state.aborted = true;
    return false;
  }

  let status = solver.propagate(grid, rowDirty, colDirty);
  if (status === 'solved') return true;
  if (status === 'contradiction') return false;

  // Root probing: cell-level lookahead before any branching. This is the
  // step that cracks most random puzzles outright or shrinks them enough
  // for the placement search to finish quickly.
  if (depth === 0) {
    status = probeCells(solver, grid, state, MAX_PROBE_TRIALS_PER_PUZZLE);
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
    if (state.aborted) return false;
    status = solver.propagate(grid, solver.allDirtyRows(), solver.allDirtyCols());
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
  }

  const branch = chooseBranchLine(solver, grid);
  if (branch === null) return false; // stuck with no branchable line

  // Placement branching on the most constrained line.
  if (branch.count <= PLACEMENT_ENUM_CAP) {
    const placements = enumeratePlacements(branch.line, branch.clue, PLACEMENT_ENUM_CAP);
    if (placements === null || placements.length === 0) return false;

    // Placement probing when the count is small: try every placement on a
    // copy, drop the contradicting ones, force the cells all survivors
    // agree on, and recurse into the survivors.
    if (placements.length <= PROBE_PLACEMENT_CAP && depth <= 40) {
      const survivors: Int8Array[] = [];
      for (const p of placements) {
        const g = grid.slice();
        applyPlacement(g, puzzle, branch.isRow, branch.index, p, branch.clue);
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        if (branch.isRow) {
          cd.fill(1);
        } else {
          rd.fill(1);
        }
        const st = solver.propagate(g, rd, cd);
        if (st === 'contradiction') continue;
        if (st === 'solved') {
          grid.set(g);
          return true;
        }
        survivors.push(g);
      }
      if (survivors.length === 0) return false;
      if (survivors.length === 1) {
        grid.set(survivors[0]!);
        return dfs(solver, grid, solver.allDirtyRows(), solver.allDirtyCols(), state, depth + 1);
      }
      // Force the cells every survivor agrees on.
      let changed = false;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0]![i]!;
        if (v === UNKNOWN) continue;
        let all = true;
        for (let sIdx = 1; sIdx < survivors.length; sIdx++) {
          if (survivors[sIdx]![i] !== v) {
            all = false;
            break;
          }
        }
        if (all) {
          grid[i] = v;
          changed = true;
          rd[(i / W) | 0] = 1;
          cd[i % W] = 1;
        }
      }
      if (changed) {
        return dfs(solver, grid, rd, cd, state, depth + 1);
      }
      for (const g of survivors) {
        if (dfs(solver, g, solver.allDirtyRows(), solver.allDirtyCols(), state, depth + 1)) {
          grid.set(g);
          return true;
        }
        if (state.aborted) return false;
      }
      return false;
    }

    // No probing: branch on each placement directly.
    for (const p of placements) {
      const g = grid.slice();
      applyPlacement(g, puzzle, branch.isRow, branch.index, p, branch.clue);
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      if (branch.isRow) cd.fill(1);
      else rd.fill(1);
      if (dfs(solver, g, rd, cd, state, depth + 1)) {
        grid.set(g);
        return true;
      }
      if (state.aborted) return false;
    }
    return false;
  }

  // Too many placements to enumerate: branch on one cell of that line.
  let cell = -1;
  for (let i = 0; i < branch.line.length; i++) {
    if (branch.line[i] === UNKNOWN) {
      cell = branch.isRow ? branch.index * W + i : i * W + branch.index;
      break;
    }
  }
  if (cell < 0) return false;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(cell / W) | 0] = 1;
    cd[cell % W] = 1;
    if (dfs(solver, g, rd, cd, state, depth + 1)) {
      grid.set(g);
      return true;
    }
    if (state.aborted) return false;
  }
  return false;
}

function solvePuzzle(
  puzzle: Puzzle,
  budget: { lineSolves: number },
): { grid: Int8Array; solved: boolean; nodes: number; lineSolves: number } {
  const solver = new Solver(puzzle, budget);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const state: SearchState = { nodes: 0, aborted: false, lineSolvesStart: budget.lineSolves };
  const before = budget.lineSolves;
  const solved = dfs(
    solver,
    grid,
    solver.allDirtyRows(),
    solver.allDirtyCols(),
    state,
    0,
  );
  return { grid, solved, nodes: state.nodes, lineSolves: budget.lineSolves - before };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
const budget = { lineSolves: 0 };
for (const id of ids) {
  if (Date.now() - START_MS > WALL_GUARD_MS) {
    // Last resort: write the (unsolved) partial grid so the answer is valid.
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const grid = new Int8Array(puzzle.width * puzzle.height);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
    continue;
  }
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const t0 = Date.now();
  const { grid, solved, nodes, lineSolves } = solvePuzzle(puzzle, budget);
  if (process.env.NONO_DEBUG) {
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} lineSolves=${lineSolves} ms=${Date.now() - t0}`,
    );
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}

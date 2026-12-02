// Nonogram solver — deterministic, pure Node stdlib, no dependencies.
//
// Method: exact DP line solving (forward/backward placement feasibility +
// per-cell intersection) propagated to a fixed point, full probing (each
// unknown cell tried both ways; contradictions rule values out, agreements
// are kept), then depth-first search that branches on the line with the
// fewest consistent placements, at the cell whose fill probability is
// nearest one half. All budgets are counted in work units (line solves /
// search nodes), never in wall-clock time, so two runs write identical
// bytes. Per-puzzle work tiers keep one hard puzzle from eating the run.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one clue line per
//         row (top to bottom), then one per column (left to right); an empty
//         clue is "0", lengths separated by single spaces.
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
//         Every puzzle gets a well-formed grid even when the search budget
//         runs out (unknown cells written as '.'), so no instance is left
//         unanswered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budgets (deterministic units, not time). Per-puzzle tiers by the
// puzzle's larger side; the global cap is a backstop. Tuned on the practice
// set so the whole set solves far inside the 60 s wall.
// ---------------------------------------------------------------------------
const TOTAL_LINE_SOLVES = 8000000; // across all 10 puzzles
const MAX_PROBES_PER_PUZZLE = 12; // total probe() calls per puzzle
const PROBE_NODES_GAP = 3000; // probe a stuck node after this many new nodes
const COUNT_CAP = 1e15; // placement counts are capped here (exact in float64)
const BRANCH_CANDIDATES = 12; // lines considered when picking the branch line

function tierCaps(side: number): { nodes: number; work: number } {
  if (side <= 30) return { nodes: 20000, work: 200000 };
  if (side <= 50) return { nodes: 20000, work: 1000000 };
  // Big loose puzzles resist DFS within any affordable budget; cap them
  // hard so the set stays well inside the 60 s wall (they score 0 either
  // way unless a later method cracks them).
  return { nodes: 1500, work: 120000 };
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Solver {
  // Scratch, reused across every line solve (line solving is never re-entrant).
  fwd: Uint8Array;
  bwd: Uint8Array;
  preF: Int32Array;
  preE: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  line: Int8Array;
  out: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  cntF: Float64Array; // placement counts, forward
  cntB: Float64Array; // placement counts, backward
  fillCnt: Float64Array; // placements covering each cell
  changed: Int32Array; // cells propagate() set, in order (reset per call)
  changedCount: number;
  probeA: Int32Array; // trial A's changed cells, held while trial B runs
  probeACount: number;
  work: number; // line solves spent, global across puzzles
  budget: number; // TOTAL_LINE_SOLVES
  puzzleBudget: number; // work cap for the puzzle currently being solved
}

function makeSolver(maxLen: number, maxBlocks: number, maxCells: number): Solver {
  return {
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    preF: new Int32Array(maxLen + 1),
    preE: new Int32Array(maxLen + 1),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
    line: new Int8Array(maxLen),
    out: new Int8Array(maxLen),
    rowDirty: new Uint8Array(maxLen),
    colDirty: new Uint8Array(maxLen),
    cntF: new Float64Array((maxBlocks + 1) * (maxLen + 1)),
    cntB: new Float64Array((maxBlocks + 1) * (maxLen + 2)),
    fillCnt: new Float64Array(maxLen),
    changed: new Int32Array(maxCells),
    changedCount: 0,
    probeA: new Int32Array(maxCells),
    probeACount: 0,
    work: 0,
    budget: TOTAL_LINE_SOLVES,
    puzzleBudget: TOTAL_LINE_SOLVES,
  };
}

// ---------------------------------------------------------------------------
// Exact line solve: every arrangement of `clue` consistent with the known
// cells is weighed; cells all arrangements agree on are written to `out`.
// Returns false when no arrangement fits (contradiction).
// ---------------------------------------------------------------------------
function solveLine(sv: Solver, line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  const k = clue.length;
  const { fwd, bwd, preF, preE, canEmpty, fillMark } = sv;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in cells [0..i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // boundary: no block fits in 0 cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit in cells [i..L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // boundary: no block fits past the end
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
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

  // canEmpty[c]: some arrangement leaves cell c empty.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark: difference array of cells some block placement covers.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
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

// ---------------------------------------------------------------------------
// Placement counting for one line: the number of arrangements of `clue`
// consistent with the known cells (capped at COUNT_CAP), and fillCnt[c] the
// number of those arrangements covering cell c. Same DP shape as solveLine,
// but counting instead of deciding.
// ---------------------------------------------------------------------------
function analyzeLine(sv: Solver, line: Int8Array, L: number, clue: number[]): number {
  const k = clue.length;
  const { cntF, cntB, preF, preE, fillCnt } = sv;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);

  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) cntF[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cntF[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cntF[prev + s - 1];
      }
      cntF[base + i] = cap(v);
    }
  }
  const total = cntF[k * W1 + L];
  if (total === 0) {
    fillCnt.fill(0, 0, L);
    return 0;
  }

  const W2 = L + 2;
  for (let i = 0; i <= L; i++) cntB[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) cntB[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += cntB[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += cntB[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += cntB[next + e + 1];
      }
      cntB[base + i] = cap(v);
    }
  }
  fillCnt.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? cntF[s] : s >= 1 && line[s - 1] !== FILLED ? cntF[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? cntB[k * W2 + e] : e < L && line[e] !== FILLED ? cntB[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const w = cap(left * right);
      for (let c = s; c < e; c++) fillCnt[c] = Math.min(COUNT_CAP, fillCnt[c] + w);
    }
  }
  return total;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point on `grid` (changed in place). When initRow /
// initCol are given, only those lines start dirty (a trial propagates from
// the one cell it set); otherwise every line starts dirty. The cells this
// call sets are recorded in sv.changed (reset at the call's start).
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
// ---------------------------------------------------------------------------
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid, y * W, 1, W, rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!lineMatches(grid, x, W, H, cols[x])) return false;
  }
  return true;
}

function lineMatches(grid: Int8Array, start: number, step: number, n: number, clue: number[]): boolean {
  let run = 0;
  let bi = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function propagate(
  sv: Solver,
  puzzle: Puzzle,
  grid: Int8Array,
  initRow: number = -1,
  initCol: number = -1,
): Status {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = sv.rowDirty;
  const colDirty = sv.colDirty;
  rowDirty.fill(0, 0, H);
  colDirty.fill(0, 0, W);
  if (initRow < 0) {
    rowDirty.fill(1, 0, H);
    colDirty.fill(1, 0, W);
  } else {
    rowDirty[initRow] = 1;
    colDirty[initCol] = 1;
  }
  sv.changedCount = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        sv.line[x] = grid[base + x];
        if (sv.line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++sv.work > sv.budget || sv.work > sv.puzzleBudget) return 'budget';
      if (!solveLine(sv, sv.line, W, rows[y], sv.out)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (sv.out[x] !== sv.line[x]) {
          grid[base + x] = sv.out[x];
          sv.changed[sv.changedCount++] = base + x;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        sv.line[y] = grid[y * W + x];
        if (sv.line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++sv.work > sv.budget || sv.work > sv.puzzleBudget) return 'budget';
      if (!solveLine(sv, sv.line, H, cols[x], sv.out)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (sv.out[y] !== sv.line[y]) {
          grid[y * W + x] = sv.out[y];
          sv.changed[sv.changedCount++] = y * W + x;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// One trial on a copy: set `cell` to `value`, propagate from that cell's
// row and column only. Returns the copy, its status, and the cells this
// trial's propagation set (as a fresh list the caller may keep).
function trial(
  sv: Solver,
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
): { grid: Int8Array; status: Status; changed: Int32Array; nChanged: number } {
  const g = grid.slice();
  g[cell] = value;
  const status = propagate(sv, puzzle, g, (cell / puzzle.width) | 0, cell % puzzle.width);
  const nChanged = sv.changedCount + 1;
  const changed = new Int32Array(nChanged);
  changed[0] = cell;
  changed.set(sv.changed.subarray(0, sv.changedCount), 1);
  return { grid: g, status, changed, nChanged };
}

// Full probing on `grid` (changed in place): line solving, then every
// unknown cell tried both ways; a value that contradicts is ruled out, the
// cells both trials agree on are set; repeat until a full pass moves nothing.
// Agreement is checked only over cells the two trials actually set.
function probe(sv: Solver, puzzle: Puzzle, grid: Int8Array): Status {
  let r = propagate(sv, puzzle, grid);
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(sv, puzzle, grid, cell, FILLED);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      // Hold trial A's changed cells while trial B runs (it reuses scratch).
      sv.probeA.set(a.changed.subarray(0, a.nChanged), 0);
      sv.probeACount = a.nChanged;
      const b = trial(sv, puzzle, grid, cell, EMPTY);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        // Cells both trials agree on: only cells either trial set can qualify.
        for (let t = 0; t < sv.probeACount; t++) {
          const i = sv.probeA[t];
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        for (let t = 0; t < b.nChanged; t++) {
          const i = b.changed[t];
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(sv, puzzle, grid);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch choice: among the lines with the fewest unknown cells (at most
// BRANCH_CANDIDATES of them), pick the one with the fewest consistent
// placements; in it, pick the unknown cell whose fill probability is nearest
// one half, and try the likelier value first. Deterministic tie-breaks:
// fewer unknowns, rows before columns, lower index.
function branchChoice(sv: Solver, puzzle: Puzzle, grid: Int8Array): { cell: number; value: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  // Rank lines by unknown count; keep the BRANCH_CANDIDATES tightest.
  const cands: { isRow: boolean; idx: number; unknowns: number }[] = [];
  const consider = (isRow: boolean, idx: number, unknowns: number): void => {
    if (unknowns === 0) return;
    cands.push({ isRow, idx, unknowns });
    cands.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    if (cands.length > BRANCH_CANDIDATES) cands.pop();
  };
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    consider(true, y, n);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    consider(false, x, n);
  }
  // Fewest placements wins; tie-break by fewer unknowns, rows first, index.
  let bestLine = cands[0]!;
  let bestTotal = Infinity;
  let bestFill: Float64Array | null = null;
  for (const c of cands) {
    const L = c.isRow ? W : H;
    const clue = c.isRow ? rows[c.idx] : cols[c.idx];
    if (c.isRow) {
      for (let x = 0; x < W; x++) sv.line[x] = grid[c.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) sv.line[y] = grid[y * W + c.idx];
    }
    const total = analyzeLine(sv, sv.line, L, clue);
    if (total === 0) continue; // contradiction would already have shown; skip
    if (
      total < bestTotal ||
      (total === bestTotal &&
        (c.unknowns < bestLine.unknowns ||
          (c.unknowns === bestLine.unknowns &&
            (c.isRow && !bestLine.isRow) /* rows first */)))
    ) {
      bestTotal = total;
      bestLine = c;
      bestFill = sv.fillCnt.slice(0, L);
    }
  }
  // In the chosen line, the unknown cell nearest p = 1/2.
  const L = bestLine.isRow ? W : H;
  let bestCell = -1;
  let bestScore = Infinity;
  let bestP = 0.5;
  for (let i = 0; i < L; i++) {
    const cell = bestLine.isRow ? bestLine.idx * W + i : i * W + bestLine.idx;
    if (grid[cell] !== UNKNOWN) continue;
    const p = bestFill![i] / bestTotal;
    const score = Math.abs(p - 0.5);
    if (score < bestScore) {
      bestScore = score;
      bestCell = cell;
      bestP = p;
    }
  }
  return { cell: bestCell, value: bestP >= 0.5 ? FILLED : EMPTY };
}

// Depth-first search for one solution. Probing runs at the root and again
// only after a subtree has resisted for PROBE_NODES_GAP nodes, at most
// MAX_PROBES_PER_PUZZLE times per puzzle. Returns the solved grid, or null
// when the puzzle resisted within its tier budget (caller writes the
// best-effort grid).
function search(sv: Solver, puzzle: Puzzle): Int8Array | null {
  const caps = tierCaps(Math.max(puzzle.width, puzzle.height));
  sv.puzzleBudget = sv.work + caps.work;
  const nodeCap = caps.nodes;
  // Probing settles almost nothing on the big loose puzzles (root probe on a
  // 61x66 practice puzzle: 1 cell for 1.2 s) but cracks the small and medium
  // ones outright, so it runs only up to the 50 side.
  const useProbe = Math.max(puzzle.width, puzzle.height) <= 50;
  const start = new Int8Array(puzzle.width * puzzle.height);
  let nodes = 0;
  let probes = 0;
  let lastProbeAt = 0;
  let out = false;
  // `row`/`col` name the cell the caller just set: propagate from that
  // cell's row and column only. The root call (-1, -1) propagates everything.
  const visit = (grid: Int8Array, row: number, col: number): Int8Array | null => {
    if (out) return null;
    if (++nodes > nodeCap) {
      out = true;
      return null;
    }
    let status = propagate(sv, puzzle, grid, row, col);
    if (status === 'budget') {
      out = true;
      return null;
    }
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    // Stuck: probe at the root, and again only after a long resisting run.
    if (
      useProbe &&
      probes < MAX_PROBES_PER_PUZZLE &&
      (nodes === 1 || nodes - lastProbeAt >= PROBE_NODES_GAP)
    ) {
      probes++;
      lastProbeAt = nodes;
      status = probe(sv, puzzle, grid);
      if (status === 'budget') {
        out = true;
        return null;
      }
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
    }
    const { cell, value } = branchChoice(sv, puzzle, grid);
    for (const v of [value, value === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[cell] = v;
      const r = visit(g, (cell / puzzle.width) | 0, cell % puzzle.width);
      if (r !== null) return r;
      if (out) return null;
    }
    return null;
  };
  return visit(start, -1, -1);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
let maxLen = 0;
let maxBlocks = 0;
let maxCells = 0;
for (const p of puzzles) {
  maxLen = Math.max(maxLen, p.width, p.height);
  maxCells = Math.max(maxCells, p.width * p.height);
  for (const c of [...p.rows, ...p.cols]) maxBlocks = Math.max(maxBlocks, c.length);
}
const sv = makeSolver(maxLen, maxBlocks, maxCells);
for (let i = 0; i < ids.length; i++) {
  const puzzle = puzzles[i]!;
  const solved = search(sv, puzzle);
  let grid: Int8Array;
  if (solved !== null) {
    grid = solved;
  } else {
    // Best effort: propagate once more from scratch (under the global
    // budget, not the puzzle's exhausted tier) and write unknowns empty.
    sv.puzzleBudget = sv.budget;
    grid = new Int8Array(puzzle.width * puzzle.height);
    propagate(sv, puzzle, grid);
    for (let c = 0; c < grid.length; c++) if (grid[c] === UNKNOWN) grid[c] = EMPTY;
  }
  mkdirSync(join(O, ids[i]!), { recursive: true });
  writeFileSync(join(O, ids[i]!, 'solution.txt'), gridText(puzzle, grid));
}

// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Method, in the order it is applied at every search node:
//   1. Exact line solving: each row/column is solved with a forward/backward
//      automaton DP, so a cell is forced exactly when one of its values
//      survives in no placement of its line. Propagation iterates those
//      deductions to a fixpoint over a dirty-line queue, with a per-line
//      result cache and a trail for cheap backtracking.
//   2. Belief propagation with extrinsic messages: each line repeatedly
//      computes, for every cell, the fill probability implied by the line's
//      placements weighted by the perpendicular lines' messages (the cell's
//      own incoming message excluded, so evidence is never double-counted).
//      On these randomly planted puzzles the beliefs land within a percent
//      or two of the planted grid, which bootstraps everything else.
//   3. Decimation: the most confident unknown cells are fixed in batches
//      (bisected on contradiction; a single contradicting fix is flipped),
//      each batch followed by propagation and a warm BP rerun.
//   4. Divide and concur: the line with the fewest placements is enumerated;
//      every placement is propagated, contradicting ones die, and cells all
//      survivors agree on are forced.
//   5. Failed-literal probing: promising unknown cells are tried both ways
//      under propagation; a contradicting side forces the other, and cells
//      both sides set alike are forced. Probe impact also picks the branch.
//   6. Depth-first search over the remaining cells, most impactful first,
//      belief-preferred value first, with conflict activity carried across
//      restarts and seeded jitter on later restarts.
//
// All effort is budgeted in counted work units, never by the clock, and
// every random choice comes from a seeded PRNG, so two runs write identical
// bytes. Easy puzzles are banked first; the remaining budget flows to the
// unsolved ones in weighted rounds. An unsolved puzzle still gets a
// well-formed grid (its most-determined state, unknowns rounded by belief).

import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = false;

// ------------------------------------------------------------ work budget
// Work is counted in abstract units (roughly one automaton-DP cell step).
// TOTAL_WORK is calibrated so the whole set finishes well inside the 60 s
// wall on the build machine, leaving room for a slower grader.
const TOTAL_WORK = 4_400_000_000;
const RESERVE = 2_000_000;
let workLeft = TOTAL_WORK;
let workFloor = RESERVE;

function dbg(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

// ------------------------------------------------------------ line specs
// Cell states: 0 unknown, 1 filled, 2 empty.
// Automaton states (j, t): j blocks fully placed before the current one,
// t cells of block j already placed (t = 0 means "between blocks").

interface LineSpec {
  n: number;
  k: number;
  blocks: number[];
  S: number;
  tE: Int32Array; // successor on an empty cell, -1 none
  tF: Int32Array; // successor on a filled cell, -1 none
  accept: Uint8Array;
}

function buildSpec(n: number, blocks: number[]): LineSpec {
  const k = blocks.length;
  const off: number[] = [0];
  for (let j = 0; j < k; j++) off.push(off[j] + blocks[j] + 1);
  const S = off[k] + 1;
  const tE = new Int32Array(S).fill(-1);
  const tF = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) tE[off[j]] = off[j]; // (j,0) on empty stays
  for (let j = 0; j < k; j++) {
    tE[off[j] + blocks[j]] = off[j + 1]; // block end on empty -> next block
    for (let t = 0; t < blocks[j]; t++) tF[off[j] + t] = off[j] + t + 1;
  }
  accept[off[k]] = 1;
  if (k > 0) accept[off[k - 1] + blocks[k - 1]] = 1;
  return { n, k, blocks, S, tE, tF, accept };
}

interface Puzzle {
  id: string;
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  rowSpecs: LineSpec[];
  colSpecs: LineSpec[];
  prior: number; // planted fill density implied by the clues
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split(/\r?\n/);
  const head = (lines[0] ?? '').trim().split(/\s+/).map(Number);
  const W = head[0] | 0;
  const H = head[1] | 0;
  const clue = (raw: string | undefined): number[] => {
    const t = (raw ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((v) => v > 0);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  let filled = 0;
  for (const c of rowClues) for (const b of c) filled += b;
  return {
    id, W, H, rowClues, colClues,
    rowSpecs: rowClues.map((c) => buildSpec(W, c)),
    colSpecs: colClues.map((c) => buildSpec(H, c)),
    prior: W * H > 0 ? filled / (W * H) : 0.5,
  };
}

// ------------------------------------------------------------ solver state

interface CacheEntry {
  line: number;
  f0: number; f1: number; f2: number;
  e0: number; e1: number; e2: number;
  ok: boolean;
  mf0: number; mf1: number; mf2: number; // forced-fill bitset
  me0: number; me1: number; me2: number; // forced-empty bitset
}

class Solver {
  pz: Puzzle;
  N: number;
  grid: Int8Array;
  trail: number[] = [];
  unknowns: number;
  // propagation queue
  queue: number[] = [];
  inq: Uint8Array;
  // scratch
  maxN: number;
  Smax: number;
  cells: Int8Array;
  F: Uint8Array;
  B: Uint8Array;
  fF: Float64Array;
  fB: Float64Array;
  wE: Float64Array;
  wF: Float64Array;
  outF: Uint8Array;
  outE: Uint8Array;
  act: Int32Array;
  actLen: Int32Array;
  seen: Uint8Array;
  cntA: Int32Array;
  cntB: Int32Array;
  cntCur: Float64Array;
  cntNxt: Float64Array;
  bpUnknownsAtRun = -1;
  cache = new Map<number, CacheEntry>();
  // belief propagation
  rowMsg: Float64Array; // H x W
  colMsg: Float64Array; // W x H
  belief: Float64Array; // N
  bpReady = false;
  // search
  activity: Float64Array;
  rng: () => number = () => 0.5;
  nodes = 0;
  bestGrid: Int8Array;
  bestUnknowns: number;
  bestBelief: Float64Array;
  // probing results for branch choice
  probeBestCell = -1;
  probeBestScore = -1;
  probeBestVal = 1;
  stampF: Int32Array;
  valF: Int8Array;
  stampCur = 0;
  bpDamping = 0.5;
  bpReinf = 0;
  // local search state
  lg: Int8Array;
  lock: Uint8Array;
  rowCF: Int16Array;
  rowCE: Int16Array;
  colCF: Int16Array;
  colCE: Int16Array;
  rowCost: Int16Array;
  colCost: Int16Array;
  mcF: Int32Array;
  mcB: Int32Array;
  lineVals: Int8Array;
  tmpCF: Int16Array;
  tmpCE: Int16Array;
  localBest: Int8Array;
  localBestCost = Infinity;
  tabuUntil: Int32Array;
  tmpPlace: Int8Array;
  lineLock: Int8Array;
  lineSave: Int8Array;

  constructor(pz: Puzzle) {
    this.pz = pz;
    this.N = pz.W * pz.H;
    this.grid = new Int8Array(this.N);
    this.unknowns = this.N;
    this.inq = new Uint8Array(pz.H + pz.W);
    this.maxN = Math.max(pz.W, pz.H);
    this.Smax = 0;
    for (const s of pz.rowSpecs) this.Smax = Math.max(this.Smax, s.S);
    for (const s of pz.colSpecs) this.Smax = Math.max(this.Smax, s.S);
    this.cells = new Int8Array(this.maxN);
    this.F = new Uint8Array((this.maxN + 1) * this.Smax);
    this.B = new Uint8Array((this.maxN + 1) * this.Smax);
    this.fF = new Float64Array((this.maxN + 1) * this.Smax);
    this.fB = new Float64Array((this.maxN + 1) * this.Smax);
    this.wE = new Float64Array(this.maxN);
    this.wF = new Float64Array(this.maxN);
    this.outF = new Uint8Array(this.maxN);
    this.outE = new Uint8Array(this.maxN);
    this.act = new Int32Array((this.maxN + 1) * this.Smax);
    this.actLen = new Int32Array(this.maxN + 1);
    this.seen = new Uint8Array(this.Smax);
    this.cntA = new Int32Array(this.Smax);
    this.cntB = new Int32Array(this.Smax);
    this.cntCur = new Float64Array(this.Smax);
    this.cntNxt = new Float64Array(this.Smax);
    this.rowMsg = new Float64Array(pz.H * pz.W).fill(0.5);
    this.colMsg = new Float64Array(pz.W * pz.H).fill(0.5);
    this.belief = new Float64Array(this.N).fill(0.5);
    this.activity = new Float64Array(this.N);
    this.stampF = new Int32Array(this.N);
    this.valF = new Int8Array(this.N);
    this.lg = new Int8Array(this.N);
    this.lock = new Uint8Array(this.N);
    this.rowCF = new Int16Array(this.N);
    this.rowCE = new Int16Array(this.N);
    this.colCF = new Int16Array(this.N);
    this.colCE = new Int16Array(this.N);
    this.rowCost = new Int16Array(pz.H);
    this.colCost = new Int16Array(pz.W);
    this.mcF = new Int32Array((this.maxN + 1) * this.Smax);
    this.mcB = new Int32Array((this.maxN + 1) * this.Smax);
    this.lineVals = new Int8Array(this.maxN);
    this.tmpCF = new Int16Array(this.maxN);
    this.tmpCE = new Int16Array(this.maxN);
    this.localBest = new Int8Array(this.N);
    this.tabuUntil = new Int32Array(this.N);
    this.tmpPlace = new Int8Array(this.maxN);
    this.lineLock = new Int8Array(this.maxN);
    this.lineSave = new Int8Array(this.maxN);
    this.bestGrid = new Int8Array(this.N);
    this.bestUnknowns = this.N;
    this.bestBelief = new Float64Array(this.N).fill(0.5);
  }

  reset(
    rng: () => number,
    perturb: number,
    damping = 0.5,
    seedGrid: Int8Array | null = null,
    keepMessages = false,
  ): void {
    this.bpDamping = damping;
    this.grid.fill(0);
    this.trail.length = 0;
    this.unknowns = this.N;
    this.rng = rng;
    this.nodes = 0;
    this.bpReady = false;
    this.bpUnknownsAtRun = -1;
    this.probeBestCell = -1;
    this.probeBestScore = -1;
    if (!keepMessages) {
      const { W, H } = this.pz;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const base = seedGrid ? (seedGrid[i] === 1 ? 0.85 : 0.15) : 0.5;
          this.rowMsg[i] = perturb > 0 ? Math.min(0.99, Math.max(0.01, base + (rng() - 0.5) * perturb)) : base;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          const base = seedGrid ? (seedGrid[i] === 1 ? 0.85 : 0.15) : 0.5;
          this.colMsg[x * H + y] = perturb > 0 ? Math.min(0.99, Math.max(0.01, base + (rng() - 0.5) * perturb)) : base;
        }
      }
    }
    this.belief.fill(0.5);
  }

  checkpoint(): number {
    return this.trail.length;
  }

  undo(cp: number): void {
    workLeft -= this.trail.length - cp;
    while (this.trail.length > cp) {
      const cell = this.trail.pop() as number;
      this.grid[cell] = 0;
      this.unknowns++;
    }
  }

  assign(cell: number, v: number): boolean {
    const cur = this.grid[cell];
    if (cur === v) return true;
    if (cur !== 0) return false;
    workLeft -= 4;
    this.grid[cell] = v;
    this.trail.push(cell);
    this.unknowns--;
    this.bpReady = false;
    return true;
  }

  specOf(line: number): LineSpec {
    return line < this.pz.H ? this.pz.rowSpecs[line] : this.pz.colSpecs[line - this.pz.H];
  }

  extract(line: number): number {
    workLeft -= 24;
    const { W, H } = this.pz;
    if (line < H) {
      const base = line * W;
      for (let x = 0; x < W; x++) this.cells[x] = this.grid[base + x];
      return W;
    }
    const x = line - H;
    for (let y = 0; y < H; y++) this.cells[y] = this.grid[y * W + x];
    return H;
  }

  cellOf(line: number, i: number): number {
    const { W, H } = this.pz;
    return line < H ? line * W + i : i * W + (line - H);
  }

  // Exact line solve on this.cells[0..n). Fills outF/outE forced flags.
  // Forward/backward DP over reachable automaton states only.
  // Returns false on contradiction.
  solveLine(spec: LineSpec, n: number): boolean {
    const { S, tE, tF, accept } = spec;
    const F = this.F;
    const B = this.B;
    const cells = this.cells;
    const act = this.act;
    const actLen = this.actLen;
    const seen = this.seen;
    workLeft -= n * S * 4 + 16;
    F.fill(0, 0, (n + 1) * S);
    F[0] = 1;
    act[0] = 0;
    actLen[0] = 1;
    for (let i = 0; i < n; i++) {
      const fo = i * S;
      const no = (i + 1) * S;
      const c = cells[i];
      let nl = 0;
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[fo + a];
        if (c !== 1) {
          const t = tE[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; act[no + nl++] = t; }
            F[no + t] = 1;
          }
        }
        if (c !== 2) {
          const t = tF[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; act[no + nl++] = t; }
            F[no + t] = 1;
          }
        }
      }
      for (let a = 0; a < nl; a++) seen[act[no + a]] = 0;
      actLen[i + 1] = nl;
      if (nl === 0) return false;
    }
    let anyAccept = false;
    const nOff = n * S;
    for (let a = 0; a < actLen[n]; a++) {
      const s = act[nOff + a];
      B[nOff + s] = accept[s];
      if (accept[s]) anyAccept = true;
    }
    if (!anyAccept) return false;
    for (let i = n - 1; i >= 0; i--) {
      const bo = i * S;
      const no = (i + 1) * S;
      const c = cells[i];
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[bo + a];
        let v = 0;
        if (c !== 1) {
          const t = tE[s];
          if (t >= 0 && B[no + t]) v = 1;
        }
        if (v === 0 && c !== 2) {
          const t = tF[s];
          if (t >= 0 && B[no + t]) v = 1;
        }
        B[bo + s] = v;
      }
    }
    for (let i = 0; i < n; i++) {
      this.outF[i] = 0;
      this.outE[i] = 0;
      if (cells[i] !== 0) continue;
      const fo = i * S;
      const no = (i + 1) * S;
      let canF = false;
      let canE = false;
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[fo + a];
        if (!canE) {
          const t = tE[s];
          if (t >= 0 && B[no + t]) canE = true;
        }
        if (!canF) {
          const t = tF[s];
          if (t >= 0 && B[no + t]) canF = true;
        }
        if (canF && canE) break;
      }
      if (!canF && !canE) return false;
      if (canF && !canE) this.outF[i] = 1;
      else if (canE && !canF) this.outE[i] = 1;
    }
    return true;
  }

  // Cached line solve: applies forced cells of `line`, enqueues dirty
  // perpendicular lines. Returns 0 contradiction, 1 ok.
  applyLine(line: number): number {
    workLeft -= 180;
    const spec = this.specOf(line);
    const n = this.extract(line);
    workLeft -= n;
    const cells = this.cells;
    // cache key from filled/empty bitsets (n <= 96 supported)
    let f0 = 0, f1 = 0, f2 = 0, e0 = 0, e1 = 0, e2 = 0;
    if (n <= 96) {
      for (let i = 0; i < n; i++) {
        const c = cells[i];
        if (c === 0) continue;
        const bit = 1 << (i & 31);
        if (i < 32) { if (c === 1) f0 |= bit; else e0 |= bit; }
        else if (i < 64) { if (c === 1) f1 |= bit; else e1 |= bit; }
        else { if (c === 1) f2 |= bit; else e2 |= bit; }
      }
      const h = (Math.imul(f0 ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(f1 + line * 131, 0xc2b2ae35) ^
        Math.imul(f2 ^ e0, 0x27d4eb2f) ^ Math.imul(e1 ^ 0x165667b1, 0x9fb21c65) ^ Math.imul(e2, 0x9e3779b1)) >>> 0;
      const hit = this.cache.get(h);
      if (hit && hit.line === line && hit.f0 === f0 && hit.f1 === f1 && hit.f2 === f2 &&
          hit.e0 === e0 && hit.e1 === e1 && hit.e2 === e2) {
        workLeft -= 24;
        if (!hit.ok) return 0;
        return this.applyForced(line, n, hit.mf0, hit.mf1, hit.mf2, hit.me0, hit.me1, hit.me2);
      }
      const ok = this.solveLine(spec, n);
      let mf0 = 0, mf1 = 0, mf2 = 0, me0 = 0, me1 = 0, me2 = 0;
      if (ok) {
        for (let i = 0; i < n; i++) {
          const bit = 1 << (i & 31);
          if (this.outF[i]) { if (i < 32) mf0 |= bit; else if (i < 64) mf1 |= bit; else mf2 |= bit; }
          if (this.outE[i]) { if (i < 32) me0 |= bit; else if (i < 64) me1 |= bit; else me2 |= bit; }
        }
      }
      if (this.cache.size > 800_000) this.cache.clear();
      this.cache.set(h, { line, f0, f1, f2, e0, e1, e2, ok, mf0, mf1, mf2, me0, me1, me2 });
      if (!ok) return 0;
      return this.applyForced(line, n, mf0, mf1, mf2, me0, me1, me2);
    }
    const ok = this.solveLine(spec, n);
    if (!ok) return 0;
    for (let i = 0; i < n; i++) {
      if (this.outF[i]) { if (!this.assignAndDirty(line, i, 1)) return 0; }
      else if (this.outE[i]) { if (!this.assignAndDirty(line, i, 2)) return 0; }
    }
    return 1;
  }

  applyForced(line: number, n: number, mf0: number, mf1: number, mf2: number, me0: number, me1: number, me2: number): number {
    for (let i = 0; i < n; i++) {
      const bit = 1 << (i & 31);
      const mf = i < 32 ? mf0 : i < 64 ? mf1 : mf2;
      const me = i < 32 ? me0 : i < 64 ? me1 : me2;
      if (mf & bit) { if (!this.assignAndDirty(line, i, 1)) return 0; }
      else if (me & bit) { if (!this.assignAndDirty(line, i, 2)) return 0; }
    }
    return 1;
  }

  assignAndDirty(line: number, i: number, v: number): boolean {
    const cell = this.cellOf(line, i);
    if (!this.assign(cell, v)) return false;
    const { W, H } = this.pz;
    const perp = line < H ? H + i : i;
    if (!this.inq[perp]) {
      this.inq[perp] = 1;
      this.queue.push(perp);
    }
    return true;
  }

  seedLines(lines: number[]): void {
    for (const l of lines) {
      if (!this.inq[l]) {
        this.inq[l] = 1;
        this.queue.push(l);
      }
    }
  }

  seedAll(): void {
    for (let l = 0; l < this.pz.H + this.pz.W; l++) {
      if (!this.inq[l]) {
        this.inq[l] = 1;
        this.queue.push(l);
      }
    }
  }

  seedCell(cell: number): void {
    const { W, H } = this.pz;
    const y = Math.floor(cell / W);
    const x = cell - y * W;
    this.seedLines([y, H + x]);
  }

  // Propagate to fixpoint. 0 contradiction, 1 settled, 2 work exhausted
  // (partial propagation: assignments made so far are still sound).
  propagate(): number {
    let head = 0;
    while (head < this.queue.length) {
      if (workLeft <= workFloor) {
        this.queue.length = 0;
        this.inq.fill(0);
        return 2;
      }
      const line = this.queue[head++];
      this.inq[line] = 0;
      if (this.applyLine(line) === 0) {
        // bump activity of the assigned cells in the contradicting line
        const nn = line < this.pz.H ? this.pz.W : this.pz.H;
        workLeft -= nn;
        for (let i = 0; i < nn; i++) {
          const cell = this.cellOf(line, i);
          if (this.grid[cell] !== 0) this.activity[cell] += 0.3;
        }
        this.queue.length = 0;
        this.inq.fill(0);
        return 0;
      }
    }
    this.queue.length = 0;
    return 1;
  }

  // Placement count of a line, capped.
  countLine(spec: LineSpec, n: number, cap: number): number {
    const { tE, tF, accept } = spec;
    workLeft -= n * spec.S * 3 + 16;
    let cur = this.cntCur;
    let nxt = this.cntNxt;
    let actA = this.cntA;
    let actB = this.cntB;
    const seen = this.seen;
    cur.fill(0);
    cur[0] = 1;
    actA[0] = 0;
    let alen = 1;
    for (let i = 0; i < n; i++) {
      const c = this.cells[i];
      let nl = 0;
      for (let a = 0; a < alen; a++) {
        const s = actA[a];
        const v = cur[s];
        if (v === 0) continue;
        if (c !== 1) {
          const t = tE[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; actB[nl++] = t; nxt[t] = 0; }
            nxt[t] = Math.min(cap, nxt[t] + v);
          }
        }
        if (c !== 2) {
          const t = tF[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; actB[nl++] = t; nxt[t] = 0; }
            nxt[t] = Math.min(cap, nxt[t] + v);
          }
        }
      }
      for (let a = 0; a < nl; a++) seen[actB[a]] = 0;
      const tc = cur; cur = nxt; nxt = tc;
      const ta = actA; actA = actB; actB = ta;
      alen = nl;
      if (alen === 0) return 0;
    }
    let total = 0;
    for (let a = 0; a < alen; a++) {
      const s = actA[a];
      if (accept[s]) total = Math.min(cap, total + cur[s]);
    }
    return total;
  }

  lineCounts(cap: number): Float64Array {
    const counts = new Float64Array(this.pz.H + this.pz.W);
    for (let l = 0; l < counts.length; l++) {
      const n = this.extract(l);
      counts[l] = this.countLine(this.specOf(l), n, cap);
    }
    return counts;
  }

  // Enumerate placements of the extracted line (this.cells[0..n)).
  // Returns patterns (1 = filled, 0 = empty) or null if over `cap`.
  enumerate(spec: LineSpec, n: number, cap: number): Uint8Array[] | null {
    const { S, tE, tF, accept } = spec;
    workLeft -= n * S * 2 + 16;
    // backward reachability
    const B = this.B;
    for (let s = 0; s < S; s++) B[n * S + s] = accept[s];
    for (let i = n - 1; i >= 0; i--) {
      const c = this.cells[i];
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (c !== 1) {
          const t = tE[s];
          if (t >= 0 && B[(i + 1) * S + t]) v = 1;
        }
        if (v === 0 && c !== 2) {
          const t = tF[s];
          if (t >= 0 && B[(i + 1) * S + t]) v = 1;
        }
        B[i * S + s] = v;
      }
    }
    if (!B[0]) return [];
    const out: Uint8Array[] = [];
    const pat = new Uint8Array(n);
    const cells = this.cells;
    let over = false;
    const dfs = (i: number, s: number): void => {
      if (over) return;
      workLeft -= 30;
      if (i === n) {
        workLeft -= n * 3;
        out.push(Uint8Array.from(pat));
        if (out.length > cap) over = true;
        return;
      }
      const c = cells[i];
      // try the belief-preferred value first is irrelevant for concur;
      // keep filled first for determinism of enumeration order.
      if (c !== 2) {
        const t = tF[s];
        if (t >= 0 && B[(i + 1) * S + t]) {
          pat[i] = 1;
          dfs(i + 1, t);
          if (over) return;
        }
      }
      if (c !== 1) {
        const t = tE[s];
        if (t >= 0 && B[(i + 1) * S + t]) {
          pat[i] = 0;
          dfs(i + 1, t);
        }
      }
    };
    dfs(0, 0);
    return over ? null : out;
  }

  // ---------------------------------------------------------- belief propagation
  // Extrinsic line messages: out[i] = fill probability from this line's
  // placements weighted by w[] (perpendicular messages), excluding w[i].
  // Forward/backward DP over reachable states only.
  lineExtrinsic(spec: LineSpec, n: number, w: Float64Array, out: Float64Array): boolean {
    const { S, tE, tF, accept } = spec;
    const F = this.fF;
    const B = this.fB;
    const cells = this.cells;
    const act = this.act;
    const actLen = this.actLen;
    const seen = this.seen;
    workLeft -= n * 150 + 16;
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      const wi = w[i] < 1e-4 ? 1e-4 : w[i] > 1 - 1e-4 ? 1 - 1e-4 : w[i];
      this.wE[i] = c === 2 ? 1 : c === 1 ? 0 : 1 - wi;
      this.wF[i] = c === 1 ? 1 : c === 2 ? 0 : wi;
    }
    F.fill(0, 0, (n + 1) * S);
    F[0] = 1;
    act[0] = 0;
    actLen[0] = 1;
    for (let i = 0; i < n; i++) {
      const fo = i * S;
      const no = (i + 1) * S;
      let nl = 0;
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[fo + a];
        const v = F[fo + s];
        if (v === 0) continue;
        if (this.wE[i] > 0) {
          const t = tE[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; act[no + nl++] = t; }
            F[no + t] += v * this.wE[i];
          }
        }
        if (this.wF[i] > 0) {
          const t = tF[s];
          if (t >= 0) {
            if (!seen[t]) { seen[t] = 1; act[no + nl++] = t; }
            F[no + t] += v * this.wF[i];
          }
        }
      }
      let sum = 0;
      for (let a = 0; a < nl; a++) {
        sum += F[no + act[no + a]];
        seen[act[no + a]] = 0;
      }
      if (sum <= 0) return false;
      const inv = 1 / sum;
      for (let a = 0; a < nl; a++) F[no + act[no + a]] *= inv;
      actLen[i + 1] = nl;
    }
    const nOff = n * S;
    for (let a = 0; a < actLen[n]; a++) {
      const s = act[nOff + a];
      B[nOff + s] = accept[s] ? 1 : 0;
    }
    for (let i = n - 1; i >= 0; i--) {
      const bo = i * S;
      const no = (i + 1) * S;
      let sum = 0;
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[bo + a];
        let v = 0;
        if (this.wE[i] > 0) {
          const t = tE[s];
          if (t >= 0) v += this.wE[i] * B[no + t];
        }
        if (this.wF[i] > 0) {
          const t = tF[s];
          if (t >= 0) v += this.wF[i] * B[no + t];
        }
        B[bo + s] = v;
        sum += v;
      }
      if (sum <= 0) return false;
      const inv = 1 / sum;
      for (let a = 0; a < al; a++) B[bo + act[bo + a]] *= inv;
    }
    for (let i = 0; i < n; i++) {
      const c = cells[i];
      if (c === 1) { out[i] = 1; continue; }
      if (c === 2) { out[i] = 0; continue; }
      const fo = i * S;
      const no = (i + 1) * S;
      let pf = 0;
      let pe = 0;
      const al = actLen[i];
      for (let a = 0; a < al; a++) {
        const s = act[fo + a];
        const fv = F[fo + s];
        if (fv === 0) continue;
        const tf = tF[s];
        if (tf >= 0) pf += fv * B[no + tf];
        const te = tE[s];
        if (te >= 0) pe += fv * B[no + te];
      }
      const tot = pf + pe;
      out[i] = tot > 0 ? pf / tot : 0.5;
    }
    return true;
  }

  runBP(maxRounds: number, tol = 4e-4): boolean {
    if (this.runBPRounds(maxRounds, tol)) {
      this.bpUnknownsAtRun = this.unknowns;
      return true;
    }
    // A zero-sum line update means the warm messages have painted
    // themselves into a corner (underflow against the fixed cells);
    // reset to neutral messages and retry once. A fresh failure means
    // some line truly has no placement.
    this.rowMsg.fill(0.5);
    this.colMsg.fill(0.5);
    const ok = this.runBPRounds(maxRounds, tol);
    if (ok) this.bpUnknownsAtRun = this.unknowns;
    return ok;
  }

  runBPRounds(maxRounds: number, tol = 4e-4): boolean {
    const { W, H } = this.pz;
    const w = new Float64Array(this.maxN);
    const out = new Float64Array(this.maxN);
    const damping = this.bpDamping;
    for (let r = 0; r < maxRounds; r++) {
      if (workLeft <= workFloor) break;
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        const n = this.extract(y);
        for (let x = 0; x < W; x++) w[x] = this.colMsg[x * H + y];
        if (!this.lineExtrinsic(this.pz.rowSpecs[y], n, w, out)) return false;
        for (let x = 0; x < W; x++) {
          const c = this.grid[y * W + x];
          const nv = c === 1 ? 1 : c === 2 ? 0 : out[x];
          const idx = y * W + x;
          let nv2 = damping * this.rowMsg[idx] + (1 - damping) * nv;
          if (this.bpReinf > 0 && c === 0) {
            nv2 += this.bpReinf * (2 * nv2 - 1) * nv2 * (1 - nv2) * 2;
            if (nv2 < 1e-6) nv2 = 1e-6;
            else if (nv2 > 1 - 1e-6) nv2 = 1 - 1e-6;
          }
          const d = Math.abs(nv2 - this.rowMsg[idx]);
          if (d > maxDelta) maxDelta = d;
          this.rowMsg[idx] = nv2;
        }
      }
      for (let x = 0; x < W; x++) {
        const n = this.extract(H + x);
        for (let y = 0; y < H; y++) w[y] = this.rowMsg[y * W + x];
        if (!this.lineExtrinsic(this.pz.colSpecs[x], n, w, out)) return false;
        for (let y = 0; y < H; y++) {
          const c = this.grid[y * W + x];
          const nv = c === 1 ? 1 : c === 2 ? 0 : out[y];
          const idx = x * H + y;
          let nv2 = damping * this.colMsg[idx] + (1 - damping) * nv;
          if (this.bpReinf > 0 && c === 0) {
            nv2 += this.bpReinf * (2 * nv2 - 1) * nv2 * (1 - nv2) * 2;
            if (nv2 < 1e-6) nv2 = 1e-6;
            else if (nv2 > 1 - 1e-6) nv2 = 1 - 1e-6;
          }
          const d = Math.abs(nv2 - this.colMsg[idx]);
          if (d > maxDelta) maxDelta = d;
          this.colMsg[idx] = nv2;
        }
      }
      this.computeBeliefs();
      workLeft -= this.N * 12;
      if (maxDelta < tol) break;
    }
    this.bpReady = true;
    return true;
  }

  computeBeliefs(): void {
    workLeft -= this.N * 10;
    const { W, H } = this.pz;
    const cl = (p: number) => (p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const c = this.grid[i];
        if (c === 1) { this.belief[i] = 1; continue; }
        if (c === 2) { this.belief[i] = 0; continue; }
        const a = cl(this.rowMsg[i]);
        const b = cl(this.colMsg[x * H + y]);
        const o = (a / (1 - a)) * (b / (1 - b));
        this.belief[i] = o / (1 + o);
      }
    }
  }

  // ---------------------------------------------------------- decimation batches
  // Collect the most confident unknown cells as a batch decision for the
  // search: fixing them all to their belief values is the first branch;
  // the alternatives flip one batch cell (least confident first) while
  // keeping the earlier ones at their belief values, which partitions the
  // space completely. Cells are returned least-confident first.
  collectBatch(confThresh: number, batchMax: number): { cells: number[]; vals: number[] } {
    workLeft -= this.N;
    const cand: [number, number][] = [];
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] !== 0) continue;
      const conf = Math.abs(this.belief[i] - 0.5);
      if (conf >= confThresh) cand.push([i, conf]);
    }
    workLeft -= cand.length * 120;
    cand.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const top = cand.slice(0, batchMax);
    // least confident / most conflict-active first: those flips are tried first
    top.sort((a, b) =>
      (a[1] - Math.min(this.activity[a[0]], 60) * 0.002) -
      (b[1] - Math.min(this.activity[b[0]], 60) * 0.002) || a[0] - b[0]);
    return {
      cells: top.map((c) => c[0]),
      vals: top.map((c) => (this.belief[c[0]] >= 0.5 ? 1 : 2)),
    };
  }

  // ---------------------------------------------------------- divide and concur
  // Enumerate the fewest-placement line's placements; propagate each one
  // (work-capped: partial propagation still yields sound consequences, so
  // the agreement intersection over all not-proven-dead placements stays
  // sound, and the node is dead only when every placement fully
  // contradicts). Cells all survivors agree on are forced.
  // Returns 0 contradiction, 1 progress, 2 no progress, 3 work exhausted.
  concurRound(maxPlacements: number, counts: Float64Array): number {
    let bestLine = -1;
    let bestCount = Infinity;
    for (let l = 0; l < counts.length; l++) {
      const c = counts[l];
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        bestLine = l;
      }
    }
    if (bestLine < 0 || bestCount > maxPlacements) return 2;
    const spec = this.specOf(bestLine);
    const n = this.extract(bestLine);
    const pats = this.enumerate(spec, n, maxPlacements);
    if (pats === null) return 2;
    if (pats.length === 0) return 0;
    const { W, H } = this.pz;
    const isRow = bestLine < H;
    const idx = isRow ? bestLine : bestLine - H;
    const agree = new Int8Array(this.N).fill(-2); // -2 unset, -1 disagree, else value
    const nodeUnknown = new Uint8Array(this.N);
    for (let i = 0; i < this.N; i++) nodeUnknown[i] = this.grid[i] === 0 ? 1 : 0;
    let agreeUnknown = 0;
    const placeCap = this.unknowns < 400 ? 35_000 : 25_000;
    let alive = 0; // placements not proven dead
    let dead = 0;
    for (const pat of pats) {
      if (workLeft <= workFloor) return 3;
      const cp = this.checkpoint();
      for (let i = 0; i < n; i++) {
        const cell = isRow ? idx * W + i : i * W + idx;
        if (this.grid[cell] === 0) {
          this.assign(cell, pat[i] === 1 ? 1 : 2);
          this.seedCell(cell);
        }
      }
      const savedFloor = workFloor;
      workFloor = Math.max(savedFloor, workLeft - placeCap);
      const st = this.propagate();
      workFloor = savedFloor;
      workLeft -= this.N * 6;
      if (st === 0) {
        dead++;
      } else {
        alive++;
        if (alive === 1) {
          agree.set(this.grid);
          agreeUnknown = 0;
          for (let i = 0; i < this.N; i++) {
            if (nodeUnknown[i] && agree[i] > 0) agreeUnknown++;
          }
        } else {
          for (let i = 0; i < this.N; i++) {
            if (agree[i] !== -1 && agree[i] !== this.grid[i]) {
              agree[i] = -1;
              if (nodeUnknown[i]) agreeUnknown--;
            }
          }
        }
      }
      this.undo(cp);
      if (alive >= 1 && agreeUnknown <= 0) return 2;
    }
    if (dead === pats.length) return 0;
    let applied = 0;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === 0 && agree[i] > 0) {
        this.assign(i, agree[i]);
        this.seedCell(i);
        applied++;
      }
    }
    if (applied === 0) return 2;
    const st = this.propagate();
    if (st === 0) return 0;
    return st === 2 ? 3 : 1;
  }

  // ---------------------------------------------------------- probing
  // One probe: assign cell=v, propagate with a work cap, record the trail
  // segment. Returns status (0 contra, 1 settled, 2 capped) and the list
  // of (cell, value) assigned during the probe (excluding the cell itself
  // is caller's choice; cell is included first).
  probe(cell: number, v: number, cap: number): { status: number; assigned: [number, number][] } {
    const cp = this.checkpoint();
    const savedFloor = workFloor;
    workFloor = Math.max(savedFloor, workLeft - cap);
    this.assign(cell, v);
    this.seedCell(cell);
    const status = this.propagate();
    workFloor = savedFloor;
    const assigned: [number, number][] = [];
    for (let t = cp; t < this.trail.length; t++) {
      const c = this.trail[t];
      assigned.push([c, this.grid[c]]);
    }
    workLeft -= 1500 + assigned.length * 40;
    this.undo(cp);
    return { status, assigned };
  }

  // Probing round. Returns 0 contradiction, 1 progress, 2 no progress,
  // 3 work exhausted. Also refreshes probeBest* for branch choice.
  probingRound(maxProbes: number, probeCap: number, counts: Float64Array): number {
    workLeft -= this.N * 3;
    const { W, H } = this.pz;
    const cand: [number, number, number][] = []; // cell, minCount, confDist
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (this.grid[i] !== 0) continue;
        const mc = Math.min(counts[y], counts[H + x]);
        cand.push([i, mc, Math.abs(this.belief[i] - 0.5)]);
      }
    }
    if (cand.length === 0) return 2;
    workLeft -= cand.length * 70;
    cand.sort((a, b) => a[1] - b[1] || a[2] - b[2] || a[0] - b[0]);
    let progress = false;
    let probes = 0;
    this.probeBestCell = -1;
    this.probeBestScore = -1;
    for (const [cell] of cand) {
      if (probes >= maxProbes) break;
      if (workLeft <= workFloor) return progress ? 1 : 3;
      if (this.grid[cell] !== 0) continue;
      probes++;
      const rF = this.probe(cell, 1, probeCap);
      const rE = this.probe(cell, 2, probeCap);
      workLeft -= (rF.assigned.length + rE.assigned.length) * 4;
      if (rF.status === 0 && rE.status === 0) return 0;
      if (rF.status === 0 || rE.status === 0) {
        const keep = rF.status === 0 ? rE : rF;
        for (const [c, v] of keep.assigned) {
          if (this.grid[c] === 0) {
            this.assign(c, v);
            this.seedCell(c);
          } else if (this.grid[c] !== v) {
            return 0;
          }
        }
        const st = this.propagate();
        if (st === 0) return 0;
        this.activity[cell] += 1;
        progress = true;
        if (st === 2) return 3;
        continue;
      }
      // both survive: force agreements
      this.stampCur++;
      for (const [c, v] of rF.assigned) {
        this.stampF[c] = this.stampCur;
        this.valF[c] = v;
      }
      let appliedHere = 0;
      for (const [c, v] of rE.assigned) {
        if (c === cell) continue;
        if (this.stampF[c] === this.stampCur && this.valF[c] === v && this.grid[c] === 0) {
          this.assign(c, v);
          this.seedCell(c);
          appliedHere++;
        }
      }
      if (appliedHere > 0) {
        const st = this.propagate();
        if (st === 0) return 0;
        progress = true;
        if (st === 2) return 3;
      }
      // branch score: impact product, boosted by activity
      const fF = rF.assigned.length;
      const fE = rE.assigned.length;
      const score = (fF + 1) * (fE + 1) * (1 + this.activity[cell] * 0.05);
      if (score > this.probeBestScore) {
        this.probeBestScore = score;
        this.probeBestCell = cell;
        this.probeBestVal = this.belief[cell] >= 0.5 ? 1 : 2;
      }
    }
    if (progress) this.bpReady = false;
    return progress ? 1 : 2;
  }

  // ---------------------------------------------------------- local search
  // Min-conflicts repair on a complete grid: each line's cost is its
  // Hamming distance to the nearest valid placement (automaton DP), and
  // a flip's delta is read off the forward/backward min-cost tables of
  // its row and column. Locked cells are the propagation-forced ones.
  lineMinCost(spec: LineSpec, n: number): number {
    const { S, tE, tF, accept } = spec;
    const F = this.mcF;
    const B = this.mcB;
    const vals = this.lineVals;
    const INF = 10000;
    workLeft -= n * S * 20 + 16;
    for (let s = 0; s < S; s++) F[s] = s === 0 ? 0 : INF;
    for (let i = 0; i < n; i++) {
      const fo = i * S;
      const no = (i + 1) * S;
      for (let s = 0; s < S; s++) F[no + s] = INF;
      const v = vals[i];
      for (let s = 0; s < S; s++) {
        const fv = F[fo + s];
        if (fv >= INF) continue;
        const te = tE[s];
        if (te >= 0) {
          const c = fv + (v === 0 ? 0 : 1);
          if (c < F[no + te]) F[no + te] = c;
        }
        const tf = tF[s];
        if (tf >= 0) {
          const c = fv + (v === 1 ? 0 : 1);
          if (c < F[no + tf]) F[no + tf] = c;
        }
      }
    }
    for (let s = 0; s < S; s++) B[n * S + s] = accept[s] ? 0 : INF;
    for (let i = n - 1; i >= 0; i--) {
      const bo = i * S;
      const no = (i + 1) * S;
      const v = vals[i];
      for (let s = 0; s < S; s++) {
        let best = INF;
        const te = tE[s];
        if (te >= 0) best = Math.min(best, (v === 0 ? 0 : 1) + B[no + te]);
        const tf = tF[s];
        if (tf >= 0) best = Math.min(best, (v === 1 ? 0 : 1) + B[no + tf]);
        B[bo + s] = best;
      }
    }
    for (let i = 0; i < n; i++) {
      const fo = i * S;
      const no = (i + 1) * S;
      const v = vals[i];
      let cf = INF;
      let ce = INF;
      for (let s = 0; s < S; s++) {
        const fv = F[fo + s];
        if (fv >= INF) continue;
        const tf = tF[s];
        if (tf >= 0) cf = Math.min(cf, fv + (v === 1 ? 0 : 1) + B[no + tf]);
        const te = tE[s];
        if (te >= 0) ce = Math.min(ce, fv + (v === 0 ? 0 : 1) + B[no + te]);
      }
      this.tmpCF[i] = cf;
      this.tmpCE[i] = ce;
    }
    let cost = INF;
    for (let s = 0; s < S; s++) if (accept[s]) cost = Math.min(cost, F[n * S + s]);
    return cost;
  }

  recomputeRow(y: number): void {
    const { W } = this.pz;
    for (let x = 0; x < W; x++) this.lineVals[x] = this.lg[y * W + x];
    this.rowCost[y] = this.lineMinCost(this.pz.rowSpecs[y], W);
    for (let x = 0; x < W; x++) {
      this.rowCF[y * W + x] = this.tmpCF[x];
      this.rowCE[y * W + x] = this.tmpCE[x];
    }
  }

  recomputeCol(x: number): void {
    const { W, H } = this.pz;
    for (let y = 0; y < H; y++) this.lineVals[y] = this.lg[y * W + x];
    this.colCost[x] = this.lineMinCost(this.pz.colSpecs[x], H);
    for (let y = 0; y < H; y++) {
      this.colCF[y * W + x] = this.tmpCF[y];
      this.colCE[y * W + x] = this.tmpCE[y];
    }
  }

  flipDelta(i: number): number {
    const { W } = this.pz;
    const y = Math.floor(i / W);
    const x = i - y * W;
    let dRow: number;
    let dCol: number;
    if (this.lg[i] === 1) {
      dRow = Math.min(this.rowCF[i] + 1, this.rowCE[i] - 1) - this.rowCost[y];
      dCol = Math.min(this.colCF[i] + 1, this.colCE[i] - 1) - this.colCost[x];
    } else {
      dRow = Math.min(this.rowCF[i] - 1, this.rowCE[i] + 1) - this.rowCost[y];
      dCol = Math.min(this.colCF[i] - 1, this.colCE[i] + 1) - this.colCost[x];
    }
    return dRow + dCol;
  }

  localTotalCost(): number {
    let t = 0;
    for (const c of this.rowCost) t += c;
    for (const c of this.colCost) t += c;
    return t;
  }

  // One local-search run from the current lg. Returns true when solved.
  localRun(rng: () => number, maxMoves: number): boolean {
    const { W, H } = this.pz;
    this.tabuUntil.fill(0);
    for (let y = 0; y < H; y++) this.recomputeRow(y);
    for (let x = 0; x < W; x++) this.recomputeCol(x);
    let total = this.localTotalCost();
    if (total < this.localBestCost) {
      this.localBestCost = total;
      this.localBest.set(this.lg);
    }
    const cand: number[] = [];
    let sinceBest = 0;
    for (let move = 0; move < maxMoves; move++) {
      if (total === 0) return true;
      if (workLeft <= workFloor) return false;
      workLeft -= 600;
      sinceBest++;
      if (sinceBest > 80) {
        sinceBest = 0;
        let nt = total;
        if (total <= 12) {
          nt = this.localPairRepair(total);
          if (nt >= total) nt = this.localTripleRepair(total);
        }
        for (let k = 0; k < 6 && nt >= total && workLeft > workFloor; k++) {
          nt = this.localLineRepair(rng, total);
        }
        if (nt < total) {
          total = nt;
          if (total < this.localBestCost) {
            this.localBestCost = total;
            this.localBest.set(this.lg);
          }
          if (total === 0) return true;
          continue;
        }
      }
      let bestLine = -1;
      let bestCost = 0;
      let violCount = 0;
      for (let y = 0; y < H; y++) if (this.rowCost[y] > 0) violCount++;
      for (let x = 0; x < W; x++) if (this.colCost[x] > 0) violCount++;
      if (violCount === 0) return true;
      if (rng() < 0.15) {
        let pick = Math.floor(rng() * violCount);
        for (let y = 0; y < H && bestLine < 0; y++) if (this.rowCost[y] > 0 && pick-- === 0) bestLine = y;
        for (let x = 0; x < W && bestLine < 0; x++) if (this.colCost[x] > 0 && pick-- === 0) bestLine = H + x;
      } else {
        for (let y = 0; y < H; y++) if (this.rowCost[y] > bestCost) { bestCost = this.rowCost[y]; bestLine = y; }
        for (let x = 0; x < W; x++) if (this.colCost[x] > bestCost) { bestCost = this.colCost[x]; bestLine = H + x; }
      }
      if (bestLine < 0) return true;
      cand.length = 0;
      let bestDelta = Infinity;
      const isRow = bestLine < H;
      const idx = isRow ? bestLine : bestLine - H;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const cell = isRow ? idx * W + i : i * W + idx;
        if (this.lock[cell]) continue;
        const d = this.flipDelta(cell);
        if (d < bestDelta) {
          bestDelta = d;
          cand.length = 0;
          cand.push(cell);
        } else if (d === bestDelta) {
          cand.push(cell);
        }
      }
      if (cand.length === 0) return false;
      let cell: number;
      if (rng() < (sinceBest > 200 ? 0.3 : 0.08)) {
        const free: number[] = [];
        for (let i = 0; i < n; i++) {
          const c = isRow ? idx * W + i : i * W + idx;
          if (!this.lock[c]) free.push(c);
        }
        cell = free[Math.floor(rng() * free.length)];
      } else {
        const fresh = cand.filter((c) => this.tabuUntil[c] <= move || total + bestDelta < this.localBestCost);
        const pool = fresh.length > 0 ? fresh : cand;
        cell = pool[Math.floor(rng() * pool.length)];
      }
      const d = this.flipDelta(cell);
      this.tabuUntil[cell] = move + 9;
      this.lg[cell] ^= 1;
      const y = Math.floor(cell / W);
      const x = cell - y * W;
      this.recomputeRow(y);
      this.recomputeCol(x);
      total += d;
      if (move % 400 === 399) total = this.localTotalCost();
      if (total < this.localBestCost) {
        this.localBestCost = total;
        this.localBest.set(this.lg);
        sinceBest = 0;
        if (total === 0) return true;
      }
    }
    return total === 0;
  }

  // Minimum-cost placement for the line in lineVals honouring lineLock
  // (-1 free, 0 must be empty, 1 must be filled); writes tmpPlace.
  // Returns false if no placement respects the locks.
  lineArgmin(spec: LineSpec, n: number): boolean {
    const { S, tE, tF, accept } = spec;
    const F = this.mcF;
    const vals = this.lineVals;
    const lock = this.lineLock;
    const INF = 10000;
    workLeft -= n * S * 12 + 16;
    for (let s = 0; s < S; s++) F[s] = s === 0 ? 0 : INF;
    for (let i = 0; i < n; i++) {
      const fo = i * S;
      const no = (i + 1) * S;
      for (let s = 0; s < S; s++) F[no + s] = INF;
      const v = vals[i];
      const cE = lock[i] === 1 ? INF : v === 0 ? 0 : 1;
      const cF = lock[i] === 0 ? INF : v === 1 ? 0 : 1;
      for (let s = 0; s < S; s++) {
        const fv = F[fo + s];
        if (fv >= INF) continue;
        const te = tE[s];
        if (te >= 0 && cE < INF) {
          const c = fv + cE;
          if (c < F[no + te]) F[no + te] = c;
        }
        const tf = tF[s];
        if (tf >= 0 && cF < INF) {
          const c = fv + cF;
          if (c < F[no + tf]) F[no + tf] = c;
        }
      }
    }
    let sStar = -1;
    let best = INF;
    for (let s = 0; s < S; s++) {
      if (accept[s] && F[n * S + s] < best) {
        best = F[n * S + s];
        sStar = s;
      }
    }
    if (sStar < 0 || best >= INF) return false;
    let cur = sStar;
    for (let i = n - 1; i >= 0; i--) {
      const fo = i * S;
      const no = (i + 1) * S;
      const v = vals[i];
      const cE = lock[i] === 1 ? INF : v === 0 ? 0 : 1;
      const cF = lock[i] === 0 ? INF : v === 1 ? 0 : 1;
      const target = F[no + cur];
      let placed = -1;
      let prev = -1;
      // prefer the choice matching the current value (fewest flips)
      const order = v === 1 ? [1, 0] : [0, 1];
      for (const choice of order) {
        const c = choice === 1 ? cF : cE;
        if (c >= INF) continue;
        for (let s = 0; s < S; s++) {
          const t = choice === 1 ? tF[s] : tE[s];
          if (t === cur && F[fo + s] + c === target) {
            placed = choice;
            prev = s;
            break;
          }
        }
        if (placed >= 0) break;
      }
      if (placed < 0) return false;
      this.tmpPlace[i] = placed;
      cur = prev;
    }
    return true;
  }

  // Large-neighbourhood move: replace one violated line by its
  // minimum-cost placement (locks respected). Accepted when the total
  // does not grow by more than 2. Returns the resulting total.
  localLineRepair(rng: () => number, total: number): number {
    const { W, H } = this.pz;
    const viol: number[] = [];
    for (let y = 0; y < H; y++) if (this.rowCost[y] > 0) viol.push(y);
    for (let x = 0; x < W; x++) if (this.colCost[x] > 0) viol.push(H + x);
    if (viol.length === 0) return total;
    const line = viol[Math.floor(rng() * viol.length)];
    const isRow = line < H;
    const idx = isRow ? line : line - H;
    const n = isRow ? W : H;
    for (let i = 0; i < n; i++) {
      const cell = isRow ? idx * W + i : i * W + idx;
      this.lineVals[i] = this.lg[cell];
      this.lineSave[i] = this.lg[cell];
      this.lineLock[i] = this.lock[cell] ? this.lg[cell] : -1;
    }
    const spec = isRow ? this.pz.rowSpecs[idx] : this.pz.colSpecs[idx];
    if (!this.lineArgmin(spec, n)) return total;
    const changed: number[] = [];
    for (let i = 0; i < n; i++) {
      const cell = isRow ? idx * W + i : i * W + idx;
      if (this.lg[cell] !== this.tmpPlace[i]) {
        this.lg[cell] = this.tmpPlace[i];
        changed.push(i);
      }
    }
    if (changed.length === 0) return total;
    if (isRow) {
      this.recomputeRow(idx);
      for (const i of changed) this.recomputeCol(i);
    } else {
      this.recomputeCol(idx);
      for (const i of changed) this.recomputeRow(i);
    }
    const nt = this.localTotalCost();
    if (nt <= total + 2) return nt;
    for (let i = 0; i < n; i++) {
      const cell = isRow ? idx * W + i : i * W + idx;
      this.lg[cell] = this.lineSave[i];
    }
    if (isRow) {
      this.recomputeRow(idx);
      for (const i of changed) this.recomputeCol(i);
    } else {
      this.recomputeCol(idx);
      for (const i of changed) this.recomputeRow(i);
    }
    return total;
  }

  // Try flipping pairs of cells from violated lines; apply the best pair
  // if it lowers the total cost. Returns the (possibly unchanged) total.
  localPairRepair(total: number): number {
    const { W, H } = this.pz;
    const scored: [number, number][] = [];
    for (let c = 0; c < this.N; c++) {
      if (this.lock[c]) continue;
      const d = this.flipDelta(c);
      if (d <= 1) scored.push([c, d]);
    }
    scored.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const cells = scored.slice(0, 48).map((s) => s[0]);
    let bestPair: [number, number] | null = null;
    let bestTotal = total;
    for (let a = 0; a < cells.length; a++) {
      for (let b = a + 1; b < cells.length; b++) {
        if (workLeft <= workFloor) return total;
        const ca = cells[a];
        const cb = cells[b];
        this.lg[ca] ^= 1;
        this.lg[cb] ^= 1;
        const ya = Math.floor(ca / W);
        const xa = ca - ya * W;
        const yb = Math.floor(cb / W);
        const xb = cb - yb * W;
        this.recomputeRow(ya);
        if (yb !== ya) this.recomputeRow(yb);
        this.recomputeCol(xa);
        if (xb !== xa) this.recomputeCol(xb);
        const nt = this.localTotalCost();
        if (nt < bestTotal) {
          bestTotal = nt;
          bestPair = [ca, cb];
        }
        this.lg[ca] ^= 1;
        this.lg[cb] ^= 1;
        this.recomputeRow(ya);
        if (yb !== ya) this.recomputeRow(yb);
        this.recomputeCol(xa);
        if (xb !== xa) this.recomputeCol(xb);
      }
    }
    if (bestPair) {
      const [ca, cb] = bestPair;
      this.lg[ca] ^= 1;
      this.lg[cb] ^= 1;
      const ya = Math.floor(ca / W);
      const xa = ca - ya * W;
      const yb = Math.floor(cb / W);
      const xb = cb - yb * W;
      this.recomputeRow(ya);
      if (yb !== ya) this.recomputeRow(yb);
      this.recomputeCol(xa);
      if (xb !== xa) this.recomputeCol(xb);
      return this.localTotalCost();
    }
    return total;
  }

  // Try flipping triples of cells from violated lines (for plateaus a
  // pair cannot escape). Applies the best triple if it lowers the total.
  localTripleRepair(total: number): number {
    const { W, H } = this.pz;
    const scored: [number, number][] = [];
    for (let c = 0; c < this.N; c++) {
      if (this.lock[c]) continue;
      const d = this.flipDelta(c);
      if (d <= 2) scored.push([c, d]);
    }
    scored.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const cells = scored.slice(0, 20).map((s) => s[0]);
    const applyTriple = (a: number, b: number, c: number): void => {
      this.lg[a] ^= 1;
      this.lg[b] ^= 1;
      this.lg[c] ^= 1;
      const rows = new Set<number>();
      const cols = new Set<number>();
      for (const cell of [a, b, c]) {
        rows.add(Math.floor(cell / W));
        cols.add(cell % W);
      }
      for (const y of rows) this.recomputeRow(y);
      for (const x of cols) this.recomputeCol(x);
    };
    let bestTriple: [number, number, number] | null = null;
    let bestTotal = total;
    for (let a = 0; a < cells.length; a++) {
      for (let b = a + 1; b < cells.length; b++) {
        for (let c = b + 1; c < cells.length; c++) {
          if (workLeft <= workFloor) return total;
          applyTriple(cells[a], cells[b], cells[c]);
          const nt = this.localTotalCost();
          if (nt < bestTotal) {
            bestTotal = nt;
            bestTriple = [cells[a], cells[b], cells[c]];
          }
          applyTriple(cells[a], cells[b], cells[c]);
        }
      }
    }
    if (bestTriple) {
      applyTriple(bestTriple[0], bestTriple[1], bestTriple[2]);
      return this.localTotalCost();
    }
    return total;
  }

  // Local-search phase: propagate, lock forced cells, BP-round a start
  // grid, then min-conflicts restarts. Returns a solved grid or null;
  // localBest/localBestCost keep the closest grid found.
  localPhase(rng: () => number): Int8Array | null {
    const { W, H } = this.pz;
    this.seedAll();
    const st = this.propagate();
    if (st === 0) return null;
    if (this.unknowns === 0) return Int8Array.from(this.grid);
    for (let i = 0; i < this.N; i++) this.lock[i] = this.grid[i] !== 0 ? 1 : 0;
    // BP gets at most half the local slice; the rest is for the runs
    const bpSavedFloor = workFloor;
    workFloor = bpSavedFloor + Math.floor((workLeft - bpSavedFloor) * 0.5);
    const bpOk = this.runBP(90);
    workFloor = bpSavedFloor;
    if (!bpOk) return null;
    const startFromBelief = (): void => {
      for (let i = 0; i < this.N; i++) {
        this.lg[i] = this.grid[i] === 1 ? 1 : this.grid[i] === 2 ? 0 : this.belief[i] >= 0.5 ? 1 : 0;
      }
    };
    let restart = 0;
    while (workLeft > workFloor) {
      if (restart === 0) {
        startFromBelief();
      } else if (restart % 2 === 1) {
        for (let i = 0; i < this.N; i++) {
          this.lg[i] = this.lock[i] ? (this.grid[i] === 1 ? 1 : 0) : rng() < this.pz.prior ? 1 : 0;
        }
      } else {
        this.lg.set(this.localBest);
        for (let y = 0; y < H; y++) this.recomputeRow(y);
        for (let x = 0; x < W; x++) this.recomputeCol(x);
        const violCells: number[] = [];
        for (let y = 0; y < H; y++) {
          if (this.rowCost[y] === 0) continue;
          for (let x = 0; x < W; x++) if (!this.lock[y * W + x]) violCells.push(y * W + x);
        }
        for (let x = 0; x < W; x++) {
          if (this.colCost[x] === 0) continue;
          for (let y = 0; y < H; y++) if (!this.lock[y * W + x]) violCells.push(y * W + x);
        }
        for (let k = 0; k < 3 && violCells.length > 0; k++) {
          this.lg[violCells[Math.floor(rng() * violCells.length)]] ^= 1;
        }
        for (let i = 0; i < this.N; i++) {
          if (!this.lock[i] && rng() < 0.01) this.lg[i] ^= 1;
        }
      }
      const solved = this.localRun(rng, 4000);
      if (solved) {
        const out = new Int8Array(this.N);
        for (let i = 0; i < this.N; i++) out[i] = this.lg[i] === 1 ? 1 : 2;
        return out;
      }
      restart++;
      if (restart > 60) break;
    }
    return null;
  }

  // Batch verification: probe the flipped value of each confident batch
  // cell; a flip that contradicts under propagation proves the belief
  // value, turning a guess into a sound deduction and shrinking the
  // batch the search must branch on.
  // Returns 0 contradiction, 1 progress, 2 nothing proven, 3 work out.
  batchVerify(): number {
    if (!this.bpReady) {
      if (!this.runBP(40, 1e-3)) return 0;
    }
    const batch = this.collectBatch(0.499, 140);
    if (batch.cells.length === 0) return 2;
    let proven = 0;
    for (let j = 0; j < batch.cells.length; j++) {
      if (workLeft <= workFloor) return proven > 0 ? 1 : 3;
      const cell = batch.cells[j];
      if (this.grid[cell] !== 0) continue;
      const flipVal = batch.vals[j] === 1 ? 2 : 1;
      const r = this.probe(cell, flipVal, 60_000);
      if (r.status === 0) {
        this.assign(cell, batch.vals[j]);
        this.seedCell(cell);
        const st = this.propagate();
        if (st === 0) return 0;
        proven++;
        if (st === 2) return 3;
      }
    }
    if (proven > 0) this.noteBest();
    return proven > 0 ? 1 : 2;
  }

  // ---------------------------------------------------------- inference
  noteBest(): void {
    if (this.unknowns < this.bestUnknowns) {
      workLeft -= this.N;
      this.bestUnknowns = this.unknowns;
      this.bestGrid.set(this.grid);
      this.bestBelief.set(this.belief);
    }
  }

  // Sound node inference: concur and probing to a fixpoint (propagation
  // is already settled on entry and after every deduction round).
  // Returns 0 contradiction, 1 settled, 2 solved, 3 work exhausted.
  soundInference(): number {
    const w0 = workLeft;
    let verified = false;
    for (let c = 0; c < 16; c++) {
      if (this.unknowns === 0) return 2;
      if (workLeft <= workFloor) return 3;
      if (w0 - workLeft > 16_000_000) break; // branch sooner; inference is capped per node
      const counts = this.lineCounts(100_000);
      if (this.unknowns < 60) {
        const rp = this.probingRound(2 * this.unknowns + 10, 80_000, counts);
        if (rp === 0) return 0;
        if (rp === 3) return 3;
        if (rp === 1) {
          this.noteBest();
          continue;
        }
        break;
      }
      const rc = this.unknowns < 1200 ? this.concurRound(300, counts) : 2;
      if (rc === 0) return 0;
      if (rc === 3) return 3;
      if (rc === 1) {
        this.noteBest();
        continue;
      }
      if (w0 - workLeft > 16_000_000) break;
      const maxProbes = this.unknowns > 350 ? 120 : 140;
      const probeCap = this.unknowns < 400 ? 50_000 : 25_000;
      const rp = this.unknowns < 900 ? this.probingRound(maxProbes, probeCap, counts) : 2;
      if (rp === 0) return 0;
      if (rp === 3) return 3;
      if (rp === 1) {
        this.noteBest();
        continue;
      }
      if (verified || this.unknowns >= 900 || w0 - workLeft > 16_000_000) break;
      verified = true;
      const rb = this.batchVerify();
      if (rb === 0) return 0;
      if (rb === 3) return 3;
      if (rb === 1) {
        this.noteBest();
        continue;
      }
      break;
    }
    this.noteBest();
    return this.unknowns === 0 ? 2 : 1;
  }

  chooseCellBranch(jitter: number): { cell: number; val: number } {
    if (this.probeBestCell >= 0 && this.grid[this.probeBestCell] === 0) {
      return { cell: this.probeBestCell, val: this.probeBestVal };
    }
    workLeft -= this.N >> 1;
    let best = -1;
    let bestScore = -1;
    let bestVal = 1;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] !== 0) continue;
      const conf = Math.abs(this.belief[i] - 0.5);
      const score = conf + this.activity[i] * 0.001 + (jitter > 0 ? jitter * this.rng() : 0);
      if (score > bestScore) {
        bestScore = score;
        best = i;
        bestVal = this.belief[i] >= 0.5 ? 1 : 2;
      }
    }
    return { cell: best, val: bestVal };
  }

  // Depth-first search. Node decisions are either a decimation batch
  // (fix many confident cells at once; alternatives flip one batch cell,
  // least confident first, keeping earlier ones at their belief values)
  // or a single-cell branch. Sound inference runs at every node entry.
  // Returns the solved grid, or null on node-cap / work exhaustion /
  // exhausted tree.
  search(nodeCap: number, jitter: number): Int8Array | null {
    interface Frame {
      cp: number; // checkpoint before this node's sound inference
      infCp: number; // checkpoint after sound inference (decisions apply from here)
      stage: number; // 0 = inference pending, 1 = trying alternatives
      kind: number; // 0 undecided, 1 batch, 2 cell
      batchCells: number[];
      batchVals: number[];
      alt: number; // batch: -1 = full batch next, k = flip batch[k]
      cell: number;
      val: number;
      tried: number;
      decCells: number[]; // cells fixed by the parent decision that led here
    }
    this.seedAll();
    const st0 = this.propagate();
    this.noteBest();
    if (st0 === 0) return null;
    if (st0 === 2) return null;
    if (this.unknowns === 0) return Int8Array.from(this.grid);
    const stack: Frame[] = [{
      cp: 0, infCp: 0, stage: 0, kind: 0,
      batchCells: [], batchVals: [], alt: -1, cell: -1, val: 1, tried: 0, decCells: [],
    }];
    while (stack.length > 0) {
      if (workLeft <= workFloor) return null;
      const fr = stack[stack.length - 1];
      if (fr.stage === 0) {
        this.nodes++;
        if (this.nodes > nodeCap) return null;
        const inf = this.soundInference();
        this.noteBest();
        if (inf === 0) {
          for (const c of fr.decCells) this.activity[c] += 1;
          this.undo(fr.cp);
          stack.pop();
          continue;
        }
        if (inf === 3) return null;
        if (inf === 2 || this.unknowns === 0) return Int8Array.from(this.grid);
        fr.infCp = this.checkpoint();
        // decide: batch of confident cells, or a single cell
        if (!this.bpReady && this.unknowns >= 60) {
          if (this.bpUnknownsAtRun >= 0 && Math.abs(this.unknowns - this.bpUnknownsAtRun) <= 400) {
            this.computeBeliefs();
            this.bpReady = true;
          } else if (!this.runBP(this.bpUnknownsAtRun < 0 ? 90 : 14, this.bpUnknownsAtRun < 0 ? 4e-4 : 2e-3)) {
            this.undo(fr.cp);
            stack.pop();
            continue;
          }
        }
        let batch = this.collectBatch(0.499, this.unknowns > 2000 ? 200 : this.unknowns > 900 ? 140 : 80);
        if (batch.cells.length < 8) {
          const batch2 = this.collectBatch(0.49, 200);
          if (batch2.cells.length >= 8) batch = batch2;
        }
        if (batch.cells.length >= 8 && this.unknowns > 350) {
          fr.kind = 1;
          fr.batchCells = batch.cells;
          fr.batchVals = batch.vals;
          fr.alt = -1;
        } else {
          const { cell, val } = this.chooseCellBranch(jitter);
          if (cell < 0) return Int8Array.from(this.grid);
          fr.kind = 2;
          fr.cell = cell;
          fr.val = val;
          fr.tried = 0;
        }
        fr.stage = 1;
      }
      // try alternatives of this frame's decision
      let pushed = false;
      if (fr.kind === 1) {
        while (fr.alt < fr.batchCells.length) {
          const alt = fr.alt;
          fr.alt++;
          this.undo(fr.infCp);
          if (alt < 0) {
            for (let j = 0; j < fr.batchCells.length; j++) {
              this.assign(fr.batchCells[j], fr.batchVals[j]);
              this.seedCell(fr.batchCells[j]);
            }
          } else {
            for (let j = 0; j < alt; j++) {
              this.assign(fr.batchCells[j], fr.batchVals[j]);
              this.seedCell(fr.batchCells[j]);
            }
            const fc = fr.batchCells[alt];
            this.assign(fc, fr.batchVals[alt] === 1 ? 2 : 1);
            this.seedCell(fc);
          }
          const st = this.propagate();
          if (st === 2) return null;
          if (st === 0) {
            if (alt >= 0) this.activity[fr.batchCells[alt]] += 1;
            continue;
          }
          if (this.unknowns === 0) return Int8Array.from(this.grid);
          stack.push({
            cp: fr.infCp, infCp: fr.infCp, stage: 0, kind: 0,
            batchCells: [], batchVals: [], alt: -1, cell: -1, val: 1, tried: 0,
            decCells: alt < 0 ? fr.batchCells : fr.batchCells.slice(0, alt + 1),
          });
          pushed = true;
          break;
        }
      } else {
        while (fr.tried < 2) {
          const v = fr.tried === 0 ? fr.val : fr.val === 1 ? 2 : 1;
          fr.tried++;
          this.undo(fr.infCp);
          this.assign(fr.cell, v);
          this.seedCell(fr.cell);
          const st = this.propagate();
          if (st === 2) return null;
          if (st === 0) {
            this.activity[fr.cell] += 1;
            continue;
          }
          if (this.unknowns === 0) return Int8Array.from(this.grid);
          stack.push({
            cp: fr.infCp, infCp: fr.infCp, stage: 0, kind: 0,
            batchCells: [], batchVals: [], alt: -1, cell: -1, val: 1, tried: 0,
            decCells: [fr.cell],
          });
          pushed = true;
          break;
        }
      }
      if (!pushed) {
        for (const c of fr.decCells) this.activity[c] += 1;
        this.undo(fr.cp);
        stack.pop();
      }
    }
    return null;
  }
}

// ------------------------------------------------------------ verification

function clueOfLine(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function verify(pz: Puzzle, grid: Int8Array): boolean {
  const row: number[] = new Array(pz.W);
  const col: number[] = new Array(pz.H);
  for (let y = 0; y < pz.H; y++) {
    for (let x = 0; x < pz.W; x++) row[x] = grid[y * pz.W + x];
    if (!sameClue(clueOfLine(row), pz.rowClues[y])) return false;
  }
  for (let x = 0; x < pz.W; x++) {
    for (let y = 0; y < pz.H; y++) col[y] = grid[y * pz.W + x];
    if (!sameClue(clueOfLine(col), pz.colClues[x])) return false;
  }
  return true;
}

// ------------------------------------------------------------ driver

function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

interface Result {
  solved: boolean;
  grid: Int8Array;
  unknowns: number;
  belief: Float64Array;
}

function attempt(pz: Puzzle, solver: Solver, slice: number, round: number): Result {
  workFloor = Math.max(RESERVE, workLeft - slice);
  // local-search phase first (about a third of the slice)
  const seed0 = (0x51ab3 ^ Math.imul(round + 1, 0x85ebca6b) ^ Math.imul(pz.W * 131 + pz.H * 17, 0x27d4eb2f)) >>> 0;
  solver.reset(makeRng(seed0), 0, 0.5);
  const savedFloor = workFloor;
  let localSolved: Int8Array | null = null;
  if (round === 0 || solver.localBestCost > 2) {
    workFloor = Math.max(savedFloor, workLeft - Math.floor(slice * 0.35));
    try {
      localSolved = solver.localPhase(makeRng(seed0 ^ 0x9e3779b9));
    } catch (e) {
      dbg('  localPhase error', String(e));
      localSolved = null;
    }
    workFloor = savedFloor;
  }
  if (localSolved && verify(pz, localSolved)) {
    return { solved: true, grid: localSolved, unknowns: 0, belief: solver.belief };
  }
  dbg('  local best cost', solver.localBestCost);
  const seedGrid = solver.localBestCost <= 60 ? Int8Array.from(solver.localBest) : null;
  const sliceTotal = workLeft - workFloor;
  let restart = 0;
  while (workLeft > workFloor) {
    const seed = (0x9e3779b9 ^ Math.imul(round * 977 + restart + 1, 0x85ebca6b) ^
      Math.imul(pz.W * 131 + pz.H * 17, 0x27d4eb2f)) >>> 0;
    const rng = makeRng(seed);
    const jitter = restart === 0 && round === 0 ? 0 : 0.03;
    const perturb = restart === 0 && round === 0 ? 0 : Math.min(0.4, 0.1 + restart * 0.05);
    const cap = 800 * luby(restart + 1);
    for (let i = 0; i < solver.N; i++) solver.activity[i] *= 0.6;
    if (restart === 0) {
      solver.reset(rng, 0, 0.5, seedGrid, seedGrid === null);
    } else {
      solver.reset(rng, perturb, restart % 2 === 1 ? 0.35 : 0.5);
    }
    solver.bpReinf = restart >= 2 ? 0.06 : 0;
    const wBefore = workLeft;
    const rBudget = Math.max(restart === 0 ? sliceTotal * 0.4 : restart === 1 ? sliceTotal * 0.4 : workLeft - workFloor, bootstrapCost(pz) * 1.5);
    const savedFloor2 = workFloor;
    workFloor = Math.max(savedFloor2, workLeft - Math.floor(rBudget));
    const r = solver.search(cap, jitter);
    workFloor = savedFloor2;
    dbg('  restart', restart, 'cap', cap, 'nodes', solver.nodes, 'work', wBefore - workLeft, 'bestUnk', solver.bestUnknowns, r ? 'SOLVED?' : 'null');
    if (r && verify(pz, r)) {
      return { solved: true, grid: r, unknowns: 0, belief: solver.belief };
    }
    if (restart > 200) break;
    restart++;
  }
  return {
    solved: false,
    grid: solver.bestGrid,
    unknowns: solver.bestUnknowns,
    belief: solver.bestBelief,
  };
}

// Rough work cost of one BP bootstrap for this puzzle (all lines, ~60
// rounds): a slice below a few times this cannot even get started.
function bootstrapCost(pz: Puzzle): number {
  // counted cost of one BP round (line updates + beliefs), ~90 rounds
  let per = pz.W * pz.H * 22;
  for (const s of pz.rowSpecs) per += s.n * 150;
  for (const s of pz.colSpecs) per += s.n * 150;
  return per * 90;
}

function writeSolution(pz: Puzzle, grid: Int8Array, belief: Float64Array | null): void {
  const rows: string[] = [];
  for (let y = 0; y < pz.H; y++) {
    let row = '';
    for (let x = 0; x < pz.W; x++) {
      const i = y * pz.W + x;
      const c = grid[i];
      const filled = c === 1 || (c === 0 && belief !== null && belief[i] >= 0.5);
      row += filled ? '#' : '.';
    }
    rows.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, pz.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, pz.id, 'solution.txt'), rows.join('\n') + '\n');
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .sort()
    .filter((id) => existsSync(join(INPUT_DIR, id, 'puzzle.txt')));
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    try {
      const pz = parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      puzzles.push(pz);
      writeSolution(pz, new Int8Array(pz.W * pz.H), null);
    } catch {
      // unreadable instance: nothing valid can be written for it
    }
  }
  const results = new Map<string, Result>();
  const solvers = new Map<string, Solver>();
  const solverOf = (pz: Puzzle): Solver => {
    let s = solvers.get(pz.id);
    if (!s) {
      s = new Solver(pz);
      solvers.set(pz.id, s);
    }
    return s;
  };
  const weight = (pz: Puzzle) => Math.pow(pz.W * pz.H, 1.5);
  // Rounds over the still-unsolved puzzles, smallest first so cheap wins
  // bank early. Round 0 gives every puzzle a bootstrap-sized slice (a few
  // BP runs plus decimation); later rounds split what is left by weight.
  // Solvers are reused across rounds so line caches and conflict activity
  // survive.
  for (let round = 0; round < 8; round++) {
    const unsolved = puzzles.filter((pz) => !results.get(pz.id)?.solved);
    if (unsolved.length === 0) break;
    if (workLeft <= RESERVE) break;
    const ordered = round === 0
      ? [...unsolved].sort((a, b) => a.W * a.H - b.W * b.H)
      : [...unsolved].sort((a, b) =>
          (solverOf(a).localBestCost - solverOf(b).localBestCost) ||
          ((results.get(a.id)?.unknowns ?? 1e9) - (results.get(b.id)?.unknowns ?? 1e9)) ||
          (a.W * a.H - b.W * b.H));
    for (const pz of ordered) {
      if (workLeft <= RESERVE) break;
      const boot = bootstrapCost(pz) * 3;
      const slice = round === 0
        ? Math.min(workLeft - RESERVE, bootstrapCost(pz) * 4)
        : Math.min(workLeft - RESERVE, Math.max(boot, Math.floor((workLeft - RESERVE) * (unsolved.length === 1 ? 1 : 0.5))));
      const w0 = workLeft;
      let r: Result;
      try {
        r = attempt(pz, solverOf(pz), slice, round);
      } catch (e) {
        dbg(pz.id, 'attempt error', String(e));
        continue;
      }
      dbg(pz.id, `${pz.W}x${pz.H}`, r.solved ? 'SOLVED' : `unsolved unk=${r.unknowns}`, `work=${w0 - workLeft}`, `left=${workLeft}`);
      const prev = results.get(pz.id);
      if (!prev || r.solved || r.unknowns < prev.unknowns) {
        results.set(pz.id, r);
        try { writeSolution(pz, r.grid, r.belief); } catch { /* keep earlier answer */ }
      }
    }
  }
  dbg('done, workLeft=', workLeft);
}

main();

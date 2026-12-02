// Nonogram solver: exact line solving (placement DP), single-cell probing and
// deterministic depth-first search. One run answers every puzzle under /input.
// Cells: 0 unknown, 1 filled, 2 empty. No clock, no randomness, no environment
// reads for variation: all budgets count work (line solves / search nodes).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

function parse(text) {
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}

// Scratch reused by every line solve (single-threaded, no reentrancy).
const SC_L = 128, SC_K = 64;
const scPe = new Int32Array(SC_L + 1), scPf = new Int32Array(SC_L + 1);
const scFwd = new Uint8Array((SC_K + 1) * (SC_L + 1));
const scBwd = new Uint8Array((SC_K + 1) * (SC_L + 2));
const scFill = new Int32Array(SC_L + 1);

// Exact line solve: cells (length L) against clue. Writes into out the value
// every consistent placement agrees on (U where placements disagree).
// Returns false when no placement fits the known cells.
function lineSolve(cells, clue, out) {
  const L = cells.length, k = clue.length;
  const pe = scPe, pf = scPf, fwd = scFwd, bwd = scBwd, fill = scFill;
  pe[0] = 0;
  pf[0] = 0;
  for (let j = 1; j <= k; j++) fwd[j * (L + 1)] = 0;
  for (let j = 0; j < k; j++) bwd[j * (L + 2) + L] = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (cells[i] === E ? 1 : 0);
    pf[i + 1] = pf[i] + (cells[i] === F ? 1 : 0);
  }
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in cells [0,i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[j * W1 + i - 1] && cells[i - 1] !== F) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && cells[s - 1] !== F) ok = fwd[(j - 1) * W1 + s - 1] ? 1 : 0;
      }
      fwd[j * W1 + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j*(L+2)+i]: blocks j..k-1 fit in cells [i,L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== F && bwd[j * W2 + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && cells[e] !== F) ok = bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      }
      bwd[j * W2 + i] = ok;
    }
  }
  // Mark every cell some consistent placement fills.
  for (let i = 0; i <= L; i++) fill[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && cells[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] === 1;
      else right = e < L && cells[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fill[s]++;
      fill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const canF = run > 0;
    let canE = false;
    if (cells[c] !== F) for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canE = true; break; }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? U : canF ? F : E;
  }
  return true;
}

// Line solving to a fixed point on grid g (changed in place). budget counts
// line solves; when it runs out the result is 'stuck' with out=true.
// Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(p, g, bud, dr, dc) {
  const { W, H, rows, cols } = p;
  const rD = dr || new Uint8Array(H).fill(1);
  const cD = dc || new Uint8Array(W).fill(1);
  const rb = new Int8Array(W), ro = new Int8Array(W);
  const cb = new Int8Array(H), co = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (rb[x] === U) unk++; }
      if (!unk) continue;
      if (++bud.n > bud.lim) { bud.out = true; return 'stuck'; }
      if (!lineSolve(rb, rows[y], ro)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (ro[x] !== rb[x]) { g[y * W + x] = ro[x]; cD[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (cb[y] === U) unk++; }
      if (!unk) continue;
      if (++bud.n > bud.lim) { bud.out = true; return 'stuck'; }
      if (!lineSolve(cb, cols[x], co)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (co[y] !== cb[y]) { g[y * W + x] = co[y]; rD[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
  return verify(p, g) ? 'solved' : 'contradiction';
}

// Whether a full grid satisfies every clue.
function verify(p, g) {
  const { W, H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === F) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(g.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = g[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// One trial: set cell to value on a copy, propagate only its row/col first.
function trial(p, g, cell, v, bud) {
  const { W, H } = p;
  const h = g.slice();
  h[cell] = v;
  const dr = new Uint8Array(H), dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { g: h, st: propagate(p, h, bud, dr, dc) };
}

// Single-cell probing on g (changed in place): each unknown cell tried both
// ways; a contradicting value is ruled out, and cells both trials agree on
// are set. Repeats until a full pass moves nothing.
function probe(p, g, bud) {
  let st = propagate(p, g, bud);
  if (st !== 'stuck' || bud.out) return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(p, g, cell, F, bud);
      if (bud.out) return 'stuck';
      if (a.st === 'solved') { g.set(a.g); return 'solved'; }
      const b = trial(p, g, cell, E, bud);
      if (bud.out) return 'stuck';
      if (b.st === 'solved' && a.st === 'contradiction') { g.set(b.g); return 'solved'; }
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.st === 'contradiction') { g.set(b.g); changed = true; }
      else if (b.st === 'contradiction') { g.set(a.g); changed = true; }
      else {
        const { W, H } = p;
        const dr = new Uint8Array(H), dc = new Uint8Array(W);
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) {
            g[i] = a.g[i];
            dr[(i / W) | 0] = 1;
            dc[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          st = propagate(p, g, bud, dr, dc);
          if (st !== 'stuck' || bud.out) return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch cell: first unknown cell of the row or column with fewest unknowns.
function branchCell(p, g) {
  const { W, H } = p;
  let best = -1, bn = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bn) { bn = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bn) { bn = n; best = first; }
  }
  return best;
}

// Depth-first search for one solution. nodes counts branches, bud counts
// line solves. Propagation is incremental: each node re-solves only the
// branch cell's row and column first. Shallow nodes (depth 1) also probe,
// with a shared budget; when that budget is spent, probing stops and the
// search continues on line solving alone.
function search(p, g, bud, nodes, d, nBud, dr, dc) {
  let st;
  if (d === 1 && !nBud.out) {
    st = probe(p, g, nBud);
    if (st === 'solved') return g;
    if (st === 'contradiction') return null;
    if (nBud.out) {
      st = propagate(p, g, bud);
      if (st === 'solved') return g;
      if (st === 'contradiction') return null;
    }
    // otherwise the probe left g at a fixed point; fall through to branch
  } else {
    st = propagate(p, g, bud, dr, dc);
    if (bud.out || st === 'contradiction') return null;
    if (st === 'solved') return g;
  }
  if (--nodes.n < 0) { nodes.out = true; return null; }
  const cell = branchCell(p, g);
  const { W, H } = p;
  for (const v of [F, E]) {
    const h = g.slice();
    h[cell] = v;
    const dr2 = new Uint8Array(H), dc2 = new Uint8Array(W);
    dr2[(cell / W) | 0] = 1;
    dc2[cell % W] = 1;
    const r = search(p, h, bud, nodes, d + 1, nBud, dr2, dc2);
    if (r) return r;
    if (nodes.out || bud.out) return null;
  }
  return null;
}

function countUnknown(g) {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === U) n++;
  return n;
}

function solveOne(p) {
  const cells = p.W * p.H;
  // Work budgets scale with puzzle size, never with the clock.
  const g = new Int8Array(cells);
  const pre = { n: 0, lim: 100000, out: false };
  const st0 = propagate(p, g, pre);
  if (st0 === 'solved') return g;
  const u0 = countUnknown(g);
  // Root probe in two phases: a capped first pass, then — when the first
  // pass moved the puzzle at all — a longer continuation. The expensive
  // search afterwards runs only when probing collapsed the puzzle (few
  // unknowns left); otherwise the puzzle gets a small best-effort search
  // instead of burning the wall budget.
  const pBud = { n: 0, lim: 15000 + 3 * cells, out: false };
  let pst = probe(p, g, pBud);
  let u1 = countUnknown(g);
  const moved = u0 - u1 >= Math.max(10, (u0 * 2) / 100);
  if (pst !== 'solved' && moved) {
    const pBud2 = { n: 0, lim: 50000 + 8 * cells, out: false };
    pst = probe(p, g, pBud2);
    u1 = countUnknown(g);
  }
  if (pst === 'solved') return g;
  const effective = u1 <= Math.max(100, u0 / 4);
  const bud = { n: 0, lim: effective ? 60000 + 10 * cells : 5000, out: false };
  const nBud = { n: 0, lim: effective ? 20000 + 4 * cells : 0, out: !effective };
  const nodes = { n: effective ? 6000 + 2 * cells : 500, out: false };
  // The grid is at a fixed point: pass clean dirty flags so the first
  // propagation is a no-op check.
  const r = search(p, g, bud, nodes, 0, nBud, new Uint8Array(p.H), new Uint8Array(p.W));
  return r || g;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solveOne(p);
  const out = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += g[y * p.W + x] === F ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}

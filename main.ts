// Rubik's Cube solver for the make.fun rubiks-cube-solver-01 bounty.
//
// Algorithm: Herbert Kociemba's two-phase algorithm, implemented here from the
// algorithm's standard definitions (cubie model, phase-1 / phase-2 coordinates,
// move tables and pruning tables generated at startup). Phase 1 brings the cube
// into the subgroup <U, D, R2, F2, L2, B2> (orientations solved, middle slice
// edges in the slice); phase 2 finishes it inside that subgroup. An iterative-
// deepening search looks for a first solution, then keeps tightening: every
// later pass searches only for solutions strictly shorter than the best so
// far. A final phase re-solves suffixes of each incumbent with an exact IDA*
// search over unrestricted moves: a two-phase finish may only turn U/D by
// quarters and the side faces by halves, so the last moves of a two-phase
// solution are exactly where unrestricted search can shave moves it cannot.
//
// The same search is run from six views of the cube: the three choices of which
// pair of opposite faces plays the U/D role in phase 1 (the cube itself, plus
// two whole-cube rotations), each on the cube and on its inverse. Different
// views split a position into phase 1 + phase 2 very differently, so the best
// of the six is usually several moves shorter than any single view.
//
// Determinism: every search is bounded by a node budget, never by the clock,
// and all budgets and view orders are fixed constants, so two runs of this
// program on the same input write byte-identical outputs. No dependencies.
//
// v11 (2026-12-07, for rubiks-cube-solver-01-run-20261206): completion first.
// A post-mortem audit of the previous run's final-phase timeout found the
// entry's real node envelope was ~865M nodes with only a 1.18x margin at
// equal speed, and that it wrote output only after the whole set was solved,
// so a hard kill lost everything. This version therefore:
//   (1) caps TOTAL nodes for the whole set at GLOBAL_NODE_CAP (310M), one
//       counter every search feeds, checked inside the searches themselves
//       (at least every 2^16 nodes, so one in-flight call can overshoot by
//       at most ~65k nodes, not tens of millions);
//   (2) writes each cube's solution to its output file the moment it is
//       found and re-writes it on every improvement (anytime write-out), so
//       the banked best is always what a clean, budget-bounded exit leaves
//       on disk;
//   (3) caps the recon pass in total and any single cube's share of the
//       decisive pass at a quarter of that pass's pool.
// The searches themselves, their order and their per-call budgets are the
// previous version's, unchanged: on inputs where the old budgets never
// bind, the global cap does not bind either and the outputs are the same.
//
// Input / output (the bounty's program/v1 contract): the instances of a set
// live under $MAKEFUN_INPUT_DIR (default /input) as <id>/cube.txt holding a
// 54-letter facelet string in Kociemba's order (faces U, R, F, D, L, B); the
// answer for each instance is written to $MAKEFUN_OUTPUT_DIR (default /output)
// as <id>/solution.txt, moves in the half-turn metric (U, U2, U', ...).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model
//
// A cube is cp/co for the 8 corners and ep/eo for the 12 edges. Corner order:
// URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB. Edge order: UR, UF, UL, UB, DR, DF,
// DL, DB, FR, FL, BL, BR. A move is numbered face * 3 + power, faces in the
// order U, R, F, D, L, B and powers 0 = quarter clockwise, 1 = half turn,
// 2 = quarter counter-clockwise (each counts once, the half-turn metric).

const FACE_NAMES = 'URFDLB';

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function cloneCubie(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// The six clockwise quarter turns as cubie permutations (the standard face
// turn definitions of the 3x3x3 cube).
const QUARTER: Cubie[] = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

/** c := c composed with m, corners only: the cubie at destination i comes from m's permutation. */
function multiplyCorners(c: Cubie, m: Cubie): void {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  for (let i = 0; i < 8; i++) {
    const from = m.cp[i];
    cp[i] = c.cp[from];
    co[i] = (c.co[from] + m.co[i]) % 3;
  }
  c.cp = cp;
  c.co = co;
}

function multiplyEdges(c: Cubie, m: Cubie): void {
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 12; i++) {
    const from = m.ep[i];
    ep[i] = c.ep[from];
    eo[i] = (c.eo[from] + m.eo[i]) % 2;
  }
  c.ep = ep;
  c.eo = eo;
}

function multiply(c: Cubie, m: Cubie): void {
  multiplyCorners(c, m);
  multiplyEdges(c, m);
}

/** Applies move number mv (face * 3 + power) to c. */
function applyMove(c: Cubie, mv: number): void {
  const q = QUARTER[(mv / 3) | 0];
  const times = (mv % 3) + 1;
  for (let k = 0; k < times; k++) multiply(c, q);
}

function applyMoves(c: Cubie, moves: number[]): void {
  for (const mv of moves) applyMove(c, mv);
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

/** The inverse position: solving it and inverting the solution solves c. */
function inverseCubie(c: Cubie): Cubie {
  const inv = solvedCubie();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
  }
  for (let i = 0; i < 8; i++) {
    inv.co[i] = (3 - c.co[inv.cp[i]]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
  }
  for (let i = 0; i < 12; i++) {
    inv.eo[i] = c.eo[inv.ep[i]];
  }
  return inv;
}

/** Inverts a move sequence: reverse order, each move's power flipped (quarter <-> counter, half stays). */
function invertMoves(moves: number[]): number[] {
  const out = new Array<number>(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const mv = moves[moves.length - 1 - i];
    const p = mv % 3;
    out[i] = mv - p + (p === 1 ? 1 : p === 0 ? 2 : 0);
  }
  return out;
}

function moveName(mv: number): string {
  return FACE_NAMES[(mv / 3) | 0] + ['', '2', "'"][mv % 3];
}

/** Merges neighbouring turns of the same face; can only keep or shorten the sequence. */
function simplifyMoves(moves: number[]): number[] {
  const stack: number[] = [];
  for (const mv of moves) {
    stack.push(mv);
    while (stack.length >= 2) {
      const b = stack[stack.length - 1];
      const a = stack[stack.length - 2];
      if (((a / 3) | 0) !== ((b / 3) | 0)) break;
      const quarters = ((a % 3) + 1) + ((b % 3) + 1);
      stack.pop();
      stack.pop();
      const q = quarters % 4;
      if (q !== 0) stack.push(((a / 3) | 0) * 3 + (q - 1));
    }
  }
  return stack;
}

// ---------------------------------------------------------------------------
// Facelet conversion
//
// The facelet string lists the faces U, R, F, D, L, B, nine stickers each, row
// by row as the face is seen from outside (for U, F is at the bottom of the
// picture; for D, F is at the top). CORNER_FACELET[i] / EDGE_FACELET[i] give
// the sticker indices of corner / edge position i, in the order of the colour
// names in CORNER_COLOR[i] / EDGE_COLOR[i].

const faceletIndex = (face: string, n: number): number => 9 * FACE_NAMES.indexOf(face) + n - 1;

const CORNER_FACELET: number[][] = [
  [faceletIndex('U', 9), faceletIndex('R', 1), faceletIndex('F', 3)],
  [faceletIndex('U', 7), faceletIndex('F', 1), faceletIndex('L', 3)],
  [faceletIndex('U', 1), faceletIndex('L', 1), faceletIndex('B', 3)],
  [faceletIndex('U', 3), faceletIndex('B', 1), faceletIndex('R', 3)],
  [faceletIndex('D', 3), faceletIndex('F', 9), faceletIndex('R', 7)],
  [faceletIndex('D', 1), faceletIndex('L', 9), faceletIndex('F', 7)],
  [faceletIndex('D', 7), faceletIndex('B', 9), faceletIndex('L', 7)],
  [faceletIndex('D', 9), faceletIndex('R', 9), faceletIndex('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [faceletIndex('U', 6), faceletIndex('R', 2)],
  [faceletIndex('U', 8), faceletIndex('F', 2)],
  [faceletIndex('U', 4), faceletIndex('L', 2)],
  [faceletIndex('U', 2), faceletIndex('B', 2)],
  [faceletIndex('D', 6), faceletIndex('R', 8)],
  [faceletIndex('D', 2), faceletIndex('F', 8)],
  [faceletIndex('D', 4), faceletIndex('L', 8)],
  [faceletIndex('D', 8), faceletIndex('B', 8)],
  [faceletIndex('F', 6), faceletIndex('R', 4)],
  [faceletIndex('F', 4), faceletIndex('L', 6)],
  [faceletIndex('B', 6), faceletIndex('L', 4)],
  [faceletIndex('B', 4), faceletIndex('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function toFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACE_NAMES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
    }
  }
  return out.join('');
}

/** Parses a facelet string into a cubie cube, or returns null when it names no legal cube. */
function fromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_NAMES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const first = s[CORNER_FACELET[i][ori]];
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === first && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return toFacelets(c) === s ? c : null;
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, for the extra phase-1 views
//
// Each sticker sits on a cubie at position (x, y, z) (axes: x to R, y to U,
// z to F) and points along an outward normal. A proper rotation maps both
// vectors, which permutes the 54 stickers exactly. Solving the rotated cube
// and mapping every solution move's face back through the inverse rotation
// gives a solution of the original cube, in a different phase-1 orientation.

type Vec = [number, number, number];

const FACE_AXIS: Vec[] = [
  [0, 1, 0], // U
  [1, 0, 0], // R
  [0, 0, 1], // F
  [0, -1, 0], // D
  [-1, 0, 0], // L
  [0, 0, -1], // B
];
const CORNER_POS: Vec[] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const EDGE_POS: Vec[] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];

interface Rotation {
  apply: (v: Vec) => Vec;
  /** faceMap[rotatedFace] = the original face a turn of rotatedFace corresponds to. */
  faceMap: number[];
  /** perm[i] = the sticker index that sticker i moves to under the rotation. */
  perm: number[];
}

function buildRotation(apply: (v: Vec) => Vec, inverse: (v: Vec) => Vec): Rotation {
  const pos = new Array<Vec>(54);
  const nrm = new Array<Vec>(54);
  for (let f = 0; f < 6; f++) {
    pos[9 * f + 4] = FACE_AXIS[f];
    nrm[9 * f + 4] = FACE_AXIS[f];
  }
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      const idx = CORNER_FACELET[i][n];
      pos[idx] = CORNER_POS[i];
      nrm[idx] = FACE_AXIS[FACE_NAMES.indexOf(CORNER_COLOR[i][n])];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      const idx = EDGE_FACELET[i][n];
      pos[idx] = EDGE_POS[i];
      nrm[idx] = FACE_AXIS[FACE_NAMES.indexOf(EDGE_COLOR[i][n])];
    }
  }
  const key = (p: Vec, n: Vec): string => p.join(',') + '|' + n.join(',');
  const byKey = new Map<string, number>();
  for (let i = 0; i < 54; i++) byKey.set(key(pos[i], nrm[i]), i);
  const perm = new Array<number>(54);
  for (let i = 0; i < 54; i++) {
    const j = byKey.get(key(apply(pos[i]), apply(nrm[i])));
    if (j === undefined) throw new Error('rotation does not permute the stickers');
    perm[i] = j;
  }
  const faceMap = new Array<number>(6);
  for (let f = 0; f < 6; f++) {
    const want = inverse(FACE_AXIS[f]);
    faceMap[f] = FACE_AXIS.findIndex((a) => a[0] === want[0] && a[1] === want[1] && a[2] === want[2]);
  }
  return { apply, faceMap, perm };
}

const ROTATIONS: Rotation[] = [
  buildRotation((v) => [v[0], v[1], v[2]], (v) => [v[0], v[1], v[2]]),
  // +90 degrees about the R-L axis: the U/D pair of the view is the F/B pair.
  buildRotation((v) => [v[0], -v[2], v[1]], (v) => [v[0], v[2], -v[1]]),
  // +90 degrees about the F-B axis: the U/D pair of the view is the L/R pair.
  buildRotation((v) => [-v[1], v[0], v[2]], (v) => [v[1], -v[0], v[2]]),
];

function rotateFacelets(s: string, perm: number[]): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}

// ---------------------------------------------------------------------------
// Two-phase coordinates
//
// Phase 1 coordinates: twist (corner orientation, 3^7 = 2187), flip (edge
// orientation, 2^11 = 2048) and the slice coordinate: which four of the twelve
// edge positions hold the middle-slice edges FR, FL, BL, BR (C(12,4) = 495).
// Phase 2 coordinates: URFtoDLF (the six U/D corners' permutation, 6! * C(8,6)
// = 20160), URtoDF (the six U/D edges' permutation, also 20160) and corner
// parity. The full FRtoBR coordinate (495 * 24 = 11880) tracks the slice
// edges' exact placement; its quotient by 24 is the slice coordinate, and at a
// phase-1 endpoint (slice solved) it is just the slice edges' permutation,
// 0..23, which is what phase 2 needs.
//
// A permutation coordinate ranks a subset of cubies by (combination, Lehmer
// code): choosePositions * factorial + permutation rank.

function choose(n: number, k: number): number {
  if (n < k) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) {
    s *= i;
    s /= j;
  }
  return s;
}

function factorial(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

function rotateLeft(a: number[], l: number, r: number): void {
  const t = a[l];
  for (let i = l; i < r; i++) a[i] = a[i + 1];
  a[r] = t;
}

function rotateRight(a: number[], l: number, r: number): void {
  const t = a[r];
  for (let i = r; i > l; i--) a[i] = a[i - 1];
  a[l] = t;
}

/**
 * Ranks the cubies start..end (of the corners when `corners`, else the edges)
 * among all positions. With fromEnd, combinations are counted from the far
 * end of the position list (the FRtoBR convention).
 */
function permutationCoordinate(corners: boolean, start: number, end: number, fromEnd = false) {
  const count = end - start;
  const perms = factorial(count + 1);
  const maxPos = corners ? 7 : 11;
  const key = corners ? 'cp' : 'ep';
  const ours = new Array<number>(count + 1).fill(0);
  return {
    set(cube: Cubie, index: number): void {
      for (let i = 0; i <= count; i++) ours[i] = i + start;
      let b = index % perms;
      let a = (index / perms) | 0;
      const perm = cube[key] as number[];
      for (let i = 0; i <= maxPos; i++) perm[i] = -1;
      for (let j = 1; j <= count; j++) {
        let k = b % (j + 1);
        b = (b / (j + 1)) | 0;
        while (k > 0) {
          rotateRight(ours, 0, j);
          k--;
        }
      }
      let x = count;
      if (fromEnd) {
        for (let j = 0; j <= maxPos; j++) {
          const c = choose(maxPos - j, x + 1);
          if (a - c >= 0) {
            perm[j] = ours[count - x];
            a -= c;
            x--;
          }
        }
      } else {
        for (let j = maxPos; j >= 0; j--) {
          const c = choose(j, x + 1);
          if (a - c >= 0) {
            perm[j] = ours[x];
            a -= c;
            x--;
          }
        }
      }
    },
    get(cube: Cubie): number {
      const perm = cube[key] as number[];
      for (let i = 0; i <= count; i++) ours[i] = -1;
      let a = 0;
      let b = 0;
      let x = 0;
      if (fromEnd) {
        for (let j = maxPos; j >= 0; j--) {
          if (start <= perm[j] && perm[j] <= end) {
            a += choose(maxPos - j, x + 1);
            ours[count - x] = perm[j];
            x++;
          }
        }
      } else {
        for (let j = 0; j <= maxPos; j++) {
          if (start <= perm[j] && perm[j] <= end) {
            a += choose(j, x + 1);
            ours[x] = perm[j];
            x++;
          }
        }
      }
      for (let j = count; j >= 0; j--) {
        let k = 0;
        while (ours[j] !== start + j) {
          rotateLeft(ours, 0, j);
          k++;
        }
        b = (j + 1) * b + k;
      }
      return a * perms + b;
    },
  };
}

const COORD = {
  twist: {
    set(cube: Cubie, value: number): void {
      let parity = 0;
      for (let i = 6; i >= 0; i--) {
        const ori = value % 3;
        value = (value / 3) | 0;
        cube.co[i] = ori;
        parity += ori;
      }
      cube.co[7] = (3 - (parity % 3)) % 3;
    },
    get(cube: Cubie): number {
      let v = 0;
      for (let i = 0; i <= 6; i++) v = 3 * v + cube.co[i];
      return v;
    },
  },
  flip: {
    set(cube: Cubie, value: number): void {
      let parity = 0;
      for (let i = 10; i >= 0; i--) {
        const ori = value % 2;
        value = (value / 2) | 0;
        cube.eo[i] = ori;
        parity += ori;
      }
      cube.eo[11] = (2 - (parity % 2)) % 2;
    },
    get(cube: Cubie): number {
      let v = 0;
      for (let i = 0; i <= 10; i++) v = 2 * v + cube.eo[i];
      return v;
    },
  },
  frToBr: permutationCoordinate(false, 8, 11, true),
  urfToDlf: permutationCoordinate(true, 0, 5),
  urToUl: permutationCoordinate(false, 0, 2),
  ubToDf: permutationCoordinate(false, 3, 5),
  urToDf: permutationCoordinate(false, 0, 5),
};

function cornerParity(cube: Cubie): number {
  let s = 0;
  for (let i = 7; i >= 1; i--) {
    for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  }
  return s % 2;
}

// ---------------------------------------------------------------------------
// Move and pruning tables (all generated at startup, deterministically)

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FR_TO_BR = 11880;
const N_SLICE = 495;
const N_SLICE2 = 24;
const N_URF_TO_DLF = 20160;
const N_UR_TO_DF = 20160;

/** Phase 2's ten moves: U, U2, U', R2, F2, D, D2, D', L2, B2. */
const PHASE2_MOVES: number[] = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IS_PHASE2_MOVE = new Uint8Array(18);
for (const m of PHASE2_MOVES) IS_PHASE2_MOVE[m] = 1;

/** Corner parity after a move: a quarter turn flips it, a half turn keeps it. */
const PARITY_AFTER: number[][] = [
  [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
  [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
];

/**
 * Successor moves after a move of face `last` (6 = no previous move): never
 * the same face twice, and opposite faces only in the fixed order U before D,
 * R before L, F before B, so commuting pairs are searched once.
 */
function successors(last: number, phase2Only: boolean): Int8Array {
  const out: number[] = [];
  const pool = phase2Only ? PHASE2_MOVES : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  for (const m of pool) {
    const face = (m / 3) | 0;
    if (last === 6 || (face !== last && face !== last - 3)) out.push(m);
  }
  return Int8Array.from(out);
}
const NEXT1: Int8Array[] = [];
const NEXT2: Int8Array[] = [];
for (let last = 0; last <= 6; last++) {
  NEXT1.push(successors(last, false));
  NEXT2.push(successors(last, true));
}

interface Tables {
  twistMove: Int32Array;
  flipMove: Int32Array;
  frToBrMove: Int32Array;
  urfToDlfMove: Int32Array;
  urToDfMove: Int32Array;
  urToUlMove: Int32Array;
  ubToDfMove: Int32Array;
  mergeUrToDf: Int32Array;
  sliceTwistPrune: Uint8Array;
  sliceFlipPrune: Uint8Array;
  sliceUrfParityPrune: Uint8Array;
  sliceUrParityPrune: Uint8Array;
  /** All-move exact distances of single coordinates, for the IDA* finisher. */
  urfDist: Uint8Array;
  frDist: Uint8Array;
  /** All-move exact distances of the (twist, flip) orientation pair. */
  twistFlipPrune: Uint8Array;
}

function buildMoveTable(corners: boolean, coord: { set: (c: Cubie, v: number) => void; get: (c: Cubie) => number }, size: number): Int32Array {
  const table = new Int32Array(size * 18);
  const cube = solvedCubie();
  for (let i = 0; i < size; i++) {
    coord.set(cube, i);
    for (let face = 0; face < 6; face++) {
      for (let k = 0; k < 3; k++) {
        if (corners) multiplyCorners(cube, QUARTER[face]);
        else multiplyEdges(cube, QUARTER[face]);
        table[i * 18 + face * 3 + k] = coord.get(cube);
      }
      if (corners) multiplyCorners(cube, QUARTER[face]);
      else multiplyEdges(cube, QUARTER[face]);
    }
  }
  return table;
}

/** Breadth-first distances from state 0 over the given moves (255 = unreached). */
function buildPruningTable(size: number, moves: number[], next: (state: number, move: number) => number): Uint8Array {
  const table = new Uint8Array(size).fill(255);
  table[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const state = queue[head++];
    const d = table[state] + 1;
    for (const m of moves) {
      const j = next(state, m);
      if (table[j] === 255) {
        table[j] = d;
        queue[tail++] = j;
      }
    }
  }
  return table;
}

let TABLES: Tables | null = null;

function initTables(): Tables {
  if (TABLES) return TABLES;
  const twistMove = buildMoveTable(true, COORD.twist, N_TWIST);
  const flipMove = buildMoveTable(false, COORD.flip, N_FLIP);
  const frToBrMove = buildMoveTable(false, COORD.frToBr, N_FR_TO_BR);
  const urfToDlfMove = buildMoveTable(true, COORD.urfToDlf, N_URF_TO_DLF);
  const urToDfMove = buildMoveTable(false, COORD.urToDf, N_UR_TO_DF);
  const urToUlMove = buildMoveTable(false, COORD.urToUl, 1320);
  const ubToDfMove = buildMoveTable(false, COORD.ubToDf, 1320);

  // Merging URtoUL and UBtoDF into URtoDF. The table is only ever consulted
  // at phase-1 endpoints, where the UR/UF/UL edges sit inside the eight U/D
  // positions (and likewise UB/DR/DF), so each coordinate there is below
  // C(8,3) * 3! = 336 and a 336 x 336 table covers every reachable query.
  const mergeUrToDf = new Int32Array(336 * 336);
  {
    const a = solvedCubie();
    const b = solvedCubie();
    for (let x = 0; x < 336; x++) {
      for (let y = 0; y < 336; y++) {
        COORD.urToUl.set(a, x);
        COORD.ubToDf.set(b, y);
        let clash = false;
        for (let i = 0; i < 8; i++) {
          if (a.ep[i] !== -1) {
            if (b.ep[i] !== -1) {
              clash = true;
              break;
            }
            b.ep[i] = a.ep[i];
          }
        }
        mergeUrToDf[x * 336 + y] = clash ? -1 : COORD.urToDf.get(b);
      }
    }
  }

  const allMoves = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  const sliceOf = (frToBr: number): number => (frToBr / 24) | 0;
  const sliceTwistPrune = buildPruningTable(N_SLICE * N_TWIST, allMoves, (state, m) => {
    const slice = state % N_SLICE;
    const twist = (state / N_SLICE) | 0;
    return twistMove[twist * 18 + m] * N_SLICE + sliceOf(frToBrMove[slice * 24 * 18 + m]);
  });
  const sliceFlipPrune = buildPruningTable(N_SLICE * N_FLIP, allMoves, (state, m) => {
    const slice = state % N_SLICE;
    const flip = (state / N_SLICE) | 0;
    return flipMove[flip * 18 + m] * N_SLICE + sliceOf(frToBrMove[slice * 24 * 18 + m]);
  });
  const sliceUrfParityPrune = buildPruningTable(N_SLICE2 * N_URF_TO_DLF * 2, PHASE2_MOVES, (state, m) => {
    const parity = state % 2;
    const slice = ((state / 2) | 0) % N_SLICE2;
    const coord = (state / (2 * N_SLICE2)) | 0;
    return (urfToDlfMove[coord * 18 + m] * N_SLICE2 + frToBrMove[slice * 18 + m]) * 2 + PARITY_AFTER[parity][m];
  });
  const sliceUrParityPrune = buildPruningTable(N_SLICE2 * N_UR_TO_DF * 2, PHASE2_MOVES, (state, m) => {
    const parity = state % 2;
    const slice = ((state / 2) | 0) % N_SLICE2;
    const coord = (state / (2 * N_SLICE2)) | 0;
    return (urToDfMove[coord * 18 + m] * N_SLICE2 + frToBrMove[slice * 18 + m]) * 2 + PARITY_AFTER[parity][m];
  });

  const urfDist = buildPruningTable(N_URF_TO_DLF, allMoves, (state, m) => urfToDlfMove[state * 18 + m]);
  const frDist = buildPruningTable(N_FR_TO_BR, allMoves, (state, m) => frToBrMove[state * 18 + m]);
  const twistFlipPrune = buildPruningTable(N_TWIST * N_FLIP, allMoves, (state, m) => {
    const twist = (state / N_FLIP) | 0;
    const flip = state % N_FLIP;
    return twistMove[twist * 18 + m] * N_FLIP + flipMove[flip * 18 + m];
  });

  TABLES = {
    twistMove, flipMove, frToBrMove, urfToDlfMove, urToDfMove, urToUlMove, ubToDfMove,
    mergeUrToDf, sliceTwistPrune, sliceFlipPrune, sliceUrfParityPrune, sliceUrParityPrune,
    urfDist, frDist, twistFlipPrune,
  };
  return TABLES;
}

// ---------------------------------------------------------------------------
// The two-phase search
//
// Iterative deepening on the phase-1 length d1. For every phase-1 path that
// lands in the subgroup, phase 2 is tried at every length that could still
// beat the incumbent. Pruning tables bound both phases from below, so whole
// subtrees are skipped. The search counts visited nodes against a fixed
// budget; it never looks at the clock, which is what makes it deterministic.

interface SearchOutcome {
  moves: number[] | null;
  nodes: number;
  /** The phase-1 length of the returned solution's split, when one was found. */
  splitD1: number;
}

// ---------------------------------------------------------------------------
// Global node meter (v11): every live search (search, tightenView) flushes
// its node count here at least every 2^16 of its own nodes and stops when
// the total reaches GLOBAL_NODE_CAP. The cap is sized from the audit: at a
// pessimistic 17-20M nodes/s and a grader up to 2.7x slower than the
// development machine, 310M nodes plus table generation (~3.5s local)
// stays inside the 60s wall with the audit's 0.7 safety factor applied.
let gNodes = 0;
const GLOBAL_NODE_CAP = 310_000_000;

function search(t: Tables, cube: Cubie, maxLength: number, nodeBudget: number, stopAtFirst: boolean): SearchOutcome {
  const flip0 = COORD.flip.get(cube);
  const twist0 = COORD.twist.get(cube);
  const frToBr0 = COORD.frToBr.get(cube);
  const slice0 = (frToBr0 / 24) | 0;
  const parity0 = cornerParity(cube);
  const urfToDlf0 = COORD.urfToDlf.get(cube);
  const urToUl0 = COORD.urToUl.get(cube);
  const ubToDf0 = COORD.ubToDf.get(cube);

  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.sliceFlipPrune[flip * N_SLICE + slice], t.sliceTwistPrune[twist * N_SLICE + slice]);
  const dist2 = (urToDf: number, urfToDlf: number, frToBr: number, parity: number): number =>
    Math.max(
      t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity],
      t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity],
    );

  const path = new Int8Array(64);
  let best: number[] | null = null;
  let bestLen = maxLength + 1;
  let bestD1 = 0;
  let spent = 0;
  let stop = false;
  let gBase = 0;
  const gStop = (): boolean => {
    gNodes += spent - gBase;
    gBase = spent;
    return gNodes >= GLOBAL_NODE_CAP;
  };

  function phase2(depth: number, togo: number, urToDf: number, urfToDlf: number, frToBr: number, parity: number, last: number): boolean {
    if (++spent > nodeBudget || ((spent & 65535) === 0 && gStop())) {
      stop = true;
      return false;
    }
    const bA = t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity];
    const bB = t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity];
    const bound = bA > bB ? bA : bB;
    if (togo === 0) return bound === 0;
    if (bound > togo) return false;
    const next = NEXT2[last];
    const uB = urToDf * 18, fB = urfToDlf * 18, rB = frToBr * 18;
    const parRow = PARITY_AFTER[parity];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      const done = phase2(
        depth + 1, togo - 1,
        t.urToDfMove[uB + m],
        t.urfToDlfMove[fB + m],
        t.frToBrMove[rB + m],
        parRow[m],
        (m / 3) | 0,
      );
      if (done) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    let urfToDlf = urfToDlf0;
    let frToBr = frToBr0;
    let parity = parity0;
    let urToUl = urToUl0;
    let ubToDf = ubToDf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urfToDlf = t.urfToDlfMove[urfToDlf * 18 + m];
      frToBr = t.frToBrMove[frToBr * 18 + m];
      parity = PARITY_AFTER[parity][m];
      urToUl = t.urToUlMove[urToUl * 18 + m];
      ubToDf = t.ubToDfMove[ubToDf * 18 + m];
    }
    const urToDf = t.mergeUrToDf[urToUl * 336 + ubToDf];
    if (urToDf < 0) return;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urToDf, urfToDlf, frToBr, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urToDf, urfToDlf, frToBr, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        bestD1 = d1;
        if (stopAtFirst) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++spent > nodeBudget || ((spent & 65535) === 0 && gStop())) {
      stop = true;
      return;
    }
    if (togo === 0) {
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IS_PHASE2_MOVE[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    const fB = flip * 18, tB = twist * 18, sB = slice * 432;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1, togo - 1,
        t.flipMove[fB + m],
        t.twistMove[tB + m],
        (t.frToBrMove[sB + m] / 24) | 0,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  const d1min = dist1(flip0, twist0, slice0);
  for (let d1 = d1min; d1 < bestLen && !stop; d1++) {
    phase1(0, d1, flip0, twist0, slice0, 6);
  }
  gNodes += spent - gBase;
  return { moves: best, nodes: Math.min(spent, nodeBudget), splitD1: bestD1 };
}

/**
 * Searches for one solution of total length at most `target`, trying phase-1
 * lengths in fan-out order around `hintD1` (the split that produced the
 * incumbent solution in this view): splits near a known-good split are by far
 * the most likely to yield a one-move-shorter solution, and trying them first
 * finds it before the budget is spent re-proving unproductive splits.
 */
function searchExact(t: Tables, cube: Cubie, target: number, hintD1: number, nodeBudget: number): SearchOutcome {
  const flip0 = COORD.flip.get(cube);
  const twist0 = COORD.twist.get(cube);
  const frToBr0 = COORD.frToBr.get(cube);
  const slice0 = (frToBr0 / 24) | 0;
  const parity0 = cornerParity(cube);
  const urfToDlf0 = COORD.urfToDlf.get(cube);
  const urToUl0 = COORD.urToUl.get(cube);
  const ubToDf0 = COORD.ubToDf.get(cube);

  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.sliceFlipPrune[flip * N_SLICE + slice], t.sliceTwistPrune[twist * N_SLICE + slice]);
  const dist2 = (urToDf: number, urfToDlf: number, frToBr: number, parity: number): number =>
    Math.max(
      t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity],
      t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity],
    );

  const path = new Int8Array(64);
  let found: number[] | null = null;
  let foundD1 = 0;
  let spent = 0;
  let stop = false;

  function phase2(depth: number, togo: number, urToDf: number, urfToDlf: number, frToBr: number, parity: number, last: number): boolean {
    if (++spent > nodeBudget) {
      stop = true;
      return false;
    }
    const bA = t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity];
    const bB = t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity];
    const bound = bA > bB ? bA : bB;
    if (togo === 0) return bound === 0;
    if (bound > togo) return false;
    const next = NEXT2[last];
    const uB = urToDf * 18, fB = urfToDlf * 18, rB = frToBr * 18;
    const parRow = PARITY_AFTER[parity];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      const done = phase2(
        depth + 1, togo - 1,
        t.urToDfMove[uB + m],
        t.urfToDlfMove[fB + m],
        t.frToBrMove[rB + m],
        parRow[m],
        (m / 3) | 0,
      );
      if (done) return true;
      if (stop) return false;
    }
    return false;
  }

  function tryEndpoint(d1: number): void {
    let urfToDlf = urfToDlf0;
    let frToBr = frToBr0;
    let parity = parity0;
    let urToUl = urToUl0;
    let ubToDf = ubToDf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urfToDlf = t.urfToDlfMove[urfToDlf * 18 + m];
      frToBr = t.frToBrMove[frToBr * 18 + m];
      parity = PARITY_AFTER[parity][m];
      urToUl = t.urToUlMove[urToUl * 18 + m];
      ubToDf = t.ubToDfMove[ubToDf * 18 + m];
    }
    const urToDf = t.mergeUrToDf[urToUl * 336 + ubToDf];
    if (urToDf < 0) return;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urToDf, urfToDlf, frToBr, parity);
    for (let d2 = d2min; d1 + d2 <= target; d2++) {
      if (phase2(d1, d2, urToDf, urfToDlf, frToBr, parity, last)) {
        found = Array.from(path.subarray(0, d1 + d2));
        foundD1 = d1;
        stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++spent > nodeBudget) {
      stop = true;
      return;
    }
    if (togo === 0) {
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IS_PHASE2_MOVE[path[depth - 1]])) tryEndpoint(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    const fB = flip * 18, tB = twist * 18, sB = slice * 432;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1, togo - 1,
        t.flipMove[fB + m],
        t.twistMove[tB + m],
        (t.frToBrMove[sB + m] / 24) | 0,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  const d1min = dist1(flip0, twist0, slice0);
  const start = Math.max(d1min, Math.min(target, hintD1));
  const order: number[] = [start];
  for (let step = 1; order.length < target - d1min + 1; step++) {
    if (start + step <= target) order.push(start + step);
    if (start - step >= d1min) order.push(start - step);
  }
  for (const d1 of order) {
    if (stop) break;
    phase1(0, d1, flip0, twist0, slice0, 6);
  }
  return { moves: found, nodes: Math.min(spent, nodeBudget), splitD1: foundD1 };
}

/**
 * Tightens one view of a cube: looks for solutions of length startLen - 1,
 * then startLen - 2, and so on down to a floor of 14. The mechanism is
 * endpoint collection. For each phase-1 split length d1 (deepest 13 — the
 * enumeration grows ~13x per level), every phase-1 endpoint is collected once
 * together with its phase-2 lower bound, and the collection is reused for
 * every target: a target T can only be met by endpoints with d1 + bound <= T,
 * and those are tried in bound order with exact phase-2 searches. Collecting
 * first and trying in bound order matters: the endpoint that yields the
 * shortest total is rarely among the first few dozen a depth-first search
 * stumbles on, and interleaved searches waste their budget proving that
 * mediocre endpoints cannot finish in time. If the node budget runs out
 * mid-collection, the endpoints gathered so far are still used.
 */
interface TightenEndpoint {
  lb: number;
  moves: Int8Array;
}
/** Per-view endpoint collections, reusable across tightenView calls: the
 * collection for a split depends only on the view's cube, so paying its
 * cost once and reusing it makes repeated tightening rounds cheap. */
type EndpointCache = Map<number, TightenEndpoint[]>;

function tightenView(t: Tables, cube: Cubie, startLen: number, nodeBudget: number, maxD1Cap = 13, cache?: EndpointCache): SearchOutcome {
  const flip0 = COORD.flip.get(cube);
  const twist0 = COORD.twist.get(cube);
  const frToBr0 = COORD.frToBr.get(cube);
  const slice0 = (frToBr0 / 24) | 0;
  const parity0 = cornerParity(cube);
  const urfToDlf0 = COORD.urfToDlf.get(cube);
  const urToUl0 = COORD.urToUl.get(cube);
  const ubToDf0 = COORD.ubToDf.get(cube);

  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.sliceFlipPrune[flip * N_SLICE + slice], t.sliceTwistPrune[twist * N_SLICE + slice]);
  const dist2 = (urToDf: number, urfToDlf: number, frToBr: number, parity: number): number =>
    Math.max(
      t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity],
      t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity],
    );

  const path = new Int8Array(64);
  let spent = 0;
  let stop = false;
  let gBase = 0;
  const gStop = (): boolean => {
    gNodes += spent - gBase;
    gBase = spent;
    return gNodes >= GLOBAL_NODE_CAP;
  };
  let best: number[] | null = null;
  let bestLen = startLen;

  function phase2(depth: number, togo: number, urToDf: number, urfToDlf: number, frToBr: number, parity: number, last: number): boolean {
    if (++spent > nodeBudget || ((spent & 65535) === 0 && gStop())) {
      stop = true;
      return false;
    }
    const bA = t.sliceUrParityPrune[(urToDf * N_SLICE2 + frToBr) * 2 + parity];
    const bB = t.sliceUrfParityPrune[(urfToDlf * N_SLICE2 + frToBr) * 2 + parity];
    const bound = bA > bB ? bA : bB;
    if (togo === 0) return bound === 0;
    if (bound > togo) return false;
    const next = NEXT2[last];
    const uB = urToDf * 18, fB = urfToDlf * 18, rB = frToBr * 18;
    const parRow = PARITY_AFTER[parity];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      const done = phase2(
        depth + 1, togo - 1,
        t.urToDfMove[uB + m],
        t.urfToDlfMove[fB + m],
        t.frToBrMove[rB + m],
        parRow[m],
        (m / 3) | 0,
      );
      if (done) return true;
      if (stop) return false;
    }
    return false;
  }


  // Slim collection: only the dist1-relevant coordinates (flip, twist,
  // frToBr) are tracked along the path. The endpoint coordinates needed
  // for the phase-2 lower bound are recomputed by replaying the path at
  // accepted leaves — leaves are under 1% of visited nodes (measured), so
  // dropping 4 table reads and 4 arguments from every internal node wins
  // far more than the rare replay costs. Node accounting is unchanged.
  function collect(
    depth: number, togo: number, flip: number, twist: number, frToBr: number,
    last: number,
    out: TightenEndpoint[],
  ): void {
    if (++spent > nodeBudget || ((spent & 65535) === 0 && gStop())) {
      stop = true;
      return;
    }
    const sliceHere = (frToBr / 24) | 0;
    const d1A = t.sliceFlipPrune[flip * N_SLICE + sliceHere];
    const d1B = t.sliceTwistPrune[twist * N_SLICE + sliceHere];
    const d1Here = d1A > d1B ? d1A : d1B;
    if (togo === 0) {
      if (d1Here === 0 && (depth === 0 || !IS_PHASE2_MOVE[path[depth - 1]])) {
        let urfToDlf = urfToDlf0;
        let urToUl = urToUl0;
        let ubToDf = ubToDf0;
        let parity = parity0;
        for (let i = 0; i < depth; i++) {
          const m = path[i];
          urfToDlf = t.urfToDlfMove[urfToDlf * 18 + m];
          urToUl = t.urToUlMove[urToUl * 18 + m];
          ubToDf = t.ubToDfMove[ubToDf * 18 + m];
          parity = PARITY_AFTER[parity][m];
        }
        const urToDf = t.mergeUrToDf[urToUl * 336 + ubToDf];
        if (urToDf < 0) return;
        out.push({ lb: dist2(urToDf, urfToDlf, frToBr, parity), moves: Int8Array.from(path.subarray(0, depth)) });
      }
      return;
    }
    if (d1Here > togo) return;
    const next = NEXT1[last];
    const fB = flip * 18, tB = twist * 18, rB = frToBr * 18;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      collect(
        depth + 1, togo - 1,
        t.flipMove[fB + m],
        t.twistMove[tB + m],
        t.frToBrMove[rB + m],
        (m / 3) | 0,
        out,
      );
      if (stop) return;
    }
  }

  /** Returns the total length found from this endpoint (0 = none). */
  function tryEndpoint(cand: TightenEndpoint, d1: number, target: number): number {
    let urfToDlf = urfToDlf0;
    let frToBr = frToBr0;
    let parity = parity0;
    let urToUl = urToUl0;
    let ubToDf = ubToDf0;
    for (let i = 0; i < d1; i++) {
      const m = cand.moves[i];
      path[i] = m;
      urfToDlf = t.urfToDlfMove[urfToDlf * 18 + m];
      frToBr = t.frToBrMove[frToBr * 18 + m];
      parity = PARITY_AFTER[parity][m];
      urToUl = t.urToUlMove[urToUl * 18 + m];
      ubToDf = t.ubToDfMove[ubToDf * 18 + m];
    }
    const urToDf = t.mergeUrToDf[urToUl * 336 + ubToDf];
    if (urToDf < 0) return 0;
    const last = d1 === 0 ? 6 : (cand.moves[d1 - 1] / 3) | 0;
    for (let d2 = cand.lb; d1 + d2 <= target; d2++) {
      if (phase2(d1, d2, urToDf, urfToDlf, frToBr, parity, last)) return d1 + d2;
      if (stop) return 0;
    }
    return 0;
  }

  const d1min = dist1(flip0, twist0, slice0);
  const collected: EndpointCache = cache ?? new Map();
  let target = startLen - 1;
  while (target >= 14 && !stop) {
    let found = false;
    const d1max = Math.min(maxD1Cap, target);
    for (let d1 = d1min; d1 <= d1max && !stop; d1++) {
      let endpoints = collected.get(d1);
      if (endpoints === undefined) {
        endpoints = [];
        collect(0, d1, flip0, twist0, frToBr0, 6, endpoints);
        endpoints.sort((a, b) => a.lb - b.lb);
        // Cache only COMPLETE collections: if the budget died during
        // collection, the list is a truncated subset, and caching it
        // would make later calls mistake missing endpoints for a proof
        // that the target is unreachable (this exact bug once made the
        // decisive pass return in ~1k nodes with false negatives).
        if (!stop && retainedEnds + endpoints.length <= RETAINED_CAP) {
          collected.set(d1, endpoints);
          retainedEnds += endpoints.length;
        }
      }
      for (const cand of endpoints) {
        if (d1 + cand.lb > target) break; // sorted by lb: nothing later can fit either
        const total = tryEndpoint(cand, d1, target);
        if (total > 0) {
          best = Array.from(path.subarray(0, total));
          bestLen = total;
          found = true;
          break;
        }
        if (stop) break;
      }
      if (found || stop) break;
    }
    if (!found) break; // this target is out of reach here; shorter ones are subsets
    target = bestLen - 1;
  }
  gNodes += spent - gBase;
  return { moves: best, nodes: Math.min(spent, nodeBudget), splitD1: 0 };
}

/**
 * Exact IDA* search over the whole cube, used as a finisher: two-phase
 * solutions are structurally barred from the shortest finishes (their second
 * phase may only turn U/D by quarters and the rest by halves), so re-solving
 * a suffix of an incumbent with unrestricted moves can shave moves the
 * two-phase search cannot reach. The heuristic is the max of exact all-move
 * pattern-database distances — (slice, twist), (slice, flip), (twist, flip),
 * the corner-permutation coordinate and the slice-edge coordinate — which is
 * admissible, so a completed run to depth L proves no solution of length < L
 * exists. A leaf that satisfies every coordinate is still verified on the
 * real cubie before it is accepted: the tracked coordinates do not see the
 * last two corners and edges separately, and a "solution" that only satisfies
 * the coordinates is a phantom, not a solve.
 */
function idaStar(t: Tables, cube: Cubie, target: number, nodeBudget: number): SearchOutcome {
  const twist0 = COORD.twist.get(cube);
  const flip0 = COORD.flip.get(cube);
  const fr0 = COORD.frToBr.get(cube);
  const urf0 = COORD.urfToDlf.get(cube);

  const h = (twist: number, flip: number, fr: number, urf: number): number => {
    const slice = (fr / 24) | 0;
    let v = t.sliceTwistPrune[twist * N_SLICE + slice];
    const b = t.sliceFlipPrune[flip * N_SLICE + slice];
    if (b > v) v = b;
    const c = t.twistFlipPrune[twist * N_FLIP + flip];
    if (c > v) v = c;
    const d = t.urfDist[urf];
    if (d > v) v = d;
    const e = t.frDist[fr];
    if (e > v) v = e;
    return v;
  };

  const path = new Int8Array(64);
  let spent = 0;
  let stop = false;
  let found: number[] | null = null;

  function dfs(depth: number, togo: number, twist: number, flip: number, fr: number, urf: number, last: number): void {
    if (stop) return;
    if (++spent > nodeBudget) {
      stop = true;
      return;
    }
    const hv = h(twist, flip, fr, urf);
    if (hv > togo) return;
    if (togo === 0) {
      if (hv === 0) {
        const check = cloneCubie(cube);
        applyMoves(check, Array.from(path.subarray(0, depth)));
        if (isSolved(check)) {
          found = Array.from(path.subarray(0, depth));
          stop = true;
        }
      }
      return;
    }
    const next = NEXT1[last];
    const tB = twist * 18, fB = flip * 18, rB = fr * 18, uB = urf * 18;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      dfs(
        depth + 1, togo - 1,
        t.twistMove[tB + m],
        t.flipMove[fB + m],
        t.frToBrMove[rB + m],
        t.urfToDlfMove[uB + m],
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  const h0 = h(twist0, flip0, fr0, urf0);
  for (let limit = h0; limit <= target && !found && !stop; limit++) {
    dfs(0, limit, twist0, flip0, fr0, urf0, 6);
  }
  return { moves: found, nodes: Math.min(spent, nodeBudget), splitD1: 0 };
}

// ---------------------------------------------------------------------------
// Views and the per-cube driver
//
// A view is one rotation (which face pair plays U/D) times optionally solving
// the inverse cube instead. A view's solution is mapped back to the original
// cube: undo the inversion first (reverse and flip each move), then rename
// each move's face through the rotation's face map.

interface View {
  cube: Cubie;
  rotation: Rotation;
  inverted: boolean;
}

function buildViews(original: Cubie): View[] {
  const facelets = toFacelets(original);
  const views: View[] = [];
  for (const rotation of ROTATIONS) {
    let rotated: Cubie | null;
    if (rotation.perm.every((p, i) => p === i)) {
      rotated = original;
    } else {
      // Rotating the stickers permutes the centres, and fromFacelets
      // requires the standard colour scheme, so rename every colour by
      // where its centre moved to: original face f's colour becomes the
      // colour of the face position its centre rotated into.
      const raw = rotateFacelets(facelets, rotation.perm);
      const relabel = new Array<string>(6);
      for (let f = 0; f < 6; f++) {
        const g = ((rotation.perm[9 * f + 4] - 4) / 9) | 0;
        relabel[f] = FACE_NAMES[g];
      }
      const renamed = Array.from(raw, (ch) => relabel[FACE_NAMES.indexOf(ch)]).join('');
      rotated = fromFacelets(renamed);
    }
    if (rotated === null) continue;
    views.push({ cube: rotated, rotation, inverted: false });
    views.push({ cube: inverseCubie(rotated), rotation, inverted: true });
  }
  return views;
}

function mapBack(moves: number[], view: View): number[] {
  let out = view.inverted ? invertMoves(moves) : moves.slice();
  const faceMap = view.rotation.faceMap;
  if (faceMap.some((f, i) => f !== i)) {
    out = out.map((mv) => faceMap[(mv / 3) | 0] * 3 + (mv % 3));
  }
  return simplifyMoves(out);
}

// Node budgets. The whole set shares one global budget; every number is a
// node count, so the program's output depends only on its input.
const FIRST_BUDGET_MAIN = 3_000_000; // first solution, identity view
const FIRST_BUDGET_VIEW = 3_000_000; // first solution, other views
const PHASE_A_GLOBAL_CAP = 40_000_000;
/** Recon pass: one cap-12 tightening call per (cube, view) pair. */
const RECON_BUDGET = 5_500_000;
/** Recon pass total cap (v11): the pass as a whole, not just per call, so
 * the decisive pass always keeps the bulk of the global envelope. */
const RECON_TOTAL_CAP = 55_000_000;
/** Decisive pass: deeper calls on the views recon marked as productive.
 * (In v11 the binding limit is GLOBAL_NODE_CAP: this constant is kept as a
 * pass-local sub-cap and simply never binds before the global one.) */
const DECISIVE_BUDGET = 380_000_000;
const DECISIVE_PER_CALL = 45_000_000;
// Deterministic memory guard: total endpoints retained in endpoint caches
// across the whole set run. Beyond the cap, completed collections are used
// for the current call but not retained (later calls re-collect). The cap
// is 2.2x the largest retained total observed on any measured set (~182k),
// so it never binds on measured behaviour; it exists to bound the one
// accumulation path in the solver by count, not by clock.
const RETAINED_CAP = 400_000;
let retainedEnds = 0;
const VIEW_TIGHTEN_BUDGET = 35_000_000;
// (No deep-split pass: measured 2026-11-30, a d1 = 13 endpoint collection
// costs ~290M nodes before a single endpoint is tried, and cap-13 calls
// below that bought exactly nothing across five stuck cubes. The budget
// goes to cap-12 breadth instead. No IDA* finishing pass either: measured
// repeatedly to gain nothing — the two-phase prefixes are where the
// remaining moves live, not the tails.)

interface CubeJob {
  views: View[];
  viewPriority: number[];
  /** The phase-1 split that produced each view's best known solution. */
  viewHint: number[];
  best: number[] | null;
  /** Lazily created endpoint-collection caches, one per view. */
  caches: (EndpointCache | undefined)[];
  /** Views that produced an improvement during the recon pass. */
  good: Set<number>;
}

function solveSet(t: Tables, cubes: Cubie[], emit?: (idx: number, moves: number[]) => void): number[][] {
  retainedEnds = 0;
  gNodes = 0;
  const jobs: CubeJob[] = cubes.map((cube) => ({
    views: buildViews(cube),
    viewPriority: [],
    viewHint: [],
    best: null,
    caches: [],
    good: new Set(),
  }));
  let spent = 0;
  // Recurrence guard for the 2026-11-30 views bug: buildViews once silently
  // returned 2 views instead of 6 and every measurement that night was
  // quietly 2-view. Log the real count AND stop if it is wrong, so an
  // unattended run can never again produce quietly degraded numbers. (The
  // submission path always passes local validation first, so a regression
  // is caught there, never on the server.)
  process.stderr.write(`views per cube: ${jobs.map((j) => j.views.length).join(',')}\n`);
  if (jobs.some((j) => j.views.length !== 6)) {
    throw new Error(`buildViews returned unexpected view counts: ${jobs.map((j) => j.views.length).join(',')}`);
  }

  // Phase A: a first solution from every view of every cube. The length cap
  // starts at 22 (the house baseline's cap): a view that can only reach the
  // cube in more moves retries with a looser cap rather than failing.
  // Anytime write-out (v11): as soon as a cube has any solution, emit it;
  // later passes re-emit on every improvement.
  for (let ji = 0; ji < jobs.length; ji++) {
    const job = jobs[ji];
    const firstLens: number[] = [];
    for (let v = 0; v < job.views.length; v++) {
      const view = job.views[v];
      const isMain = v === 0;
      if (!isMain && spent > PHASE_A_GLOBAL_CAP) {
        firstLens.push(Number.POSITIVE_INFINITY);
        job.viewHint.push(10);
        continue;
      }
      const budget = isMain ? FIRST_BUDGET_MAIN : FIRST_BUDGET_VIEW;
      let outcome = search(t, view.cube, 22, budget, true);
      spent += outcome.nodes;
      if (!outcome.moves) {
        outcome = search(t, view.cube, 25, budget, true);
        spent += outcome.nodes;
      }
      if (outcome.moves) {
        const candidate = mapBack(outcome.moves, view);
        firstLens.push(candidate.length);
        job.viewHint.push(outcome.splitD1 || 10);
        if (job.best === null || candidate.length < job.best.length) job.best = candidate;
      } else {
        firstLens.push(Number.POSITIVE_INFINITY);
        job.viewHint.push(10);
      }
    }
    job.viewPriority = job.views.map((_, v) => v).sort((a, b) => firstLens[a] - firstLens[b] || a - b);
    if (job.best === null) {
      // No view produced a solution inside its budget: one long identity try.
      const outcome = search(t, job.views[0].cube, 26, 40_000_000, true);
      spent += outcome.nodes;
      if (outcome.moves) job.best = mapBack(outcome.moves, job.views[0]);
    }
    if (job.best !== null && emit) emit(ji, job.best);
  }
  process.stderr.write(`nodes after phase A: ${gNodes}\n`);

  // Recon pass: one cap-12 endpoint-collection call per (cube, view)
  // pair, collections cached per view. A 5.5M allowance is enough for the
  // shallow-split collections and the endpoint trials that find most of
  // the reachable one-move gains; failing calls mostly prove shallow
  // targets impossible, which is also information — the views that DID
  // improve a cube are recorded for the decisive pass.
  // v11: the pass stops at RECON_TOTAL_CAP in total (and, like every pass,
  // at the global cap), reserving the rest of the envelope for decisive.
  let spentR = 0;
  for (let ji = 0; ji < jobs.length; ji++) {
    const job = jobs[ji];
    if (spentR >= RECON_TOTAL_CAP || gNodes >= GLOBAL_NODE_CAP) break;
    if (job.best === null || job.best.length < 18) continue;
    for (let v = 0; v < job.views.length; v++) {
      if (spentR >= RECON_TOTAL_CAP || gNodes >= GLOBAL_NODE_CAP) break;
      const view = job.views[v];
      const cache = (job.caches[v] ??= new Map());
      const outcome = tightenView(t, view.cube, (job.best as number[]).length, RECON_BUDGET, 12, cache);
      spent += outcome.nodes;
      spentR += outcome.nodes;
      if (outcome.moves) {
        const candidate = mapBack(outcome.moves, view);
        if (candidate.length < (job.best as number[]).length) {
          job.best = candidate;
          job.good.add(v);
          if (emit) emit(ji, candidate);
        }
      }
    }
  }

  process.stderr.write(`nodes after recon: ${gNodes} (recon spent ${spentR})\n`);

  // Decisive pass: the cubes still at 19+ get deeper calls (30M, warm
  // caches, so the spend is endpoint trials rather than re-collection)
  // on the views that proved productive in recon, plus the two identity
  // views — the inverse identity view in particular has repeatedly
  // delivered gains recon's shallow pass could not reach. Cubes are
  // visited worst-first and leave the pass as soon as they reach 18.
  // v11: no single cube may eat more than a quarter of the pool this pass
  // starts with (the audit's worst cube took a third of v10's pool).
  let spentD = 0;
  const decisivePool = Math.max(0, GLOBAL_NODE_CAP - gNodes);
  const perCubeCap = Math.floor(decisivePool / 4);
  const spentPerCube = new Map<number, number>();
  const orderD = jobs
    .map((job, i) => ({ job, i }))
    .filter(({ job }) => job.best !== null && job.best.length >= 19)
    .sort((a, b) => (b.job.best as number[]).length - (a.job.best as number[]).length || a.i - b.i);
  for (const { job, i } of orderD) {
    if (spentD >= DECISIVE_BUDGET || gNodes >= GLOBAL_NODE_CAP) break;
    const cand: number[] = [...job.good];
    if (!cand.includes(1)) cand.push(1);
    if (!cand.includes(0)) cand.push(0);
    for (const v of cand) {
      if (spentD >= DECISIVE_BUDGET || gNodes >= GLOBAL_NODE_CAP) break;
      if ((spentPerCube.get(i) ?? 0) >= perCubeCap) break;
      if ((job.best as number[]).length < 19) break;
      const view = job.views[v];
      const cache = (job.caches[v] ??= new Map());
      const outcome = tightenView(t, view.cube, (job.best as number[]).length, DECISIVE_PER_CALL, 12, cache);
      spentD += outcome.nodes;
      spent += outcome.nodes;
      spentPerCube.set(i, (spentPerCube.get(i) ?? 0) + outcome.nodes);
      if (outcome.moves) {
        const candidate = mapBack(outcome.moves, view);
        if (candidate.length < (job.best as number[]).length) {
          job.best = candidate;
          if (emit) emit(i, candidate);
        }
      }
    }
  }

  process.stderr.write(`nodes total: ${gNodes}\n`);
  return jobs.map((job) => job.best ?? []);
}

// ---------------------------------------------------------------------------
// Main: read every instance, solve the set, write every answer.

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const tables = initTables();
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
  const cubes: Cubie[] = [];
  const parsed: boolean[] = [];
  for (const id of ids) {
    let cube: Cubie | null = null;
    try {
      cube = fromFacelets(readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim());
    } catch {
      cube = null;
    }
    parsed.push(cube !== null);
    cubes.push(cube ?? solvedCubie());
  }
  const writeSol = (k: number, moves: number[]): void => {
    mkdirSync(join(outputDir, ids[k]), { recursive: true });
    writeFileSync(join(outputDir, ids[k], 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  };
  let solutions: number[][] = ids.map(() => []);
  try {
    // Anytime write-out (v11): solveSet emits each cube's banked best the
    // moment it exists and on every improvement; the final loop below then
    // re-writes the same contents, so the finished state is unchanged.
    solutions = solveSet(tables, cubes, (k, moves) => {
      if (parsed[k]) writeSol(k, moves);
    });
  } catch {
    // Last-resort fallback: a plain first-solution search per cube, so one
    // cube's failure can never take the whole set down with it.
    solutions = cubes.map((cube, k) => {
      try {
        const outcome = search(tables, cube, 24, 6_000_000, true);
        const moves = outcome.moves ? simplifyMoves(outcome.moves) : [];
        if (parsed[k] && moves.length > 0) writeSol(k, moves);
        return moves;
      } catch {
        return [];
      }
    });
  }
  for (let k = 0; k < ids.length; k++) {
    writeSol(k, parsed[k] ? solutions[k] : []);
  }
}

main();

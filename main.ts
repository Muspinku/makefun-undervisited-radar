// North Star Radar — Undervisited Radar: Rank the Next Roblox Breakout
//
// Reads one snapshot per file from /input/<id>.in and writes the ranked
// shortlist to /output/<id>.out. A game breaks out when it is eligible
// (visits < 25,000) and its visits plus the next 30 days reach 100,000.
//
// Method (calibrated on the kit's 12 practice snapshots, whose outcomes are
// public): a logistic model scores every eligible game on
//   - recent level L (mean of the last 3 non-zero daily counts),
//   - log-linear growth slope over the 14 days (and over the last 7),
//   - how much growth the game still needs (need / 30L),
//   - spike shape (max day vs recent level), age, history length,
//   - favorites share and session length as staying-power signals,
//   - the platform drift of established games that week.
// Two gates protect the no-breakout weeks (worth 5 points each, passed only
// by an empty list): the platform drifting down AND a total breakout
// probability mass below 5, or a mass below 4.3 on its own — both mean
// "nothing is credibly reaching 100k", so the answer is the empty list.
// A quiet week with real candidates is never emptied by drift alone.
// Otherwise the top games with breakout probability >= 0.18 are listed,
// likeliest first, at most 10.
//
// Deterministic: no randomness, no network, no clock. Runs in milliseconds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted logistic weights (trained in-session on the 12 practice
// snapshots; 1725 eligible games, 68 breakouts) ---
const W = [
  -4.781699, 0.57251, 0.502887, 0.179124, -0.115413, -0.491263, -0.043835,
  0.250265, -0.506784, 0.211327, -0.573294, 0.347465, 0.264212, -0.756325,
  0.251979, 0.682674, 0.056024, 0.395364, -0.549129, 0.334631,
];
const MU = [
  0.0, 4.71222, 0.024965, 0.008603, -0.019687, 0.025037, 3.584451, 0.056812,
  0.37971, 0.853747, 3.336615, 0.521258, 0.690487, 0.467753, 1.563122,
  0.101897, 0.206691, -0.015101, 0.399696, 8.035885,
];
const SD = [
  1.0, 1.619838, 0.089332, 0.016163, 0.039708, 0.144314, 1.59008, 0.231482,
  0.485315, 0.286346, 1.645356, 0.296769, 0.382524, 0.503879, 1.555448,
  0.280889, 0.319246, 0.25359, 0.451779, 1.323801,
];

const PICK_THRESHOLD = 0.18;
const DRIFT_GATE = -0.008; // platform log-drift per day below this: dead week
const MASS_GATE = 4.3; // total breakout probability below this: dead week

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function logSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

function platformDrift(games: Game[]): number {
  let est = games.filter((g) => g.visits >= 25000);
  if (est.length < 10) est = games; // too few established games: use all
  if (est.length === 0) return 0;
  const days = est[0].daily_visits.length;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let d = 0; d < days; d++) {
    let tot = 0;
    for (const g of est) tot += g.daily_visits[d] || 0;
    xs.push(d);
    ys.push(Math.log(Math.max(1, tot)));
  }
  return logSlope(xs, ys);
}

function breakoutProbability(g: Game, drift: number): number {
  const dv = g.daily_visits;
  const nz: number[] = [];
  for (const v of dv) if (v > 0) nz.push(v);
  const n = nz.length;
  if (n === 0) return 0;
  const last3 = nz.slice(-3);
  const L = last3.reduce((a, b) => a + b, 0) / last3.length;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    xs.push(i);
    ys.push(Math.log(nz[i]));
  }
  const slope = logSlope(xs, ys);
  let slope7 = slope;
  if (n >= 4) {
    const k = Math.min(7, n);
    slope7 = logSlope(
      xs.slice(n - k),
      ys.slice(n - k),
    );
  }
  const m7 = dv.slice(-7).reduce((a, b) => a + b, 0) / Math.min(7, dv.length);
  const m14 = dv.reduce((a, b) => a + b, 0) / dv.length;
  const mx = Math.max(...dv);
  const mean = nz.reduce((a, b) => a + b, 0) / n;
  let varSum = 0;
  for (const v of nz) varSum += (v - mean) * (v - mean);
  const cv = Math.sqrt(varSum / n) / Math.max(1, mean);
  const need = 100000 - g.visits;
  const age = g.days_since_release ?? 14;
  const fav = (g.favorites ?? 0) / Math.max(1, g.visits);
  const sess = g.avg_session_min ?? 10;
  const s = slope;
  const x = [
    1,
    Math.log(Math.max(1, L)),
    s,
    s * s,
    Math.min(s, 0),
    slope7,
    Math.log(age),
    age <= 2 ? 1 : 0,
    age >= 61 ? 1 : 0,
    n / 14,
    Math.log(Math.max(1, need / (30 * Math.max(1, L)))),
    fav * 10,
    sess / 20,
    Math.log(Math.max(1, mx / Math.max(1, L))),
    drift * 100,
    s * Math.log(age),
    Math.log(Math.max(0.01, m7 / Math.max(1, m14))),
    Math.log(Math.max(0.01, dv[dv.length - 1] / Math.max(1, L))),
    cv,
    Math.log(Math.max(1, g.visits)),
  ];
  let z = 0;
  for (let i = 0; i < W.length; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
  return sigmoid(z);
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  const drift = platformDrift(games);
  const scored: { id: string; p: number }[] = [];
  let mass = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const p = breakoutProbability(g, drift);
    mass += p;
    scored.push({ id: g.id, p });
  }
  // Dead-week safety net: a no-breakout week is slower and weaker still.
  // Empty the list when the platform is drifting down AND no game is
  // credibly close to 100k (both must hold, so a quiet week with real
  // candidates is never emptied by drift alone), or when the total
  // breakout probability mass is tiny on a full-size snapshot.
  if (games.length >= 100) {
    if (mass < MASS_GATE) return [];
    if (drift < DRIFT_GATE && mass < 5.0) return [];
  } else if (drift < DRIFT_GATE && mass < 5.0) {
    return [];
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const out: string[] = [];
  for (const c of scored) {
    if (c.p < PICK_THRESHOLD) break;
    out.push(c.id);
    if (out.length >= 10) break;
  }
  return out;
}

function main(): void {
  // The grader hands the mounts over as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
  // under the process driver, and as /input and /output in the sandbox.
  const inputDir =
    process.argv[2] ?? process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir =
    process.argv[3] ?? process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  let files: string[] = [];
  try {
    files = readdirSync(inputDir).filter((f) => f.endsWith(".in"));
  } catch {
    files = [];
  }
  for (const f of files) {
    const id = basename(f, ".in");
    let ranked: string[] = [];
    try {
      const snap = JSON.parse(readFileSync(join(inputDir, f), "utf8"));
      ranked = rankSnapshot(snap);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n");
  }
}

main();

// North Star Radar v4 — Undervisited Radar: Rank the Next Roblox Breakout
//
// Reads one snapshot per file from /input/<id>.in and writes the ranked
// shortlist to /output/<id>.out. A game breaks out when it is eligible
// (visits < 25,000) and its visits plus the next 30 days reach 100,000.
//
// Method (calibrated on the kit's 12 practice snapshots, whose outcomes are
// public): a logistic model scores every eligible game on
//   - recent level (log of the mean of the last 3 non-zero daily counts)
//     and total visits,
//   - how much growth the game still needs (need / 30 days at recent level),
//   - age and history length, plus the slope x log-age interaction
//     (a steep rise matters most for a young game),
//   - spike shape (max day vs recent level), daily volatility,
//     and post-spike retention (mean daily visits after the peak day,
//     divided by the peak: a spike that holds is real, one that
//     collapses is a trap),
//   - consistency (share of up-days; share of the last 7 days above the
//     median of the first 7),
//   - favorites share and session length as staying-power signals,
//   - the platform drift of established games that week,
//   - recent-vs-older momentum (last-7 mean vs 14-day mean, last day
//     vs recent level).
// Raw per-game log-slopes were dropped: rolling-origin backtests and
// leave-one-snapshot-out checks showed the slope features added noise
// once the ratio and interaction features were in; only the
// slope x log-age interaction survived ablation.
// One gate protects the no-breakout weeks (worth 5 points each, passed
// only by an empty list): the platform drifting down AND a total breakout
// probability mass below 5 means "nothing is credibly reaching 100k",
// so the answer is the empty list. There is deliberately no
// mass-only gate: a quiet week with real candidates ranked #1/#2 must
// never be emptied by a low total mass alone.
// Otherwise the top games with breakout probability >= 0.18 are listed,
// likeliest first, at most 10.
//
// Deterministic: no randomness, no network, no clock. Runs in milliseconds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted logistic weights (trained in-session on the 12 practice
// snapshots; 1725 eligible games, 68 breakouts; L2 lambda 1.0,
// batch gradient descent, lr 0.1, 10000 iterations) ---
// Feature order: logL, logVisits, logNeed, logAge, ageNew, ageOld,
// histLen, sLogAge, logSpike, cv, postPeak, upShare, aboveMed,
// fav10, sess20, drift100, logM7M14, logLastL.
const W = [
  -6.42465, 0.592024, 0.533266, -0.650067, -0.247518, -0.039078, -0.948448,
  0.338108, 1.281497, -0.609918, -0.867486, 0.035597, 0.522135, -0.339966,
  0.401306, 0.293051, 0.548557, 0.156411, 0.278745,
];
const MU = [
  4.72012, 8.059432, 3.327429, 3.572775, 0.056344, 0.373333, 0.852258,
  0.066642, 0.502255, 0.389075, 0.719861, 0.505127, 0.515392, 0.524672,
  0.694935, 0.803592, 0.181976, -0.023429,
];
const SD = [
  1.60326, 1.316321, 1.630477, 1.581743, 0.230585, 0.48369, 0.287697,
  0.275267, 0.521247, 0.441532, 0.207242, 0.181748, 0.363127, 0.29847,
  0.387407, 1.864283, 0.331634, 0.249848,
];

const PICK_THRESHOLD = 0.18;
const DRIFT_GATE = -0.008; // platform log-drift per day below this: dead week
const MASS_GATE = 5.0; // with a down-drifting platform, mass below this: dead week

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
  const dv = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const nz: number[] = [];
  for (const v of dv) if (v > 0) nz.push(v);
  const n = nz.length;
  if (n === 0) return 0;
  const last3 = nz.slice(-3);
  const L = last3.reduce((a, b) => a + b, 0) / last3.length;
  // Slope is used only inside the slope x log-age interaction.
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    xs.push(i);
    ys.push(Math.log(nz[i]));
  }
  const s = logSlope(xs, ys);
  const m7 = dv.slice(-7).reduce((a, b) => a + b, 0) / Math.min(7, dv.length);
  const m14 = dv.reduce((a, b) => a + b, 0) / dv.length;
  const mx = Math.max(...dv);
  const mean = nz.reduce((a, b) => a + b, 0) / n;
  let varSum = 0;
  for (const v of nz) varSum += (v - mean) * (v - mean);
  const cv = Math.sqrt(varSum / n) / Math.max(1, mean);
  const need = 100000 - g.visits;
  const age = Math.max(1, g.days_since_release ?? 14);
  const fav = (g.favorites ?? 0) / Math.max(1, g.visits);
  const sess = g.avg_session_min ?? 10;
  // Post-spike retention: what survives after the peak day.
  let peakIdx = 0;
  for (let i = 1; i < dv.length; i++) if (dv[i] > dv[peakIdx]) peakIdx = i;
  const after = dv.slice(peakIdx + 1);
  const postPeak =
    mx === 0
      ? 0
      : (after.length
          ? after.reduce((a, b) => a + b, 0) / after.length
          : dv[dv.length - 1]) / mx;
  // Consistency: share of up-days, and share of the last 7 days above
  // the median of the first 7 days.
  let up = 0;
  let upTot = 0;
  for (let i = 1; i < dv.length; i++) {
    if (dv[i - 1] > 0 || dv[i] > 0) {
      upTot++;
      if (dv[i] > dv[i - 1]) up++;
    }
  }
  const upShare = upTot ? up / upTot : 0;
  const first7 = [...dv.slice(0, 7)].sort((a, b) => a - b);
  const med7 = first7.length ? first7[Math.floor(first7.length / 2)] : 0;
  const last7 = dv.slice(-7);
  const aboveMed = last7.length
    ? last7.filter((v) => v > med7).length / last7.length
    : 0;
  const x = [
    Math.log(Math.max(1, L)),
    Math.log(Math.max(1, g.visits)),
    Math.log(Math.max(1, need / (30 * Math.max(1, L)))),
    Math.log(age),
    age <= 2 ? 1 : 0,
    age >= 61 ? 1 : 0,
    n / 14,
    s * Math.log(age),
    Math.log(Math.max(1, mx / Math.max(1, L))),
    cv,
    postPeak,
    upShare,
    aboveMed,
    fav * 10,
    sess / 20,
    drift * 100,
    Math.log(Math.max(0.01, m7 / Math.max(1, m14))),
    Math.log(Math.max(0.01, dv[dv.length - 1] / Math.max(1, L))),
  ];
  let z = W[0];
  for (let i = 0; i < x.length; i++) z += W[i + 1] * ((x[i] - MU[i]) / SD[i]);
  return sigmoid(z);
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  const drift = platformDrift(games);
  const scored: { id: string; p: number }[] = [];
  let mass = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    let p = 0;
    try {
      p = breakoutProbability(g, drift);
    } catch {
      p = 0; // one malformed record must not sink the whole snapshot
    }
    if (!Number.isFinite(p)) p = 0;
    mass += p;
    scored.push({ id: g.id, p });
  }
  // Dead-week safety net: a no-breakout week is slower and weaker still.
  // Empty the list only when the platform is drifting down AND no game
  // is credibly close to 100k. A quiet week with real candidates is
  // never emptied: its drift is flat or up, and a low total mass alone
  // (a quiet week has few breakouts by nature) must not erase it.
  if (drift < DRIFT_GATE && mass < MASS_GATE) return [];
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

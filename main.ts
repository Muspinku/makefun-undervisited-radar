// North Star Radar v4 — Undervisited Radar: Rank the Next Roblox Breakout
//
// One snapshot per file: reads /input/<id>.in, writes the ranked shortlist
// to /output/<id>.out as {"ranked": [...]}. A game breaks out when it is
// eligible (visits < 25,000) and its visits plus the next 30 days reach
// 100,000.
//
// Method (fitted on the kit's 12 public practice snapshots): a logistic
// model scores every eligible game on 18 features:
//   level — log of the mean of the last 3 non-zero daily counts, and log
//     of total visits;
//   need — how much growth is still required: log of
//     (100,000 - visits) / (30 days at the recent level);
//   age — log age, a new-game flag (age <= 2), an old-game flag
//     (age >= 61), and history length (non-zero days / 14);
//   slope x log-age — the log-slope of daily visits, used only inside
//     this interaction: a steep rise matters most for a young game. Raw
//     log-slope features were dropped after ablation showed they added
//     noise once the ratio and interaction features were in;
//   spike shape — log of (peak day / recent level), daily volatility
//     (coefficient of variation), and post-spike retention (mean daily
//     visits after the peak day, divided by the peak: a spike that holds
//     is real, one that collapses is a trap);
//   consistency — share of up-days, and share of the last 7 days above
//     the median of the first 7 days;
//   engagement — favorites share x10 and session length / 20, as
//     staying-power signals;
//   drift — the platform drift of established games that week x100;
//   momentum — log of (last-7 mean / whole-history mean) and log of
//     (last day / recent level).
// One gate protects the no-breakout weeks (5 points each, passed only by
// an empty list): the platform drifting down AND a total breakout
// probability mass below 5 means "nothing is credibly reaching 100k", so
// the answer is the empty list. There is deliberately no mass-only gate:
// a quiet week with real candidates ranked #1/#2 must never be emptied
// by a low total mass alone.
// Otherwise the top games with breakout probability >= 0.18 are listed,
// likeliest first, at most 10.
//
// Deterministic: no randomness, no network, no clock. Runs in milliseconds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted logistic weights (trained on the 12 practice snapshots;
// 1,725 eligible games, 68 breakouts; L2 lambda 1.0, batch gradient
// descent, lr 0.1, 10,000 iterations) ---
// Feature order: logL, logVisits, logNeed, logAge, ageNew, ageOld,
// histLen, sLogAge, logSpike, cv, postPeak, upShare, aboveMed,
// fav10, sess20, drift100, logM7M14, logLastL.
// W[0] is the intercept; W[i+1] is the weight of feature i.
const W = [
  -6.424649652109552, 0.5920239377636576, 0.5332655392540592,
  -0.6500666793894249, -0.24751841769931604, -0.03907757652882289,
  -0.9484476143908679, 0.33810771097721065, 1.281496952932631,
  -0.6099177672538562, -0.8674861837751283, 0.03559709536767814,
  0.52213452851242, -0.3399660836179492, 0.4013060722211964,
  0.29305087757795856, 0.5485571301768086, 0.1564111291521953,
  0.27874463526411186,
];
const MU = [
  4.720120044151817, 8.059431624644285, 3.3274285900371217,
  3.5727746340272764, 0.056344086021505375, 0.37333333333333335,
  0.8522580645161301, 0.06664150484010033, 0.5022551541038595,
  0.3890749674721951, 0.7198612168583511, 0.5051266200943635,
  0.5153917050691235, 0.5246721000601701, 0.6949354838709676,
  0.8035918376833485, 0.18197583432841466, -0.023428986194733426,
];
const SD = [
  1.6032596563020345, 1.3163214084674817, 1.6304774221395955,
  1.5817431155028094, 0.23058497347378829, 0.48368952392579023,
  0.28769713814976744, 0.27526659052912156, 0.5212468662002618,
  0.4415316478049043, 0.20724219941003627, 0.18174758557063703,
  0.3631266539675812, 0.2984697492663671, 0.3874067853600981,
  1.8642826381060669, 0.3316341902133926, 0.2498476702144389,
];

const PICK_THRESHOLD = 0.18;
const MAX_PICKS = 10;
const DRIFT_GATE = -0.008; // platform log-drift per day below this: dead week
const MASS_GATE = 5.0; // with a down-drifting platform, mass below this: dead week
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_TARGET = 100000;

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
  let est = games.filter((g) => g.visits >= ELIGIBLE_VISITS);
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
  const need = BREAKOUT_TARGET - g.visits;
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
    if (g.visits >= ELIGIBLE_VISITS) continue;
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
    if (out.length >= MAX_PICKS) break;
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

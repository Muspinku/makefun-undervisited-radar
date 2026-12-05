// North Star Radar v5 — Undervisited Radar: Rank the Next Roblox Breakout
//
// One snapshot per file: reads /input/<id>.in, writes the ranked shortlist
// to /output/<id>.out as {"ranked": [...]}. A game breaks out when it is
// eligible (visits < 25,000) and its visits plus the next 30 days reach
// 100,000.
//
// Method (fitted on the kit's 12 public practice snapshots): a logistic
// model scores every eligible game on 22 features — the 18 of v4 plus
// four new ones validated in rolling-origin and leave-one-snapshot-out
// backtests (see README.md):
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
//     (last day / recent level);
//   peer-relative (NEW) — percentile ranks (0–1) of short-window
//     velocity, favorite rate and recent level among games in the same
//     age bucket (<=7, 8–30, 31–60, >=61 days; whole snapshot when a
//     bucket holds fewer than 5 games). A game is judged against its
//     age peers, not against the whole platform at once;
//   robust spike (NEW) — (latest day − median of the 14 daily counts) /
//     max(1.4826 × MAD, 1), clamped to [−10, 10]: a spike measured
//     against the game's own typical day, immune to one wild day.
// One gate protects the no-breakout weeks (5 points each, passed only by
// an empty list): the platform drifting down AND a total breakout
// probability mass below 5 means "nothing is credibly reaching 100k", so
// the answer is the empty list. A mass below 2.0 on a full-size snapshot
// empties the list on its own: no breakout week in the practice data
// comes near it (weakest: 3.00), while no-breakout weeks peak at 1.92.
// There is deliberately no mass-only gate on small snapshots: the brief
// example has a single eligible game, whose mass is one probability by
// construction. A quiet week with real candidates must never be emptied
// by a low total mass alone.
// Otherwise the top games with breakout probability at or above the
// adaptive threshold are listed, likeliest first, at most 10. The
// threshold adapts to the week's regime: 0.15 when the platform drifts
// down (drift < −0.002, a quiet week where real candidates score lower)
// and 0.22 otherwise. The threshold is chosen from the snapshot's own
// drift, never from outcomes.
//
// Deterministic: no randomness, no network, no clock. Runs in milliseconds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted logistic weights (trained on the 12 practice snapshots;
// 1,725 eligible games, 68 breakouts; L2 lambda 1.0, batch gradient
// descent, lr 0.1, 10,000 iterations) ---
// Feature order: logL, logVisits, logNeed, logAge, ageNew, ageOld,
// histLen, sLogAge, logSpike, cv, postPeak, upShare, aboveMed,
// fav10, sess20, drift100, logM7M14, logLastL,
// peerVel, peerFav, peerLevel, robustZ.
// W[0] is the intercept; W[i+1] is the weight of feature i.
const W = [
  -6.381009646428053, 0.3016476834913293, 0.2619464841669934,
  -0.34760057588496296, -0.24104733541949594, -0.05574110441641069,
  -1.0278672482510305, 0.14293492181627912, 1.3223869903097027,
  -0.7485178285892911, -0.6322584821997882, 0.0781705492585313,
  0.5338701923618913, -0.509910510141096, -0.10650186596540849,
  0.23747721888099882, 0.477603832049753, 0.30038508964399996,
  0.2849309374938896, -0.19306961180010696, 0.6939945351278409,
  0.7497216119426671, -0.4383115795787778,
];
const MU = [
  4.720120044151817, 8.059431624644285, 3.3274285900371217,
  3.5727746340272764, 0.056344086021505375, 0.37333333333333335,
  0.8522580645161301, 0.06664150484010033, 0.5022551541038595,
  0.3890749674721951, 0.7198612168583511, 0.5051266200943635,
  0.5153917050691235, 0.5246721000601701, 0.6949354838709676,
  0.8035918376833485, 0.18197583432841466, -0.023428986194733426,
  0.48952386222874683, 0.48964859052600995, 0.4887292957804317,
  2.3600728679803575,
];
const SD = [
  1.6032596563020345, 1.3163214084674817, 1.6304774221395955,
  1.5817431155028094, 0.23058497347378829, 0.48368952392579023,
  0.28769713814976744, 0.27526659052912156, 0.5212468662002618,
  0.4415316478049043, 0.20724219941003627, 0.18174758557063703,
  0.3631266539675812, 0.2984697492663671, 0.3874067853600981,
  1.8642826381060669, 0.3316341902133926, 0.2498476702144389,
  0.28858431046368127, 0.28865325631383276, 0.2895713187536191,
  4.132557065769929,
];

// Adaptive threshold (E07, variant B, pre-registered): a down-drifting
// platform means a quiet week, where real candidates score lower, so
// the bar drops; otherwise it rises to keep wrong picks out.
const THRESHOLD_QUIET = 0.15;
const THRESHOLD_OTHER = 0.22;
const DRIFT_THRESHOLD_SPLIT = -0.002;
const MAX_PICKS = 10;
const DRIFT_GATE = -0.008; // platform log-drift per day below this: dead week
const MASS_GATE = 5.0; // with a down-drifting platform, mass below this: dead week
// A mass floor on its own also means "dead week" — but only on a
// full-size snapshot. The total probability mass of a handful of games
// is small by construction (the brief example has one eligible game),
// so the floor applies only when at least 50 games are eligible.
// Practice margins: no-breakout weeks peak at mass 1.92, the weakest
// breakout week (p01, 2 breakouts) sits at 3.00.
const MASS_FLOOR = 2.0;
const MIN_GAMES_FOR_MASS_FLOOR = 50;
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

// The 18 v4 features plus the raw values the v5 peer features need.
// Peer ranks and robustZ are filled in by rankSnapshot (second pass),
// because they are computed across the snapshot's eligible games.
interface GameFeatures {
  x18: number[]; // v4 features, in W order (first 18)
  logL: number;
  velShort: number;
  favRate: number;
  robustZ: number;
  age: number;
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

function median(a: number[]): number {
  if (a.length === 0) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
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

function gameFeatures(g: Game, drift: number): GameFeatures | null {
  const dv = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const nz: number[] = [];
  for (const v of dv) if (v > 0) nz.push(v);
  const n = nz.length;
  if (n === 0) return null; // flat zero: no signal, cannot credibly break out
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
  const cv = Math.sqrt(varSum / Math.max(1, n)) / Math.max(1, mean);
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
  // --- v5 additions (definitions identical to the training harness) ---
  // Short-window velocity: raw means, zeros included (a zero day is a
  // real zero, not a missing day).
  const last3raw = dv.slice(-3);
  const mean3raw = last3raw.length
    ? last3raw.reduce((a, b) => a + b, 0) / last3raw.length
    : 0;
  const last7raw = dv.slice(-7);
  const mean7raw = last7raw.length
    ? last7raw.reduce((a, b) => a + b, 0) / last7raw.length
    : 0;
  const velShort = Math.log1p(mean3raw) - Math.log1p(mean7raw);
  // Robust spike: latest day against the game's own median day, scaled
  // by the median absolute deviation (1.4826 makes MAD comparable to a
  // standard deviation), clamped so one wild day cannot dominate.
  const med14 = median(dv);
  const mad = median(dv.map((v) => Math.abs(v - med14)));
  const latest = dv.length ? dv[dv.length - 1] : 0;
  let robustZ = (latest - med14) / Math.max(1.4826 * mad, 1);
  robustZ = Math.max(-10, Math.min(10, robustZ));
  const x18 = [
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
  return { x18, logL: x18[0], velShort, favRate: fav, robustZ, age };
}

function ageBucket(age: number): number {
  if (age <= 7) return 0;
  if (age <= 30) return 1;
  if (age <= 60) return 2;
  return 3;
}

function breakoutProbability(f: GameFeatures, peer: number[]): number {
  const x = [...f.x18, peer[0], peer[1], peer[2], f.robustZ];
  let z = W[0];
  for (let i = 0; i < x.length; i++) z += W[i + 1] * ((x[i] - MU[i]) / SD[i]);
  return sigmoid(z);
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  const drift = platformDrift(games);
  // First pass: per-game features for every eligible game. A malformed
  // record scores 0 instead of sinking the whole snapshot.
  const rows: { id: string; f: GameFeatures }[] = [];
  const zeroIds: string[] = []; // no usable history: probability 0
  for (const g of games) {
    if (g.visits >= ELIGIBLE_VISITS) continue;
    let f: GameFeatures | null = null;
    try {
      f = gameFeatures(g, drift);
    } catch {
      f = null;
    }
    if (f === null) zeroIds.push(g.id);
    else rows.push({ id: g.id, f });
  }
  // Second pass: peer-relative percentile ranks within age bucket.
  // Peers come from this snapshot alone (no outcomes, no future data),
  // so there is no leakage. A bucket with fewer than 5 games falls back
  // to the whole snapshot.
  const buckets: { id: string; f: GameFeatures }[][] = [[], [], [], []];
  for (const r of rows) buckets[ageBucket(r.f.age)].push(r);
  const pct = (vals: number[], v: number): number => {
    if (vals.length === 0) return 0.5;
    let below = 0;
    for (const q of vals) if (q < v) below++;
    return below / vals.length;
  };
  const scored: { id: string; p: number }[] = [];
  let mass = 0;
  for (const r of rows) {
    let peers = buckets[ageBucket(r.f.age)];
    if (peers.length < 5) peers = rows;
    const peer = [
      pct(peers.map((q) => q.f.velShort), r.f.velShort),
      pct(peers.map((q) => q.f.favRate), r.f.favRate),
      pct(peers.map((q) => q.f.logL), r.f.logL),
    ];
    let p = 0;
    try {
      p = breakoutProbability(r.f, peer);
    } catch {
      p = 0;
    }
    if (!Number.isFinite(p)) p = 0;
    mass += p;
    scored.push({ id: r.id, p });
  }
  for (const id of zeroIds) scored.push({ id, p: 0 });
  // Dead-week safety net: a no-breakout week is slower and weaker still.
  // Empty the list when the platform is drifting down AND no game is
  // credibly close to 100k — or when the total mass is below the floor
  // on a full-size snapshot, which no breakout week in the practice
  // data comes near. A quiet week with real candidates is never
  // emptied: its drift is flat or up, and its mass clears the floor.
  if (drift < DRIFT_GATE && mass < MASS_GATE) return [];
  const eligibleCount = rows.length + zeroIds.length;
  if (eligibleCount >= MIN_GAMES_FOR_MASS_FLOOR && mass < MASS_FLOOR) return [];
  const threshold = drift < DRIFT_THRESHOLD_SPLIT ? THRESHOLD_QUIET : THRESHOLD_OTHER;
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const out: string[] = [];
  for (const c of scored) {
    if (c.p < threshold) break;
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

// Reproducible 72-transcript evaluation of Flowy's 4-stage allowlist intent router.
// Usage: node eval/eval_router_72.cjs (requires FLOWY_GEMINI_API_KEY in env)
const fs = require("node:fs");
const path = require("node:path");
const { routeIntent } = require(path.resolve(__dirname, "../dist-electron/backend/ai/router.js"));

process.env.FLOWY_GEMINI_MODEL = "gemini-2.5-flash";
const savedGroq = process.env.FLOWY_GROQ_API_KEY;
delete process.env.FLOWY_GROQ_API_KEY;

const routines = [
  {
    id: "routine_work_mode",
    name: "Deep Focus (Work Mode)",
    category: "work",
    description: "Sets workspace volume, turns on Do Not Disturb, and launches coding apps.",
    stepTitles: ["Set Master Volume", "Turn ON Focus Assist", "Launch Visual Studio Code", "Launch Spotify", "Open GitHub & Workspace"],
  },
  {
    id: "routine_gaming_time",
    name: "Gaming Zone (Mabar Time)",
    category: "gaming",
    description: "Pumps audio to 70%, launches Steam and Discord for gaming sessions.",
    stepTitles: ["Set Master Volume", "Launch Discord", "Launch Steam Client"],
  },
  {
    id: "routine_meeting_stealth",
    name: "Stealth Meeting (Mode Rapat)",
    category: "work",
    description: "Mutes microphone initially, sets volume to 40%, and launches Zoom.",
    stepTitles: ["Set Volume to 40%", "Mute Microphone", "Launch Zoom Client"],
  },
  {
    id: "routine_chill_night",
    name: "Night Chill (Mode Santai)",
    category: "chill",
    description: "Dim volume, open streaming movies, and set a peaceful shutdown timer.",
    stepTitles: ["Set Volume to 30%", "Open Netflix / YouTube", "Set 60m Sleep Timer"],
  },
];

const EXPECTED = {
  clip01: null,
  clip02: "routine_work_mode",
  clip03: "routine_chill_night",
  clip04: "routine_work_mode",
  clip05: "routine_gaming_time",
  clip06: "routine_work_mode",
  clip07: "routine_meeting_stealth",
  clip08: "routine_meeting_stealth",
  clip09: null,
  clip10: "routine_gaming_time",
  clip11: null,
  clip12: null,
};

function parseCsv(filePath) {
  const lines = fs.readFileSync(filePath, "utf8").replace(/^\uFEFF/, "").trim().split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const vals = [];
    let cur = "", inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === "\"") {
        if (inQ && line[i + 1] === "\"") { cur += "\""; i++; }
        else inQ = !inQ;
      } else if (ch === "," && !inQ) { vals.push(cur); cur = ""; }
      else cur += ch;
    }
    vals.push(cur);
    const obj = {};
    headers.forEach((h, idx) => (obj[h] = vals[idx]));
    return obj;
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const flowyDir = path.resolve(__dirname, "..");
  const files = [
    ["zipformer", path.join(flowyDir, "results-zipformer.csv")],
    ["dg_off", path.join(flowyDir, "results-deepgram-off.csv")],
    ["dg_on", path.join(flowyDir, "results-deepgram-on.csv")],
  ];
  const allRows = [];
  for (const [eng, fp] of files) {
    for (const r of parseCsv(fp)) allRows.push({ eng, ...r });
  }
  const uniqueTexts = [...new Set(allRows.map((r) => r.hypothesis.trim()))];

  const origLog = console.log;
  const origErr = console.error;
  const cache = new Map();

  for (let i = 0; i < uniqueTexts.length; i++) {
    const txt = uniqueTexts[i];
    let res = null, stage = "unknown", ms = 0;
    for (let attempt = 1; attempt <= 5; attempt++) {
      stage = "unknown";
      let hit429 = false;
      console.log = (...args) => {
        const msg = args.join(" ");
        if (msg.includes("fast-match")) stage = "stage1_fast";
        else if (msg.includes("responded in")) stage = "stage2_gemini";
        else if (msg.includes("local fuzzy fallback")) stage = "stage4_fuzzy";
      };
      console.error = (...args) => {
        const msg = args.join(" ");
        if (msg.includes("429") || msg.includes("503") || msg.includes("RESOURCE_EXHAUSTED") || msg.includes("UNAVAILABLE")) {
          hit429 = true;
        }
      };
      const t0 = Date.now();
      res = await routeIntent({ requestId: `eval-${i + 1}`, text: txt, routines }, new AbortController().signal);
      ms = Date.now() - t0;
      console.log = origLog;
      console.error = origErr;
      if (!hit429 && stage !== "stage4_fuzzy") break;
      await sleep(16000 * attempt);
    }
    cache.set(txt, { res, stage, ms });
    await sleep(1200);
  }

  const origGemini = process.env.FLOWY_GEMINI_API_KEY;
  process.env.FLOWY_GEMINI_API_KEY = "offline-sim";
  const origFetch = global.fetch;
  global.fetch = async () => { throw new Error("Simulated offline"); };
  const offlineCache = new Map();
  for (const txt of uniqueTexts) {
    console.log = () => {};
    console.error = () => {};
    const res = await routeIntent({ requestId: "off", text: txt, routines }, new AbortController().signal);
    console.log = origLog;
    console.error = origErr;
    offlineCache.set(txt, res);
  }
  global.fetch = origFetch;
  process.env.FLOWY_GEMINI_API_KEY = origGemini;
  if (savedGroq) process.env.FLOWY_GROQ_API_KEY = savedGroq;

  const summary = { engines: {}, per_run: [] };
  for (const [eng] of files) {
    const rows = allRows.filter((x) => x.eng === eng);
    const stats = {
      in_scope_total: 0, in_scope_correct_match: 0, in_scope_ambiguous: 0, in_scope_safe_abort: 0, in_scope_wrong_match: 0,
      out_scope_total: 0, out_scope_safe_abort: 0, out_scope_ambiguous: 0, out_scope_overmatch: 0,
      typo_clips_total: 0, typo_clips_recovered: 0,
      offline_in_scope_correct: 0, offline_in_scope_ambig: 0, offline_in_scope_abort: 0, offline_in_scope_wrong: 0,
      latencies_ms: [],
    };
    for (const r of rows) {
      const exp = EXPECTED[r.clip];
      const { res, stage, ms } = cache.get(r.hypothesis.trim());
      const offRes = offlineCache.get(r.hypothesis.trim());
      stats.latencies_ms.push(ms);
      const dec = res.ok ? res.decision : { status: "no_match" };
      const offDec = offRes.ok ? offRes.decision : { status: "no_match" };
      if (exp !== null) {
        stats.in_scope_total++;
        const hasAsrErr = Number(r.wer) > 0;
        if (hasAsrErr) stats.typo_clips_total++;
        if (dec.status === "match" && dec.routineId === exp) {
          stats.in_scope_correct_match++;
          if (hasAsrErr) stats.typo_clips_recovered++;
        } else if (dec.status === "ambiguous") stats.in_scope_ambiguous++;
        else if (dec.status === "no_match") stats.in_scope_safe_abort++;
        else stats.in_scope_wrong_match++;
        if (offDec.status === "match" && offDec.routineId === exp) stats.offline_in_scope_correct++;
        else if (offDec.status === "ambiguous") stats.offline_in_scope_ambig++;
        else if (offDec.status === "no_match") stats.offline_in_scope_abort++;
        else stats.offline_in_scope_wrong++;
      } else {
        stats.out_scope_total++;
        if (dec.status === "no_match") stats.out_scope_safe_abort++;
        else if (dec.status === "ambiguous") stats.out_scope_ambiguous++;
        else stats.out_scope_overmatch++;
      }
      summary.per_run.push({
        eng, cond: r.condition, clip: r.clip, wer: Number(r.wer),
        hyp: r.hypothesis.trim(), expected: exp,
        online_stage: stage, online_ms: ms, online_decision: dec, offline_decision: offDec,
      });
    }
    summary.engines[eng] = stats;
  }

  const outPath = path.resolve(__dirname, "./router-eval-72.json");
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
  console.log("Wrote", outPath);
})();

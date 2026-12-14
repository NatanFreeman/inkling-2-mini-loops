// Rebuild every Chat Completions body Pi 0.83.0 sent in a real run, from its session file, with Pi's own code:
// session-manager's buildSessionContext, messages.js convertToLlm, pi-ai's streamSimple (onPayload capture), and for
// compactions, compaction.js prepareCompaction + compact with a capturing streamFn. System prompt and tools come from
// a real first request captured in the task's image (caps/<task>/requests.jsonl).
// usage: node reconstruct.mjs <sessions root> <caps dir> <out dir> [patched-jobs regexp]
import fs from "node:fs";
import path from "node:path";
const PI = process.env.PI_DIR || "/usr/local/lib/node_modules/@earendil-works/pi-coding-agent";
const { loadEntriesFromFile, buildSessionContext } = await import(PI + "/dist/core/session-manager.js");
const { convertToLlm } = await import(PI + "/dist/core/messages.js");
const { prepareCompaction, compact } = await import(PI + "/dist/core/compaction/compaction.js");
const { streamSimple } = await import(PI + "/node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js");
const [root, caps, outDir, patchedRe = "pinkling"] = process.argv.slice(2);

const model = {
  id: "inkling-2-mini", name: "inkling-2-mini", api: "openai-completions", provider: "harbor-endpoint",
  baseUrl: "http://172.17.0.1:8112/v1", reasoning: false, input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 131072, maxTokens: 32768,
};

async function capture(context, options = {}) {
  let body;
  const s = streamSimple(model, context, { apiKey: "dummy", ...options,
    onPayload: (p) => { body = JSON.parse(JSON.stringify(p)); throw new Error("captured"); } });
  for await (const _ of s) { /* drain */ }
  if (!body) throw new Error("no payload");
  return body;
}

fs.mkdirSync(outDir, { recursive: true });
for (const job of fs.readdirSync(root)) {
  for (const file of fs.readdirSync(path.join(root, job))) {
    const trial = file.replace(/\.jsonl$/, "");
    const task = trial.replace(/__.*/, "");
    const cap = JSON.parse(fs.readFileSync(path.join(caps, task, "requests.jsonl"), "utf8").split("\n")[0]).body;
    const systemPrompt = cap.messages[0].content;
    const tools = cap.tools.map((t) => ({ name: t.function.name, description: t.function.description,
                                          parameters: t.function.parameters }));
    const patched = new RegExp(patchedRe).test(job);
    let entries = loadEntriesFromFile(path.join(root, job, file));
    // The D64 patch turns a cut reply with no tool call into an error in memory (the session keeps "length").
    if (patched) entries = entries.map((e) => (e.type === "message" && e.message.role === "assistant" &&
      e.message.stopReason === "length" && !e.message.content.some((c) => c.type === "toolCall"))
      ? { ...e, message: { ...e.message, stopReason: "error" } } : e);
    const byId = new Map(entries.map((e) => [e.id, e]));
    const out = [];
    let i = 0;
    for (const e of entries) {
      if (e.type === "message" && e.message.role === "assistant") {
        const ctx = buildSessionContext(entries, e.parentId, byId);
        const body = await capture({ systemPrompt, messages: convertToLlm(ctx.messages), tools });
        out.push({ i: i++, kind: "turn", entry: e.id, body });
      } else if (e.type === "compaction") {
        // The path up to the compaction, as prepareCompaction saw it.
        const pathEntries = [];
        for (let p = byId.get(e.parentId); p; p = p.parentId ? byId.get(p.parentId) : undefined) pathEntries.unshift(p);
        const prep = prepareCompaction(pathEntries, { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 });
        if (!prep) { out.push({ i: i++, kind: "summary-unprepared", entry: e.id }); continue; }
        if (prep.firstKeptEntryId !== e.firstKeptEntryId) out.push({ i: i++, kind: "summary-cut-mismatch", entry: e.id });
        const streamFn = async (m, context, options) => {
          out.push({ i: i++, kind: "summary", entry: e.id, body: await capture(context, options) });
          return { result: async () => ({ role: "assistant", content: [{ type: "text", text: "S" }], stopReason: "stop",
            usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: {} } }) };
        };
        await compact(prep, model, "dummy", undefined, undefined, undefined, "off", streamFn);
      }
    }
    fs.mkdirSync(path.join(outDir, job), { recursive: true });
    fs.writeFileSync(path.join(outDir, job, trial + ".jsonl"), out.map((o) => JSON.stringify(o)).join("\n") + "\n");
    console.log(job, trial, out.length, out.filter((o) => o.kind !== "turn").map((o) => o.kind).join(","));
  }
}

(() => {
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt = (n) => (n === undefined || n === null || n === "") ? "" : Number(n).toLocaleString("en-US");
const bytes = (n) => { if (n == null) return ""; const u = ["B","KB","MB","GB","TB"]; let i = 0; while (n >= 1000 && i < u.length - 1) { n /= 1000; i++; } return n.toFixed(i ? 2 : 0) + " " + u[i]; };

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({ error: "bad response" }));
  if (!r.ok) { const e = new Error(j.error || r.statusText); e.status = r.status; e.data = j; throw e; }
  return j;
}

// ---------- tabs ----------
function showTab(name) {
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  if (name === "info") loadInfo();
  if (name === "setup") loadSetup();
  if (name === "train") { loadCheckpoints(); pollTrain(); }
  if (name === "chat") loadCheckpoints();
  history.replaceState(null, "", "#" + name);
}
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ---------- setup ----------
let setup = null;
async function loadSetup() {
  setup = await api("/api/setup");
  $("s-rex").value = setup.config.rex_dir || "";
  $("s-data").value = setup.config.data_dir || "";
  $("s-python").value = setup.config.python || "";
  $("s-python").placeholder = setup.python;
  const rows = [
    ["Rex checkout in use", setup.rex_dir ? `${esc(setup.rex_dir)} <span class="meta">(${esc(setup.rex_dir_source)})</span>` : '<span class="err">not found</span>'],
    ["model.py found", setup.rex_ok ? "yes" : '<span class="err">no</span>'],
    ["8T data dir in use", `${esc(setup.data_dir)} <span class="meta">(${esc(setup.data_dir_source)})</span>`],
    ["C:\\max-param-model-8T", setup.legacy_windows_dir_exists ? "exists" : "not present on this computer"],
    ["System", esc(setup.platform)],
    ["Python", `${esc(setup.python)} (${esc(setup.python_version)})`],
    ["CUDA", setup.cuda.cuda ? `available: ${esc(setup.cuda.name)} (torch ${esc(setup.cuda.torch)})` : (setup.cuda.torch ? `PyTorch ${esc(setup.cuda.torch)} installed, no CUDA device` : "PyTorch not installed, using CPU (NumPy)")],
    ["App data (settings, checkpoints)", esc(setup.home)],
  ];
  $("s-table").querySelector("tbody").innerHTML = rows.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("");
  $("hdr-status").textContent = `Rex: ${setup.rex_dir || "not found"} · ${setup.cuda.cuda ? "CUDA: " + setup.cuda.name : "CPU"}`;
}
$("s-save").onclick = async () => {
  try {
    await api("/api/setup", { rex_dir: $("s-rex").value, data_dir: $("s-data").value, python: $("s-python").value });
    await loadSetup(); infoLoaded = false;
    $("s-msg").textContent = "Saved.";
  } catch (e) { $("s-msg").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
};
$("s-detect").onclick = async () => {
  try { await api("/api/setup", { rex_dir: "", data_dir: "" }); await loadSetup(); infoLoaded = false; $("s-msg").textContent = "Cleared saved paths; using auto-detection."; }
  catch (e) { $("s-msg").textContent = e.message; }
};

// ---------- checkpoints ----------
let checkpoints = [];
async function loadCheckpoints() {
  try { checkpoints = (await api("/api/checkpoints")).checkpoints; } catch (e) { checkpoints = []; }
  const sel = $("c-ckpt"); const cur = sel.value;
  sel.innerHTML = '<option value="">No checkpoint (initial weights)</option>' + checkpoints.map((c) =>
    `<option value="${esc(c.ref)}">${esc(c.name)} · ${esc(c.preset || "?")} · step ${esc(c.step ?? "?")}${c.managed ? "" : " (external)"}</option>`).join("");
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  $("ckpt-names").innerHTML = checkpoints.filter((c) => c.managed).map((c) => `<option value="${esc(c.name)}">`).join("");
  const tb = $("k-table").querySelector("tbody");
  tb.innerHTML = checkpoints.length ? checkpoints.map((c) => `<tr>
    <td>${esc(c.name)}</td><td>${esc(c.preset || "")}</td><td class="num">${esc(c.step ?? "")}</td>
    <td class="num">${c.train_loss_last != null ? Number(c.train_loss_last).toFixed(4) : ""}</td>
    <td>${esc(c.saved_at || "")}</td><td>${bytes(c.bytes)}</td>
    <td class="mono" title="${esc(c.path)}">${c.managed ? "Rex App" : esc(c.path)}${c.shards_exist ? "" : ' <span class="err">(shards missing)</span>'}</td>
    <td class="row">${c.managed ? `<button class="small" data-resume="${esc(c.name)}" data-preset="${esc(c.preset || "small")}">Resume</button>` : ""}
      <button class="small" data-chat="${esc(c.ref)}" data-preset="${esc(c.preset || "")}">Chat</button>
      ${c.managed ? `<button class="small" data-rename="${esc(c.name)}">Rename</button><button class="small" data-del="${esc(c.name)}">Delete</button>` : ""}</td></tr>`).join("")
    : '<tr><td colspan="8" class="meta">No checkpoints yet. Train on a folder to create one.</td></tr>';
}
$("c-refresh").onclick = loadCheckpoints;
$("k-refresh").onclick = loadCheckpoints;
$("k-table").addEventListener("click", async (ev) => {
  const b = ev.target.closest("button"); if (!b) return;
  try {
    if (b.dataset.chat !== undefined) {
      if (b.dataset.preset) $("c-preset").value = b.dataset.preset;
      await loadCheckpoints();
      $("c-ckpt").value = b.dataset.chat;
      showTab("chat");
    } else if (b.dataset.resume) {
      $("t-ckpt").value = b.dataset.resume; $("t-preset").value = b.dataset.preset; $("t-mode").value = "resume";
      update8tWarn();
      $("t-msg").textContent = `Ready to resume ${b.dataset.resume}. Check the folder, then press Resume.`;
    } else if (b.dataset.rename) {
      const nn = prompt("New name for " + b.dataset.rename, b.dataset.rename);
      if (nn) { await api("/api/checkpoints/rename", { name: b.dataset.rename, new_name: nn }); await loadCheckpoints(); }
    } else if (b.dataset.del) {
      if (confirm(`Delete checkpoint ${b.dataset.del}? This removes its dense weights and optimizer state. Shard files are not deleted.`)) {
        await api("/api/checkpoints/delete", { name: b.dataset.del }); await loadCheckpoints();
      }
    }
  } catch (e) { alert(e.message); }
});
$("c-ckpt").addEventListener("change", () => {
  const c = checkpoints.find((x) => x.ref === $("c-ckpt").value);
  if (c && c.preset) $("c-preset").value = c.preset;
});

// ---------- chat ----------
let genSrc = null;
function setGenerating(on) { $("c-go").disabled = on; $("c-stop").disabled = !on; }
$("c-go").onclick = () => {
  const prompt = $("c-prompt").value;
  const q = new URLSearchParams({ prompt, preset: $("c-preset").value, checkpoint: $("c-ckpt").value,
    max_tokens: $("c-max").value || "64", temperature: $("c-temp").value || "0.8", device: $("c-device").value });
  if ($("c-seed").value !== "") q.set("seed", $("c-seed").value);
  const out = $("c-out");
  const ph = out.querySelector(".placeholder"); if (ph) ph.remove();
  const turn = document.createElement("div"); turn.className = "turn";
  const ck = $("c-ckpt").selectedOptions[0]?.textContent || "";
  turn.innerHTML = `<div class="h">${esc($("c-preset").value)} · ${esc(ck)} · temp ${esc($("c-temp").value)} · ${esc($("c-device").value)}</div><div><span class="p"></span><span class="g"></span></div>`;
  turn.querySelector(".p").textContent = prompt;
  out.appendChild(turn);
  const g = turn.querySelector(".g");
  setGenerating(true);
  $("c-meta").textContent = "Loading Rex…";
  let n = 0; const t0 = performance.now();
  genSrc = new EventSource("/api/generate?" + q.toString());
  genSrc.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "start") {
      $("c-meta").textContent = `Loaded ${m.preset}${m.step != null ? " (checkpoint step " + m.step + ")" : ""} on ${m.device} in ${m.load_s}s. Generating…`;
    } else if (m.type === "token") {
      g.textContent += m.text; n++;
      out.scrollTop = out.scrollHeight;
      $("c-meta").textContent = `${n} bytes · ${((performance.now() - t0) / 1000).toFixed(1)}s · last byte ${m.dt}s`;
    } else if (m.type === "done") {
      $("c-meta").textContent = `Done: ${m.tokens} bytes, mean ${m.mean_s_per_token ?? "-"} s/token.`;
      genSrc.close(); genSrc = null; setGenerating(false);
    } else if (m.type === "error") {
      $("c-meta").innerHTML = `<span class="err">${esc(m.message)}</span>`;
      genSrc.close(); genSrc = null; setGenerating(false);
    }
  };
  genSrc.onerror = () => { if (genSrc) { genSrc.close(); genSrc = null; } setGenerating(false); if (!$("c-meta").textContent.startsWith("Done")) $("c-meta").textContent += " (stream ended)"; };
};
$("c-stop").onclick = () => { if (genSrc) { genSrc.close(); genSrc = null; } setGenerating(false); $("c-meta").textContent = "Stopped."; };
$("c-clear").onclick = () => { $("c-out").innerHTML = '<div class="placeholder">Output appears here as Rex generates it, one byte at a time.</div>'; $("c-meta").textContent = ""; };
$("c-prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("c-go").disabled) $("c-go").click(); });

// ---------- train ----------
function update8tWarn() { $("t-8t-warn").classList.toggle("hidden", $("t-preset").value !== "8t"); }
$("t-preset").onchange = update8tWarn;

async function startTrain(mode) {
  const body = { folder: $("t-folder").value, preset: $("t-preset").value, checkpoint: $("t-ckpt").value,
    mode: mode || $("t-mode").value, steps: $("t-steps").value, lr: $("t-lr").value, batch_size: $("t-batch").value,
    seq_len: $("t-seq").value, save_every: $("t-save").value, device: $("t-device").value,
    confirm_8t: $("t-8t-confirm").checked };
  if (body.mode === "fresh" && checkpoints.some((c) => c.managed && c.name === body.checkpoint)) {
    if (!confirm(`Checkpoint ${body.checkpoint} exists. Start fresh and ignore it?`)) return;
    body.confirm_fresh = true;
  }
  try {
    await api("/api/train/start", body);
    $("t-msg").textContent = "Training started.";
    logSince = 0; $("t-log").textContent = "";
    pollTrain();
  } catch (e) { $("t-msg").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}
$("t-start").onclick = () => startTrain();
$("t-resume").onclick = () => startTrain("resume");
$("t-stop").onclick = async () => { try { await api("/api/train/stop", {}); $("t-msg").textContent = "Stopping…"; } catch (e) { $("t-msg").textContent = e.message; } };

let logSince = 0, trainTimer = null, lastState = null;
async function pollTrain() {
  clearTimeout(trainTimer);
  let s;
  try { s = await api("/api/train/status?since=" + logSince); } catch (e) { return; }
  if (s.log && s.log.length) { $("t-log").textContent += s.log.join("\n") + "\n"; $("t-log").scrollTop = $("t-log").scrollHeight; }
  logSince = s.log_len || 0;
  const st = $("t-state"); st.textContent = s.state; st.className = "badge " + s.state;
  const running = s.state === "running" || s.state === "stopping";
  $("t-start").disabled = running; $("t-resume").disabled = running; $("t-stop").disabled = !running;
  if (s.command) $("t-cmd").textContent = s.command;
  drawChart(s.points || []);
  if (lastState && (lastState === "running" || lastState === "stopping") && !running) {
    loadCheckpoints();
    $("t-msg").textContent = `Training ${s.state}. Last saved step: ${s.last_saved_step ?? "none"}.`;
  }
  lastState = s.state;
  if (running || $("tab-train").classList.contains("active")) trainTimer = setTimeout(pollTrain, running ? 700 : 3000);
}

function drawChart(points) {
  const c = $("t-chart"); const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 48, r: 14, t: 12, b: 28 };
  ctx.strokeStyle = "#272b38"; ctx.fillStyle = "#9aa1b4"; ctx.font = "11px system-ui";
  if (!points.length) { ctx.fillText("Loss per step appears here while training.", pad.l, h / 2); return; }
  const xs = points.map((p) => p.step);
  const ys = []; points.forEach((p) => { ys.push(p.train_loss); if (p.eval_train != null) ys.push(p.eval_train); if (p.val_loss != null) ys.push(p.val_loss); });
  let xmin = Math.min(...xs), xmax = Math.max(...xs); if (xmin === xmax) xmax = xmin + 1;
  let ymin = Math.min(...ys), ymax = Math.max(...ys); const yr = (ymax - ymin) || 1; ymin -= yr * 0.08; ymax += yr * 0.08;
  if (Math.min(...ys) >= 0 && ymin < 0) ymin = 0;
  const X = (x) => pad.l + (x - xmin) / (xmax - xmin) * (w - pad.l - pad.r);
  const Y = (y) => pad.t + (1 - (y - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);
  for (let i = 0; i <= 4; i++) {
    const yv = ymin + (ymax - ymin) * i / 4, y = Y(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(yv.toFixed(2), 6, y + 4);
  }
  const ticks = Math.min(8, xmax - xmin);
  for (let i = 0; i <= ticks; i++) { const xv = Math.round(xmin + (xmax - xmin) * i / ticks); ctx.fillText(String(xv), X(xv) - 6, h - 8); }
  const line = (key, color, dots) => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2; ctx.beginPath(); let started = false;
    points.forEach((p) => { if (p[key] == null || !isFinite(p[key])) return; const x = X(p.step), y = Y(p[key]); if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y); });
    ctx.stroke();
    if (dots) points.forEach((p) => { if (p[key] == null) return; ctx.beginPath(); ctx.arc(X(p.step), Y(p[key]), 3, 0, Math.PI * 2); ctx.fill(); });
  };
  line("train_loss", "#ff7a1a", false);
  line("eval_train", "#4ea1ff", true);
  line("val_loss", "#3ecf8e", true);
}

// ---------- info ----------
let infoLoaded = false;
async function loadInfo(force) {
  if (infoLoaded && !force) return;
  $("i-raw").textContent = "Running model.py --info…";
  let d;
  try { d = await api("/api/info"); } catch (e) { $("i-raw").textContent = e.message; return; }
  infoLoaded = true;
  const label = { small: "small", medium: "medium", "8t": "8t (full 8.053T)" };
  $("i-table").querySelector("tbody").innerHTML = ["small", "medium", "8t"].map((p) => {
    const r = d.presets[p] || {}; const q = r.parsed || {};
    if (r.error || !q.params_total) return `<tr><td>${label[p]}</td><td colspan="6" class="err">${esc(r.error || r.raw || "no --info output")}</td></tr>`;
    return `<tr><td>${label[p]}</td><td class="num">${fmt(q.params_total)}</td><td class="num">${fmt(q.params_1bit)}</td><td class="num">${fmt(q.params_dense)}</td><td class="num">${fmt(q.active_per_token)}</td><td>${esc(q.architecture || "")}</td><td>${esc(q.shard_storage || "")}</td></tr>`;
  }).join("");
  const hh = d.shards_8t;
  const pct = hh.expected ? (100 * hh.right_size / hh.expected) : 0;
  $("i-health").innerHTML = `<div class="big">${hh.right_size} / ${hh.expected} shards present at the right size</div>
    <div class="bar"><div style="width:${pct}%"></div></div>
    <div>Data dir: <span class="mono">${esc(hh.data_dir)}</span> · shards folder: <span class="mono">${esc(hh.shards_dir)}</span>${hh.exists ? "" : ' <span class="err">(not found)</span>'}</div>
    <div>Present: ${hh.present} · missing: ${hh.missing} · wrong size: ${hh.wrong_size} · expected size per shard: ${fmt(hh.shard_bytes)} B · bytes on disk: ${fmt(hh.bytes)} of ${fmt(hh.expected_bytes)} B</div>
    <div>dense_weights.npz in data dir: ${hh.dense_weights ? "yes" : "no"}</div>
    ${hh.wrong_examples.length ? "<div>Wrong size: " + hh.wrong_examples.map((x) => esc(x.name) + " (" + fmt(x.bytes) + " B)").join(", ") + "</div>" : ""}
    <div class="${hh.complete ? "" : "meta"}">${hh.complete ? "All 160 shards of the full 8.053T model are present." : "The full 8T model can only run where all 160 shards are present. small and medium work without them."}</div>`;
  $("i-preset-shards").textContent = ["small", "medium"].map((p) => `${p}: ${d.preset_shards[p].right_size}/${d.preset_shards[p].expected} shards in ${d.preset_shards[p].shards_dir}`).join(" · ");
  $("i-raw").textContent = ["small", "medium", "8t"].map((p) => `$ ${(d.presets[p] || {}).command || ""}\n${(d.presets[p] || {}).raw || ""}`).join("\n\n");
}
$("i-refresh").onclick = () => loadInfo(true);

// ---------- folder browser ----------
let browseTarget = null, browseCur = null;
async function openBrowser(target, start) {
  browseTarget = target; $("browser").classList.remove("hidden");
  await browseTo(start || $(target).value || "");
}
async function browseTo(path) {
  const d = await api("/api/browse?path=" + encodeURIComponent(path || ""));
  browseCur = d; $("b-path").value = d.path;
  $("b-roots").innerHTML = d.roots.map((r) => `<button class="small" data-root="${esc(r)}">${esc(r)}</button>`).join("");
  const sep = d.path.includes("\\") ? "\\" : "/";
  const join = (n) => d.path.endsWith(sep) ? d.path + n : d.path + sep + n;
  $("b-list").innerHTML = d.dirs.map((n) => `<div data-dir="${esc(join(n))}">📁 ${esc(n)}</div>`).join("") +
    d.files.map((n) => `<div class="file" data-file="${esc(join(n))}">📄 ${esc(n)}</div>`).join("");
}
$("b-list").addEventListener("click", (e) => { const d = e.target.closest("[data-dir]"); if (d) browseTo(d.dataset.dir);
  const f = e.target.closest("[data-file]"); if (f && browseTarget === "t-folder") { $("t-folder").value = f.dataset.file; $("browser").classList.add("hidden"); } });
$("b-roots").addEventListener("click", (e) => { const b = e.target.closest("[data-root]"); if (b) browseTo(b.dataset.root); });
$("b-up").onclick = () => browseCur && browseCur.parent && browseTo(browseCur.parent);
$("b-go").onclick = () => browseTo($("b-path").value);
$("b-close").onclick = () => $("browser").classList.add("hidden");
$("b-pick").onclick = () => { if (browseTarget) $(browseTarget).value = browseCur.path; $("browser").classList.add("hidden"); };
$("t-browse").onclick = () => openBrowser("t-folder");
document.querySelectorAll("[data-browse]").forEach((b) => b.onclick = () => openBrowser(b.dataset.browse));

// init
loadSetup().catch(() => {});
loadCheckpoints();
const h = location.hash.slice(1);
if (["chat", "train", "info", "setup"].includes(h)) showTab(h);
})();

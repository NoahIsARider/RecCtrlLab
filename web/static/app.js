// Developer-minimal front end: tables and numbers, no decoration.
const $ = (id) => document.getElementById(id);

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${res.status} ${body}`);
  }
  return res.json();
}

function text(node, value) {
  node.textContent = value === null || value === undefined ? "-" : String(value);
}

function fmt(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "n/a";
  return Number(v).toFixed(digits);
}

async function loadState() {
  const s = await api("/api/state");
  text($("ds"), s.dataset);
  text($("model"), s.model_ver);
  text($("digest"), s.params_digest);
  text($("mech"), Object.entries(s.mechanisms).filter(([, v]) => v).map(([k]) => k).join("+") || "none");
  text($("ctrl"), `blk ${s.control.blacklist_keys} / demote ${s.control.demote_keys} / v${s.control.version}`);

  const sel = $("user");
  if (sel.options.length === 0) {
    s.users.forEach((u) => {
      const o = document.createElement("option");
      o.value = u;
      o.textContent = u;
      sel.appendChild(o);
    });
  }

  const list = $("control-list");
  list.innerHTML = "";
  const rows = [
    ["blacklist keys", s.control.blacklist_keys],
    ["demote keys", s.control.demote_keys],
    ["delta versions", s.control.delta_versions],
    ["control version", s.control.version],
    ["blk ttl (s)", s.params.blk_ttl_s],
    ["demote ttl (s)", s.params.demote_ttl_s],
    ["diff topk", s.params.diff_topk],
    ["diff theta", s.params.diff_theta],
    ["penalty lambda", s.params.penalty_lambda],
    ["W / delta / T", `${s.params.W} / ${s.params.delta} / ${s.params.T}`],
  ];
  rows.forEach(([k, v]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="k">${k}</span><span class="v">${v}</span>`;
    list.appendChild(li);
  });

  $("deltas").textContent = JSON.stringify(s.deltas, null, 2);
  const log = s.events_log.slice(-12).reverse();
  $("log").textContent = JSON.stringify(log, null, 1);
  return s;
}

async function recommend() {
  const user = $("user").value;
  if (!user) return;
  const r = await api(`/api/rec?user_id=${encodeURIComponent(user)}&n=12`);
  const body = $("rec-body");
  body.innerHTML = "";
  r.items.forEach((it) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="num">${it.rank}</td>
      <td>${it.item_id}</td>
      <td>${it.category}</td>
      <td class="num">${fmt(it.score, 4)}</td>
      <td class="num">${it.demote > 0 ? fmt(it.demote, 3) : ""}</td>
      <td></td>`;
    const btn = document.createElement("button");
    btn.className = "warn";
    btn.textContent = "dislike";
    btn.onclick = async () => {
      await api("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: user, item_id: it.item_id, kind: "dislike" }),
      });
      await loadState();
      await recommend();
    };
    const diff = document.createElement("button");
    diff.textContent = "diff";
    diff.onclick = async () => {
      try {
        const out = await api(
          `/api/replay?user_id=${encodeURIComponent(user)}&item_id=${encodeURIComponent(it.item_id)}`
        );
        $("replay-out").textContent = JSON.stringify(out, null, 2);
        $("replay-panel").hidden = false;
      } catch (err) {
        $("replay-out").textContent = String(err);
        $("replay-panel").hidden = false;
      }
    };
    tr.lastElementChild.append(btn, diff);
    body.appendChild(tr);
  });
  const sup = $("sup-body");
  sup.innerHTML = "";
  if (!r.suppressed.length) {
    sup.innerHTML = '<tr><td colspan="2" class="empty">none</td></tr>';
  } else {
    r.suppressed.forEach((s) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${s.item_id}</td><td>${s.reason}</td>`;
      sup.appendChild(tr);
    });
  }
  text(
    $("timing"),
    `total ${fmt(r.timings.total_ms, 2)} ms · recall ${fmt(r.timings.recall_ms, 2)} · rank ${fmt(r.timings.rank_ms, 2)} · rerank ${fmt(r.timings.rerank_ms, 2)}`
  );
}

async function sendInstruction() {
  const user = $("user").value;
  const text = $("instruct-text").value;
  try {
    const out = await api("/api/instruction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: user, text }),
    });
    $("instruct-out").textContent = JSON.stringify(out, null, 2);
    await loadState();
    await recommend();
  } catch (err) {
    $("instruct-out").textContent = String(err);
  }
}

async function loadRuns() {
  const r = await api("/api/runs");
  const body = $("runs-body");
  body.innerHTML = "";
  if (!r.runs.length) return;
  r.runs.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.exp}</td><td>${row.cell}</td>
      <td class="num">${fmt(row.gauc, 4)}</td>
      <td class="num">${row.sweep ?? "n/a"}</td>
      <td class="num">${fmt(row.cdr, 3)}</td>
      <td class="num">${row.l_effect ?? "censored"}</td>
      <td></td>`;
    const detail = document.createElement("button");
    detail.textContent = "metrics";
    detail.onclick = async () => {
      try {
        const m = await api(`/api/run/${encodeURIComponent(row.exp)}/${encodeURIComponent(row.cell)}`);
        $("run-detail").textContent = JSON.stringify(m, null, 2);
      } catch (err) {
        $("run-detail").textContent = String(err);
      }
    };
    tr.lastElementChild.appendChild(detail);
    body.appendChild(tr);
  });
  const figs = ["fig1_tradeoff.png", "fig2_l_effect.png", "fig3_dispatch.png", "fig4_sensitivity.png", "fig5_ablation.png"];
  const list = $("fig-list");
  list.innerHTML = "";
  figs.forEach((f) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="k">${f}</span><span class="v"><a href="/api/figures/${f}" target="_blank">open</a></span>`;
    list.appendChild(li);
  });
}

$("refresh").onclick = () => recommend().catch((e) => text($("timing"), String(e)));
$("instruct-toggle").onclick = () => {
  const panel = $("instruct-panel");
  panel.hidden = !panel.hidden;
};
$("instruct-send").onclick = sendInstruction;
$("reset").onclick = async () => {
  await api("/api/reset", { method: "POST" });
  location.reload();
};

loadState().then(() => {
  recommend().catch(() => {});
  loadRuns().catch(() => {});
});

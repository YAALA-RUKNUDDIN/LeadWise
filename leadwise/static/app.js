"use strict";
const el = (id) => document.getElementById(id);
const pageSize = 8;
let leads = [],
  page = 0,
  priority = "All",
  selected,
  added = 0;
const percent = (n) => (100 * n).toFixed(1) + "%";
// Encode text and quoted attributes before inserting data into HTML templates.
const escapeHTML = (value) =>
  String(value).replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const bounded = (n) => (Number.isFinite(n) ? Math.min(100, Math.max(0, n)) : 0);
const pill = (p) =>
  `<span class="pill ${escapeHTML(p)}">${escapeHTML(p)}</span>`;
const bar = (score) =>
  `<span class="track"><i style="width:${bounded(score)}%"></i></span>`;
const pair = (key, value) =>
  `<div class="kv"><span>${escapeHTML(key)}</span><strong>${escapeHTML(value)}</strong></div>`;

async function request(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) {
    const message = Array.isArray(body.detail)
      ? body.detail.map((e) => e.msg.replace("Value error, ", "")).join(" ")
      : body.detail;
    throw new Error(message || "Unable to process this request.");
  }
  return body;
}

function showDetails(row) {
  el("details").hidden = !row;
  if (!row) return;
  const reasons = row.reasons
    .map(
      (r) => `
    <div class="reason ${escapeHTML(r.direction)}">
      <b aria-hidden="true">${{ Higher: "↑", Lower: "↓", Neutral: "–" }[r.direction]}</b>
      ${escapeHTML(r.observed)}<small>${escapeHTML(r.direction)}</small>
    </div>`,
    )
    .join("");
  el("details").innerHTML = `
    <div class="profile">
      <div><div class="eyebrow">Rank ${escapeHTML(row.rank)} of ${leads.length}</div>
      <h2>${escapeHTML(row.enquiry_id)}</h2><p>${escapeHTML(row.course)} · ${escapeHTML(row.location)}</p>${pill(row.priority)}</div>
      <div class="ring" style="--fill:${bounded(row.lead_score)}%"><div>${escapeHTML(row.lead_score)}<small>out of 100</small></div></div>
    </div>
    <div class="block">
      <div class="todo"><div class="eyebrow">Next action</div><strong>${escapeHTML(row.suggested_action)}</strong></div>
      <h3>Why this score?</h3>${reasons}
      <p class="muted">Arrows show how each signal moves the estimate relative to the training average.</p>
    </div>
    <div class="block">
      <h3>Enquiry details</h3>
      ${pair("Source", row.source)}
      ${pair("Enquiry age", row.age_minutes.toLocaleString() + " min")}
      ${pair("First reply", row.response_time_minutes === null ? "Unanswered" : row.response_time_minutes + " min")}
      ${pair("Follow-ups", row.follow_ups)}
    </div>`;
}

function seeSelection() {
  if (window.matchMedia("(max-width:880px)").matches) {
    el("details").focus();
    el("details").scrollIntoView();
  }
}

function render() {
  leads.forEach((r, i) => (r.rank = i + 1));
  const query = el("query").value.toLowerCase().trim();
  const city = el("cityFilter").value;
  const matches = leads.filter(
    (r) =>
      (!city || city === r.location) &&
      [r.enquiry_id, r.course, r.source].some((s) =>
        s.toLowerCase().includes(query),
      ),
  );
  for (const key of ["All", "High", "Medium", "Low"]) {
    const button = el("filters").querySelector("." + key);
    button.setAttribute("aria-pressed", key === priority);
    button.querySelector("b").textContent = matches.filter(
      (r) => key === "All" || r.priority === key,
    ).length;
  }
  const filtered = matches.filter(
    (r) => priority === "All" || priority === r.priority,
  );
  const start = page * pageSize;
  const visible = filtered.slice(start, start + pageSize);
  if (!visible.includes(selected)) selected = visible[0];
  el("rows").replaceChildren();
  for (const r of visible) {
    const tr = el("rows").insertRow();
    tr.className = r.priority + (r === selected ? " selected" : "");
    tr.innerHTML = `<td>${escapeHTML(r.rank)}</td>
      <td><button aria-pressed="${r === selected}">${escapeHTML(r.enquiry_id)}</button><small>${escapeHTML(r.course)} · ${escapeHTML(r.location)}</small></td>
      <td class="channel">${escapeHTML(r.source)}</td>
      <td><div class="score">${escapeHTML(r.lead_score)}${bar(r.lead_score)}</div></td>
      <td>${pill(r.priority)}</td>`;
    tr.onclick = () => {
      selected = r;
      for (const other of el("rows").rows) {
        other.classList.toggle("selected", other === tr);
        other
          .querySelector("button")
          .setAttribute("aria-pressed", other === tr);
      }
      showDetails(r);
      seeSelection();
    };
  }
  el("empty").hidden = !!filtered.length;
  el("range").textContent = filtered.length
    ? `${start + 1}–${start + visible.length} of ${filtered.length} enquiries`
    : "0 enquiries";
  el("prev").disabled = page === 0;
  el("next").disabled = start + pageSize >= filtered.length;
  showDetails(selected);
}

function resetFilters() {
  el("query").value = el("cityFilter").value = "";
  priority = "All";
  page = 0;
}

function review(m) {
  const compare = (label, hits) => `
    <div class="compare"><strong>${label}</strong><b>${escapeHTML(hits)} / ${escapeHTML(m.k)} · ${percent(hits / m.k)}</b></div>
    ${bar((100 * hits) / m.k)}`;
  const [[tn, fp], [fn, tp]] = m.model.matrix;
  el("review").innerHTML = `
    <div class="heading"><div><div class="eyebrow">Held-out evaluation</div><h1>Model review</h1></div></div>
    <p>Based on ${escapeHTML(m.n)} synthetic enquiries, including ${escapeHTML(m.joined)} eventual joiners. New examples added in this tab are excluded.</p>
    <div class="grid">
      <div class="card block">
        <h2>20 calls available</h2>
        <p>How many eventual joiners appeared in the first 20 slots?</p>
        ${compare("LeadWise", m.model_hits)}
        <div class="Low">${compare("Oldest first", m.oldest_hits)}</div>
        <p>One case moves this result by five percentage points. The comparison measures ranking. It cannot tell us whether calling caused anyone to enrol.</p>
      </div>
      <div class="card block">
        <h2>Classification quality</h2>
        ${pair("Accuracy", percent(m.model.accuracy))}${pair("Precision", percent(m.model.precision))}
        ${pair("Recall", percent(m.model.recall))}${pair("F1 score", percent(m.model.f1))}
        <p>Baseline accuracy was ${percent(m.dummy.accuracy)}. We chose the ${escapeHTML(m.threshold)} classification cutoff on a separate validation set.</p>
      </div>
      <div class="card block"><h2>Where it missed</h2>
        ${pair("Correctly predicted joiners", tp)}${pair("Correctly predicted non-joiners", tn)}
        ${pair("False positives", fp)}${pair("Missed joiners", fn)}
        <p>Keep lower-ranked students in the follow-up process. Even a low score can lead to enrolment.</p>
      </div>
      <div class="card block"><h2>Local inference</h2>
        ${pair("Median latency", m.timing.median_ms.toFixed(2) + " ms")}
        ${pair("95th percentile", m.timing.p95_ms.toFixed(2) + " ms")}
        ${pair("Estimated compute per 100", "₹" + m.timing.cost_inr.toFixed(6))}
        <p>100 sequential in-process requests at an illustrative ₹${escapeHTML(m.timing.hourly_inr)}/hour of busy time. No external model fees. Network and idle time excluded.</p>
      </div>
    </div>`;
}

function switchView(isReview) {
  el("queue").hidden = isReview;
  el("review").hidden = !isReview;
  el("queueTab").setAttribute("aria-pressed", !isReview);
  el("reviewTab").setAttribute("aria-pressed", isReview);
}

async function init() {
  try {
    const data = await request("/queue");
    leads = data.rows;
    for (const [name, options] of Object.entries({
      course: data.courses,
      source: data.sources,
      location: data.cities,
    })) {
      for (const opt of options)
        el("form").elements[name].add(new Option(opt, opt));
    }
    for (const city of data.cities)
      el("cityFilter").add(new Option(city, city));
    for (const key of ["All", "High", "Medium", "Low"]) {
      const button = document.createElement("button");
      button.innerHTML = key + "<b></b>";
      button.className = "filter " + key;
      button.onclick = () => {
        priority = key;
        page = 0;
        render();
      };
      el("filters").append(button);
    }
    el("query").oninput = el("cityFilter").onchange = () => {
      page = 0;
      render();
    };
    el("prev").onclick = () => {
      page--;
      render();
    };
    el("next").onclick = () => {
      page++;
      render();
    };
    el("clear").onclick = () => {
      resetFilters();
      render();
    };
    el("add").onclick = () => {
      el("error").textContent = "";
      el("form").reset();
      el("dialog").showModal();
    };
    el("close").onclick = () => el("dialog").close();
    el("queueTab").onclick = () => switchView(false);
    el("reviewTab").onclick = () => switchView(true);
    render();
    el("status").hidden = true;
    switchView(false);
  } catch (error) {
    el("status").textContent = error.message + " Refresh to retry.";
    return;
  }
  try {
    review(await request("/evaluation"));
  } catch (error) {
    el("review").textContent = error.message;
  }
}

el("form").onsubmit = async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(event.target));
  for (const key of ["age_minutes", "response_time_minutes", "follow_ups"]) {
    data[key] = data[key] === "" ? null : Number(data[key]);
  }
  el("submit").disabled = true;
  try {
    const result = await request("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    selected = {
      ...data,
      ...result,
      enquiry_id: "NEW-" + String(++added).padStart(4, "0"),
    };
    leads.push(selected);
    leads.sort(
      (a, b) =>
        b.probability - a.probability ||
        a.enquiry_id.localeCompare(b.enquiry_id),
    );
    resetFilters();
    page = Math.floor(leads.indexOf(selected) / pageSize);
    render();
    el("dialog").close();
    seeSelection();
  } catch (error) {
    el("error").textContent = error.message;
  } finally {
    el("submit").disabled = false;
  }
};
init();

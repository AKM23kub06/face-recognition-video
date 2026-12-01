const $ = (s, el = document) => el.querySelector(s);
const fmt = (t) => {
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function setMsg(el, text, kind = "") {
  el.textContent = text;
  el.className = "msg " + kind;
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    const text = typeof d === "string" ? d : d?.message
      ? d.message + (d.rejected?.length ? ": " + d.rejected.map((r) => `${r.file} (${r.reason})`).join(", ") : "")
      : `Error ${res.status}`;
    throw new Error(text);
  }
  return data;
}

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab, .panel").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
    $("#" + btn.dataset.tab).classList.add("active");
  })
);

// ---------- drop zones ----------
document.querySelectorAll(".drop").forEach((zone) => {
  const input = $("input", zone), hint = $("small", zone);
  const original = hint.textContent;
  ["dragenter", "dragover"].forEach((e) => zone.addEventListener(e, () => zone.classList.add("over")));
  ["dragleave", "drop"].forEach((e) => zone.addEventListener(e, () => zone.classList.remove("over")));
  input.addEventListener("change", () => {
    const n = input.files.length;
    hint.textContent = n === 0 ? original : n === 1 ? input.files[0].name : `${n} files selected`;
  });
});

// ---------- people ----------
async function loadPeople() {
  const people = await api("/api/people");
  const grid = $("#people-grid");
  if (!people.length) {
    grid.innerHTML = `<div class="empty">No people yet. Add someone above to start.</div>`;
    return;
  }
  grid.innerHTML = people.map((p) => `
    <div class="person">
      <img src="/media/faces/${p.thumb}" alt="${esc(p.name)}">
      <div>
        <span><b>${esc(p.name)}</b><small>${p.photos} photo${p.photos === 1 ? "" : "s"}</small></span>
        <button data-id="${p.id}" title="Delete">✕</button>
      </div>
    </div>`).join("");
  grid.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", async () => {
      if (!confirm("Delete this person and all their photos?")) return;
      await api(`/api/people/${b.dataset.id}`, { method: "DELETE" });
      loadPeople();
    })
  );
}

$("#person-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, btn = $("button", form), msg = $("#person-msg");
  btn.disabled = true;
  setMsg(msg, "Finding faces…");
  try {
    const r = await api("/api/people", { method: "POST", body: new FormData(form) });
    let text = `Added ${r.accepted} photo${r.accepted === 1 ? "" : "s"}.`;
    if (r.rejected.length) text += " Skipped: " + r.rejected.map((x) => `${x.file} (${x.reason})`).join(", ");
    setMsg(msg, text, r.rejected.length ? "" : "ok");
    form.reset();
    $("#person-files").textContent = "No files selected";
    loadPeople();
  } catch (err) {
    setMsg(msg, err.message, "err");
  } finally {
    btn.disabled = false;
  }
});

// ---------- video ----------
const thr = $('#video-form [name=threshold]'), fps = $('#video-form [name=analyze_fps]');
thr.addEventListener("input", () => ($("#thr-val").textContent = Number(thr.value).toFixed(2)));
fps.addEventListener("input", () => ($("#fps-val").textContent = fps.value));

$("#video-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, btn = $("button", form), msg = $("#video-msg"), bar = $("#progress");
  btn.disabled = true;
  $("#video-result").classList.add("hidden");
  setMsg(msg, "Uploading…");
  try {
    const { job_id } = await api("/api/videos", { method: "POST", body: new FormData(form) });
    setMsg(msg, "Processing…");
    bar.classList.remove("hidden");
    const job = await poll(job_id, (p) => {
      $("div", bar).style.width = `${p * 100}%`;
      $("span", bar).textContent = `${Math.round(p * 100)}%`;
    });
    setMsg(msg, "Done.", "ok");
    showVideoResult(job);
  } catch (err) {
    setMsg(msg, err.message, "err");
  } finally {
    btn.disabled = false;
    bar.classList.add("hidden");
  }
});

async function poll(id, onProgress) {
  while (true) {
    const job = await api(`/api/jobs/${id}`);
    onProgress(job.progress || 0);
    if (job.status === "done") return job;
    if (job.status === "error") throw new Error(job.error || "Processing failed");
    await new Promise((r) => setTimeout(r, 800));
  }
}

function showVideoResult(job) {
  const r = job.result, player = $("#player");
  player.src = job.video;
  const base = job.video.replace("annotated.mp4", "");

  $("#summary").innerHTML = `
    <h3>${r.people.length ? `Found ${r.people.length} known ${r.people.length === 1 ? "person" : "people"}` : "No known people found"}</h3>
    ${r.people.map((p) => `
      <div class="stat">
        <img src="${base}${p.shot}" alt="">
        <span>
          <b><span class="dot" style="display:inline-block;background:${p.color}"></span> ${esc(p.name)}</b>
          <small>first at ${fmt(p.first_seen)} · on screen ~${p.screen_time.toFixed(1)} s · best match ${p.best_score}</small>
        </span>
      </div>`).join("")}
    <div class="stat"><span><small>Video ${fmt(r.duration)} · ${r.frames} frames · ${r.unknown_faces} unknown face track${r.unknown_faces === 1 ? "" : "s"}</small></span></div>`;

  const tl = $("#timeline");
  if (!r.people.length) {
    tl.innerHTML = `<div class="empty">Nobody from your list appeared in this video.</div>`;
  } else {
    tl.innerHTML = r.people.map((p) => `
      <div class="tl-row">
        <div class="tl-name">${esc(p.name)}</div>
        <div class="tl-track">
          ${p.segments.map(([s, e]) => `<div class="tl-seg" data-t="${s}" title="${fmt(s)}–${fmt(e)}"
            style="left:${(s / r.duration) * 100}%;width:${((e - s) / r.duration) * 100}%;background:${p.color}"></div>`).join("")}
          <div class="tl-cursor"></div>
        </div>
      </div>`).join("") +
      `<div class="tl-axis"><span>0:00</span><span>${fmt(r.duration / 2)}</span><span>${fmt(r.duration)}</span></div>`;
    tl.querySelectorAll(".tl-seg").forEach((seg) =>
      seg.addEventListener("click", () => { player.currentTime = +seg.dataset.t; player.play(); })
    );
    player.ontimeupdate = () =>
      tl.querySelectorAll(".tl-cursor").forEach((c) => (c.style.left = `${(player.currentTime / r.duration) * 100}%`));
  }
  $("#video-result").classList.remove("hidden");
  $("#video-result").scrollIntoView({ behavior: "smooth" });
}

// ---------- photo ----------
$("#photo-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, btn = $("button", form), msg = $("#photo-msg");
  btn.disabled = true;
  setMsg(msg, "Recognizing…");
  try {
    const fd = new FormData(form);
    fd.append("threshold", thr.value);
    const r = await api("/api/recognize/image", { method: "POST", body: fd });
    $("#photo-img").src = r.image;
    $("#photo-summary").innerHTML = `<h3>${r.faces.length} face${r.faces.length === 1 ? "" : "s"} found</h3>` +
      r.faces.map((f) => `<div class="stat"><span><b>${esc(f.name)}</b><small>similarity ${f.score}</small></span></div>`).join("");
    $("#photo-result").classList.remove("hidden");
    setMsg(msg, "");
  } catch (err) {
    setMsg(msg, err.message, "err");
  } finally {
    btn.disabled = false;
  }
});

loadPeople();

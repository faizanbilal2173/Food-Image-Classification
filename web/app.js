const $ = (id) => document.getElementById(id);

let currentBlob = null;
let stream = null;
let facingMode = "environment";

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    const tab = btn.dataset.tab;
    $("pane-upload").classList.toggle("hidden", tab !== "upload");
    $("pane-camera").classList.toggle("hidden", tab !== "camera");
    if (tab === "camera") startCamera();
    else stopCamera();
  })
);

// ---------- upload ----------
const drop = $("drop");
$("file").addEventListener("change", (e) => e.target.files[0] && setImage(e.target.files[0]));
$("file-capture").addEventListener("change", (e) => e.target.files[0] && setImage(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); })
);
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); })
);
drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) setImage(f);
});
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) setImage(item.getAsFile());
});

// ---------- camera ----------
async function startCamera() {
  const msg = $("cam-msg");
  msg.classList.remove("hidden");
  msg.textContent = "Starting camera…";
  if (!navigator.mediaDevices?.getUserMedia) {
    msg.textContent = "Camera access needs a secure page (https or localhost). Use “Upload photo” instead.";
    return;
  }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    $("video").srcObject = stream;
    msg.classList.add("hidden");
  } catch (err) {
    msg.textContent = `Could not open the camera (${err.name}). Allow camera access in your browser, or upload a photo instead.`;
  }
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
}

$("flip").addEventListener("click", () => {
  facingMode = facingMode === "environment" ? "user" : "environment";
  startCamera();
});

$("snap").addEventListener("click", () => {
  const v = $("video");
  if (!stream || !v.videoWidth) return;
  const c = $("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((blob) => {
    setImage(blob);
    stopCamera();
  }, "image/jpeg", 0.92);
});

// ---------- image state ----------
function setImage(blob) {
  currentBlob = blob;
  $("preview").src = URL.createObjectURL(blob);
  $("preview-wrap").classList.remove("hidden");
  $("pane-upload").classList.add("hidden");
  $("pane-camera").classList.add("hidden");
  $("analyze").disabled = false;
  analyze();
}

$("clear").addEventListener("click", () => {
  currentBlob = null;
  $("file").value = "";
  $("file-capture").value = "";
  $("preview-wrap").classList.add("hidden");
  $("result-card").classList.add("hidden");
  $("analyze").disabled = true;
  const tab = document.querySelector(".tab.active").dataset.tab;
  $(`pane-${tab}`).classList.remove("hidden");
  if (tab === "camera") startCamera();
});

// ---------- controls ----------
const portion = $("portion");
portion.addEventListener("input", () => ($("portion-val").textContent = `${(+portion.value).toFixed(2).replace(/0$/, "")}×`));
portion.addEventListener("change", () => currentBlob && analyze());
$("model").addEventListener("change", () => currentBlob && analyze());
$("analyze").addEventListener("click", analyze);

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    const sel = $("model");
    sel.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.name;
      const acc = m.test_acc != null ? ` · test acc ${(m.test_acc * 100).toFixed(1)}%` : "";
      opt.textContent = `${m.name} (${m.arch ?? "?"}, ${m.num_classes ?? "?"} dishes${acc})`;
      if (m.name === data.default) opt.selected = true;
      sel.appendChild(opt);
    }
    if (!data.models.length) showError("No trained model found on the server. Run train.py first.");
  } catch {
    showError("Could not reach the server.");
  }
}

// ---------- predict ----------
async function analyze() {
  if (!currentBlob) return;
  hideError();
  const btn = $("analyze");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Analyzing…';

  const form = new FormData();
  form.append("image", currentBlob, "photo.jpg");
  form.append("portion", portion.value);
  if ($("model").value) form.append("model", $("model").value);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`);
    render(data);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Estimate calories";
  }
}

function render(r) {
  $("r-label").textContent = r.label;
  $("r-kcal").textContent = Math.round(r.kcal);
  $("r-serving").textContent = `${(+portion.value)}× ${r.serving_desc} · ~${Math.round(r.serving_g)} g · ${r.kcal_per_100g} kcal/100 g`;
  const pct = (r.confidence * 100).toFixed(1);
  $("r-conf-bar").style.width = `${pct}%`;
  $("r-conf").textContent = `${pct}% confident`;
  $("r-warn").classList.toggle("hidden", r.confidence >= 0.4);

  const ul = $("r-topk");
  ul.innerHTML = "";
  for (const t of r.topk) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><span class="num">${(t.prob * 100).toFixed(1)}%</span><span class="num">${Math.round(t.kcal)} kcal</span><div class="bar"><div style="width:${t.prob * 100}%"></div></div>`;
    li.firstChild.textContent = t.label;
    ul.appendChild(li);
  }
  $("r-extra").textContent = `Probability-weighted estimate: ${Math.round(r.kcal_expected)} kcal · model ${r.model} (${r.num_classes} dishes)`;
  $("result-card").classList.remove("hidden");
  $("result-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showError(msg) { $("error").textContent = msg; $("error").classList.remove("hidden"); }
function hideError() { $("error").classList.add("hidden"); }

loadModels();

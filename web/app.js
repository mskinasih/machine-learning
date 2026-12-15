import { Classifier, handFeature, faceFeature } from "./classifier.js";

const V = "1.4.0";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${V}`;
const MODELS = "https://storage.googleapis.com/mediapipe-models";
const URLS = {
  hand: `${MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  face: `${MODELS}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
  embed: `${MODELS}/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite`,
};
const ROI = 0.72;
const CAPTURE_MS = 3000;
const FACE_DEFAULTS = ["Senang", "Sedih", "Terkejut", "Netral"];
const DEFAULT_LABELS = { object: ["Helm", "Botol minum"], gesture: ["Telapak terbuka", "Tangan mengepal"] };
const MAX = { object: 250, gesture: 400, face: 500 };
const INTERVAL = { object: 250, gesture: 200, face: 200 };
const EVERY = { object: 3, gesture: 2, face: 2 };

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const ctx = overlay.getContext("2d");
const crop = document.createElement("canvas");
crop.width = crop.height = 224;

const clf = {
  object: new Classifier(),
  gesture: new Classifier(),
  face: new Classifier({ requiredClasses: 4 }),
};
const rows = { object: [], gesture: [], face: [] };
const tasks = {};
let vision = null;
let tab = "object";
let capture = null;
let lastTime = -1;
const lastPredict = { object: 0, gesture: 0, face: 0 };
let reaction = { label: null, frames: 0, last: null, lastTime: 0 };
let stickerExpiry = 0;

const status = (t) => ($("status").textContent = t);

async function loadTask(kind) {
  if (tasks[kind]) return tasks[kind];
  status("Memuat model...");
  vision ??= await (async () => {
    const mod = await import(`${CDN}/vision_bundle.mjs`);
    const fileset = await mod.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
    return { mod, fileset };
  })();
  const { mod, fileset } = vision;
  const base = { modelAssetPath: URLS[kind === "object" ? "embed" : kind] };
  const make = {
    hand: () => mod.HandLandmarker.createFromOptions(fileset, { baseOptions: base, runningMode: "VIDEO", numHands: 1 }),
    face: () => mod.FaceLandmarker.createFromOptions(fileset, { baseOptions: base, runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true }),
    object: () => mod.ImageEmbedder.createFromOptions(fileset, { baseOptions: base, runningMode: "IMAGE", l2Normalize: true }),
  };
  tasks[kind] = await make[kind]();
  status("Model siap.");
  return tasks[kind];
}

function addRow(mode, label) {
  const row = { label };
  const el = document.createElement("div");
  el.className = "row";
  const input = document.createElement("input");
  input.value = label;
  input.maxLength = 40;
  input.addEventListener("change", () => {
    const next = input.value.trim();
    if (!next || rows[mode].some((r) => r !== row && r.label === next)) {
      input.value = row.label;
      return;
    }
    clf[mode].rename(row.label, next);
    row.label = next;
    refreshCounts(mode);
  });
  const rec = document.createElement("button");
  rec.textContent = "Rekam 3 dtk";
  rec.addEventListener("click", () => startCapture(mode, row));
  el.append(input, rec);
  if (mode !== "face") {
    const del = document.createElement("button");
    del.textContent = "✕";
    del.addEventListener("click", () => {
      clf[mode].remove(row.label);
      rows[mode] = rows[mode].filter((r) => r !== row);
      el.remove();
      refreshCounts(mode);
    });
    el.append(del);
  }
  row.el = el;
  rows[mode].push(row);
  $(`${mode}-rows`).append(el);
}

function refreshCounts(mode) {
  const c = clf[mode].counts();
  const text = Object.entries(c).map(([k, v]) => `${k}: ${v}`).join(" · ");
  $(`${mode}-counts`).textContent = text || `Belum ada sampel ${{ object: "benda", gesture: "gestur", face: "ekspresi wajah" }[mode]}.`;
}

async function startCamera() {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    await video.play();
    $("camera-btn").hidden = true;
    status("Kamera aktif.");
    requestAnimationFrame(loop);
  } catch (e) {
    status(`Kamera tidak dapat dibuka: ${e.message}. Pastikan izin kamera diberikan dan situs memakai HTTPS.`);
  }
}

async function startCapture(mode, row) {
  if (capture) return;
  if (!video.srcObject) return status("Hubungkan webcam terlebih dahulu.");
  const label = row.label.trim();
  if (!label) return status("Isi nama kelas terlebih dahulu.");
  try {
    await loadTask(mode === "object" ? "object" : mode);
  } catch (e) {
    return status(`Gagal memuat model: ${e.message}`);
  }
  if (mode !== "face") clf[mode].invalidate();
  capture = { mode, label, end: performance.now() + CAPTURE_MS, tick: 0, count: 0 };
  setBusy(true);
  status(`Mengambil sampel untuk kelas '${label}'.`);
}

function setBusy(busy) {
  document.querySelectorAll(".row button, [data-train], .add").forEach((b) => (b.disabled = busy));
}

function finishCapture() {
  const { mode, label, count } = capture;
  capture = null;
  setBusy(false);
  const p = $(`${mode}-progress`);
  p.value = 100;
  refreshCounts(mode);
  if (count === 0 && mode !== "object")
    status(`${mode === "gesture" ? "Tangan" : "Wajah"} tidak terdeteksi. Coba ulangi dengan posisi lebih jelas.`);
  else status(`Pengambilan sampel '${label}' selesai: ${count} sampel baru.`);
}

function objectFeature() {
  const w = video.videoWidth, h = video.videoHeight;
  const side = Math.max(32, Math.floor(Math.min(w, h) * ROI));
  crop.getContext("2d").drawImage(video, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 224, 224);
  return tasks.object.embed(crop).embeddings[0].floatEmbedding;
}

function show(target, pred, subject) {
  $(target).textContent =
    !pred || pred.confidence < 0.55
      ? `${subject}: belum yakin.`
      : `${subject}: ${pred.label} (${Math.round(pred.confidence * 100)}%)`;
}

function drawPoints(points, r = 3) {
  ctx.fillStyle = "#4fffa0";
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x * overlay.width, p.y * overlay.height, r, 0, 7);
    ctx.fill();
  }
}

const REACTIONS = [
  [["telapak", "terbuka", "open", "wave"], "👋", "HELLO!"],
  [["mengep", "kepal", "fist", "power"], "😎", "POWER MODE!"],
  [["jempol", "thumb", "like", "bagus"], "👍", "NICE!"],
  [["peace", "victory", "dua jari"], "✌️", "PEACE!"],
];

function react(pred, now) {
  const reset = () => (reaction.label = null, reaction.frames = 0);
  if (!pred || pred.confidence < 0.68 || pred.label === reaction.last) return reset();
  if (pred.label === reaction.label) reaction.frames++;
  else (reaction.label = pred.label, reaction.frames = 1);
  if (reaction.frames < 3 || now - reaction.lastTime < 1250) return;
  reaction = { label: null, frames: 0, last: pred.label, lastTime: now };
  if (!$("feedback").checked) return;
  const low = pred.label.toLowerCase();
  const [, emoji, head] = REACTIONS.find(([w]) => w.some((x) => low.includes(x))) ?? [0, "🎉", "GESTURE DETECTED!"];
  const s = $("sticker");
  s.textContent = "";
  const big = document.createElement("div");
  big.style.fontSize = "34px";
  big.textContent = emoji;
  const t = document.createElement("div");
  t.textContent = head;
  const sub = document.createElement("small");
  sub.textContent = `AI: ${pred.label}`;
  s.append(big, t, sub);
  s.hidden = false;
  stickerExpiry = now + 2000;
}

function step(now) {
  const mode = tab;
  const task = tasks[mode];
  if (!task) return;
  const trained = clf[mode].isTrained;
  let feature = null;
  const ts = Math.round(now);
  if (mode === "object") {
    const s = Math.min(overlay.width, overlay.height) * ROI;
    ctx.strokeStyle = "#ffd24f";
    ctx.lineWidth = 3;
    ctx.strokeRect((overlay.width - s) / 2, (overlay.height - s) / 2, s, s);
    if (capture || (trained && now - lastPredict.object >= INTERVAL.object)) feature = objectFeature();
  } else if (mode === "gesture") {
    const r = task.detectForVideo(video, ts);
    if (r.landmarks?.length) (feature = handFeature(r.landmarks[0]), drawPoints(r.landmarks[0]));
  } else {
    const r = task.detectForVideo(video, ts);
    if (r.faceBlendshapes?.length && r.faceLandmarks?.length) {
      feature = faceFeature(r.faceBlendshapes[0].categories);
      drawPoints([10, 152, 33, 263, 61, 291, 1, 199, 0, 17].map((i) => r.faceLandmarks[0][i]));
    }
  }

  if (capture?.mode === mode) {
    capture.tick++;
    if (capture.tick % EVERY[mode] === 0 && feature) {
      clf[mode].addFeature(capture.label, feature, MAX[mode]);
      capture.count++;
    }
    const left = Math.max(0, capture.end - now);
    $(`${mode}-progress`).value = Math.min(100, (1 - left / CAPTURE_MS) * 100);
    if (now >= capture.end) finishCapture();
    return;
  }
  if (!trained) return;
  const out = { object: "object-result", gesture: "gesture-result", face: "face-result" }[mode];
  const subj = { object: "Benda", gesture: "Gestur", face: "Ekspresi" }[mode];
  if (!feature) {
    if (mode !== "object")
      $(out).textContent = mode === "gesture"
        ? "Tangan belum terdeteksi. Tunjukkan satu tangan ke kamera."
        : "Wajah belum terdeteksi. Posisikan wajah di depan kamera.";
    return;
  }
  if (now - lastPredict[mode] < INTERVAL[mode]) return;
  lastPredict[mode] = now;
  const pred = clf[mode].predict(feature);
  show(out, pred, subj);
  if (mode === "gesture") react(pred, now);
}

function loop(now) {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastTime) return;
  lastTime = video.currentTime;
  if (overlay.width !== video.videoWidth) (overlay.width = video.videoWidth, overlay.height = video.videoHeight);
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  try {
    step(now);
  } catch (e) {
    status(`Pemrosesan bermasalah: ${e.message}`);
    capture = null;
    setBusy(false);
  }
  if (now >= stickerExpiry) $("sticker").hidden = true;
}

function train(mode) {
  const labels = rows[mode].map((r) => r.label.trim());
  const subject = { object: "benda", gesture: "gestur", face: "ekspresi" }[mode];
  if (!labels.every(Boolean) || new Set(labels).size !== labels.length)
    return status("Isi nama kelas yang berbeda dan tidak kosong.");
  const have = [...clf[mode].samples.keys()];
  if (have.length !== labels.length || !labels.every((l) => have.includes(l)))
    return status("Ambil sampel untuk semua kelas. Nama kelas harus sama dengan nama yang dipakai saat merekam.");
  try {
    clf[mode].train();
  } catch (e) {
    return status(`Model ${subject} belum siap: ${e.message}`);
  }
  $(`${mode}-result`).textContent = `Model ${subject} berhasil dilatih dengan ${labels.length} kelas: ${labels.join(", ")}.`;
  status(`Model ${subject} selesai dilatih (hanya di browser ini).`);
}

function init() {
  DEFAULT_LABELS.object.forEach((l) => addRow("object", l));
  DEFAULT_LABELS.gesture.forEach((l) => addRow("gesture", l));
  FACE_DEFAULTS.forEach((l) => addRow("face", l));
  $("camera-btn").addEventListener("click", startCamera);
  document.querySelectorAll("[data-add]").forEach((b) =>
    b.addEventListener("click", () => {
      const m = b.dataset.add;
      let i = rows[m].length + 1;
      while (rows[m].some((r) => r.label === `Kelas ${i}`)) i++;
      addRow(m, `Kelas ${i}`);
    }));
  document.querySelectorAll("[data-train]").forEach((b) => b.addEventListener("click", () => train(b.dataset.train)));
  document.querySelectorAll("[data-clear]").forEach((b) =>
    b.addEventListener("click", () => {
      clf[b.dataset.clear].clear();
      refreshCounts(b.dataset.clear);
      $(`${b.dataset.clear}-result`).textContent = "Model dihapus.";
    }));
  document.querySelectorAll("#tabs button").forEach((b) =>
    b.addEventListener("click", async () => {
      if (capture) return;
      tab = b.dataset.tab;
      document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
      document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== `tab-${tab}`));
      try {
        await loadTask(tab);
      } catch (e) {
        status(`Gagal memuat model: ${e.message}`);
      }
    }));
  loadTask("object").catch((e) => status(`Gagal memuat model: ${e.message}`));
}

init();

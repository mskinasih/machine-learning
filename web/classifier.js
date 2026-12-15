const K = 5;

export class Classifier {
  constructor({ minPerClass = 10, requiredClasses = null, minClasses = 2 } = {}) {
    Object.assign(this, { minPerClass, requiredClasses, minClasses });
    this.samples = new Map();
    this.model = null;
  }

  get isTrained() {
    return this.model !== null;
  }

  addFeature(label, feature, maxSamples = 300) {
    label = label.trim();
    if (!label) throw new Error("Nama kelas tidak boleh kosong.");
    const list = this.samples.get(label) ?? [];
    if (list.length < maxSamples) list.push(Float32Array.from(feature));
    this.samples.set(label, list);
  }

  clear() {
    this.samples.clear();
    this.model = null;
  }

  invalidate() {
    this.model = null;
  }

  rename(from, to) {
    if (from !== to && this.samples.has(from)) {
      this.samples.set(to, this.samples.get(from));
      this.samples.delete(from);
    }
    this.model = null;
  }

  remove(label) {
    this.samples.delete(label);
    this.model = null;
  }

  counts() {
    return Object.fromEntries([...this.samples].map(([k, v]) => [k, v.length]));
  }

  train() {
    const labels = [...this.samples.keys()];
    if (this.requiredClasses !== null && labels.length !== this.requiredClasses)
      throw new Error(`Model ini membutuhkan tepat ${this.requiredClasses} kelas berbeda.`);
    if (labels.length < this.minClasses)
      throw new Error(`Tambahkan minimal ${this.minClasses} kelas yang berbeda sebelum training.`);
    const counts = this.counts();
    const small = labels.filter((l) => counts[l] < this.minPerClass);
    if (small.length)
      throw new Error(
        `Setiap kelas membutuhkan minimal ${this.minPerClass} sampel. Tambahkan sampel untuk: ` +
          small.map((l) => `${l}: ${counts[l]} sampel`).join(", ") + ".",
      );

    const rows = [];
    const ys = [];
    for (const l of labels) for (const f of this.samples.get(l)) (rows.push(f), ys.push(l));
    const dim = rows[0].length;
    const mean = new Float32Array(dim);
    const std = new Float32Array(dim);
    for (const r of rows) for (let i = 0; i < dim; i++) mean[i] += r[i] / rows.length;
    for (const r of rows) for (let i = 0; i < dim; i++) std[i] += (r[i] - mean[i]) ** 2 / rows.length;
    for (let i = 0; i < dim; i++) std[i] = Math.sqrt(std[i]) < 1e-6 ? 1 : Math.sqrt(std[i]);
    const xs = rows.map((r) => r.map((v, i) => (v - mean[i]) / std[i]));
    this.model = { mean, std, xs, ys };
    return { labels, counts };
  }

  predict(feature) {
    if (!this.model) return null;
    const { mean, std, xs, ys } = this.model;
    const q = Float32Array.from(feature, (v, i) => (v - mean[i]) / std[i]);
    const nearest = xs
      .map((x, j) => {
        let d = 0;
        for (let i = 0; i < q.length; i++) d += (x[i] - q[i]) ** 2;
        return [d, ys[j]];
      })
      .sort((a, b) => a[0] - b[0])
      .slice(0, K);
    const votes = new Map();
    for (const [, y] of nearest) votes.set(y, (votes.get(y) ?? 0) + 1);
    const [label, n] = [...votes].sort((a, b) => b[1] - a[1])[0];
    return { label, confidence: n / nearest.length };
  }
}

export function handFeature(landmarks) {
  if (landmarks.length !== 21) throw new Error("Landmark tangan tidak berjumlah 21 titik.");
  const w = landmarks[0];
  const pts = landmarks.map((p) => [p.x - w.x, p.y - w.y, p.z - w.z]);
  let scale = Math.hypot(pts[9][0], pts[9][1]);
  if (scale < 1e-5) scale = 1;
  return Float32Array.from(pts.flat(), (v) => Math.max(-5, Math.min(5, v / scale)));
}

export function faceFeature(categories) {
  const ordered = categories
    .map((c, i) => [c.index >= 0 ? c.index : i, c.score])
    .sort((a, b) => a[0] - b[0]);
  if (ordered.length !== 52)
    throw new Error(`MediaPipe mengembalikan ${ordered.length} blendshape; aplikasi membutuhkan 52.`);
  return Float32Array.from(ordered, ([, s]) => Math.max(0, Math.min(1, s)));
}

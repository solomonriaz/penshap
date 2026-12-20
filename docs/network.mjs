// Lightweight inference for the trained model. Layers are decoded once at
// startup. All inference, including the stroke explanations, runs locally.

const P = 24;
const array = (n) => new Float64Array(n);
const f32 = Math.fround;

// Uniform arc-length interpolation within one stroke, including both endpoints.
function sample(path) {
  const lo = [Infinity, Infinity],
    hi = [-Infinity, -Infinity];
  const arc = array(path.length);
  for (let i = 0; i < path.length; i++) {
    const p = path[i];
    if (i)
      arc[i] =
        arc[i - 1] + Math.hypot(p[0] - path[i - 1][0], p[1] - path[i - 1][1]);
    for (let d = 0; d < 2; d++) {
      lo[d] = Math.min(lo[d], p[d]);
      hi[d] = Math.max(hi[d], p[d]);
    }
  }
  const length = arc.at(-1);
  let j = 1;
  const points = Array.from({ length: P }, (_, k) => {
    const t = (length * k) / (P - 1);
    while (j < path.length - 1 && arc[j] < t) j++;
    if (j === path.length) return path[0].map(f32);
    const a = path[j - 1],
      b = path[j],
      s = (t - arc[j - 1]) / (arc[j] - arc[j - 1] || 1);
    return a.map((v, d) => f32(v + s * (b[d] - v)));
  });
  return { points, lo: lo.map(f32), hi: hi.map(f32), length: f32(length) };
}

// Use the same descriptors as penshap/features.py. Normalization is frozen
// for all subsets of a drawing so erasing a path does not move its neighbors.
export function encode(paths) {
  if (!paths.length) return [];
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity;
  for (const path of paths)
    for (const [x, y] of path) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
  const width = Math.max(x1 - x0, y1 - y0) || 1;
  const rows = paths.map((path) =>
    sample(
      path.map(([x, y]) => [
        ((x - x0) / width) * 255,
        ((y - y0) / width) * 255,
      ]),
    ),
  );
  const min = [0, 1].map((d) => Math.min(...rows.map((r) => r.lo[d])));
  const max = [0, 1].map((d) => Math.max(...rows.map((r) => r.hi[d])));
  const center = min.map((v, d) => f32((v + max[d]) / 2));
  const span = f32(Math.max(1e-6, ...max.map((v, d) => v - min[d])));
  return rows.map(({ points, lo, hi, length }) => {
    const mid = lo.map((v, d) => f32((v + hi[d]) / 2));
    const size = hi.map((v, d) => f32(v - lo[d]));
    const local = f32(Math.max(span * 0.02, ...size));
    const len = f32(Math.max(length, span * 0.001));
    const global = points.map((pt) =>
      pt.map((v, d) => f32(f32(v - center[d]) * f32(2 / span))),
    );
    const mean = [0, 1].map((d) => global.reduce((a, p) => a + p[d], 0) / P);
    const sd = mean.map((m, d) =>
      Math.sqrt(global.reduce((a, p) => a + (p[d] - m) ** 2, 0) / P),
    );
    const delta = points.at(-1).map((v, d) => v - points[0][d]);
    return Float32Array.from([
      ...points.flatMap((pt) =>
        pt.map((v, d) => f32(v - mid[d]) * f32(2 / local)),
      ),
      ...points
        .slice(1)
        .flatMap((pt, i) =>
          pt.map((v, d) => f32(v - points[i][d]) * f32((P - 1) / len)),
        ),
      ...mid.map((v, d) => (2 * (v - center[d])) / span),
      ...size.map((v) => v / span),
      ...size.map((v) => v / local),
      ...size.map((v) => v / len),
      ...global[0],
      ...global.at(-1),
      Math.min(len / span, 6),
      Math.hypot(...delta) / len,
      ...mean,
      ...sd,
    ]);
  });
}

function parameters(meta, buffer) {
  if (meta.version !== 1 || meta.points !== P || meta.features !== 112)
    throw Error("Unknown model version");
  const params = {};
  for (const { name, offset, shape, encoding } of meta.tensors) {
    const rows = shape[0],
      cols = shape[1] ?? 1,
      count = rows * cols;
    if (encoding === "f32") {
      params[name] = new Float32Array(buffer, offset, count);
    } else if (encoding === "i8") {
      const values = new Int8Array(buffer, offset, count);
      const scales = new Float32Array(buffer, offset + count, rows);
      const decoded = array(count);
      for (let i = 0; i < count; i++)
        decoded[i] = values[i] * scales[Math.floor(i / cols)];
      params[name] = decoded;
    } else throw Error("Unsupported weight format");
  }
  return params;
}

function dense(params, prefix, input) {
  const w = params[prefix + ".weight"],
    b = params[prefix + ".bias"];
  const y = array(b.length);
  for (let r = 0, at = 0; r < y.length; r++) {
    let s = b[r];
    for (let c = 0; c < input.length; c++) s += input[c] * w[at++];
    y[r] = s;
  }
  return y;
}

function normalizeAndActivate(x, w, b) {
  let mean = 0,
    variance = 0;
  for (let i = 0; i < x.length; i++) mean += x[i] / x.length;
  for (let i = 0; i < x.length; i++) variance += (x[i] - mean) ** 2 / x.length;
  const scale = 1 / Math.sqrt(variance + 1e-5);
  for (let i = 0; i < x.length; i++) {
    const t = (x[i] - mean) * scale * w[i] + b[i];
    x[i] = t / (1 + Math.exp(-t));
  }
}

export function network(meta, buffer) {
  const params = parameters(meta, buffer);
  const { labels, temperature } = meta;
  const d = params["encoder.9.bias"].length / 2;
  const weight = params["readout.weight"],
    bias = params["readout.bias"];
  function prepare(paths) {
    const scale = 1 / Math.sqrt(paths.length);
    return encode(paths).map((x) => {
      for (const i of [0, 3, 6]) {
        x = dense(params, "encoder." + i, x);
        normalizeAndActivate(
          x,
          params["encoder." + (i + 1) + ".weight"],
          params["encoder." + (i + 1) + ".bias"],
        );
      }
      const v = dense(params, "encoder.9", x);
      return {
        m: v.slice(0, d).map((t) => Math.max(t, 0)),
        u: v.slice(d).map((t) => Math.tanh(t) * scale),
      };
    });
  }

  function predict(rows) {
    const pooled = array(3 * d);
    for (const { m, u } of rows) {
      for (let j = 0; j < d; j++) {
        pooled[j] = Math.max(pooled[j], m[j]);
        pooled[j + d] += u[j];
      }
    }
    for (let j = 0; j < d; j++) pooled[j + 2 * d] = pooled[j + d] ** 2;
    const logits = dense(params, "readout", pooled).map((v) => v / temperature);
    const best = Math.max(...logits),
      p = logits.map((v) => Math.exp(v - best));
    const sum = p.reduce((a, b) => a + b, 0);
    const order = labels.map((_, i) => i).sort((i, j) => p[j] - p[i]);
    return { logits, probabilities: p.map((v) => v / sum), order };
  }

  function contrast(a, b) {
    const weights = array(3 * d);
    for (let i = 0; i < 3 * d; i++)
      weights[i] =
        (weight[a * 3 * d + i] - weight[b * 3 * d + i]) / temperature;
    return { weights, base: (bias[a] - bias[b]) / temperature };
  }

  function explain(rows, a, b) {
    const n = rows.length,
      { weights: w, base } = contrast(a, b);
    const phi = array(n),
      without = array(n).fill(base);
    let margin = base;
    const order = rows.map((_, i) => i);
    for (let j = 0; j < d; j++) {
      // Each successive height increment belongs to all paths reaching it.
      order.sort((a, b) => rows[a].m[j] - rows[b].m[j]);
      let prev = 0,
        shared = 0,
        sum = 0;
      for (let rank = 0; rank < n; rank++) {
        const i = order[rank],
          value = rows[i].m[j];
        shared += (value - prev) / (n - rank);
        phi[i] += w[j] * shared;
        prev = value;
        sum += rows[i].u[j];
      }
      const second = n > 1 ? rows[order[n - 2]].m[j] : 0;
      const linear = w[j + d],
        quad = w[j + 2 * d];
      margin += w[j] * prev + linear * sum + quad * sum * sum;
      for (let i = 0; i < n; i++) {
        const u = rows[i].u[j],
          other = sum - u;
        // Split every pair interaction in the square equally.
        phi[i] += u * (linear + sum * quad);
        without[i] +=
          w[j] * (i === order[n - 1] ? second : prev) +
          other * (linear + quad * other);
      }
    }
    return { base, margin, phi, without };
  }

  // Return the strongest reversal using the fewest removals, up to two.
  // Three largest values per channel suffice for every pair deletion.
  function flip(rows, a, b, game = explain(rows, a, b)) {
    const { margin, without } = game,
      direction = Math.sign(margin);
    let best = 0,
      answer = [];
    if (rows.length < 2 || !direction) return answer;
    without.forEach((z, i) => {
      if (z * direction < best) {
        best = z * direction;
        answer = [i];
      }
    });
    if (answer.length || rows.length < 3) return answer;
    const { weights: w, base } = contrast(a, b);
    const info = Array.from({ length: d }, (_, j) => {
      const order = rows
        .map((_, i) => i)
        .sort((l, r) => rows[r].m[j] - rows[l].m[j]);
      const total = rows.reduce((v, row) => v + row.u[j], 0);
      return { top: order.slice(0, 3), total };
    });
    for (let l = 0; l < rows.length; l++)
      for (let r = l + 1; r < rows.length; r++) {
        let z = base;
        for (let j = 0; j < d; j++) {
          const { top, total } = info[j];
          let k = 0;
          while (top[k] === l || top[k] === r) k++;
          const sum = total - rows[l].u[j] - rows[r].u[j];
          z += rows[top[k]].m[j] * w[j] + sum * (w[j + d] + sum * w[j + 2 * d]);
        }
        if (z * direction < best) {
          best = z * direction;
          answer = [l, r];
        }
      }
    return answer;
  }

  return { labels, prepare, predict, explain, flip };
}

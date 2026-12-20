import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { network } from "../docs/network.mjs";

const data = (name) =>
  fs.readFileSync(new URL("../docs/" + name, import.meta.url));
const bytes = data("weights.bin");
const model = network(
  JSON.parse(data("model.json")),
  bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length),
);
const gallery = JSON.parse(data("examples.json"));

test("every prompt has a distinct held-out example", () => {
  assert.deepEqual(
    gallery.map((e) => e.label),
    model.labels,
  );
  assert.equal(new Set(gallery.map((e) => e.id)).size, 32);
});

test("find a flip agrees with exhaustive single and pair deletions", () => {
  const lengths = new Set();
  for (const { paths, label } of gallery) {
    const rows = model.prepare(paths);
    const { order, logits } = model.predict(rows);
    const [a, b] = order;
    assert.equal(model.labels[a], label);
    const direction = Math.sign(logits[a] - logits[b]);
    const margin = (omit) => {
      const { logits: z } = model.predict(
        rows.filter((_, k) => !omit.includes(k)),
      );
      return direction * (z[a] - z[b]);
    };
    const choices = [];
    if (rows.length > 1) {
      for (let i = 0; i < rows.length; i++) choices.push([i]);
    }
    if (rows.length > 2) {
      for (let i = 0; i < rows.length; i++)
        for (let j = i + 1; j < rows.length; j++) choices.push([i, j]);
    }
    const best = choices
      .map((ids) => ({ ids, score: margin(ids) }))
      .filter((c) => c.score < 0)
      .sort((x, y) => x.ids.length - y.ids.length || x.score - y.score)[0];
    const answer = model.flip(rows, a, b);
    lengths.add(answer.length);
    assert.equal(answer.length, best?.ids.length ?? 0, label);
    if (best) assert.ok(Math.abs(margin(answer) - best.score) < 1e-8, label);
    assert.deepEqual(model.flip(rows, b, a), answer, label);
  }
  assert.deepEqual([...lengths].sort(), [0, 1, 2]);
});

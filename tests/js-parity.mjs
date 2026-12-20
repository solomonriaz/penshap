import fs from "node:fs";
import { network } from "../docs/network.mjs";
const root = new URL(
  process.argv[2] === "adapted" ? "../docs/adapted/" : "../docs/",
  import.meta.url,
);
const json = (name) =>
  JSON.parse(fs.readFileSync(new URL(name + ".json", root)));
const weights = fs.readFileSync(new URL("weights.bin", root));
const buffer = weights.buffer.slice(
  weights.byteOffset,
  weights.byteOffset + weights.byteLength,
);
const net = network(json("model"), buffer);
const sketches = JSON.parse(fs.readFileSync(0, "utf-8"));
const results = sketches.map((paths) => {
  const rows = net.prepare(paths);
  const { logits, order, probabilities } = net.predict(rows);
  const [a, b] = order;
  const { base, margin, phi, without } = net.explain(rows, a, b);
  const masks = rows.map((_, i) => {
    const z = net.predict(rows.filter((_, j) => i !== j)).logits;
    return z[a] - z[b];
  });
  return {
    logits: [...logits],
    probabilities: [...probabilities],
    base,
    margin,
    phi: [...phi],
    without: [...without],
    masks,
  };
});
console.log(JSON.stringify(results));

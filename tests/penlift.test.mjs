import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { length, bisect, intervention } from "../docs/penlift.mjs";

const gallery = JSON.parse(
  fs.readFileSync(new URL("../docs/examples.json", import.meta.url)),
);
const total = (paths) => paths.map(length).reduce((a, b) => a + b, 0);

test("bisect at a vertex or between vertices, and preserve dots", () => {
  assert.deepEqual(
    bisect([
      [1, 2],
      [2, 2],
      [2, 3],
    ]),
    [
      [
        [1, 2],
        [2, 2],
      ],
      [
        [2, 2],
        [2, 3],
      ],
    ],
  );
  assert.deepEqual(
    bisect([
      [1, 2],
      [4, 2],
    ]),
    [
      [
        [1, 2],
        [2.5, 2],
      ],
      [
        [2.5, 2],
        [4, 2],
      ],
    ],
  );
  assert.deepEqual(bisect([[1, 2]]), [[[1, 2]]]);
});

test("every gallery intervention preserves arc length and the input", () => {
  for (const { paths } of gallery) {
    const original = structuredClone(paths);
    for (const mode of ["all", "reverse", "longest"]) {
      const changed = intervention(paths, mode);
      assert.ok(Math.abs(total(paths) - total(changed.paths)) < 1e-8);
      assert.equal(changed.paths.length, paths.length + changed.cuts.length);
      if (mode === "reverse")
        assert.deepEqual(intervention(changed.paths, mode).paths, original);
      if (mode === "longest") assert.equal(changed.cuts.length, 1);
      assert.deepEqual(paths, original);
    }
  }
});

// Change the segmentation of a trajectory while keeping its polyline fixed.
export function length(path) {
  let total = 0;
  for (let i = 1; i < path.length; i++)
    total += Math.hypot(
      path[i][0] - path[i - 1][0],
      path[i][1] - path[i - 1][1],
    );
  return total;
}

export function bisect(path) {
  const goal = length(path) / 2;
  if (!goal) return [path];
  let before = 0;
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1],
      b = path[i];
    const step = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (before + step === goal) return [path.slice(0, i + 1), path.slice(i)];
    if (before + step > goal) {
      const t = (goal - before) / step;
      const joint = a.map((v, j) => v + t * (b[j] - v));
      return [
        [...path.slice(0, i), joint],
        [joint, ...path.slice(i)],
      ];
    }
    before += step;
  }
  return [path];
}

export function intervention(paths, mode) {
  if (mode === "reverse")
    return { paths: paths.map((p) => p.slice().reverse()), cuts: [] };
  const lengths = paths.map(length);
  const longest = lengths.indexOf(Math.max(...lengths));
  const cuts = [];
  const edited = paths.flatMap((path, i) => {
    if (mode === "longest" && i !== longest) return [path];
    const parts = bisect(path);
    if (parts.length > 1) cuts.push(parts[1][0]);
    return parts;
  });
  return { paths: edited, cuts };
}

import { network } from "./network.mjs";
import { intervention } from "./penlift.mjs";

const $ = (id) => document.getElementById(id);
const title = (s) => s[0].toUpperCase() + s.slice(1);
const icon = (name) =>
  `<svg aria-hidden="true" class="${name === "eye" || name === "hide" ? "eye" : ""}"><use href="#i-${name}"/></svg>`;
const pathD = (path) =>
  "M" +
  path.map((p) => p.map((v) => +v.toFixed(2)).join(" ")).join("L") +
  (path.length === 1 ? "l.01 .01" : "");
const pct = (p) =>
  p < 0.0005 ? "<0.1%" : p > 0.9995 ? ">99.9%" : (100 * p).toFixed(1) + "%";
const ink = $("ink");
const colors = ["#284fe1", "#e45b2d"];
const samples = [
  "cat",
  "bicycle",
  "flower",
  "pizza",
  "light bulb",
  "sailboat",
  "umbrella",
];
const MAX_PATHS = 128;

function fit(paths, width, height, fill = 0.84) {
  const all = paths.flat();
  let x1 = Infinity,
    y1 = Infinity,
    x2 = -Infinity,
    y2 = -Infinity;
  for (const [x, y] of all) {
    x1 = Math.min(x, x1);
    y1 = Math.min(y, y1);
    x2 = Math.max(x, x2);
    y2 = Math.max(y, y2);
  }
  const scale =
    fill *
    Math.min(
      width / Math.max(0.001, x2 - x1),
      height / Math.max(0.001, y2 - y1),
    );
  return paths.map((path) =>
    path.map(([x, y]) => [
      (x - (x1 + x2) / 2) * scale + width / 2,
      (y - (y1 + y2) / 2) * scale + height / 2,
    ]),
  );
}

function thumbnail(paths, size = 280) {
  const d = fit(paths, size, size, 0.86).map(pathD).join("");
  return `<svg aria-hidden="true" viewBox="0 0 ${size} ${size}"><path d="${d}"/></svg>`;
}

for (const element of document.querySelectorAll("dialog")) {
  element.querySelector(".close").onclick = () => element.close();
  element.addEventListener("click", (event) => {
    if (event.target !== element) return;
    const r = element.getBoundingClientRect();
    if (
      event.clientX < r.left ||
      event.clientX > r.right ||
      event.clientY < r.top ||
      event.clientY > r.bottom
    )
      element.close();
  });
}
for (const id of ["help", "explain"])
  $(id).onclick = () => $("method").showModal();
for (const id of ["browse", "category-list"])
  $(id).onclick = () => $("gallery").showModal();

async function init() {
  async function fetchAsset(path, binary = false) {
    const response = await fetch(new URL(path, import.meta.url));
    if (!response.ok) throw Error("Could not load " + path);
    return binary ? response.arrayBuffer() : response.json();
  }
  async function loadModel(prefix = "") {
    const [model, weights] = await Promise.all([
      fetchAsset(prefix + "model.json"),
      fetchAsset(prefix + "weights.bin", true),
    ]);
    if (globalThis.crypto?.subtle) {
      const hash = await crypto.subtle.digest("SHA-256", weights);
      const hex = Array.from(new Uint8Array(hash), (byte) =>
        byte.toString(16).padStart(2, "0"),
      ).join("");
      if (hex !== model.sha256)
        throw Error("Model and weights differ. Please reload.");
    }
    return network(model, weights);
  }
  const [net, examples] = await Promise.all([
    loadModel(),
    fetchAsset("examples.json"),
  ]);
  const names = net.labels;
  let state = {
    paths: [],
    hidden: [],
    tool: "inspect",
    sample: null,
    rival: null,
  };
  const history = [],
    future = [];
  const embeddings = new WeakMap();
  let draft = null,
    frameId = 0,
    prepared = [],
    active = [],
    pair = [],
    selected,
    values,
    explanation;
  const description = $("insight");

  let adapted,
    loadFailed = false,
    liftSource = "current",
    variant = "all";

  function updateLifts() {
    const original =
      liftSource === "current"
        ? state.paths
        : examples.find((s) => s.label === liftSource).paths;
    const paths = fit(original, 300, 156, 0.8);
    const alt = intervention(paths, variant);
    document
      .querySelectorAll("[data-demo]")
      .forEach((b) =>
        b.setAttribute("aria-pressed", b.dataset.demo === liftSource),
      );
    document
      .querySelectorAll("[data-variant]")
      .forEach((b) =>
        b.setAttribute("aria-pressed", b.dataset.variant === variant),
      );
    $("pair-of-drawings").innerHTML = [paths, alt.paths]
      .map((strokes, i) => {
        const markers =
          variant === "reverse" ? strokes.map((p) => p[0]) : i ? alt.cuts : [];
        const ink = strokes.map(pathD).join("");
        return `<figure>
        <svg viewBox="0 0 300 156" aria-hidden="true">
          <path d="${ink}"/>
          ${markers.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.5"/>`).join("")}
        </svg>
        <figcaption>${i ? "After" : "Before"} · ${strokes.length} stroke${strokes.length === 1 ? "" : "s"}</figcaption></figure>`;
      })
      .join("");
    $("key").textContent =
      variant === "reverse"
        ? "Dots mark the starting point of each path."
        : "Rings mark new pen lifts.";
    const results = [
      ["Original", net],
      ["Adapted", adapted],
    ];
    $("lift-results").querySelector("tbody").innerHTML = results
      .map(([name, model]) => {
        let winner;
        if (!model)
          return `<tr><th>${name}</th><td colspan="2">${loadFailed ? "Model unavailable" : "Loading model…"}</td></tr>`;
        return (
          `<tr><th>${name}</th>` +
          [paths, alt.paths]
            .map((drawing, i) => {
              const { order, probabilities } = model.predict(
                model.prepare(drawing),
              );
              const changed = i === 1 && winner !== order[0];
              winner = order[0];
              return `<td class="${changed ? "changed" : ""}">${title(names[winner])} <span>${pct(probabilities[winner])}</span></td>`;
            })
            .join("") +
          "</tr>"
        );
      })
      .join("");
  }
  $("lift").onclick = async () => {
    liftSource = "current";
    variant = "all";
    loadFailed = false;
    updateLifts();
    $("experiment").showModal();
    if (!adapted) {
      try {
        adapted = await loadModel("adapted/");
      } catch {
        loadFailed = true;
      }
      updateLifts();
    }
  };
  document.querySelectorAll("[data-demo]").forEach(
    (b) =>
      (b.onclick = () => {
        liftSource = b.dataset.demo;
        updateLifts();
      }),
  );
  document.querySelectorAll("[data-variant]").forEach(
    (b) =>
      (b.onclick = () => {
        variant = b.dataset.variant;
        updateLifts();
      }),
  );

  function change(next, remember = true) {
    if (remember) {
      history.push(state);
      if (history.length > 80) history.shift();
      future.length = 0;
    }
    state = { ...state, ...next };
    render();
  }
  function undo(stack, reverse) {
    if (!stack.length || draft) return;
    reverse.push(state);
    state = stack.pop();
    render();
  }
  $("undo").onclick = () => undo(history, future);
  $("redo").onclick = () => undo(future, history);
  document.addEventListener("keydown", (event) => {
    if (
      document.querySelector("dialog[open]") ||
      event.target.tagName === "SELECT"
    )
      return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) undo(future, history);
      else undo(history, future);
    }
  });

  function example(label, remember = true) {
    const entry = examples.find((s) => s.label === label);
    $("gallery").close();
    change(
      {
        paths: fit(entry.paths, 640, 380, 0.8),
        tool: "inspect",
        sample: label,
        source: entry.id,
        hidden: [],
        rival: null,
      },
      remember,
    );
    $("contributions").scrollTop = 0;
  }
  for (const [id, items] of [
    ["quick", samples],
    ["samples", names],
  ]) {
    for (const label of items) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      button.title = title(label);
      button.setAttribute("aria-label", "Load " + label);
      button.dataset.label = label;
      button.innerHTML =
        thumbnail(examples.find((s) => s.label === label).paths) +
        (id === "samples" ? `<span>${title(label)}</span>` : "");
      button.onclick = () => example(label);
      $(id).append(button);
    }
  }
  $("new").onclick = () =>
    change({
      paths: [],
      hidden: [],
      sample: null,
      source: null,
      tool: "draw",
      rival: null,
    });
  $("draw").onclick = () =>
    change({ tool: "draw", hidden: [] }, state.hidden.length > 0);
  $("inspect").onclick = () => change({ tool: "inspect" }, false);
  $("restore").onclick = () => change({ hidden: [] });

  function toggle(i) {
    const hidden = new Set(state.hidden);
    if (hidden.has(i)) hidden.delete(i);
    else if (hidden.size + 1 < state.paths.length) hidden.add(i);
    else {
      description.textContent =
        "Keep one stroke visible. Start a new sketch to clear the pad.";
      return;
    }
    change({ tool: "inspect", hidden: [...hidden] });
  }

  $("flip").onclick = () => {
    const remove = net.flip(selected, ...pair, explanation);
    if (!remove.length) {
      description.textContent =
        selected.length < 2
          ? "Add another stroke to compare removals."
          : "Hiding one or two strokes can’t reverse this pair while keeping ink visible.";
      return;
    }
    const hidden = remove.map((i) => active[i]);
    change({ tool: "inspect", hidden: [...state.hidden, ...hidden] });
    description.textContent = `Hid ${hidden.length === 1 ? "stroke" : "strokes"} ${hidden.map((i) => i + 1).join(" and ")}. The order of the two labels reversed. Undo to compare.`;
  };

  function highlight(i) {
    for (const el of ink.querySelectorAll(".line")) {
      const other = i !== null && Number(el.dataset.line) !== i;
      el.classList.toggle("muted", other);
    }
    for (const row of $("contributions").children)
      row.classList.toggle("hover", +row.dataset.row === i);
    if (i === null || !state.paths[i]) {
      description.textContent = defaultTip();
      return;
    }
    if (state.hidden.includes(i)) {
      description.textContent = `Stroke ${i + 1} is hidden. Select it again to restore it.`;
      return;
    }
    if (active.length <= 1) return;
    const a = active.indexOf(i);
    const before = explanation.margin;
    const after = explanation.without[a];
    const shift = after - before;
    const label = title(names[pair[shift > 0 ? 0 : 1]]);
    description.textContent = `Hiding stroke ${i + 1} shifts the margin ${Math.abs(shift).toFixed(2)} toward ${label}${after * before < 0 ? " and reverses the pair" : ""}.`;
  }

  function defaultTip() {
    if (state.hidden.length)
      return `${state.hidden.length} hidden. Scores use the original drawing frame. Select a dashed line to restore it.`;
    if (state.tool === "draw")
      return "Draw a line without lifting your pen to add one stroke. Inspect to hide individual strokes.";
    return matchMedia("(hover:hover)").matches
      ? "Hover to highlight a stroke. Select it to hide it and recalculate the scores."
      : "Tap a stroke or its bar to hide it. Tap again to bring it back.";
  }

  // On narrow screens the SVG may have spare space above and below its
  // nominal viewBox. Allow ink there, and keep it visible on resize/export.
  function setFrame(paths) {
    let rx = 320,
      ry = 190;
    for (const path of paths)
      for (const [x, y] of path) {
        rx = Math.max(rx, Math.abs(x - 320) + 3);
        ry = Math.max(ry, Math.abs(y - 190) + 3);
      }
    ink.setAttribute("viewBox", [320 - rx, 190 - ry, 2 * rx, 2 * ry].join(" "));
  }

  function renderInk(paths) {
    const body = paths
      .map((path, i) => {
        const hidden = state.hidden.includes(i);
        const color = colors[values[i] < 0 ? 1 : 0];
        const d = pathD(path);
        return (
          `<path class="line${hidden ? " masked" : ""}" data-line="${i}" d="${d}" stroke="${color}"/>` +
          (state.tool === "inspect"
            ? `<path data-hit="${i}" class="hit" d="${d}"/>`
            : "")
        );
      })
      .join("");
    ink.innerHTML = body;
    ink.setAttribute(
      "aria-label",
      `${state.sample ? title(state.sample) : "Your drawing"}, ${active.length} visible strokes`,
    );
  }

  function renderResults(paths, pred, full) {
    const [a, b] = pair;
    const probs = pred.probabilities;
    const winner = pred.order[0];
    $("winner").textContent =
      winner === a
        ? "32 classes"
        : `Now ${title(names[winner])} · ${pct(probs[winner])}`;
    const options = full.order
      .filter((i) => i !== a)
      .map(
        (i) =>
          `<option value="${i}" ${i === b ? "selected" : ""}>${title(names[i])}</option>`,
      )
      .join("");
    $("classes").innerHTML = pair
      .map(
        (label, k) => `
      <div class="pair ${k ? "alt" : ""}">
        <span class="name">${title(names[label])}${k ? icon("down") + '<select aria-label="Compare with">' + options + "</select>" : ""}</span>
        <div class="track"><i style="width:${100 * probs[label]}%"></i></div>
        <span class="percent">${pct(probs[label])}</span>
      </div>`,
      )
      .join("");
    $("classes").querySelector("select").onchange = (e) =>
      change({ rival: +e.target.value });
    $("legend").innerHTML =
      `<span>← Favors ${title(names[a])}</span><span>Favors ${title(names[b])} →</span>`;
    const order = paths.map((_, i) => i);
    const original = state.hidden.length
      ? net.explain(prepared, a, b).phi
      : values;
    order.sort((i, j) => Math.abs(original[j]) - Math.abs(original[i]));
    const max = Math.max(0.00001, ...values.map((v) => Math.abs(v)));
    const list = $("contributions");
    const scroll = list.scrollTop;
    list.innerHTML = order
      .map((i) => {
        const hidden = state.hidden.includes(i),
          value = values[i];
        const label = hidden
          ? "Hidden"
          : (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(2);
        const text = hidden ? "Restore" : "Hide";
        return `<button class="row ${hidden ? "off" : value >= 0 ? "positive" : "negative"}" data-row="${i}"
         aria-label="${text} stroke ${i + 1}, ${label}" title="${text} stroke ${i + 1}">
        <span class="mini">${thumbnail([paths[i]], 32)}</span>
        <span class="impact">${hidden ? "" : `<i style="width:${(Math.abs(value) * 49) / max}%"></i>`}</span>
        <span class="value">${label}</span>
        ${icon(hidden ? "hide" : "eye")}
      </button>`;
      })
      .join("");
    list.scrollTop = scroll;
    $("flip").disabled = active.length < 2;
    description.textContent = defaultTip();
    const sum = explanation.phi.reduce((a, b) => a + b, 0);
    $("check").innerHTML =
      `<strong>${title(names[a])} vs ${title(names[b])}</strong>
      <span>Base score <b>${explanation.base.toFixed(4)}</b></span>
      <span>Stroke contributions <b>${sum.toFixed(4)}</b></span>
      <span>Final margin <b>${explanation.margin.toFixed(4)}</b></span>`;
  }

  function render() {
    const paths = draft ? [...state.paths, draft.path] : state.paths;
    const has = paths.length > 0;
    if (!draft) setFrame(paths);
    for (const id of ["draw", "inspect"])
      $(id).setAttribute("aria-pressed", state.tool === id);
    $("drawing").dataset.mode = state.tool;
    $("undo").disabled = !history.length;
    $("redo").disabled = !future.length;
    $("inspect").disabled = $("download").disabled = !has;
    $("restore").hidden = state.hidden.length === 0;
    $("lift").hidden = !has || state.hidden.length > 0 || !!draft;
    $("check").hidden = !has;
    $("empty").hidden = $("waiting").hidden = has;
    $("output").hidden = !has;
    for (const b of document.querySelectorAll(".sample"))
      b.setAttribute(
        "aria-pressed",
        state.sample === b.dataset.label && !draft,
      );
    active = paths.map((_, i) => i).filter((i) => !state.hidden.includes(i));
    $("pathCount").textContent =
      `${active.length} ${state.hidden.length ? "visible " : ""}stroke${active.length !== 1 ? "s" : ""}`;
    if (!has) {
      ink.setAttribute("aria-label", "Empty canvas");
      ink.replaceChildren();
      return;
    }
    // Masking, undo and changing the contrast share the full drawing frame.
    // An in-progress stroke changes that frame, so it must be encoded afresh.
    prepared = embeddings.get(paths) ?? net.prepare(paths);
    if (!draft) embeddings.set(paths, prepared);
    const full = net.predict(prepared);
    const first = full.order[0];
    const other =
      state.rival !== null && state.rival !== first && !draft
        ? state.rival
        : full.order[1];
    pair = [first, other];
    selected = active.map((i) => prepared[i]);
    const prediction = state.hidden.length ? net.predict(selected) : full;
    explanation = net.explain(selected, ...pair);
    values = Array(paths.length).fill(0);
    active.forEach((i, j) => (values[i] = explanation.phi[j]));
    renderInk(paths);
    renderResults(paths, prediction, full);
  }

  function interactions(container, key) {
    function which(event) {
      const source = event.target.closest("[data-" + key + "]");
      return source ? Number(source.dataset[key]) : null;
    }
    container.addEventListener("click", (event) => {
      const i = which(event);
      if (i === null || draft) return;
      toggle(i);
      if (event.detail === 0 && key === "row")
        container.querySelector('[data-row="' + i + '"]')?.focus();
    });
    container.addEventListener("pointerover", (event) => {
      if (event.pointerType === "mouse" && !draft) highlight(which(event));
    });
    container.addEventListener("pointerleave", () => {
      if (!draft) highlight(null);
    });
    if (key === "row") {
      container.addEventListener("focusin", (e) => highlight(which(e)));
      container.addEventListener("focusout", () => highlight(null));
    }
  }
  interactions(ink, "hit");
  interactions($("contributions"), "row");

  function point(event) {
    const { left, top, right, bottom } = ink.getBoundingClientRect();
    const px = Math.max(left, Math.min(right, event.clientX));
    const py = Math.max(top, Math.min(bottom, event.clientY));
    const { x, y } = new DOMPoint(px, py).matrixTransform(
      ink.getScreenCTM().inverse(),
    );
    return [x, y];
  }
  const pad = $("drawing");
  pad.addEventListener("pointerdown", (event) => {
    if (
      state.tool !== "draw" ||
      draft ||
      event.button !== 0 ||
      !event.isPrimary
    )
      return;
    if (state.paths.length >= MAX_PATHS) {
      description.textContent =
        "This canvas holds 128 strokes. Save it or start a new sketch.";
      return;
    }
    event.preventDefault();
    pad.setPointerCapture(event.pointerId);
    draft = { pointer: event.pointerId, path: [point(event)] };
    render();
  });
  pad.addEventListener("pointermove", (event) => {
    if (draft?.pointer !== event.pointerId) return;
    const p = point(event),
      last = draft.path.at(-1);
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 1.6) return;
    draft.path.push(p);
    if (!frameId)
      frameId = requestAnimationFrame(() => {
        frameId = 0;
        render();
      });
  });
  function finish(event) {
    if (draft?.pointer !== event.pointerId) return;
    cancelAnimationFrame(frameId);
    frameId = 0;
    const { path } = draft;
    draft = null;
    if (event.type !== "pointerup") return render();
    const end = point(event),
      last = path.at(-1);
    if (Math.hypot(end[0] - last[0], end[1] - last[1]) > 0.2) path.push(end);
    change({ paths: [...state.paths, path], sample: null, rival: null });
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"])
    pad.addEventListener(type, finish);
  $("download").onclick = () => {
    const svg = ink.cloneNode(true);
    svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("stroke-width", "5.5");
    svg.querySelectorAll(".masked,.hit").forEach((el) => el.remove());
    if (state.source) {
      const credit = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "desc",
      );
      credit.textContent = `Based on Quick, Draw! sketch ${state.source} by Google, Inc. (https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Rescaled, recolored and possibly edited with PenSHAP.`;
      svg.prepend(credit);
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([svg.outerHTML], { type: "image/svg+xml" }),
    );
    a.download = "penshap-" + (state.sample ?? "sketch") + ".svg";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  example("cat", false);
  $("desk").setAttribute("aria-busy", "false");
  $("status").textContent = "";
}
init().catch((e) => {
  console.error(e);
  $("status").textContent =
    "Unable to load the model. Open the demo over HTTP or HTTPS and reload.";
});

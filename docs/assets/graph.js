// Attack graphs: grounded semantics round by round, and a layered drawing.
// nodes: [name], edges: [[attacker, target]]. No dependencies.

// The grounded extension, one round at a time. A round accepts every undecided argument whose attackers are all
// rejected, then rejects every argument an accepted one attacks. Arguments left at the end are undecided (cycles).
export function groundedRounds(nodes, edges) {
  const attackers = new Map(nodes.map((n) => [n, []]));
  for (const [a, b] of edges) if (attackers.has(b)) attackers.get(b).push(a);
  const state = new Map(nodes.map((n) => [n, "undec"]));
  const rounds = [];
  for (;;) {
    const accepted = nodes.filter((n) => state.get(n) === "undec" && attackers.get(n).every((a) => state.get(a) === "out"));
    if (!accepted.length) break;
    accepted.forEach((n) => state.set(n, "in"));
    const rejected = nodes.filter((n) => state.get(n) === "undec" && attackers.get(n).some((a) => state.get(a) === "in"));
    rejected.forEach((n) => state.set(n, "out"));
    rounds.push({ accepted, rejected, state: new Map(state) });
  }
  return rounds;
}

// Layer = longest attack path ending at the node (attackers above their targets); cycles are cut by a visit guard.
function layers(nodes, edges) {
  const preds = new Map(nodes.map((n) => [n, []]));
  for (const [a, b] of edges) if (preds.has(b) && a !== b) preds.get(b).push(a);
  const depth = new Map(), visiting = new Set();
  const d = (n) => {
    if (depth.has(n)) return depth.get(n);
    if (visiting.has(n)) return 0;
    visiting.add(n);
    const v = Math.max(0, ...preds.get(n).map((p) => d(p) + 1));
    visiting.delete(n); depth.set(n, v); return v;
  };
  nodes.forEach(d);
  return depth;
}

const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

// Draw into an <svg>. status: Map name -> "in" | "out" | "undec" (optional). Returns nothing; replaces content.
export function drawGraph(svg, nodes, edges, status = new Map(), opts = {}) {
  svg.replaceChildren();
  const depth = layers(nodes, edges);
  const rows = new Map();
  nodes.forEach((n) => { const k = depth.get(n); if (!rows.has(k)) rows.set(k, []); rows.get(k).push(n); });
  const nRows = rows.size ? Math.max(...rows.keys()) + 1 : 1;
  const widest = Math.max(1, ...[...rows.values()].map((r) => r.length));
  const top = 34 + (edges.some(([a, b]) => a === b) ? 20 : 0); // headroom for a self-attack loop on the top row
  const W = Math.max(opts.minWidth || 260, widest * 92), rowH = 74, H = nRows * rowH + top - 10;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  // the drawing in words, for screen readers: the attacks and, once a round has run, each witness's status
  const base = svg.dataset.label ?? (svg.dataset.label = svg.getAttribute("aria-label") || "Attack graph");
  const named = (st) => nodes.filter((n) => status.get(n) === st).join(", ") || "none";
  svg.setAttribute("aria-label", `${base}. ${edges.map(([a, b]) => `${a} attacks ${b}`).join("; ") || "No attacks"}.` +
    (status.size ? ` Believed: ${named("in")}. Defeated: ${named("out")}. Undecided: ${named("undec")}.` : ""));
  const pos = new Map();
  for (const [k, r] of rows) r.forEach((n, i) => pos.set(n, [((i + 0.5) * W) / r.length, top + k * rowH]));
  const defs = el("defs", {}, svg);
  const m = el("marker", { id: "ah" + (opts.id || ""), viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7",
    markerHeight: "7", orient: "auto-start-reverse" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--attack)" }, m);
  const R = 22;
  for (const [a, b] of edges) {
    if (!pos.has(a) || !pos.has(b)) continue;
    const [x1, y1] = pos.get(a), [x2, y2] = pos.get(b);
    if (a === b) {
      el("path", { d: `M${x1 - 8},${y1 - R} C${x1 - 30},${y1 - 60} ${x1 + 30},${y1 - 60} ${x1 + 8},${y1 - R}`, fill: "none",
        stroke: "var(--attack)", "stroke-width": 1.8, "marker-end": `url(#ah${opts.id || ""})` }, svg);
      continue;
    }
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1;
    el("line", { x1: x1 + (dx / L) * R, y1: y1 + (dy / L) * R, x2: x2 - (dx / L) * (R + 3), y2: y2 - (dy / L) * (R + 3),
      stroke: "var(--attack)", "stroke-width": 1.8, opacity: status.get(a) === "out" ? 0.3 : 1,
      "marker-end": `url(#ah${opts.id || ""})` }, svg);
  }
  for (const n of nodes) {
    const [x, y] = pos.get(n), s = status.get(n);
    el("circle", { cx: x, cy: y, r: R, fill: "var(--surface)", "stroke-width": s === "in" ? 3 : 1.8,
      stroke: s === "in" ? "var(--ok)" : s === "out" ? "var(--attack)" : "var(--no)",
      "stroke-dasharray": s === "out" || s === "undec" ? "4 3" : "none" }, svg);
    const t = el("text", { x, y: y + 4, "text-anchor": "middle", "font-size": 11.5,
      fill: s === "out" ? "var(--muted)" : "var(--fg)" }, svg);
    t.textContent = n.length > 11 ? n.slice(0, 10) + "…" : n;
    const title = el("title", {}, t); title.textContent = n;
  }
}

// Shared renderer for Fig. 1 and Fig. 2. Each figure page declares one
// coordinate table (boxes, wires, labels) in CSS px; this file draws it:
//   SVG shapes (containers, then wires, then cards)  ->  HTML text on top.
// Everything stays vector when printed to PDF.
// Text mini-syntax inside lines: "@slug" inlines a brand mark from icons.js;
// the character U+2192 is drawn as a small vector arrow (Roboto lacks it).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const HEAD_L = 6, HEAD_W = 3.2, BEND_R = 5;

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function rich(s) {
    if (s == null) return "";
    s = s.replace(/@([a-z0-9]+)/g, (m, slug) => {
      const ic = (window.ICONS || {})[slug];
      if (!ic) throw new Error("unknown icon " + slug);
      return `<svg class="lg" viewBox="0 0 24 24" role="img" aria-label="${ic.t}"><path fill="${ic.c}" d="${ic.d}"/></svg>`;
    });
    s = s.replace(/→/g, '<svg class="arw" viewBox="0 0 8 6" aria-label="to"><path d="M0 3H7.2M4.6 0.6 7.2 3 4.6 5.4"/></svg>');
    return s;
  }
  function roundRect(x, y, w, h, r) {
    return `M${x + r},${y}H${x + w - r}A${r},${r} 0 0 1 ${x + w},${y + r}V${y + h - r}` +
      `A${r},${r} 0 0 1 ${x + w - r},${y + h}H${x + r}A${r},${r} 0 0 1 ${x},${y + h - r}` +
      `V${y + r}A${r},${r} 0 0 1 ${x + r},${y}Z`;
  }

  class Fig {
    constructor(opts) {
      this.w = opts.w; this.h = opts.h;
      this.containers = []; this.cards = []; this.wires = []; this.texts = [];
      this.chips = []; this.labels = []; this.legends = [];
    }
    // tonal layer container (12 px radius) with caps label
    layer(o) { o.kind = "layer"; this.containers.push(o); return o; }
    // plain outlined group (compute nodes) with caps label
    group(o) { o.kind = "group"; this.containers.push(o); return o; }
    // cluster boundary: outline + header
    cluster(o) { o.kind = "cluster"; this.containers.push(o); return o; }
    // outlined card (8 px radius); o.role fills it with a role container colour
    card(o) { o.kind = "card"; this.cards.push(o); return o; }
    // external service: dashed outline, no fill
    ext(o) { o.kind = "ext"; this.cards.push(o); return o; }
    // storage: cylinder
    store(o) { o.kind = "store"; this.cards.push(o); return o; }
    // wire: orthogonal polyline, heads "end" | "both", optional label chip
    wire(o) { this.wires.push(o); return o; }
    legend(o) { this.legends.push(o); return o; }

    render(root) {
      root.style.width = this.w + "px"; root.style.height = this.h + "px";
      const svg = el("svg", { class: "shapes", width: this.w, height: this.h,
        viewBox: `0 0 ${this.w} ${this.h}` }, null);
      root.appendChild(svg);
      const gC = el("g", { id: "containers" }, svg);
      const gW = el("g", { id: "wires" }, svg);
      const gK = el("g", { id: "cards" }, svg);
      const H = (html, cls, style) => {
        const d = document.createElement("div");
        d.className = cls; Object.assign(d.style, style || {}); d.innerHTML = html;
        root.appendChild(d); return d;
      };
      const px = (v) => v + "px";

      for (const o of this.containers) {
        const r = o.r != null ? o.r : 12;
        if (o.kind === "layer") {
          el("path", { d: roundRect(o.x + .5, o.y + .5, o.w - 1, o.h - 1, r),
            class: `s-layer r-${o.role || "testbed"}`, "data-box": o.id || "" }, gC);
        } else if (o.kind === "group") {
          el("path", { d: roundRect(o.x + .5, o.y + .5, o.w - 1, o.h - 1, r), class: "s-group" }, gC);
        } else {
          el("path", { d: roundRect(o.x + .5, o.y + .5, o.w - 1, o.h - 1, r), class: "s-cluster" }, gC);
        }
        if (o.label) {
          const ink = o.role && o.role !== "testbed" ? ` r-${o.role}-ink` : "";
          const lx = o.labelX != null ? o.labelX : o.x + 10;
          const ly = o.labelY != null ? o.labelY : o.y + 6;
          const d = H(o.label, "lbl" + ink, { left: px(lx), top: px(ly) });
          this.labels.push(d);
        }
        if (o.labelR) { // trailing label, right-aligned in the same band
          const ink = o.role && o.role !== "testbed" ? ` r-${o.role}-ink` : "";
          const d = H(o.labelR, "lbl" + ink, { right: px(this.w - (o.x + o.w - 10)),
            top: px(o.labelY != null ? o.labelY : o.y + 6) });
          this.labels.push(d);
        }
        if (o.head) {
          const d = H(rich(o.head), "chead", { left: px(o.headX != null ? o.headX : o.x + 10),
            top: px(o.headY != null ? o.headY : o.y + 6) });
          this.labels.push(d);
        }
      }

      for (const o of this.cards) {
        const r = o.r != null ? o.r : 8;
        if (o.kind === "store") {
          const ry = 4, x = o.x + .5, y = o.y + .5, w = o.w - 1, h = o.h - 1;
          el("path", { class: "s-store", "data-box": o.id || "", d:
            `M${x},${y + ry}A${w / 2},${ry} 0 0 1 ${x + w},${y + ry}V${y + h - ry}` +
            `A${w / 2},${ry} 0 0 1 ${x},${y + h - ry}Z` }, gK);
          el("path", { class: "s-store", style: "fill:none", d:
            `M${x},${y + ry}A${w / 2},${ry} 0 0 0 ${x + w},${y + ry}` }, gK);
        } else {
          const cls = o.kind === "ext" ? "s-ext" : (o.role ? `s-card r-${o.role}` : "s-card");
          el("path", { d: roundRect(o.x + .5, o.y + .5, o.w - 1, o.h - 1, r), class: cls,
            "data-box": o.id || "" }, gK);
        }
        let html = "";
        if (o.title || o.badge) {
          html += `<div class="hd${o.wrapTitle ? " wrap" : ""}">${o.badge ? `<span class="badge">${o.badge}</span>` : ""}` +
            `<span class="ttl">${rich(o.title || "")}</span></div>`;
        }
        if (o.lines && o.lines.length) {
          html += `<div class="bd">${o.lines.map((l) => `<span class="ln">${rich(l)}</span>`).join("")}</div>`;
        }
        if (o.html) html += rich(o.html);
        if (o.roles) html += `<div class="roles">${o.roles.map(([k, t]) => `<span class="role r-${k}">${t}</span>`).join("")}</div>`;
        const pad = o.kind === "store" ? { paddingTop: "8px" } : {};
        const d = H(html, "txt" + (o.align === "center" ? " center" : "") + (o.top ? " top" : ""),
          Object.assign({ left: px(o.x), top: px(o.y), width: px(o.w), height: px(o.h) }, pad, o.style || {}));
        d.dataset.box = o.id || "";
        this.texts.push(d);
      }

      for (const w of this.wires) {
        const pts = w.pts.map((p) => p.slice());
        const n = pts.length;
        const trim = (a, b) => { // move a toward b by HEAD_L - 0.5
          const dx = Math.sign(b[0] - a[0]), dy = Math.sign(b[1] - a[1]);
          return [a[0] + dx * (HEAD_L - 0.5), a[1] + dy * (HEAD_L - 0.5)];
        };
        const heads = [];
        if (w.heads !== "none") heads.push([pts[n - 1], pts[n - 2]]);
        if (w.heads === "both") heads.push([pts[0], pts[1]]);
        const line = pts.map((p) => p.slice());
        if (w.heads !== "none") line[n - 1] = trim(pts[n - 1], pts[n - 2]);
        if (w.heads === "both") line[0] = trim(pts[0], pts[1]);
        let d = `M${line[0][0]},${line[0][1]}`;
        for (let i = 1; i < n - 1; i++) {
          const p0 = line[i - 1], p1 = line[i], p2 = line[i + 1];
          const l1 = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]), l2 = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
          const r = Math.min(BEND_R, l1 / 2, l2 / 2);
          const a = [p1[0] - (p1[0] - p0[0]) / l1 * r, p1[1] - (p1[1] - p0[1]) / l1 * r];
          const b = [p1[0] + (p2[0] - p1[0]) / l2 * r, p1[1] + (p2[1] - p1[1]) / l2 * r];
          d += `L${a[0]},${a[1]}Q${p1[0]},${p1[1]} ${b[0]},${b[1]}`;
        }
        d += `L${line[n - 1][0]},${line[n - 1][1]}`;
        el("path", { d, class: "wire" + (w.dash ? " dash" : "") }, gW);
        for (const [tip, from] of heads) {
          const dx = Math.sign(tip[0] - from[0]), dy = Math.sign(tip[1] - from[1]);
          const bx = tip[0] - dx * HEAD_L, by = tip[1] - dy * HEAD_L;
          const px1 = bx - dy * HEAD_W, py1 = by + dx * HEAD_W, px2 = bx + dy * HEAD_W, py2 = by - dx * HEAD_W;
          el("path", { class: "head", d: `M${tip[0]},${tip[1]}L${px1},${py1}L${px2},${py2}Z` }, gW);
        }
        if (w.label) {
          const side = w.side === "right" ? { left: px(w.at[0] + 5) } : w.side === "left" ? { left: px(w.at[0] - 5) } : { left: px(w.at[0]) };
          const c = H(rich(w.label), "chip" + (w.side ? " " + w.side : "") + (/<br>/.test(w.label) ? " two" : ""),
            Object.assign(side, { top: px(w.at[1]) }));
          c.dataset.wire = this.wires.indexOf(w);
          this.chips.push(c);
        }
      }

      for (const L of this.legends) {
        // one label per role, shared by both figures; each figure passes the keys it uses
        const LABEL = {
          testbed: "Testbed layer (Python 3.12)",
          infer: "Measured inference",
          train: "Training",
          user: "Simulated user (τ²)",
          ext: "External service",
          cluster: "SJSU CoE HPC cluster",
          group: "Compute-node group",
        };
        const items = L.items.map((k) => [k, LABEL[k]]);
        const sw = (k) => {
          const a = 'width="18" height="12" viewBox="0 0 18 12"';
          if (k === "ext") return `<svg ${a}><path class="s-ext" d="${roundRect(.5, .5, 17, 11, 3)}"/></svg>`;
          if (k === "cluster") return `<svg ${a}><path class="s-cluster" d="${roundRect(1, 1, 16, 10, 3)}"/></svg>`;
          if (k === "group") return `<svg ${a}><path class="s-group" d="${roundRect(.5, .5, 17, 11, 3)}"/></svg>`;
          return `<svg ${a}><path class="s-layer r-${k}" d="${roundRect(.5, .5, 17, 11, 3)}"/></svg>`;
        };
        const d = H(items.map(([k, t]) => `<div class="it">${sw(k)}<span>${t}</span></div>`).join(""),
          "legend", { left: px(L.x), top: px(L.y),
            gridTemplateColumns: `repeat(${L.cols || items.length}, max-content)` });
        this.labels.push(d);
      }

      if (/[?&]check\b/.test(location.search)) this.check(root);
    }

    // ---------- self-check, read with: chrome --headless --dump-dom 'file://...?check'
    check(root) {
      const fig = this;
      document.fonts.ready.then(() => {
        const R = (e) => { const b = e.getBoundingClientRect(); return { x: b.left, y: b.top, w: b.width, h: b.height }; };
        const hit = (a, b, m = 0) => a.x < b.x + b.w - m && b.x < a.x + a.w - m && a.y < b.y + b.h - m && b.y < a.y + a.h - m;
        const rep = { smallFonts: [], overflow: [], chipChip: [], chipBox: [], chipWire: [],
          wireText: [], wireBox: [], wireWire: [], fonts: [] };
        const pt = (e) => parseFloat(getComputedStyle(e).fontSize) * 0.75;
        // 1. font sizes
        root.querySelectorAll("*").forEach((e) => {
          if ([...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) {
            if (pt(e) < 6.5 - 1e-6) rep.smallFonts.push(e.textContent.trim().slice(0, 40) + " " + pt(e).toFixed(2));
          }
        });
        // 2. text overflow in boxes
        const lineRects = [];
        root.querySelectorAll(".txt").forEach((t) => {
          const box = R(t);
          t.querySelectorAll(".hd, .ln, .subchip").forEach((ln) => {
            const rng = document.createRange(); rng.selectNodeContents(ln);
            const r = rng.getBoundingClientRect(); const rr = { x: r.left, y: r.top, w: r.width, h: r.height };
            lineRects.push({ r: rr, t: ln.textContent.trim().slice(0, 30) });
            const inset = 4;
            if (rr.x < box.x + inset - 0.01 || rr.x + rr.w > box.x + box.w - inset + 0.01 ||
                rr.y < box.y + 1 || rr.y + rr.h > box.y + box.h - 1)
              rep.overflow.push(`${t.dataset.box}: "${ln.textContent.trim().slice(0, 40)}" ` +
                `[${rr.x.toFixed(1)},${(rr.x + rr.w).toFixed(1)}] in [${box.x},${box.x + box.w}] ` +
                `y[${rr.y.toFixed(1)},${(rr.y + rr.h).toFixed(1)}] in [${box.y},${box.y + box.h}]`);
          });
        });
        // boxes (cards + ext + store + layers) as solid rects
        const solid = fig.cards.map((o) => ({ id: o.id || o.title, x: o.x, y: o.y, w: o.w, h: o.h }));
        const outlines = fig.containers.map((o) => ({ id: o.kind + ":" + (o.id || ""), x: o.x, y: o.y, w: o.w, h: o.h }));
        const labelRects = fig.labels.map((l) => ({ r: R(l), t: l.textContent.trim().slice(0, 30) }));
        // wire segments
        const segs = [];
        fig.wires.forEach((w, i) => { for (let k = 0; k < w.pts.length - 1; k++) segs.push({ i, a: w.pts[k], b: w.pts[k + 1], lab: w.label || "#" + i }); });
        const segRect = (s, pad = 0.6) => ({ x: Math.min(s.a[0], s.b[0]) - pad, y: Math.min(s.a[1], s.b[1]) - pad,
          w: Math.abs(s.a[0] - s.b[0]) + 2 * pad, h: Math.abs(s.a[1] - s.b[1]) + 2 * pad });
        // arrowhead boxes (tip back HEAD_L along the wire, +-HEAD_W across)
        const headR = [];
        fig.wires.forEach((w, i) => {
          if (w.heads === "none") return;
          const n = w.pts.length, ends = [[w.pts[n - 1], w.pts[n - 2]]];
          if (w.heads === "both") ends.push([w.pts[0], w.pts[1]]);
          for (const [tip, from] of ends) {
            const dx = Math.sign(tip[0] - from[0]), dy = Math.sign(tip[1] - from[1]);
            const xs = [tip[0], tip[0] - dx * HEAD_L], ys = [tip[1], tip[1] - dy * HEAD_L];
            const x0 = Math.min(...xs) - (dy ? HEAD_W : 0), x1 = Math.max(...xs) + (dy ? HEAD_W : 0);
            const y0 = Math.min(...ys) - (dx ? HEAD_W : 0), y1 = Math.max(...ys) + (dx ? HEAD_W : 0);
            headR.push({ i, lab: w.label || "#" + i, r: { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } });
          }
        });
        rep.chipHead = []; rep.danglingDot = [];
        root.querySelectorAll(".ln, .chip, .subchip, .lbl, .chead").forEach((e) => {
          e.innerHTML.split(/<br\s*\/?>/).forEach((seg) => {
            const t = seg.replace(/<[^>]+>/g, "").trim();
            if (/·$/.test(t) || /^·/.test(t)) rep.danglingDot.push(t.slice(-40));
          });
        });
        // 3. chips
        const chipR = fig.chips.map((c) => ({ r: R(c), t: c.textContent, wi: +c.dataset.wire }));
        chipR.forEach((c) => headR.forEach((h) => { if (hit(c.r, h.r, -1.5)) rep.chipHead.push(c.t + " / head of " + h.lab); }));
        chipR.forEach((c, i) => {
          chipR.forEach((d, j) => { if (j > i && hit(c.r, d.r, -1)) rep.chipChip.push(c.t + " / " + d.t); });
          solid.forEach((b) => { if (hit(c.r, b, -1)) rep.chipBox.push(c.t + " / " + b.id); });
          outlines.forEach((b) => {
            const edges = [{ x: b.x, y: b.y, w: b.w, h: 1 }, { x: b.x, y: b.y + b.h - 1, w: b.w, h: 1 },
              { x: b.x, y: b.y, w: 1, h: b.h }, { x: b.x + b.w - 1, y: b.y, w: 1, h: b.h }];
            if (edges.some((e) => hit(c.r, e, -1))) rep.chipBox.push(c.t + " / outline " + b.id);
          });
          segs.forEach((s) => { if (s.i !== c.wi && hit(c.r, segRect(s), -1)) rep.chipWire.push(c.t + " / wire " + s.lab); });
          labelRects.concat(lineRects).forEach((l) => { if (hit(c.r, l.r, -1)) rep.chipBox.push(c.t + " / text " + l.t); });
        });
        // 4. wires vs text, wires vs boxes (interior), wire crossings
        segs.forEach((s) => {
          const sr = segRect(s, 0.6);
          labelRects.concat(lineRects).forEach((l) => { if (hit(sr, l.r)) rep.wireText.push(s.lab + " / " + l.t); });
          fig.cards.forEach((b) => {
            const inner = { x: b.x + 1.5, y: b.y + 1.5, w: b.w - 3, h: b.h - 3 };
            if (hit(sr, inner)) rep.wireBox.push(s.lab + " / " + (b.id || b.title));
          });
        });
        for (let i = 0; i < segs.length; i++) for (let j = i + 1; j < segs.length; j++) {
          const s = segs[i], t = segs[j]; if (s.i === t.i) continue;
          if (hit(segRect(s, 0), segRect(t, 0), -0.01)) rep.wireWire.push(s.lab + " x " + t.lab);
        }
        // 5. everything inside the page
        rep.outOfBounds = [];
        const page = R(root);
        root.querySelectorAll(".txt, .lbl, .chead, .chip, .legend .it").forEach((e) => {
          const r = R(e);
          if (r.x < page.x - 0.01 || r.y < page.y - 0.01 || r.x + r.w > page.x + page.w + 0.01 || r.y + r.h > page.y + page.h + 0.01)
            rep.outOfBounds.push(e.textContent.trim().slice(0, 30));
        });
        rep.extent = { w: fig.w, h: fig.h, bottom: Math.max(...[...root.querySelectorAll(".txt, .lbl, .chead, .chip, .legend")].map((e) => R(e).y + R(e).h)) };
        rep.fonts = [...document.fonts].filter((f) => f.status === "loaded").map((f) => f.family + " " + f.weight);
        const pre = document.createElement("pre"); pre.id = "check";
        pre.textContent = "CHECK" + JSON.stringify(rep) + "ENDCHECK";
        document.body.appendChild(pre);
      });
    }
  }
  window.Fig = Fig;
})();

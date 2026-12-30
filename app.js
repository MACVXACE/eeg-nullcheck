/* NullCheck showcase. Reads window.NC_CENSUS (generated from results/census/census.json at v3.0.0). No dependencies. */
(function () {
  "use strict";
  var DATA = window.NC_CENSUS;
  var ROWS = DATA.rows;
  var NS = "http://www.w3.org/2000/svg";
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var DATASETS = [
    { tag: "D-A", id: "ds004504", short: "Alzheimer's (ds004504)", unit: "people", unitOne: "person",
      desc: "OpenNeuro ds004504: Alzheimer's disease vs control, resting state, 65 people, one label per person. The claim needs new people." },
    { tag: "D-B", id: "BNCI2014_001", short: "Motor imagery (BNCI2014_001)", unit: "sessions", unitOne: "session",
      desc: "BNCI2014_001: left vs right hand motor imagery, 9 people, models fitted per person. The claim needs a new session." },
    { tag: "D-C", id: "Lee2019_MI", short: "Motor imagery (Lee2019_MI)", unit: "sessions", unitOne: "session",
      desc: "Lee2019_MI, subjects 1 to 10: left vs right hand motor imagery, models fitted per person. The claim needs a new session." }
  ];

  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function h(tag, attrs, text) {
    var n = document.createElement(tag);
    if (attrs) for (var k in attrs) { if (k === "class") n.className = attrs[k]; else n.setAttribute(k, attrs[k]); }
    if (text != null) n.textContent = text;
    return n;
  }
  function pct(v) { return (v * 100).toFixed(1) + "%"; }
  function f3(v) { return v.toFixed(3); }
  function ci3(c) { return "[" + f3(c[0]) + ", " + f3(c[1]) + "]"; }
  function signed(v) { return (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(1); }
  function shortName(m) { return m.replace("braindecode/", "").replace("-pretrained", ""); }
  function stateSpan(s) {
    var cls = (s === "RED" || s === "AMBER" || s === "GREEN") ? s : "NA";
    var sp = h("span", { class: "state " + cls }, s);
    return sp;
  }
  function rowsFor(tag) { return ROWS.filter(function (r) { return r.tag === tag; }); }
  function ease(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }
  function animate(ms, step, done) {
    if (reduce) { step(1); if (done) done(); return; }
    var t0 = null;
    function frame(ts) {
      if (t0 === null) t0 = ts;
      var t = Math.min(1, (ts - t0) / ms);
      step(ease(t));
      if (t < 1) requestAnimationFrame(frame); else if (done) done();
    }
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------- hero: the drop (drawn at the element's real width)
  var heroDone = false;
  function drawHero() {
    var r = ROWS.filter(function (x) { return x.unit === "ds004504/ts-lr"; })[0];
    var svg = document.getElementById("hero-svg");
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var W = Math.max(300, Math.round(svg.parentNode.clientWidth)), narrow = W < 640;
    var Hh = narrow ? 170 : 180;
    svg.setAttribute("viewBox", "0 0 " + W + " " + Hh);
    var t0 = el("title", {}, svg); t0.textContent = "Score falls from 90.1% to 72.7% when whole people are held out; chance is 50%.";
    var x0 = 12, x1 = W - 14, lo = 0.45, hi = 1.0, y = narrow ? 96 : 92;
    function X(v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); }
    el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: "var(--hairline)", "stroke-width": 1.5 }, svg);
    (narrow ? [0.5, 0.7, 0.9] : [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: y + 6, y2: y + 12, stroke: "var(--hairline)", "stroke-width": 1.5 }, svg);
      var t = el("text", { x: X(v), y: y + 30, "text-anchor": "middle", class: "t-axis" }, svg);
      t.textContent = Math.round(v * 100) + "%";
    });
    el("line", { x1: X(0.5), x2: X(0.5), y1: 24, y2: y + 12, stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "4 4" }, svg);
    var tc = el("text", { x: X(0.5) + 8, y: 34, class: "t-label-muted" }, svg); tc.textContent = "chance";
    var seg = el("line", { x1: X(r.headline), x2: X(r.headline), y1: y, y2: y, stroke: "var(--shortcut)", "stroke-width": 6, "stroke-linecap": "round" }, svg);
    el("circle", { cx: X(r.headline), cy: y, r: 13, fill: "var(--paper)", stroke: "var(--graphite)", "stroke-width": 3 }, svg);
    var dot = el("circle", { cx: X(r.headline), cy: y, r: 13, fill: "var(--ink)", stroke: "var(--paper)", "stroke-width": 2.5 }, svg);
    var lh = narrow
      ? el("text", { x: X(r.headline) + 13, y: 34, "text-anchor": "end", class: "t-label-muted" }, svg)
      : el("text", { x: X(r.headline), y: 54, "text-anchor": "middle", class: "t-label-muted" }, svg);
    lh.textContent = pct(r.headline) + " shared people";
    var lo2 = narrow
      ? el("text", { x: X(r.honest) - 13, y: 66, "text-anchor": "start", class: "t-strong", opacity: 0 }, svg)
      : el("text", { x: X(r.honest), y: 54, "text-anchor": "middle", class: "t-strong", opacity: 0 }, svg);
    lo2.textContent = pct(r.honest) + " new people";
    var lt = el("text", { x: Math.min(W - 130, Math.max(130, (X(r.honest) + X(r.headline)) / 2)), y: narrow ? 160 : 166, "text-anchor": "middle", class: "t-tax", opacity: 0 }, svg);
    lt.textContent = "\u2212" + r.tax_pp.toFixed(1) + " points: the shortcut tax";
    function finalState(t) {
      var x = X(r.headline) + (X(r.honest) - X(r.headline)) * t;
      dot.setAttribute("cx", x); seg.setAttribute("x2", x);
      lo2.setAttribute("opacity", t); lt.setAttribute("opacity", t);
    }
    if (heroDone) { finalState(1); return; }
    heroDone = true;
    setTimeout(function () { animate(1100, finalState); }, reduce ? 0 : 500);
  }
  drawHero();

  // ---------------------------------------------------------------- copy buttons
  Array.prototype.forEach.call(document.querySelectorAll("[data-copy]"), function (b) {
    b.addEventListener("click", function () {
      var text = b.getAttribute("data-copy");
      function ok() { b.textContent = "Copied"; b.setAttribute("data-done", ""); setTimeout(function () { b.textContent = "Copy"; b.removeAttribute("data-done"); }, 1600); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(ok, ok);
      else { var ta = h("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); } catch (e) {} ta.remove(); ok(); }
    });
  });

  // ---------------------------------------------------------------- inspector
  var state = { tag: "D-A", unit: "ds004504/ts-lr", test: "headline", view: "plain" };
  var shown = { score: null };
  var dsSeg = document.getElementById("ds-seg");
  DATASETS.forEach(function (d, i) {
    var lab = h("label");
    var inp = h("input", { type: "radio", name: "ds", value: d.tag });
    if (i === 0) inp.checked = true;
    lab.appendChild(inp); lab.appendChild(h("span", null, d.short));
    dsSeg.appendChild(lab);
  });
  var heldLabel = document.querySelector('#test-seg input[value="honest"] + span');

  var meter = document.getElementById("meter");
  var M = { x0: 16, x1: 624, lo: 0.4, hi: 1.0, y: 46 };
  var mSeg, mRing, mDot, mPos = { dot: null };
  function MX(v) { return M.x0 + (Math.max(M.lo, Math.min(M.hi, v)) - M.lo) / (M.hi - M.lo) * (M.x1 - M.x0); }
  function buildMeter() {
    while (meter.firstChild) meter.removeChild(meter.firstChild);
    var W = Math.max(280, Math.round(meter.parentNode.clientWidth)), narrow = W < 520;
    meter.setAttribute("viewBox", "0 0 " + W + " 96");
    var t0 = el("title", {}, meter); t0.textContent = "Score on a scale from 40% to 100%";
    M.x0 = 12; M.x1 = W - 16;
    el("line", { x1: M.x0, x2: M.x1, y1: M.y, y2: M.y, stroke: "var(--hairline)", "stroke-width": 1.5 }, meter);
    (narrow ? [0.4, 0.6, 0.8, 1.0] : [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).forEach(function (v) {
      var t = el("text", { x: MX(v), y: M.y + 34, "text-anchor": "middle", class: "t-axis" }, meter);
      t.textContent = Math.round(v * 100) + "%";
    });
    el("line", { x1: MX(0.5), x2: MX(0.5), y1: 14, y2: M.y + 14, stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "4 4" }, meter);
    var mChance = el("text", { x: MX(0.5) + 6, y: 20, class: "t-axis" }, meter); mChance.textContent = "chance";
    mSeg = el("line", { y1: M.y, y2: M.y, stroke: "var(--shortcut)", "stroke-width": 5, "stroke-linecap": "round" }, meter);
    mRing = el("circle", { cy: M.y, r: 10, fill: "var(--paper)", stroke: "var(--graphite)", "stroke-width": 2.5 }, meter);
    mDot = el("circle", { cy: M.y, r: 10, fill: "var(--ink)", stroke: "var(--paper)", "stroke-width": 2 }, meter);
  }
  buildMeter();

  function current() { return ROWS.filter(function (r) { return r.unit === state.unit; })[0]; }
  function dsMeta() { return DATASETS.filter(function (d) { return d.tag === state.tag; })[0]; }

  function buildModelList() {
    var list = document.getElementById("model-list");
    list.innerHTML = "";
    rowsFor(state.tag).forEach(function (r) {
      var b = h("button", { type: "button", role: "radio", class: "model-btn", "data-unit": r.unit,
        "aria-checked": r.unit === state.unit ? "true" : "false", tabindex: r.unit === state.unit ? "0" : "-1" });
      b.appendChild(h("span", null, shortName(r.model)));
      b.appendChild(h("span", { class: "kind" }, r.status !== "AUDITED" ? "skipped" : r.kind === "classical" ? "classical" : "foundation"));
      if (r.status !== "AUDITED") { b.disabled = true; b.title = "Skipped: " + r.status.replace("SKIPPED ", "").replace(/[()]/g, ""); }
      b.addEventListener("click", function () { state.unit = r.unit; buildModelList(); render(true); });
      b.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        e.preventDefault();
        var btns = Array.prototype.slice.call(list.querySelectorAll(".model-btn:not([disabled])"));
        var i = btns.indexOf(b), n = btns.length;
        var nx = btns[(i + (e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : n - 1)) % n];
        state.unit = nx.getAttribute("data-unit"); buildModelList(); render(true);
        list.querySelector('[data-unit="' + state.unit + '"]').focus();
      });
      list.appendChild(b);
    });
  }

  function plainText(r, d) {
    var box = document.getElementById("plain");
    box.innerHTML = "";
    var who = r.kind === "classical" ? "This classical decoder" : "This frozen foundation model, read out with a linear layer,";
    var near = r.headline - r.chance <= 0.05;
    if (state.test === "headline") {
      box.appendChild(h("p", null, who + " scores " + (r.headline * 100).toFixed(1) + " out of 100 on the shuffled test, where the same " + d.unit + " appear in training and testing. Chance is 50."));
      box.appendChild(h("p", null, "Switch the test to " + d.unit + " held out to see the score on " + d.unit + " it never saw."));
      return;
    }
    box.appendChild(h("p", null, "With whole " + d.unit + " held out, it scores " + (r.honest * 100).toFixed(1) + " out of 100."));
    if (r.tax_state === "RED" || r.tax_state === "AMBER") {
      box.appendChild(h("p", { class: "tax-line" }, "The " + r.tax_pp.toFixed(1) + "-point drop is the shortcut tax: score that came from the test sharing " + d.unit + " with training. NullCheck marks it " + r.tax_state + "."));
    } else {
      box.appendChild(h("p", null, r.tax_pp < 0
        ? "That is " + Math.abs(r.tax_pp).toFixed(1) + " points higher than the shuffled test: no drop, so NullCheck does not flag it (GREEN)."
        : "That is a " + r.tax_pp.toFixed(1) + "-point drop, too small for NullCheck to flag (GREEN)."));
    }
    if (r.p3_state === "RED" && r.p3_lookup != null) {
      box.appendChild(h("p", null, "A rule that only recognises who the person is, and repeats that person's label, scores " + (r.p3_lookup * 100).toFixed(1) + " out of 100 on the shuffled test. That does not prove the model did this. It shows the shortcut was there."));
    }
    if (near) {
      box.appendChild(h("p", null, "This model is close to chance on this task, so a small drop here does not show that shortcuts are absent."));
    }
  }

  function researchTable(r, d) {
    var box = document.getElementById("research");
    box.innerHTML = "";
    var t = h("table"), tb = h("tbody");
    function add(k, v) {
      var tr = h("tr"); tr.appendChild(h("th", { scope: "row" }, k));
      var td = h("td"); if (typeof v === "string") td.textContent = v; else td.appendChild(v);
      tr.appendChild(td); tb.appendChild(tr);
    }
    function frag(parts) { var s = h("span"); parts.forEach(function (p) { s.appendChild(typeof p === "string" ? document.createTextNode(p) : p); }); return s; }
    add("Claim, fit", r.claim + ", " + r.n_subjects + " subjects, " + r.n_epochs.toLocaleString("en-US") + " epochs");
    add("Headline (shuffled) [95% CI]", f3(r.headline) + " " + ci3(r.headline_ci));
    add("Honest (" + r.honest_split + ") [95% CI]", f3(r.honest) + " " + ci3(r.honest_ci));
    add("shortcut_tax_pp [95% CI] (P2)", frag([signed(r.tax_pp) + " [" + signed(r.tax_ci[0]) + ", " + signed(r.tax_ci[1]) + "] ", stateSpan(r.tax_state)]));
    ["P1", "P2", "P3", "P4", "P5", "P6"].forEach(function (p) { add(p, stateSpan(r.probes[p])); });
    if (r.p3_lookup != null) add("P3 lookup; subject-ID (chance)", f3(r.p3_lookup) + "; " + f3(r.p3_subject_id) + " (" + f3(r.p3_subject_id_chance) + ")");
    add("P7 model-card check", stateSpan(r.p7));
    if (r.esfr != null) add("ESFR [95% CI] (context)", f3(r.esfr) + " " + ci3(r.esfr_ci));
    if (r.esfr_pooled != null) add("ESFR, pooled diagnostic (context)", f3(r.esfr_pooled) + " " + ci3(r.esfr_pooled_ci));
    add("summary_state", frag([stateSpan(r.summary_state), " worst probe; P1 RED describes the shuffled split"]));
    t.appendChild(tb); box.appendChild(t);
  }

  function setMeter(r, animateIt) {
    var target = state.test === "honest" ? r.honest : r.headline;
    var from = mPos.dot == null ? r.headline : mPos.dot;
    mRing.setAttribute("cx", MX(r.headline));
    var scoreEl = document.getElementById("score");
    var fromScore = shown.score == null ? target : shown.score;
    var segColor = r.honest < r.headline ? "var(--shortcut)" : "var(--graphite)";
    mSeg.setAttribute("stroke", segColor);
    animate(animateIt ? 650 : 1, function (t) {
      var v = from + (target - from) * t;
      mDot.setAttribute("cx", MX(v));
      mSeg.setAttribute("x1", MX(r.headline)); mSeg.setAttribute("x2", MX(v));
      var s = fromScore + (target - fromScore) * t;
      scoreEl.textContent = pct(s);
    }, function () { mPos.dot = target; shown.score = target; scoreEl.textContent = pct(target); });
    mDot.style.opacity = state.test === "honest" ? 1 : 0;
  }

  function render(animateIt) {
    var r = current(), d = dsMeta();
    document.getElementById("ds-desc").textContent = d.desc;
    heldLabel.textContent = d.unit.charAt(0).toUpperCase() + d.unit.slice(1) + " held out";
    document.getElementById("score-label").textContent = state.test === "honest"
      ? "with whole " + d.unit + " held out" : "on the shuffled test";
    setMeter(r, animateIt);
    plainText(r, d);
    researchTable(r, d);
    document.getElementById("plain").hidden = state.view !== "plain";
    document.getElementById("research").hidden = state.view !== "research";
    highlightChart();
  }

  document.getElementById("ds-seg").addEventListener("change", function (e) {
    state.tag = e.target.value;
    var first = rowsFor(state.tag).filter(function (r) { return r.status === "AUDITED"; })[0];
    state.unit = first.unit; mPos.dot = null; shown.score = null;
    buildModelList(); drawAll(); render(false);
  var lastW = window.innerWidth, rt = null;
  window.addEventListener("resize", function () {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth; clearTimeout(rt);
    rt = setTimeout(function () { drawHero(); buildMeter(); mPos.dot = null; shown.score = null; drawAll(); render(false); }, 150);
  });
  });
  document.getElementById("test-seg").addEventListener("change", function (e) { state.test = e.target.value; render(true); });
  document.getElementById("view-seg").addEventListener("change", function (e) { state.view = e.target.value; render(false); });

  // ---------------------------------------------------------------- all-models chart
  var chart = document.getElementById("all-chart");
  var tip = document.getElementById("tip");
  function drawAll() {
    while (chart.firstChild) chart.removeChild(chart.firstChild);
    var rows = rowsFor(state.tag).filter(function (r) { return r.status === "AUDITED"; })
      .sort(function (a, b) { return b.headline - a.headline; });
    var skipped = rowsFor(state.tag).filter(function (r) { return r.status !== "AUDITED"; });
    var W = Math.max(300, Math.round(chart.parentNode.clientWidth)), narrow = W < 600;
    var left = narrow ? 10 : 190, right = W - (narrow ? 12 : 150), top = narrow ? 52 : 30, step = narrow ? 58 : 46, lo = 0.4, hi = 1.0;
    var Hh = top + step * rows.length + 40;
    chart.setAttribute("viewBox", "0 0 " + W + " " + Hh);
    function X(v) { return left + (v - lo) / (hi - lo) * (right - left); }
    (narrow ? [0.4, 0.6, 0.8, 1.0] : [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]).forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: narrow ? 14 : top - 14, y2: top + step * rows.length - (narrow ? 22 : 14), stroke: "var(--hairline)",
        "stroke-width": v === 0.5 ? 1.5 : 1, "stroke-dasharray": v === 0.5 ? "4 4" : "none" }, chart);
      var t = el("text", { x: X(v), y: top + step * rows.length + (narrow ? 0 : 10), "text-anchor": "middle", class: "t-axis" }, chart);
      t.textContent = Math.round(v * 100) + "%";
    });
    var ch = el("text", { x: X(0.5) + 6, y: narrow ? 10 : top - 18, class: "t-axis" }, chart); ch.textContent = "chance";
    rows.forEach(function (r, i) {
      var y = top + i * step + (narrow ? 18 : 6);
      var g = el("g", { class: "row-g", tabindex: "0", role: "button", "data-unit": r.unit,
        "aria-label": shortName(r.model) + ": shuffled " + pct(r.headline) + ", held out " + pct(r.honest) + ", tax " + signed(r.tax_pp) + " points, " + r.tax_state }, chart);
      el("rect", { class: "hit", x: 0, y: narrow ? y - 40 : y - 21, width: W, height: narrow ? 56 : 42, rx: 6 }, g);
      var nm = narrow
        ? el("text", { x: 10, y: y - 18, "text-anchor": "start", class: "t-name" + (r.kind === "classical" ? " classical" : "") }, g)
        : el("text", { x: left - 16, y: y + 5, "text-anchor": "end", class: "t-name" + (r.kind === "classical" ? " classical" : "") }, g);
      nm.textContent = shortName(r.model);
      el("line", { x1: X(r.honest), x2: X(r.headline), y1: y, y2: y, stroke: r.honest < r.headline ? "var(--shortcut)" : "var(--graphite)", "stroke-width": 4, "stroke-linecap": "round" }, g);
      el("circle", { cx: X(r.headline), cy: y, r: 8, fill: "var(--paper)", stroke: "var(--graphite)", "stroke-width": 2.5 }, g);
      el("circle", { cx: X(r.honest), cy: y, r: 8, fill: "var(--ink)", stroke: "var(--paper)", "stroke-width": 2 }, g);
      var tv = narrow ? el("text", { x: W - 10, y: y - 18, "text-anchor": "end", class: "t-val" }, g) : el("text", { x: right + 20, y: y + 5, class: "t-val" }, g);
      tv.textContent = (r.tax_pp > 0 ? "\u2212" : "+") + Math.abs(r.tax_pp).toFixed(1) + " pts " + r.tax_state;
      function show(evt) {
        tip.hidden = false;
        tip.innerHTML = "";
        tip.appendChild(h("b", null, shortName(r.model)));
        tip.appendChild(h("div", { class: "mono" }, "shuffled " + f3(r.headline) + " " + ci3(r.headline_ci)));
        tip.appendChild(h("div", { class: "mono" }, "held out " + f3(r.honest) + " " + ci3(r.honest_ci)));
        var line = h("div", { class: "mono" }, "tax " + signed(r.tax_pp) + " pp [" + signed(r.tax_ci[0]) + ", " + signed(r.tax_ci[1]) + "] ");
        line.appendChild(stateSpan(r.tax_state)); tip.appendChild(line);
        var box = chart.getBoundingClientRect(), wrap = chart.parentNode.getBoundingClientRect();
        var scale = box.width / W;
        var tx = Math.min(Math.max(X(r.headline) * scale - 140, 0), Math.max(0, box.width - 290));
        tip.style.left = tx + "px";
        tip.style.top = ((y + 26) * scale + (box.top - wrap.top)) + "px";
      }
      g.addEventListener("mouseenter", show); g.addEventListener("focus", show);
      g.addEventListener("mouseleave", function () { tip.hidden = true; });
      g.addEventListener("blur", function () { tip.hidden = true; });
      g.addEventListener("click", function () { state.unit = r.unit; buildModelList(); render(true); });
      g.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); state.unit = r.unit; buildModelList(); render(true); } });
    });
    var note = "Ring: shuffled test. Dot: " + dsMeta().unit + " held out. Bold: classical decoders.";
    if (skipped.length) note += " Not shown: " + skipped.map(function (r) { return shortName(r.model); }).join(", ") + ", skipped because its channel map did not fit the recording.";
    if (state.tag !== "D-A") note += " The foundation models sit at chance on this task, so a near-zero tax does not show that shortcuts are absent.";
    document.getElementById("all-note").textContent = note;
    buildTable(rows);
  }
  function highlightChart() {
    Array.prototype.forEach.call(chart.querySelectorAll(".row-g"), function (g) {
      g.querySelector(".hit").style.fill = g.getAttribute("data-unit") === state.unit ? "var(--panel)" : "";
    });
  }
  function buildTable(rows) {
    var box = document.getElementById("all-table");
    box.innerHTML = "";
    var t = h("table"), th = h("thead"), tr = h("tr");
    ["Model", "Shuffled [95% CI]", "Held out [95% CI]", "Tax pp [95% CI]", "State"].forEach(function (c) { tr.appendChild(h("th", { scope: "col" }, c)); });
    th.appendChild(tr); t.appendChild(th);
    var tb = h("tbody");
    rows.forEach(function (r) {
      var row = h("tr");
      row.appendChild(h("td", null, shortName(r.model)));
      row.appendChild(h("td", { class: "num" }, f3(r.headline) + " " + ci3(r.headline_ci)));
      row.appendChild(h("td", { class: "num" }, f3(r.honest) + " " + ci3(r.honest_ci)));
      row.appendChild(h("td", { class: "num" }, signed(r.tax_pp) + " [" + signed(r.tax_ci[0]) + ", " + signed(r.tax_ci[1]) + "]"));
      var td = h("td"); td.appendChild(stateSpan(r.tax_state)); row.appendChild(td);
      tb.appendChild(row);
    });
    t.appendChild(tb); box.appendChild(t);
  }
  var tableToggle = document.getElementById("table-toggle");
  tableToggle.addEventListener("click", function () {
    var box = document.getElementById("all-table");
    box.hidden = !box.hidden;
    tableToggle.setAttribute("aria-expanded", String(!box.hidden));
    tableToggle.textContent = box.hidden ? "Show as table" : "Hide table";
  });
  window.addEventListener("scroll", function () { tip.hidden = true; }, { passive: true });

  buildModelList(); drawAll(); render(false);
  var lastW = window.innerWidth, rt = null;
  window.addEventListener("resize", function () {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth; clearTimeout(rt);
    rt = setTimeout(function () { drawHero(); buildMeter(); mPos.dot = null; shown.score = null; drawAll(); render(false); }, 150);
  });

  // ---------------------------------------------------------------- terminal replay (real output, 30 Dec 2026)
  var RUNS = {
    shuffled: {
      note: "nullcheck_split_demo.py ships with this showcase and uses only the public v3 API: 10 people, 40 windows each, split by window.",
      lines: [
        { c: "cmd", t: "$ python nullcheck_split_demo.py shuffled", typed: true },
        { t: "NullCheck, claim: cross-subject" },
        { t: "S4 info: smallest gap between a train and a test window of one recording: 0 samples (0 s)" },
        { c: "err", t: "S2 error: 10 of 10 test subjects are also in train: 0, 1, 2, 3, 4 and 5 more" },
        { c: "cmd", t: "$ echo $?", typed: true },
        { c: "err", t: "1" }
      ]
    },
    person: {
      note: "Same ten people, split so that two whole people form the test set.",
      lines: [
        { c: "cmd", t: "$ python nullcheck_split_demo.py by-person", typed: true },
        { t: "NullCheck, claim: cross-subject" },
        { c: "ok", t: "No errors found in what was checked." },
        { c: "cmd", t: "$ echo $?", typed: true },
        { c: "ok", t: "0" }
      ]
    },
    gate: {
      note: "The script inside the repository's action.yml, run locally on the committed ds004504 ts-lr report. The action gates a saved report; it does not run an audit.",
      lines: [
        { c: "cmd", t: "$ NULLCHECK_REPORT=results/demo/ds004504/ts-lr/nullcheck-report.json \\", typed: true },
        { c: "cmd", t: "  NULLCHECK_FAIL_ON=RED NULLCHECK_LOCK=eval/LOCK.sha256 python3 gate.py", typed: true },
        { t: "NullCheck summary: RED; not scored: ['P4', 'P5']; fail-on: RED" },
        { c: "err", t: "NullCheck gate: failed: summary_state RED is at or above RED" },
        { c: "cmd", t: "$ echo $?", typed: true },
        { c: "err", t: "1" }
      ]
    }
  };
  var out = document.getElementById("term-out");
  var termNote = document.getElementById("term-note");
  var runId = 0, current_run = "shuffled";
  function play(name) {
    current_run = name;
    var my = ++runId, run = RUNS[name];
    termNote.textContent = run.note;
    out.textContent = "";
    out.setAttribute("aria-busy", "true");
    if (reduce) {
      run.lines.forEach(function (l) { var s = h("span", l.c ? { class: l.c } : null, l.t + "\n"); out.appendChild(s); });
      out.removeAttribute("aria-busy");
      return;
    }
    var i = 0;
    function next() {
      if (my !== runId) return;
      if (i >= run.lines.length) { out.removeAttribute("aria-busy"); return; }
      var l = run.lines[i++];
      var span = h("span", l.c ? { class: l.c } : null, "");
      out.appendChild(span);
      if (l.typed) {
        var k = 0, caret = h("span", { class: "caret" }, " ");
        out.appendChild(caret);
        (function type() {
          if (my !== runId) return;
          span.textContent = l.t.slice(0, ++k);
          if (k < l.t.length) setTimeout(type, 22);
          else { caret.remove(); span.textContent += "\n"; setTimeout(next, 260); }
        })();
      } else { span.textContent = l.t + "\n"; setTimeout(next, 180); }
    }
    next();
  }
  var tabs = Array.prototype.slice.call(document.querySelectorAll(".term-tabs [role=tab]"));
  function select(tab, focus) {
    tabs.forEach(function (t) { var on = t === tab; t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1; });
    document.getElementById("term").setAttribute("aria-labelledby", tab.id);
    if (focus) tab.focus();
    play(tab.getAttribute("data-run"));
  }
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { select(t); });
    t.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { e.preventDefault(); select(tabs[(i + 1) % tabs.length], true); }
      if (e.key === "ArrowLeft") { e.preventDefault(); select(tabs[(i + tabs.length - 1) % tabs.length], true); }
    });
  });
  document.getElementById("replay").addEventListener("click", function () { play(current_run); });
  // start the first recording when the terminal scrolls into view
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      if (entries[0].isIntersecting) { play("shuffled"); io.disconnect(); }
    }, { threshold: 0.4 });
    io.observe(document.getElementById("term"));
  } else { play("shuffled"); }
  // static fallback until visible
  RUNS.shuffled.lines.forEach(function (l) { out.appendChild(h("span", l.c ? { class: l.c } : null, l.t + "\n")); });
  termNote.textContent = RUNS.shuffled.note;

  // ---------------------------------------------------------------- video slot
  (function video() {
    var url = (window.NC_VIDEO_URL || "").trim();
    var ok = /^https:\/\/(www\.youtube-nocookie\.com\/embed\/|www\.youtube\.com\/embed\/|www\.loom\.com\/embed\/)[A-Za-z0-9_\-?=&]+$/.test(url);
    if (!ok) return;
    var box = document.getElementById("video");
    box.innerHTML = ""; box.classList.remove("empty");
    var f = h("iframe", { src: url, title: "NullCheck three-minute walkthrough", loading: "lazy",
      allow: "accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen", allowfullscreen: "" });
    box.appendChild(f);
  })();
})();

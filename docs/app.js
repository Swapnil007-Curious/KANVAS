/* KANVAS demo: a static port of app/app.py (Streamlit) and app/motion.js.
 *
 * The page runs the canonical KAAM in the browser (kaam.js on model.json) and takes everything else it shows
 * from demo.json (scripts/export_web.py). Every function below mirrors the app.py function of the same name;
 * Streamlit's rerun becomes update(), which recomputes the model and redraws what changed.
 */
(() => {
  "use strict";

  // ---------------------------------------------------------------- app.py constants
  const EMBER = "#FF6A55", GLACIER = "#5BA8FF";
  const INK1 = "#0D0F13", INK2 = "#14171D", INK3 = "#1B1F27";
  const PAPER = "#E9EBEE", LABEL = "#D3D7DD", FOG = "#A0A6B1", SMOKE = "#7C838F";
  const HAIR = "rgba(255,255,255,0.07)", GRID = "rgba(255,255,255,0.055)";
  const SANS = '"Mona Sans", system-ui, sans-serif';
  const MONO = '"IBM Plex Mono", ui-monospace, monospace';
  const PLOT_CFG = { displayModeBar: false, displaylogo: false, scrollZoom: false, responsive: false };
  const TEMPLATE_NONE = { data: { scatter: [{ type: "scatter" }] } };  // plotly.py template="none"
  const MINUS = "−";

  let MODEL, B, NAMES, D, Y_RANGE, LOOKUP, KEY, TEMPLATE, CASES;

  // ---------------------------------------------------------------- Python number formatting
  // Python rounds an exact binary tie to even; toFixed rounds it up. Both see the exact binary value otherwise.
  function fixed(x, d) {
    const s = x.toFixed(d), k = x * Math.pow(10, d);
    if (Number.isInteger(k * 2) && !Number.isInteger(k)) {
      const down = (Math.floor(Math.abs(k)) * Math.sign(k)) / Math.pow(10, d);
      const even = Math.floor(Math.abs(k)) % 2 === 0;
      return even ? down.toFixed(d) : s;
    }
    return s;
  }
  function groupFixed(x, d) {
    const [i, f] = fixed(x, d).split(".");
    return i.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (f !== undefined ? "." + f : "");
  }
  const fmtG = (d) => (d === 0 ? "0" : String(Number(d.toPrecision(6))));
  const plural = (d, word) => fmtG(d) + " " + word + (d === 1 ? "" : "s");
  const signed = (v, digits = 2) => (v < 0 || Object.is(v, -0) ? MINUS : "+") + fixed(Math.abs(v), digits);
  const pct = (p) => fixed(100 * p, 1) + "%";
  const rgba = (hex, a) => {
    const h = hex.replace("#", "");
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${fixed(a, 3)})`;
  };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  // printf for the slider formats ("%.1f%%"), as Streamlit's sprintf-js renders them
  const sprintf = (f, v) => f.replace(/%\.(\d)f/, (m, d) => v.toFixed(+d)).replace("%%", "%");

  // label, display scale (raw / scale = what a person reads), formatter, input widget, slider step + printf
  const META = {
    plan_cpu: { label: "CPU request", scale: 100, show: (d) => plural(d, "core"), kind: "select" },
    plan_mem: { label: "Memory request", scale: 1, show: (d) => fixed(d, 2) + " GB", kind: "select" },
    plan_gpu: { label: "GPU request", scale: 100, show: (d) => fmtG(d) + " GPU" + (d > 1 ? "s" : ""), kind: "select" },
    inst_num: { label: "Instances", scale: 1, show: (d) => plural(d, "instance"), kind: "select" },
    cap_gpu: { label: "Machine size", scale: 1, show: (d) => fmtG(d) + "-GPU machine", kind: "radio" },
    avg_cpu_usr: { label: "Machine user CPU", scale: 1, show: (d) => fixed(d, 1) + "%", kind: "slider", step: 0.1, fmt: "%.1f%%" },
    avg_gpu_util: { label: "Machine GPU utilisation", scale: 1, show: (d) => fixed(d, 0) + "%", kind: "slider", step: 1.0,
      fmt: "%.0f%%", help: "Summed over the machine's GPUs, so above 100% is normal." },
    avg_cpu_kernel: { label: "Machine kernel CPU", scale: 1, show: (d) => fixed(d, 1) + "%", kind: "slider", step: 0.1, fmt: "%.1f%%" },
    avg_load_1: { label: "Machine load average", scale: 1, show: (d) => fixed(d, 1), kind: "slider", step: 0.5, fmt: "%.1f" },
    avg_net_receive: { label: "Machine network receive", scale: 1e6, show: (d) => groupFixed(d, 0) + " MB/s", kind: "slider",
      step: 1.0, fmt: "%.0f MB/s" },
  };
  const REQUEST = ["plan_cpu", "plan_mem", "plan_gpu", "inst_num"];
  const MACHINE = ["cap_gpu", "avg_cpu_kernel", "avg_cpu_usr", "avg_gpu_util", "avg_load_1", "avg_net_receive"];

  const show = (name, raw) => META[name].show(raw / META[name].scale);
  const r6 = (x) => Math.round(x * 1e6) / 1e6;

  function count(key, value, text, { dec = 0, sign = false, group = false, suffix = "", reveal = false } = {}) {
    return `<span data-kv="count" data-key="${key}" data-to="${value.toFixed(6)}" data-dec="${dec}" ` +
      `data-sign="${+sign}" data-group="${+group}" data-suffix="${suffix}"${reveal ? ' data-reveal="1"' : ""}>${text}</span>`;
  }

  function percentile(name, raw) {
    const d = D[name];
    if (d.values) {
      let below = 0, eq = 0, total = 0;
      d.values.forEach((v, i) => { total += d.counts[i]; if (v < raw) below += d.counts[i]; else if (v === raw) eq += d.counts[i]; });
      return (100 * (below + eq / 2)) / total;
    }
    return interp(raw, d.quantiles, d.quantiles.map((_, i) => (100 * i) / (d.quantiles.length - 1)));
  }

  function interp(x, xp, fp) {  // numpy.interp
    const n = xp.length;
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
    return xp[hi] === xp[lo] ? fp[lo] : fp[lo] + ((x - xp[lo]) * (fp[hi] - fp[lo])) / (xp[hi] - xp[lo]);
  }

  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  const phi = (name, raw) => KAAM.phi(MODEL, name, raw);

  // ---------------------------------------------------------------- input state (app.py: same names)
  // A slider can only show values on its step grid, but a real task's telemetry (22.43%) is not on it. The slider
  // shows the nearest grid value, and an input nobody has touched keeps the task's exact recorded value, so a
  // loaded task reproduces the paper's numbers exactly.
  const S = { w: {}, exact: null, case: null, curve: "auto", lastClick: null, tab: "predict" };

  function _to_widget(name, raw) {
    const m = META[name];
    if (m.kind !== "slider") return raw;
    return r6(Math.round(raw / m.scale / m.step) * m.step);
  }

  function _bounds(name) {
    const m = META[name], d = D[name];
    return [r6(Math.floor(d.lo / m.scale / m.step) * m.step), r6(Math.ceil(d.hi / m.scale / m.step) * m.step)];
  }

  function _from_widget(name) {
    const v = S.w[name];
    if (S.exact !== null && v === _to_widget(name, S.exact[name])) return S.exact[name];
    return META[name].kind === "slider" ? v * META[name].scale : v;
  }

  function _set_inputs(values) {
    S.exact = Object.assign({}, values);
    for (const n of NAMES) S.w[n] = _to_widget(n, values[n]);
  }

  function _on_case() {
    if (S.case) _set_inputs(CASES[S.case].values);
  }

  function _on_edit(name) {
    if (S.exact === null || S.w[name] !== _to_widget(name, S.exact[name])) S.case = null;
  }

  // ---------------------------------------------------------------- the model, live
  function compute() {
    const raw = {};
    for (const n of NAMES) raw[n] = _from_widget(n);
    const p = KAAM.predict(MODEL, raw);
    const base = MODEL.baseline_logit;
    const logit = p.logit, risk = p.risk;
    const flagged = risk >= B.threshold;
    const requestKey = KEY.map((k) => KAAM.clipped(MODEL, k, raw[k]));
    const [runs, failed] = LOOKUP.get(JSON.stringify(requestKey)) || [0, 0];
    const kase = B.cases.find((c) => NAMES.every((n) => Math.abs(raw[n] - c.values[n]) <= 1e-9 * Math.max(1, Math.abs(c.values[n])))) || null;
    const order = NAMES.slice().sort((a, b) => Math.abs(p.contrib[b]) - Math.abs(p.contrib[a]));
    return { raw, contrib: p.contrib, base, logit, risk, flagged, requestKey, runs, failed, case: kase, order };
  }

  // ---------------------------------------------------------------- charts
  function _layout(height, kw) {
    const lay = Object.assign({
      template: TEMPLATE_NONE, height, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: SANS, size: 13, color: FOG }, showlegend: false,
      hoverlabel: { bgcolor: INK3, bordercolor: "rgba(255,255,255,0.12)", font: { family: SANS, size: 13, color: PAPER } },
    }, kw);
    for (const k of Object.keys(lay)) {
      if (/^[xy]axis\d*$/.test(k)) Object.assign(lay[k], { automargin: true, linecolor: HAIR, tickcolor: HAIR });
    }
    return lay;
  }

  const _num_axis = (kw) => Object.assign({ tickfont: { family: MONO, size: 11.5, color: SMOKE }, gridcolor: GRID, zeroline: false }, kw);

  function waterfall_fig(R) {
    const { order, contrib, raw, base, logit, risk } = R;
    const vals = order.map((n) => contrib[n]);
    const ends = [], starts = [];
    let acc = base;
    for (const v of vals) { starts.push(acc); acc += v; ends.push(acc); }
    const rows = order.map((n) => `${META[n].label}  <span style='color:${SMOKE}'>${show(n, raw[n])}</span>`);
    const cats = ["Average training task"].concat(rows, ["This task"]);
    const data = [{
      type: "bar", y: rows, x: vals, base: starts, orientation: "h", width: 0.62, customdata: order,
      marker: { color: vals.map((v) => (v > 0 ? EMBER : GLACIER)), line: { width: 0 }, cornerradius: 3 },
      text: vals.map((v) => signed(v)), textposition: "outside", cliponaxis: false,
      textfont: { family: MONO, size: 12.5, color: FOG },
      hovertext: order.map((n) => `${META[n].label}: ${show(n, raw[n])} (training percentile ` +
        `${fixed(percentile(n, raw[n]), 0)})<br>${signed(contrib[n], 3)} log-odds vs the ` +
        `average training task<br>click to see this feature's curve`),
      hoverinfo: "text", selected: { marker: { opacity: 1 } }, unselected: { marker: { opacity: 0.3 } },
    }, {
      type: "scatter", y: [cats[0], cats[cats.length - 1]], x: [base, logit], mode: "markers+text", hoverinfo: "skip",
      marker: { size: 12, color: PAPER, line: { color: INK2, width: 3 } },
      text: [`  ${signed(base)}  <span style='color:${SMOKE}'>risk ${pct(1 / (1 + Math.exp(-base)))}</span>`,
        `  ${signed(logit)}  <span style='color:${SMOKE}'>risk ${pct(risk)}</span>`],
      textposition: "middle right", textfont: { family: MONO, size: 13, color: PAPER }, cliponaxis: false,
    }];
    // connectors: each bar starts where the one above it ended
    const shapes = [base].concat(ends).map((x, k) => ({ type: "line", x0: x, x1: x, y0: k + 0.31, y1: k + 0.69,
      line: { color: "rgba(255,255,255,0.22)", width: 1 } }));
    shapes.push({ type: "line", x0: 0, x1: 0, xref: "x", y0: 0, y1: 1, yref: "y domain",
      line: { color: "rgba(255,255,255,0.32)", width: 1, dash: "dot" } });
    const lo = Math.min(...starts, ...ends, base, 0), hi = Math.max(...starts, ...ends, base, 0), span = hi - lo;
    const layout = _layout(478, {
      margin: { l: 70, r: 12, t: 4, b: 46 }, bargap: 0.3, clickmode: "event+select", meta: { kind: "wf" },
      hovermode: "closest", dragmode: "pan", shapes,
      annotations: [{ x: 0, y: -1.05, yref: "y", text: "flag threshold, risk 50%", showarrow: false,
        font: { family: SANS, size: 11.5, color: FOG }, yanchor: "middle", bgcolor: INK2, borderpad: 3 }],
      xaxis: _num_axis({ range: [lo - 0.08 * span, hi + 0.45 * span], showgrid: true,
        title: { text: "log-odds of failure  ·  each bar: change vs the average training task", font: { size: 12, color: SMOKE } } }),
      yaxis: { categoryorder: "array", categoryarray: cats, range: [11.6, -1.45], automargin: true, showgrid: false,
        tickfont: { family: SANS, size: 13.5, color: LABEL }, ticksuffix: "   " },
    });
    return { data, layout };
  }

  function _hist(name) {
    const d = D[name], s = META[name].scale;
    if (d.values) return [d.values.map((v) => v / s), d.counts, ((d.hi - d.lo) / s) * 0.018];
    const e = d.hist.edges.map((v) => v / s);
    return [e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2), d.hist.counts, (e[1] - e[0]) * 0.82];
  }

  function curve_fig(name, R, height) {
    const s = META[name].scale, d = D[name];
    const g = linspace(d.lo, d.hi, 400);
    const y = g.map((v) => phi(name, v) - MODEL.phi_mean[name]);
    const xv = R.raw[name] / s, c = R.contrib[name];
    const tone = c > 0 ? EMBER : GLACIER;
    const sparse = !!d.values && d.values.length <= 3;
    const [hx, hc, hw] = _hist(name);
    const data = [{ type: "bar", x: hx, y: hc, width: hw, xaxis: "x", yaxis: "y2",
      marker: { color: "rgba(160,166,177,0.30)", line: { width: 0 }, cornerradius: 1.5 },
      hovertemplate: "%{y:,} training tasks<extra></extra>" }];
    // app.py also asks for a zero line and for shading outside the training 5th-95th percentiles, but plotly.py
    // drops both (fig.add_hline / add_vrect run while the primary axes hold no trace yet, and make_subplots skips
    // "empty" subplots), so the original renders neither. They are left out here too, to match.
    if (sparse) {  // two real values: draw the points, and only hint at the spline between them
      data.push({ type: "scatter", x: g.map((v) => v / s), y, mode: "lines", hoverinfo: "skip", xaxis: "x", yaxis: "y",
        line: { color: SMOKE, width: 1.3, dash: "dot" } });
      data.push({ type: "scatter", x: d.values.map((v) => v / s), y: d.values.map((v) => phi(name, v) - MODEL.phi_mean[name]),
        mode: "markers", hoverinfo: "skip", xaxis: "x", yaxis: "y", marker: { size: 10, color: LABEL } });
    } else {  // a soft halo under the line, so the learned curve reads as the one luminous thing in the panel
      data.push({ type: "scatter", x: g.map((v) => v / s), y, mode: "lines", hoverinfo: "skip", xaxis: "x", yaxis: "y",
        line: { color: "rgba(233,235,238,0.07)", width: 11 } });
      data.push({ type: "scatter", x: g.map((v) => v / s), y, mode: "lines", hoverinfo: "skip", xaxis: "x", yaxis: "y",
        line: { color: PAPER, width: 2.4 } });
    }
    data.push({ type: "scatter", x: [xv], y: [c], mode: "markers", hoverinfo: "skip", xaxis: "x", yaxis: "y",
      marker: { size: 38, color: rgba(tone, 0.20), line: { width: 0 } } });
    data.push({ type: "scatter", x: [xv], y: [c], mode: "markers+text", xaxis: "x", yaxis: "y",
      marker: { size: 15, color: tone, line: { color: INK2, width: 2.5 } },
      text: [`    ${signed(c)}`], textposition: "middle right",
      textfont: { family: MONO, size: 15, color: PAPER }, cliponaxis: false,
      hovertemplate: `${show(name, R.raw[name])}: ${signed(c, 3)} log-odds<extra></extra>` });
    const layout = _layout(height, {
      margin: { l: 8, r: 8, t: 8, b: 46 }, meta: { kind: "curve", feature: name },
      xaxis: _num_axis({ anchor: "y", domain: [0, 0.94], showgrid: false,
        title: { text: META[name].label, font: { size: 12, color: SMOKE } },
        ticksuffix: { plan_cpu: " cores", plan_gpu: " GPU", plan_mem: " GB", avg_net_receive: " MB/s" }[name] || "" }),
      yaxis: _num_axis({ anchor: "x", domain: [0, 1], range: Y_RANGE.slice(),
        title: { text: "log-odds vs average task", font: { size: 12, color: SMOKE } } }),
      yaxis2: { anchor: "x", overlaying: "y", side: "right", range: [0, Math.max(...hc) * 4.6], visible: false },
    });
    return { data, layout };
  }

  // make_subplots(rows=2, cols=5, horizontal_spacing=0.035, vertical_spacing=0.17)
  const MINI_X = [[0, 0.172], [0.207, 0.379], [0.414, 0.586], [0.621, 0.7929999999999999], [0.828, 1]];
  const MINI_Y = [[0.585, 1], [0, 0.415]];

  function minis_fig(R) {
    const data = [], layout = _layout(400, { margin: { l: 6, r: 6, t: 34, b: 6 }, meta: { kind: "mini" }, annotations: [] });
    NAMES.forEach((n, i) => {
      const r = Math.floor(i / 5), c = i % 5, ax = i === 0 ? "" : String(i + 1);
      const s = META[n].scale, d = D[n];
      const g = linspace(d.lo, d.hi, 200);
      const y = g.map((v) => phi(n, v) - MODEL.phi_mean[n]);
      const cv = R.contrib[n];
      const xa = "x" + ax, ya = "y" + ax;
      // (the zero line app.py adds per subplot is dropped by plotly.py for the same reason as in curve_fig)
      if (d.values && d.values.length <= 3) {
        data.push({ type: "scatter", x: g.map((v) => v / s), y, mode: "lines", line: { color: SMOKE, width: 1.2, dash: "dot" },
          hoverinfo: "skip", xaxis: xa, yaxis: ya });
        data.push({ type: "scatter", x: d.values.map((v) => v / s), y: d.values.map((v) => phi(n, v) - MODEL.phi_mean[n]),
          mode: "markers", hoverinfo: "skip", marker: { size: 7, color: LABEL }, xaxis: xa, yaxis: ya });
      } else {
        data.push({ type: "scatter", x: g.map((v) => v / s), y, mode: "lines", line: { color: PAPER, width: 1.8 },
          hoverinfo: "skip", xaxis: xa, yaxis: ya });
      }
      data.push({ type: "scatter", x: [R.raw[n] / s], y: [cv], mode: "markers", xaxis: xa, yaxis: ya,
        marker: { size: 10, color: cv > 0 ? EMBER : GLACIER, line: { color: INK2, width: 2 } },
        hovertemplate: `${META[n].label}: ${show(n, R.raw[n])}<br>${signed(cv, 3)} log-odds<extra></extra>` });
      layout["xaxis" + ax] = { anchor: ya, domain: MINI_X[c], showticklabels: false, showgrid: false, showline: false, zeroline: false };
      layout["yaxis" + ax] = { anchor: xa, domain: MINI_Y[r], range: Y_RANGE.slice(), showticklabels: false, showgrid: false,
        zeroline: false, showline: false };
      layout.annotations.push({ text: META[n].label, x: MINI_X[c][0], xanchor: "left", xref: "paper", y: MINI_Y[r][1],
        yanchor: "bottom", yref: "paper", showarrow: false, font: { size: 12.5, family: SANS, color: LABEL } });
    });
    return { data, layout: _layout(400, layout) };
  }

  // ---------------------------------------------------------------- plot hosting (Streamlit sets the width)
  const plotted = new Map();

  function plot(host, fig, { fresh = false } = {}) {
    let gd = host.firstElementChild;
    const width = host.getBoundingClientRect().width || 500;  // 500: a chart in a hidden tab
    fig.layout.width = width;
    if (fresh || !gd) {  // a new chart element, as a Streamlit rerun mounts one (motion.js animates new ones)
      if (gd) { Plotly.purge(gd); gd.remove(); }
      gd = document.createElement("div");
      host.appendChild(gd);
      Plotly.newPlot(gd, fig.data, fig.layout, PLOT_CFG);
    } else {
      Plotly.react(gd, fig.data, fig.layout, PLOT_CFG);
    }
    host.style.height = fig.layout.height + "px";
    plotted.set(host, gd);
    return gd;
  }

  const ro = new ResizeObserver((entries) => {
    for (const en of entries) {
      const gd = plotted.get(en.target);
      const w = en.target.getBoundingClientRect().width;
      if (gd && gd.layout && w > 0 && Math.abs(gd.layout.width - w) > 0.05) Plotly.relayout(gd, { width: w });
    }
  });

  // ---------------------------------------------------------------- sidebar widgets
  const widgets = {};

  function buildSlider(n, options) {
    // options: list of widget values (raw for select sliders, display units for sliders); fmt: value -> label
    const m = META[n];
    const host = document.querySelector(`[data-widget="${n}"]`);
    const id = "w-" + n;
    host.innerHTML = `<div data-testid="stSlider"><div data-testid="stWidgetLabel"><label for="${id}">${esc(m.label)}</label>` +
      (m.help ? `<button type="button" data-testid="stTooltipIcon" aria-label="Help for ${esc(m.label)}" data-help="${esc(m.help)}">` +
        `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg></button>` : "") +
      `</div><div class="st-slider-group"><div class="st-slider-rail"><div class="st-slider-track"><div class="st-slider-fill"></div></div>` +
      `<div class="st-slider-thumb"><div data-testid="stSliderThumbValue"></div></div></div>` +
      `<div data-testid="stSliderTickBar"><span>${esc(options.fmt(options[0]))}</span><span>${esc(options.fmt(options[options.length - 1]))}</span></div>` +
      `<input type="range" id="${id}" min="0" max="${options.length - 1}" step="1"></div></div>`;
    const input = host.querySelector("input");
    const w = { kind: "slider", host, input, options, fill: host.querySelector(".st-slider-fill"),
      thumb: host.querySelector(".st-slider-thumb"), value: host.querySelector('[data-testid="stSliderThumbValue"]'),
      rail: host.querySelector(".st-slider-rail") };
    input.addEventListener("input", () => paintSlider(w, +input.value));
    let timer = 0;
    input.addEventListener("change", () => {  // Streamlit sends a slider's value on release, 200 ms after the last change
      S.w[n] = options[+input.value];
      clearTimeout(timer);
      timer = setTimeout(() => { _on_edit(n); update(); }, 200);
    });
    widgets[n] = w;
  }

  function nearestIndex(options, v) {
    let best = 0;
    for (let i = 1; i < options.length; i++) if (Math.abs(options[i] - v) < Math.abs(options[best] - v)) best = i;
    return best;
  }

  function paintSlider(w, i) {
    const frac = w.options.length > 1 ? i / (w.options.length - 1) : 0;
    const width = w.rail.getBoundingClientRect().width;
    w.input.value = String(i);
    w.input.setAttribute("aria-valuetext", w.options.fmt(w.options[i]));
    w.fill.style.width = frac * 100 + "%";
    w.thumb.style.left = frac * 100 + "%";
    w.value.textContent = w.options.fmt(w.options[i]);
    // the value sits centred over the thumb, kept inside the widget at both ends
    const lw = w.value.getBoundingClientRect().width, pad = 5.625;
    const left = Math.max(-pad, Math.min(width + pad - lw, frac * width - lw / 2));
    w.value.style.left = left - (frac * width - pad) + "px";  // relative to the thumb's left edge
  }

  function buildRadio(n) {
    const m = META[n];
    const host = document.querySelector(`[data-widget="${n}"]`);
    host.innerHTML = `<div data-testid="stRadio" role="radiogroup" aria-labelledby="lbl-${n}">` +
      `<div data-testid="stWidgetLabel" id="lbl-${n}">${esc(m.label)}</div><div data-testid="stRadioGroup">` +
      D[n].choices.map((v, i) => `<label data-testid="stRadioOption"><input type="radio" name="w-${n}" value="${i}">` +
        `<span class="st-radio-dot"></span><span>${esc(show(n, v))}</span></label>`).join("") + `</div></div>`;
    const inputs = [...host.querySelectorAll("input")];
    inputs.forEach((inp) => inp.addEventListener("change", () => {
      S.w[n] = D[n].choices[+inp.value];
      _on_edit(n);
      update();
    }));
    widgets[n] = { kind: "radio", inputs };
  }

  function buildSidebar() {
    for (const n of REQUEST) {
      const opts = D[n].choices.slice();
      opts.fmt = (raw) => show(n, raw);
      buildSlider(n, opts);
    }
    for (const n of MACHINE) {
      const m = META[n];
      if (m.kind === "radio") { buildRadio(n); continue; }
      const [lo, hi] = _bounds(n);
      const steps = Math.round((hi - lo) / m.step);
      const opts = Array.from({ length: steps + 1 }, (_, i) => r6(lo + i * m.step));
      opts.fmt = (v) => sprintf(m.fmt, v);
      buildSlider(n, opts);
    }
  }

  function syncSidebar() {
    for (const n of NAMES) {
      const w = widgets[n], v = S.w[n];
      if (w.kind === "radio") w.inputs.forEach((inp) => { inp.checked = D[n].choices[+inp.value] === v; });
      else paintSlider(w, nearestIndex(w.options, v));
    }
  }

  // ---------------------------------------------------------------- tooltip for the help icon
  function initTooltip() {
    const tip = document.getElementById("tooltip");
    const showTip = (icon) => {
      tip.textContent = icon.dataset.help;
      tip.classList.add("show");
      const r = icon.getBoundingClientRect(), t = tip.getBoundingClientRect();
      tip.style.left = Math.round(Math.max(8, Math.min(window.innerWidth - t.width - 8, r.left))) + "px";
      tip.style.top = Math.round(r.top - t.height - 10 < 8 ? r.bottom + 10 : r.top - t.height - 10) + "px";
    };
    const hide = () => tip.classList.remove("show");
    document.querySelectorAll("[data-help]").forEach((icon) => {
      icon.addEventListener("mouseenter", () => showTip(icon));
      icon.addEventListener("focus", () => showTip(icon));
      icon.addEventListener("click", () => showTip(icon));
      icon.addEventListener("mouseleave", () => { if (document.activeElement !== icon) hide(); });  // a tap keeps it open until focus moves
      icon.addEventListener("blur", hide);
    });
  }

  // ---------------------------------------------------------------- segmented control: the four cases
  function buildCases() {
    const host = document.getElementById("cases");
    host.innerHTML = Object.keys(CASES).map((name) => `<button type="button" role="radio" aria-checked="false" data-case="${esc(name)}"><p>${esc(name)}</p></button>`).join("");
    host.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      S.case = S.case === b.dataset.case ? null : b.dataset.case;  // a second click clears the selection
      _on_case();
      update();
    }));
    FRAME.edgeFade(host);
    host.addEventListener("keydown", (ev) => {
      const bs = [...host.querySelectorAll("button")], i = bs.indexOf(document.activeElement);
      if (i < 0 || !["ArrowRight", "ArrowLeft"].includes(ev.key)) return;
      ev.preventDefault();
      bs[(i + (ev.key === "ArrowRight" ? 1 : bs.length - 1)) % bs.length].focus();
    });
  }

  function syncCases() {
    document.querySelectorAll("#cases button").forEach((b, i) => {
      b.setAttribute("aria-checked", String(b.dataset.case === S.case));
      b.tabIndex = (S.case ? b.dataset.case === S.case : i === 0) ? 0 : -1;
    });
  }

  // ---------------------------------------------------------------- selectbox: which curve
  function buildSelect() {
    const options = [{ value: "auto", label: "Largest bar" }].concat(NAMES.map((n) => ({ value: n, label: META[n].label })));
    const cb = FRAME.combobox(document.getElementById("curve-select"), { label: "Curve", options, onChange: (n) => { S.curve = n; renderCurve(compute()); } });
    return (n) => cb.set(n);
  }
  let setSelectLabel = () => {};

  // ---------------------------------------------------------------- page sections
  function renderTop(R) {
    const kase = R.case;
    document.getElementById("case-note").innerHTML = kase
      ? `<div class="src" style="font-size:.86rem;padding-bottom:.78rem">Test task picked by a fixed ` +
        `rule: <span style="color:${LABEL}">${esc(kase.rule)}</span>. It actually ` +
        `<span style="color:${LABEL}">${kase.true_label ? "failed" : "finished normally"}</span>.</div>`
      : '<div class="src" style="font-size:.86rem;padding-bottom:.78rem">Custom input. Move any slider ' +
        "on the left and every number below updates.</div>";
  }

  function renderCards(R) {
    const { risk, flagged, contrib, base, logit, runs, failed } = R;
    const tone = flagged ? EMBER : GLACIER;
    const strength = 0.10 + 0.42 * Math.min(1.0, Math.abs(risk - B.threshold) / 0.5);  // glow grows with distance from the line
    const [glowE, glowG] = flagged ? [strength, 0.0] : [0.0, strength];
    const first = document.getElementById("app").classList.contains("first-run");
    const d = (ms) => (first ? `--d:${ms}ms;` : "");
    document.getElementById("card-readout").innerHTML =
      `<div class="card hero readout kv-in" style="${d(360)}--tone:${tone};--chip:${rgba(tone, 0.12)};--edge:${rgba(tone, 0.35)}">` +
      `<div class="glow e" data-kv="style" data-key="glow-e" data-prop="opacity" data-to="${glowE.toFixed(4)}" style="opacity:${glowE.toFixed(4)}"></div>` +
      `<div class="glow g" data-kv="style" data-key="glow-g" data-prop="opacity" data-to="${glowG.toFixed(4)}" style="opacity:${glowG.toFixed(4)}"></div>` +
      `<div class="inner"><div class="eyebrow">Predicted failure risk</div>` +
      `<div class="risk"><span class="n">${count("risk", 100 * risk, fixed(100 * risk, 1), { dec: 1 })}</span><span class="u">%</span></div>` +
      `<div class="rail"><div class="fill" data-kv="style" data-key="rail" data-prop="width" data-unit="%" ` +
      `data-to="${(100 * risk).toFixed(4)}" style="width:${(100 * risk).toFixed(4)}%"></div><div class="notch"></div></div>` +
      `<div class="scale"><span>0</span><span>flag at 50</span><span>100</span></div>` +
      `<div class="verdict"><span class="pill">${flagged ? "Flagged" : "Not flagged"}</span></div></div></div>`;
    const total = NAMES.reduce((a, n) => a + contrib[n], 0);
    document.getElementById("card-ledger").innerHTML =
      `<div class="card hero ledger kv-in" style="${d(430)}"><div class="eyebrow">The arithmetic</div>` +
      `<div class="row" style="margin-top:.55rem"><span class="lbl">Average training task</span>` +
      `<span class="val">${count("l-base", base, signed(base, 3), { dec: 3, sign: true })}</span></div>` +
      `<div class="row"><span class="lbl">Ten pushes, the bars below</span>` +
      `<span class="val">${count("l-sum", total, signed(total, 3), { dec: 3, sign: true })}</span></div>` +
      `<div class="total"><span class="lbl">This task, in log-odds</span>` +
      `<span class="val">${count("l-logit", logit, signed(logit, 3), { dec: 3, sign: true })}</span></div>` +
      `<div class="note">sigmoid(${signed(logit, 3)}) = <b>${pct(risk)}</b>. The bars add up exactly.</div></div>`;
    let facts;
    if (runs) {
      facts = `<div class="fact"><span class="big">${count("runs", runs, groupFixed(runs, 0), { group: true })}</span>` +
        `training runs made this exact request on this machine size</div>` +
        `<div class="fact"><span class="big">${count("fail", (100 * failed) / runs, pct(failed / runs), { dec: 1, suffix: "%" })}</span>` +
        `of those runs failed</div>`;
    } else {
      facts = '<div class="fact" style="padding-top:.5rem">No training task made this exact request on this ' +
        "machine size. The model is combining what it learned about each input separately.</div>";
    }
    if (R.case) {
      const c = R.case, right = (c.true_label === 1) === flagged;
      const what = { "1,true": "a caught failure", "0,false": "a correct all-clear", "1,false": "a missed failure",
        "0,true": "a false alarm" }[`${c.true_label},${flagged}`];
      facts += `<div class="divider"></div><div class="outcome">Actually ` +
        `<b>${c.true_label ? "failed" : "succeeded"}</b>, so this is ` +
        `<b style="color:${right ? PAPER : EMBER}">${what}</b>.</div>`;
    }
    document.getElementById("card-facts").innerHTML =
      `<div class="card hero kv-in" style="${d(500)}"><div class="eyebrow">In the training data</div>` +
      `<div style="margin-top:.55rem">${facts}</div></div>`;

    const isTemplate = R.requestKey.every((v, i) => v === TEMPLATE[i]);
    const T = B.template;
    document.getElementById("tpl-banner").innerHTML = isTemplate
      ? `<div class="banner"><span class="dot"></span><span>This exact request is mostly one user's ` +
        `recurring job: ${pct(T.user1_share)} of its ${groupFixed(T.train_runs, 0)} training runs came from a single user. ` +
        `The Audit tab shows what that does to the model.</span></div>`
      : '<div class="kv-empty"></div>';
  }

  let wfSpec = null;
  function renderWaterfall(R) {
    const fig = waterfall_fig(R);
    const spec = JSON.stringify(fig);
    if (spec === wfSpec) return;  // same figure: Streamlit keeps the chart, and its selection, as it is
    wfSpec = spec;
    S.lastClick = null;  // a changed figure starts without a selection
    const gd = plot(document.getElementById("wf-host"), fig, { fresh: true });
    // app.py reads the chart's selection on every rerun: the first selected bar's feature, if it is new, picks the curve
    const onSelection = (points) => {
      const pt = (points || []).find((p) => p.data && p.data.type === "bar");
      const clicked = pt ? pt.customdata : null;
      if (clicked && clicked !== S.lastClick) S.curve = clicked;
      S.lastClick = clicked;
      renderCurve(compute());
    };
    gd.on("plotly_selected", (ev) => onSelection(ev && ev.points));
    gd.on("plotly_deselect", () => onSelection([]));
  }

  let curveSpec = null;
  function renderCurve(R) {
    if (!["auto"].concat(NAMES).includes(S.curve)) S.curve = "auto";
    const shown = S.curve === "auto" ? R.order[0] : S.curve;
    document.getElementById("curve-title").innerHTML = `<div class="h3">The curve<span>behind the ${esc(META[shown].label)} bar</span></div>`;
    setSelectLabel(S.curve);
    const fig = curve_fig(shown, R, 418);
    const spec = JSON.stringify(fig);
    if (spec === curveSpec) return;
    curveSpec = spec;
    plot(document.getElementById("curve-host"), fig, { fresh: true });
  }

  function renderMinis(R) {
    if (!document.getElementById("exp-minis").open) return;
    plot(document.getElementById("minis-host"), minis_fig(R));
  }

  let table = null;
  const TABLE_COLUMNS = [{ name: "Input" }, { name: "Value" }, { name: "Training percentile", num: true }, { name: "φ(x)", num: true },
    { name: "Training mean of φ", num: true }, { name: "Contribution vs average task", num: true }];
  function renderTable(R) {
    const round = (x, d) => Number(fixed(x, d)) || 0;  // Python's round() on the same doubles
    const rows = R.order.map((n) => [META[n].label, show(n, R.raw[n]), round(percentile(n, R.raw[n]), 0),
      round(phi(n, R.raw[n]), 4), round(MODEL.phi_mean[n], 4), round(R.contrib[n], 4)]);
    if (!table) table = FRAME.grid(document.getElementById("breakdown"), TABLE_COLUMNS);
    table.set(rows);
    const bias = MODEL.bias, base = MODEL.baseline_logit;
    document.getElementById("breakdown-caption").textContent = `Bias ${signed(bias, 4)} + training means ${signed(base - bias, 4)} = ` +
      `average task ${signed(base, 4)}. For an additive model these centred contributions are the exact ` +
      "SHAP values: no sampling, no approximation.";
  }

  // ---------------------------------------------------------------- the rerun
  let reruns = 0;
  function update() {
    if (reruns++ > 0) document.getElementById("app").classList.remove("first-run");  // app.py: entrance on the first run only
    const R = compute();
    syncSidebar();
    syncCases();
    renderTop(R);
    renderCards(R);
    renderWaterfall(R);
    renderCurve(R);
    renderMinis(R);
    renderTable(R);
  }

  // ---------------------------------------------------------------- audit tab (new-model facts; see the report)
  function buildAudit() {
    const T = B.template, F = B.fp_request, A = B.audit, U = B.user_facts, M = B.metrics;
    const el = document.getElementById("audit");
    const md = (html) => `<div data-testid="stElementContainer"><div data-testid="stMarkdownContainer">${html}</div></div>`;
    const blank = '<div data-testid="stElementContainer"></div>';  // st.write("")
    const tv = T.values, fv = F.values;
    let h = "";
    h += md('<h2 class="title" id="the-explanations-exposed-a-shortcut"><span>The explanations exposed <em>a shortcut</em></span>' +
      document.querySelector('[data-testid="stHeaderActionElements"]').outerHTML.replace("#will-this-gpu-job-fail-and-why", "#the-explanations-exposed-a-shortcut") + "</h2>");
    h += md(`<div class="sub">The model's most confident catch in the test set made the request ` +
      `${show("plan_cpu", tv.plan_cpu)}, ${show("plan_mem", tv.plan_mem)}, ${show("plan_gpu", tv.plan_gpu)}, ` +
      `${show("inst_num", tv.inst_num)}, on an ${show("cap_gpu", tv.cap_gpu)}. Its most confident false alarm also asked for ` +
      `${show("plan_cpu", fv.plan_cpu)} and got the same ${signed(F.plan_cpu_contribution)} from that bar, though its own ` +
      `request appears in only ${groupFixed(F.train_runs, 0)} training runs, of which ${pct(F.train_failed / F.train_runs)} failed. ` +
      `Following that bar back into the data:</div>`);
    h += blank;
    const runsShare = (100 * T.train_failed) / T.train_runs;
    const stats = [
      [count("a-runs", T.train_runs, groupFixed(T.train_runs, 0), { group: true, reveal: true }),
        "training runs of that one request", "computed here from the published data"],
      [count("a-fail", runsShare, fixed(runsShare, 1) + "%", { dec: 1, suffix: "%", reveal: true }),
        "of them failed", "computed here from the published data"],
      [count("a-user", 100 * T.user1_share, fixed(100 * T.user1_share, 1) + "%", { dec: 1, suffix: "%", reveal: true }),
        "of those runs came from one user", "paper §6.6"],
      [count("a-share", 100 * A.top_user.failure_share, fixed(100 * A.top_user.failure_share, 1) + "%", { dec: 1, suffix: "%", reveal: true }),
        "of all failures came from that user", `who sent ${fixed(100 * A.top_user.task_share, 1)}% of all tasks · paper §3.6`],
    ];
    h += '<div data-testid="stHorizontalBlock" class="gap-medium">' + stats.map(([n, what, src]) =>
      `<div data-testid="stColumn" style="--w:1"><div data-testid="stVerticalBlock">${md(`<div class="card stat"><div class="n">${n}</div>` +
        `<div class="what">${what}</div><div class="src">${src}</div></div>`)}</div></div>`).join("") + "</div>";
    h += blank;
    h += '<div data-testid="stHorizontalBlock" class="gap-large">' +
      `<div data-testid="stColumn" style="--w:1.15"><div data-testid="stVerticalBlock">` +
      md(`<div class="h3" style="padding:.3rem 0 .2rem">Remove that user's tasks and the score falls.<span>On new users it falls further, close to a coin flip on some folds.</span></div>`) +
      `<div data-testid="stElementContainer" class="st-key-auc_drop"><div data-testid="stPlotlyChart" id="auc-host"></div></div></div></div>` +
      `<div data-testid="stColumn" style="--w:1"><div data-testid="stVerticalBlock">` +
      md('<div class="h3" style="padding:.3rem 0 .2rem">In training, the one-core effect is one person</div>') +
      `<div data-testid="stElementContainer" class="st-key-one_core"><div data-testid="stPlotlyChart" id="core-host"></div></div>` +
      md('<div class="src">canonical training split, computed from the full build. Other users\' 1-core tasks fail about as often ' +
        "as everything else.</div>") + "</div></div></div>";
    h += blank;
    const pc = A.plan_cpu_one_core, R = A.random, G = A.grouped_range;
    h += '<div data-testid="stHorizontalBlock" class="gap-large v-center">' +
      `<div data-testid="stColumn" style="--w:1.45"><div data-testid="stVerticalBlock">` +
      md(`<div class="card figure"><img src="assets/plan_cpu_curve_overlay_dark.png" alt="Two plan_cpu curves. ` +
        `The one learned on the canonical random split stands at ${signed(pc.canonical)} at one core; the one learned without User 1 is ` +
        `near zero there. Both rise near thirteen cores."></div>`) + "</div></div>" +
      `<div data-testid="stColumn" style="--w:1"><div data-testid="stVerticalBlock">` +
      md(`<div class="h3" style="font-size:1.45rem;line-height:1.25">Take User 1 out of training and the one-core bump ` +
        `<em>goes flat</em>.</div><div class="sub" style="margin-top:.6rem">The plan_cpu curve at one core falls from ` +
        `<span class="mono" style="color:${PAPER}">${signed(pc.canonical)}</span> to <span class="mono" style="color:${PAPER}">` +
        `${signed(pc.without_user1)}</span> log-odds.</div>`) +
      md(`<div class="sub" style="margin-top:.8rem">On a random split the readable model trails the black boxes (AUC ` +
        `${fixed(R.kaam, 3)} against ${fixed(R.mlp, 3)} for the MLP and ${fixed(R.lgbm, 3)} for LightGBM). Its explanations exposed ` +
        `a shortcut. A user-grouped test then showed every model falling to between ${fixed(G[0], 2)} and ${fixed(G[1], 2)} on ` +
        `users it has not seen, with no model clearly best. A random split hides that for all four.</div>` +
        '<div class="src" style="margin-top:.7rem">paper §6.5, Figure 9, recoloured for dark mode</div>') +
      "</div></div></div>";
    el.innerHTML = h;

    // the two charts (app.py: auc_drop and one_core)
    const auc = [[`All ${groupFixed(M.test_tasks, 0)} test tasks`, M.test_auc, null, "computed here"],
      [`Without the ${groupFixed(T.test_tasks, 0)} test tasks making that request`, T.test_auc_without, null, "computed here"],
      ["Same model, that user's test tasks removed", A.auc_without_user1.auc, null, "paper §6.4"],
      ["Retrained on a user-grouped split (unseen users)", A.grouped.auc, [A.grouped.auc - A.grouped.lo, A.grouped.hi - A.grouped.auc],
        "paper §6.3, 95% interval"]];
    const auc_fig = () => ({
      data: [{ type: "bar", y: auc.map((r) => r[0]), x: auc.map((r) => r[1]), orientation: "h", width: 0.56, hoverinfo: "skip",
        error_x: { type: "data", symmetric: false, array: auc.map((r) => (r[2] ? r[2][1] : 0)),
          arrayminus: auc.map((r) => (r[2] ? r[2][0] : 0)), visible: true, color: FOG, thickness: 1.2 },
        marker: { color: [GLACIER, rgba(GLACIER, 0.45), rgba(GLACIER, 0.45), EMBER], line: { width: 0 }, cornerradius: 3 } }],
      layout: _layout(330, {
        margin: { l: 8, r: 8, t: 8, b: 40 }, meta: { kind: "audit" },
        shapes: [{ type: "line", x0: 0.5, x1: 0.5, xref: "x", y0: 0, y1: 1, yref: "y domain",
          line: { color: "rgba(255,255,255,0.32)", dash: "dot", width: 1 } }],
        annotations: auc.map(([label, v, err, src]) => ({  // labels clear of the error bar and the coin-flip line
          y: label, x: Math.max(v + (err ? err[1] : 0) + 0.015, 0.515), xanchor: "left", showarrow: false,
          // the interval goes on its own line: on one line the plot's edge would cut it in the middle of a number
          ...(err ? { align: "left" } : {}), text: `${fixed(v, 3)}   <span style='font-family:${SANS};color:${SMOKE}'>${src}</span>` +
            (err ? `<br>${fixed(v - err[0], 3)}–${fixed(v + err[1], 3)}` : ""),
          font: { family: MONO, size: 13, color: PAPER } })).concat([{ x: 0.5, y: -0.78, text: "coin flip, 0.5", showarrow: false,
          bgcolor: INK1, borderpad: 3, font: { family: SANS, size: 11.5, color: FOG }, yanchor: "bottom" }]),
        xaxis: _num_axis({ range: [0, 1.34], tickvals: [0, 0.2, 0.4, 0.6, 0.8, 1.0],
          title: { text: "test AUC", font: { size: 12, color: SMOKE } } }),
        yaxis: { range: [3.6, -1.0], tickfont: { family: SANS, size: 13.5, color: LABEL }, ticksuffix: "   ", showgrid: false },
      }),
    });
    const rates = [[`1-core tasks,<br>that user (${groupFixed(U.one_core_user1.tasks, 0)})`, 100 * U.one_core_user1.failure_rate, EMBER],
      [`1-core tasks,<br>${U.one_core_others.users} other users (${groupFixed(U.one_core_others.tasks, 0)})`,
        100 * U.one_core_others.failure_rate, GLACIER],
      [`Everything else<br>(${groupFixed(U.not_one_core.tasks, 0)})`, 100 * U.not_one_core.failure_rate, "rgba(160,166,177,0.45)"]];
    const core_fig = () => ({
      data: [{ type: "bar", x: rates.map((r) => r[0]), y: rates.map((r) => r[1]), width: 0.5, hoverinfo: "skip",
        marker: { color: rates.map((r) => r[2]), line: { width: 0 }, cornerradius: 4 },
        text: rates.map((r) => fixed(r[1], 1) + "%"), textposition: "outside", cliponaxis: false,
        textfont: { family: MONO, size: 15, color: PAPER } }],
      layout: _layout(330, {
        margin: { l: 8, r: 8, t: 8, b: 8 }, meta: { kind: "audit" },
        yaxis: _num_axis({ range: [0, 100], ticksuffix: "%", title: { text: "failure rate, training tasks", font: { size: 12, color: SMOKE } } }),
        xaxis: { tickfont: { family: SANS, size: 12.5, color: LABEL } },
      }),
    });
    return () => {  // drawn when the tab opens, so the bars grow in (app.py's CSS animation)
      plot(document.getElementById("auc-host"), auc_fig(), { fresh: true });
      plot(document.getElementById("core-host"), core_fig(), { fresh: true });
    };
  }

  // ---------------------------------------------------------------- columns: each one's share of its row
  function sizeColumns(root) {
    root.querySelectorAll('[data-testid="stHorizontalBlock"]').forEach((row) => {
      const cols = [...row.children].filter((c) => c.dataset.testid === "stColumn");
      const W = cols.reduce((a, c) => a + (parseFloat(c.style.getPropertyValue("--w")) || 1), 0);
      cols.forEach((c) => { c.style.setProperty("--W", W); c.style.setProperty("--n", cols.length); });
    });
  }

  // ---------------------------------------------------------------- tabs, sidebar toggle
  function initTabs(drawAudit) {
    const tabs = ["predict", "audit"];
    const ind = document.getElementById("tab-ind"), strip = document.getElementById("tablist");
    const placeInd = (animate) => {
      const tab = document.getElementById("tab-" + S.tab);
      ind.classList.toggle("moving", !!animate);
      ind.style.width = tab.getBoundingClientRect().width + "px";
      ind.style.transform = `translateX(${tab.offsetLeft}px)`;
    };
    new ResizeObserver(() => placeInd(false)).observe(strip);
    if (document.fonts) document.fonts.ready.then(() => placeInd(false));
    placeInd(false);
    const select = (t, focus) => {
      S.tab = t;
      for (const x of tabs) {
        const on = x === t;
        const tab = document.getElementById("tab-" + x);
        tab.setAttribute("aria-selected", String(on));
        tab.tabIndex = on ? 0 : -1;
        document.getElementById("panel-" + x).hidden = !on;
      }
      placeInd(true);
      if (focus) document.getElementById("tab-" + t).focus();
      if (t === "audit") drawAudit();
      else {  // charts drawn while hidden have no width; Streamlit redraws on a rerun
        update();
        document.querySelectorAll("#panel-predict [data-testid='stPlotlyChart']").forEach((h) => {
          const gd = plotted.get(h);
          const w = h.getBoundingClientRect().width;
          if (gd && w > 0 && Math.abs(gd.layout.width - w) > 0.05) Plotly.relayout(gd, { width: w });
        });
      }
    };
    tabs.forEach((t) => document.getElementById("tab-" + t).addEventListener("click", () => { if (S.tab !== t) select(t); }));
    strip.addEventListener("keydown", (ev) => {
      if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(ev.key)) return;
      ev.preventDefault();
      const i = tabs.indexOf(S.tab);
      const j = ev.key === "Home" ? 0 : ev.key === "End" ? tabs.length - 1 : (i + (ev.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
      select(tabs[j], true);
    });
  }

  function initSidebarToggle() {
    const app = document.getElementById("app");
    if (window.matchMedia("(max-width: 767.98px)").matches) app.classList.add("sidebar-collapsed");  // initial_sidebar_state="auto"
    document.getElementById("collapse").addEventListener("click", () => {
      app.classList.add("sidebar-collapsed");
      document.getElementById("expand").focus();
    });
    document.getElementById("expand").addEventListener("click", () => {
      app.classList.remove("sidebar-collapsed");
      requestAnimationFrame(() => syncSidebar());
      document.getElementById("collapse").focus();
    });
    const sidebar = document.getElementById("sidebar");
    sidebar.addEventListener("transitionend", (ev) => { if (ev.target === sidebar) syncSidebar(); });
    FRAME.sidebarResize(document.getElementById("sidebar-resize"), sidebar, syncSidebar);
    FRAME.mainMenu(document.getElementById("main-menu"));
  }

  // ---------------------------------------------------------------- motion (app/motion.js, unchanged in substance)
  function installMotion() {
    const KV = (window.__kv = { vals: {}, plots: {} });
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    const EASE = "cubic-bezier(.2,.85,.25,1)";
    const LABELS = ["Average training task", "This task"].concat(NAMES.map((n) => META[n].label));

    // springs (critically damped): a value always animates from what is on screen now
    const RESPONSE = 0.42, W = (2 * Math.PI) / RESPONSE;
    function spring(key, to, render) {
      const s = KV.vals[key] || (KV.vals[key] = { x: to, v: 0 });
      if (s.raf) cancelAnimationFrame(s.raf);
      if (reduce.matches || !isFinite(to)) { s.x = to; s.v = 0; render(to); return; }
      const c1 = s.x - to, c2 = s.v + W * c1;
      let t0 = 0;
      const step = (now) => {
        if (!t0) t0 = now;
        const t = (now - t0) / 1000, e = Math.exp(-W * t);
        if (t > 1.7 * RESPONSE) { s.x = to; s.v = 0; s.raf = 0; render(to); return; }
        s.x = to + (c1 + c2 * t) * e;
        s.v = (c2 - W * (c1 + c2 * t)) * e;
        render(s.x);
        s.raf = requestAnimationFrame(step);
      };
      render(s.x);
      s.raf = requestAnimationFrame(step);
    }

    function fmt(x, d) {
      const dec = +d.dec || 0;
      const body = Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec, useGrouping: d.group === "1" });
      const zero = +body.replace(/,/g, "") === 0;
      return (x < 0 && !zero ? MINUS : d.sign === "1" ? "+" : "") + body + (d.suffix || "");
    }

    const seen = new WeakSet();
    const io = new IntersectionObserver((entries) => {
      for (const en of entries) {
        if (!en.isIntersecting) continue;
        const el = en.target, d = el.dataset;
        KV.vals[d.key] = { x: 0, v: 0 };  // revealed numbers count up from zero each time they come into view
        spring(d.key, +d.to, (x) => { el.textContent = fmt(x, d); });
      }
    });
    function animate(el) {
      const d = el.dataset;
      if (!(d.key in KV.vals)) KV.vals[d.key] = { x: 0, v: 0 };
      if (d.kv === "count") spring(d.key, +d.to, (x) => { el.textContent = fmt(x, d); });
      else if (d.kv === "style") { const unit = d.unit || ""; spring(d.key, +d.to, (x) => { el.style[d.prop] = x + unit; }); }
    }
    function bind(el) {
      if (seen.has(el)) return;
      seen.add(el);
      if (el.dataset.reveal === "1") io.observe(el); else animate(el);
    }

    const rel = (el, base) => { const r = el.getBoundingClientRect(); return { x: r.left - base.left, y: r.top - base.top, w: r.width, h: r.height }; };
    const fade = (el, delay, dur = 240) => el && el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: dur, delay, easing: "ease-out", fill: "backwards" });
    function flip(el, from, to, scale, delay = 0) {
      if (!el || !from || !to) return;
      const dx = from.x - to.x, dy = from.y - to.y;
      let sx = 1, sy = 1;
      if (scale && to.w > 0.5 && to.h > 0.5) { sx = from.w / to.w; sy = from.h / to.h; }
      if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(sx - 1) < 0.004 && Math.abs(sy - 1) < 0.004) return;
      el.style.transformBox = "fill-box";
      el.style.transformOrigin = "0 0";
      el.animate([{ transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` }, { transform: "none" }], { duration: 560, delay, easing: EASE, fill: "backwards" });
    }
    const tickKey = (t) => { const s = (t.textContent || "").trim(); return LABELS.find((l) => s.startsWith(l)); };

    function waterfall(gd) {
      const fd = gd._fullData || [];
      const bi = fd.findIndex((t) => t.type === "bar");
      if (bi < 0) return;
      const keys = fd[bi].customdata || [], xs = fd[bi].x || [];
      const base = gd.getBoundingClientRect();
      const points = [...gd.querySelectorAll(".barlayer .trace.bars .point")];
      const ticks = [...gd.querySelectorAll(".ytick")];
      const now = { bars: {}, ticks: {} };
      points.forEach((g, i) => { const p = g.querySelector("path"); if (p) now.bars[keys[i]] = rel(p, base); });
      ticks.forEach((g) => { const k = tickKey(g); if (k) now.ticks[k] = rel(g, base); });
      const prev = KV.plots.wf;
      const shapes = [...gd.querySelectorAll(".shapelayer path")];
      const marks = [...gd.querySelectorAll(".scatterlayer .trace .points path.point")];
      const marksTxt = [...gd.querySelectorAll(".scatterlayer .trace .textpoint")];
      const labels = points.map((g) => g.querySelector("text"));
      if (!reduce.matches) {
        if (prev) {  // an update: bars glide to their new size and row, then labels and connectors arrive
          points.forEach((g, i) => flip(g.querySelector("path"), prev.bars[keys[i]], now.bars[keys[i]], true));
          ticks.forEach((g) => { const k = tickKey(g); flip(g, prev.ticks[k], now.ticks[k], false); });
          labels.forEach((t) => fade(t, 380));
          shapes.forEach((s) => fade(s, 380));
          fade(marks[1], 380); fade(marksTxt[1], 380);
        } else {     // first draw: each bar grows out of the point where it starts, in sequence
          points.forEach((g, i) => {
            const p = g.querySelector("path"); if (!p) return;
            p.style.transformBox = "fill-box";
            p.style.transformOrigin = (+xs[i] >= 0 ? "0%" : "100%") + " 50%";
            p.animate([{ transform: "scaleX(0)" }, { transform: "none" }], { duration: 620, delay: 120 + 55 * i, easing: EASE, fill: "backwards" });
            fade(labels[i], 120 + 55 * i + 380);
          });
          shapes.forEach((s) => fade(s, 700, 400));
          fade(marks[1], 800); fade(marksTxt[1], 800);
        }
      }
      KV.plots.wf = now;
      setTimeout(() => {  // remeasure once everything has settled
        if (!gd.isConnected) return;
        const b = gd.getBoundingClientRect(), s = { bars: {}, ticks: {} };
        [...gd.querySelectorAll(".barlayer .trace.bars .point")].forEach((g, i) => { const p = g.querySelector("path"); if (p) s.bars[keys[i]] = rel(p, b); });
        [...gd.querySelectorAll(".ytick")].forEach((g) => { const k = tickKey(g); if (k) s.ticks[k] = rel(g, b); });
        if (KV.plots.wf === now) KV.plots.wf = s;
      }, prev ? 720 : 1300);
    }

    function curve(gd) {
      const meta = gd.layout.meta || {};
      const traces = [...gd.querySelectorAll(".scatterlayer .trace")];
      if (traces.length < 2) return;
      const halo = traces[traces.length - 2].querySelector(".points");
      const dot = traces[traces.length - 1].querySelector(".points");
      const txt = traces[traces.length - 1].querySelector(".text");
      const base = gd.getBoundingClientRect();
      const now = { feature: meta.feature, dot: dot && rel(dot, base), txt: txt && rel(txt, base) };
      const prev = KV.plots.curve;
      if (!reduce.matches) {
        if (prev && prev.feature === meta.feature) {  // same curve, new value: the dot travels, then lands
          flip(halo, prev.dot, now.dot, false); flip(dot, prev.dot, now.dot, false); flip(txt, prev.txt, now.txt, false);
          const moved = prev.dot && now.dot && Math.hypot(prev.dot.x - now.dot.x, prev.dot.y - now.dot.y) > 1;
          if (moved && halo) {
            halo.style.transformBox = "fill-box"; halo.style.transformOrigin = "50% 50%";
            halo.animate([{ transform: "scale(1)", opacity: 1 }, { transform: "scale(1.9)", opacity: 0.15 }, { transform: "scale(1)", opacity: 1 }],
              { duration: 620, delay: 470, easing: "ease-out" });
          }
        } else {  // a curve appears: draw the learned function left to right, then place the dot on it
          traces.slice(0, -2).forEach((t) => t.querySelectorAll(".js-line").forEach((p) => {
            if ((p.style.strokeDasharray || "none") !== "none") return;
            const L = p.getTotalLength(); if (!L) return;
            p.animate([{ strokeDasharray: `${L} ${L}`, strokeDashoffset: L }, { strokeDasharray: `${L} ${L}`, strokeDashoffset: 0 }],
              { duration: 900, easing: "cubic-bezier(.45,0,.15,1)" });
          }));
          [halo, dot].forEach((g) => {
            if (!g) return;
            g.style.transformBox = "fill-box"; g.style.transformOrigin = "50% 50%";
            g.animate([{ transform: "scale(.2)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 420, delay: 760, easing: EASE, fill: "backwards" });
          });
          fade(txt, 900);
        }
      }
      KV.plots.curve = now;
    }

    const done = new WeakSet();
    function tryPlot(gd) {
      if (done.has(gd) || !gd._fullLayout || !gd.layout || !gd.querySelector(".main-svg")) return;
      const kind = (gd.layout.meta || {}).kind;
      if (kind === "wf" && !gd.querySelector(".barlayer .point path")) return;
      if (kind === "curve" && !gd.querySelector(".scatterlayer .trace")) return;
      done.add(gd);
      try { if (kind === "wf") waterfall(gd); else if (kind === "curve") curve(gd); } catch (e) { /* never break the app */ }
    }
    function scan(root) {
      if (root.nodeType !== 1) return;
      if (root.matches("[data-kv]")) bind(root);
      root.querySelectorAll("[data-kv]").forEach(bind);
      const gd = root.closest(".js-plotly-plot");
      if (gd) tryPlot(gd);
      root.querySelectorAll(".js-plotly-plot").forEach(tryPlot);
    }
    new MutationObserver((muts) => {
      for (const m of muts) m.addedNodes.forEach(scan);
    }).observe(document.body, { childList: true, subtree: true });
    scan(document.body);
  }

  // ---------------------------------------------------------------- start
  const json = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url + ": HTTP " + r.status); return r.json(); });

  // IBM Plex Mono 400 is not waited for on purpose. In the original only the charts use it, so Plotly measures its
  // first labels in the fallback face and keeps those measurements; waiting here would shift every label by a pixel.
  Promise.all([json("model.json"), json("demo.json"),
    document.fonts ? Promise.all([
      document.fonts.load('400 13px "Mona Sans"'), document.fonts.load('500 13px "IBM Plex Mono"'),
      document.fonts.load('15px "Material Symbols Rounded"')]).catch(() => null) : null,
  ]).then(([model, demo]) => {
    MODEL = model; B = demo; NAMES = MODEL.features; D = B.dist; Y_RANGE = B.y_range;
    KEY = B.requests.columns;
    LOOKUP = new Map(B.requests.rows.map((row, i) => [JSON.stringify(row.map((j, k) => D[KEY[k]].choices[j])), [B.requests.runs[i], B.requests.failed[i]]]));
    TEMPLATE = KEY.map((k) => B.template.values[k]);
    CASES = Object.fromEntries(B.cases.map((c) => [c.name, c]));
    document.getElementById("m-auc").textContent = fixed(B.metrics.test_auc, 3);
    document.getElementById("m-test").textContent = groupFixed(B.metrics.test_tasks, 0);
    document.getElementById("m-train").textContent = groupFixed(B.metrics.train_tasks, 0);
    document.getElementById("footer").textContent = `Canonical KAAM, split 42, seed 0: test AUC ${fixed(B.metrics.test_auc, 4)} on ` +
      `${groupFixed(B.metrics.test_tasks, 0)} held-out tasks. Data: Alibaba cluster-trace-gpu-v2020 (CC BY 4.0). ` +
      "No user or job identifiers are used or shown.";

    installMotion();
    initSidebarToggle();
    buildSidebar();
    initTooltip();
    buildCases();
    setSelectLabel = buildSelect();
    const drawAudit = buildAudit();
    sizeColumns(document);
    initTabs(drawAudit);
    document.getElementById("exp-minis").addEventListener("toggle", () => renderMinis(compute()));
    document.querySelectorAll("[data-testid='stPlotlyChart']").forEach((h) => ro.observe(h));

    // first run: the true positive, as app.py loads it
    S.case = "True positive";
    _set_inputs(CASES["True positive"].values);
    S.curve = "auto";
    S.lastClick = null;
    update();
    drawAudit();  // Streamlit draws the hidden tab's charts at load too, which is when Plotly measures their labels
  }).catch((err) => {
    document.getElementById("app").insertAdjacentHTML("afterbegin", `<p style="position:fixed;top:1rem;left:1rem;right:1rem;z-index:99;padding:1rem;` +
      `background:#14171D;border:1px solid rgba(255,106,85,0.4);border-radius:12px">Could not load the model (${esc(err.message)}). ` +
      "Serve this folder over HTTP, for example with: python -m http.server -d docs</p>");
  });
})();

/* The Streamlit widgets the app relies on, without Streamlit: the selectbox (a filterable combobox), the dataframe grid
 * with its toolbar and column menu, the toolbar menu with the screen recorder, the segmented control's edge fade and
 * the sidebar's resize handle. Behaviour and copy follow Streamlit 1.64. Used by app.js as window.FRAME.
 */
(() => {
  "use strict";

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const CHEVRON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6 1.41-1.41z"/></svg>';
  const mi = (code) => `<span class="mi" aria-hidden="true">&#x${code};</span>`;

  // a popover closes on Escape, on a click outside, and (the page scrolling under it) follows its anchor
  function popover(el, anchor, place, onClose) {
    document.body.appendChild(el);
    place();
    const ac = new AbortController(), opt = { signal: ac.signal, capture: true };
    const close = (refocus) => {
      if (ac.signal.aborted) return;
      ac.abort();
      el.remove();
      if (onClose) onClose();
      if (refocus && anchor.focus) anchor.focus();
    };
    document.addEventListener("pointerdown", (ev) => { if (!el.contains(ev.target) && !anchor.contains(ev.target)) close(); }, opt);
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") { ev.stopPropagation(); close(true); } }, opt);
    window.addEventListener("scroll", (ev) => { if (!el.contains(ev.target)) place(); }, opt);
    window.addEventListener("resize", place, opt);
    return close;
  }

  // below the anchor, or above it when there is no room below
  function placeAt(el, r, { gap = 4, align = "left" } = {}) {
    const { width: w, height: h } = el.getBoundingClientRect();
    const left = align === "right" ? r.right - w : align === "center" ? r.left + r.width / 2 - w / 2 : r.left;
    el.style.left = Math.round(Math.max(8, Math.min(window.innerWidth - w - 8, left))) + "px";
    const below = r.bottom + gap;
    el.style.top = Math.round(below + h <= window.innerHeight - 8 || r.top - gap - h < 8 ? below : r.top - gap - h) + "px";
  }

  function menuKeys(root) {
    root.addEventListener("keydown", (ev) => {
      const items = [...root.querySelectorAll('[role="menuitem"]')], i = items.indexOf(document.activeElement);
      if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        ev.preventDefault();
        items[(i + (ev.key === "ArrowDown" ? 1 : items.length - 1)) % items.length].focus();
      } else if ((ev.key === "Enter" || ev.key === " ") && i >= 0) { ev.preventDefault(); items[i].click(); }
    });
  }

  // ---------------------------------------------------------------- selectbox
  // Streamlit filters options fuzzily: an option matches when the typed letters appear in it in order
  function fuzzy(needle, text) {
    const n = needle.toLowerCase(), t = text.toLowerCase();
    let j = 0;
    for (let i = 0; i < t.length && j < n.length; i++) if (t[i] === n[j]) j++;
    if (j < n.length) return -1;
    const at = t.indexOf(n);
    return at === 0 ? 0 : at > 0 ? (t[at - 1] === " " ? 1 : 2) : 3;
  }

  function combobox(host, { label, options, onChange }) {
    const id = "cb-" + Math.random().toString(36).slice(2);
    host.innerHTML = `<div class="st-select"><input type="text" role="combobox" aria-label="${esc(label)}" aria-autocomplete="list" ` +
      `aria-expanded="false" aria-controls="${id}" autocomplete="off" autocorrect="off" spellcheck="false" placeholder="Choose an option">` +
      `<button type="button" tabindex="-1" aria-label="Open" aria-haspopup="listbox">${CHEVRON}</button></div>`;
    const box = host.firstElementChild, input = box.querySelector("input"), btn = box.querySelector("button");
    let value = options[0].value, list = null, shown = [], active = 0, fresh = false;
    const labelOf = (v) => options.find((o) => o.value === v).label;
    const close = () => {
      if (!list) return;
      list.remove(); list = null;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
      input.value = labelOf(value);
    };
    const place = () => {
      const r = box.getBoundingClientRect();
      list.style.width = r.width + "px";
      list.style.left = Math.round(r.left) + "px";
      const h = list.offsetHeight;
      list.style.top = Math.round(window.innerHeight - r.bottom >= h + 8 || r.top < h + 8 ? r.bottom + 4 : r.top - h - 4) + "px";
    };
    const paint = () => {
      const ul = list.querySelector("ul");
      if (!ul) return;
      [...ul.children].forEach((li, i) => {
        li.classList.toggle("active", i === active);
        li.setAttribute("aria-selected", String(shown[i].value === value));
        if (i !== active) return;
        input.setAttribute("aria-activedescendant", li.id);
        if (li.offsetTop < ul.scrollTop) ul.scrollTop = li.offsetTop;
        else if (li.offsetTop + li.offsetHeight > ul.scrollTop + ul.clientHeight) ul.scrollTop = li.offsetTop + li.offsetHeight - ul.clientHeight;
      });
    };
    const choose = (v) => { value = v; close(); onChange(v); };
    const fill = (query) => {
      shown = query ? options.map((o) => [fuzzy(query, o.label), o]).filter(([s]) => s >= 0).sort((a, b) => a[0] - b[0]).map(([, o]) => o) : options;
      list.innerHTML = shown.length
        ? `<ul role="listbox" id="${id}" aria-label="${esc(label)}">` + shown.map((o, i) => `<li role="option" id="${id}-${i}"><span>${esc(o.label)}</span></li>`).join("") + "</ul>"
        : '<div class="none">No results</div>';
      list.querySelectorAll("li").forEach((li, i) => {
        li.addEventListener("pointerdown", (ev) => ev.preventDefault());
        li.addEventListener("click", () => choose(shown[i].value));
        li.addEventListener("pointermove", (ev) => { if (ev.pointerType === "mouse" && active !== i) { active = i; paint(); } });
      });
      active = query ? -1 : Math.max(0, shown.findIndex((o) => o.value === value));  // while filtering nothing is lit; Enter takes the first
      place();
      paint();
    };
    const open = () => {
      if (list) return;
      list = document.createElement("div");
      list.className = "st-listbox";
      document.body.appendChild(list);
      input.setAttribute("aria-expanded", "true");
      fill("");
      fresh = true;  // the first edit replaces the shown label
      input.focus();
    };
    input.addEventListener("beforeinput", () => { if (list && fresh) { fresh = false; input.value = ""; } });
    input.addEventListener("click", open);
    btn.addEventListener("pointerdown", (ev) => ev.preventDefault());
    btn.addEventListener("click", () => (list ? close() : open()));
    input.addEventListener("input", () => { const q = input.value; if (!list) { open(); fresh = false; } input.value = q; fill(q.trim()); });
    input.addEventListener("blur", close);
    input.addEventListener("keydown", (ev) => {
      if (!list) { if (["ArrowDown", "ArrowUp"].includes(ev.key)) { ev.preventDefault(); open(); } return; }
      if (ev.key === "ArrowDown") { ev.preventDefault(); if (shown.length) active = (active + 1) % shown.length; paint(); }
      else if (ev.key === "ArrowUp") { ev.preventDefault(); if (shown.length) active = (Math.max(active, 0) + shown.length - 1) % shown.length; paint(); }
      else if (ev.key === "Enter") { ev.preventDefault(); if (shown.length) choose(shown[Math.max(0, active)].value); }
      else if (ev.key === "Escape") { ev.preventDefault(); close(); }
      else if (ev.key === "Tab") close();
    });
    window.addEventListener("scroll", (ev) => { if (list && !list.contains(ev.target)) place(); }, true);
    window.addEventListener("resize", () => { if (list) place(); });
    return { set(v) { value = v; if (!list) input.value = labelOf(v); } };
  }

  // ---------------------------------------------------------------- dataframe
  const ICONS = {
    eye: '<path d="M12 6a9.77 9.77 0 018.82 5.5C19.17 14.87 15.79 17 12 17s-7.17-2.13-8.82-5.5A9.77 9.77 0 0112 6m0-2C7 4 2.73 7.11 1 11.5 2.73 15.89 7 19 12 19s9.27-3.11 11-7.5C21.27 7.11 17 4 12 4zm0 5a2.5 2.5 0 010 5 2.5 2.5 0 010-5m0-2c-2.48 0-4.5 2.02-4.5 4.5S9.52 16 12 16s4.5-2.02 4.5-4.5S14.48 7 12 7z"/>',
    download: '<path d="M18 15v3H6v-3H4v3c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2v-3h-2zm-1-4l-1.41-1.41L13 12.17V4h-2v8.17L8.41 9.59 7 11l5 5 5-5z"/>',
    search: '<path d="M15.5 14h-.79l-.28-.27A6.471 6.471 0 0016 9.5 6.5 6.5 0 109.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z"/>',
    full: '<path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/>',
    fullExit: '<path d="M5 16h3v3h2v-5H5v2zm3-8H5v2h5V5H8v3zm6 11h2v-3h3v-2h-5v5zm2-11V5h-2v5h5V8h-3z"/>',
    dots: '<path d="M12 8c1.1 0 2-.9 2-2s-.9-2-2-2-2 .9-2 2 .9 2 2 2zm0 2c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm0 6c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z"/>',
  };
  const svg = (k) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[k]}</svg>`;
  const CHECK = '<svg viewBox="0 0 10 8" aria-hidden="true"><path d="M1 4l3 3 5-6"/></svg>';
  const DASH = '<svg viewBox="0 0 10 2" aria-hidden="true"><line x1="1" y1="1" x2="9" y2="1"/></svg>';

  // Streamlit's number formats for a dataframe column
  const intl = (o) => { const n = new Intl.NumberFormat(undefined, o); return (v) => n.format(v); };
  const money = (currency) => intl({ style: "currency", currency, currencyDisplay: "narrowSymbol", maximumFractionDigits: currency === "JPY" ? 0 : 2 });
  const two = intl({ minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const FORMATS = [{ label: "Automatic", icon: "eb8d", fn: String }, { label: "Localized", icon: "e8e2", fn: intl({}) }, { label: "Plain", icon: "f4d1", fn: String },
    { label: "Compact", icon: "e95c", fn: intl({ notation: "compact" }) }, { label: "Dollar", icon: "e227", fn: money("USD") },
    { label: "Euro", icon: "ea15", fn: money("EUR") }, { label: "Yen", icon: "eafb", fn: money("JPY") },
    { label: "Percent", icon: "eb58", fn: intl({ style: "percent", maximumFractionDigits: 2 }) },
    { label: "Scientific", icon: "e686", fn: intl({ notation: "scientific" }) },
    { label: "Accounting", icon: "f84e", fn: (v) => (v < 0 ? `(${two(-v)})` : two(v)) }];

  // the column menu's Statistics panel: five most common values or a histogram, then the figures
  function statistics(values, num) {
    const n = values.length, distinct = new Map();
    values.forEach((v) => distinct.set(v, (distinct.get(v) || 0) + 1));
    const r2 = (x) => String(Math.round(x * 100) / 100);
    let chart, figs = [["Values", n], ["Empty", "0 (0%)"], ["Distinct", distinct.size]];
    if (num) {
      const s = values.slice().sort((a, b) => a - b), sum = s.reduce((a, b) => a + b, 0), mean = sum / n;
      const q = (p) => { const k = (n - 1) * p, i = Math.floor(k); return s[i] + (k - i) * ((i + 1 < n ? s[i + 1] : s[i]) - s[i]); };
      const bins = Math.max(1, Math.ceil(Math.sqrt(n))), lo = s[0], w = (s[n - 1] - lo) / bins || 1, counts = Array(bins).fill(0);
      s.forEach((v) => { counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++; });
      const top = Math.max(...counts), bw = 178 / bins;
      chart = '<svg class="hist" width="180" height="60" viewBox="0 0 180 60" role="img" aria-label="Histogram"><g transform="translate(1,1)">' + counts.map((k, i) => {
        if (!k) return "";
        const h = (58 * k) / top, x = i * bw, y = 58 - h, r = Math.min(2, h);
        return `<path d="M${x},58V${y + r}a${r},${r} 0 0 1 ${r},${-r}h${bw - 2 * r}a${r},${r} 0 0 1 ${r},${r}V58Z" fill="#83C9FF" stroke="#0D0F13"><title>${r2(lo + i * w)} – ${r2(lo + (i + 1) * w)}: ${k}</title></path>`;
      }).join("") + "</g></svg>";
      const sd = Math.sqrt(s.reduce((a, v) => a + (v - mean) * (v - mean), 0) / n);
      figs = figs.concat([["Average", r2(mean)], ["Standard deviation", r2(sd)], ["Minimum", r2(s[0])], ["25th percentile", r2(q(0.25))], ["Median", r2(q(0.5))],
        ["75th percentile", r2(q(0.75))], ["Maximum", r2(s[n - 1])], ["Sum", r2(sum)]]);
    } else {
      const common = [...distinct].sort((a, b) => b[1] - a[1]).slice(0, 5), len = values.map((v) => v.length);
      chart = `<div class="common">${common.map(([v, k]) => { const p = Math.round((100 * k) / n); return `<div><span>${esc(v)}</span><i><b style="width:${p}%"></b></i><em>${p}%</em></div>`; }).join("")}</div>`;
      figs = figs.concat([["Minimum length", Math.min(...len)], ["Maximum length", Math.max(...len)], ["Average length", r2(len.reduce((a, b) => a + b, 0) / n)]]);
    }
    return `<div class="in">${chart}<hr><dl>${figs.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl></div>`;
  }

  const measureCtx = document.createElement("canvas").getContext("2d");
  function textWidth(s) {
    measureCtx.font = '13.125px "Mona Sans", sans-serif';
    return measureCtx.measureText(s).width;
  }

  /* columns: [{name, num}], rows: arrays of display values (numbers stay numbers). */
  function grid(host, columns) {
    let rows = [], order = columns.map((_, i) => i), hidden = new Set(), pinned = new Set(), sort = null, showIndex = false;
    let sel = null, query = null, hitAt = 0;
    const formats = new Map(), fixed = new Set();  // a formatted or autosized column keeps its natural width
    host.innerHTML = `<div data-testid="stElementToolbar"><div data-testid="stElementToolbarButtonContainer">` +
      `<button type="button" data-act="cols" aria-label="Show/hide columns" aria-expanded="false">${svg("eye")}</button>` +
      `<button type="button" data-act="csv" aria-label="Download as CSV">${svg("download")}</button>` +
      `<button type="button" data-act="search" aria-label="Search">${svg("search")}</button>` +
      `<button type="button" data-act="full" aria-label="Fullscreen">${svg("full")}</button></div></div><div class="st-grid"><table tabindex="0"></table></div>`;
    const bar = host.firstElementChild, wrap = host.querySelector(".st-grid"), table = host.querySelector("table");
    const act = (n) => bar.querySelector(`[data-act="${n}"]`);

    const text = (v) => (typeof v === "number" ? String(v) : v);
    const shown = (c, v) => (typeof v === "number" && formats.has(c) ? FORMATS[formats.get(c)].fn(v) : text(v));
    const cols = () => {
      const list = order.filter((c) => !hidden.has(c));
      return list.filter((c) => pinned.has(c)).concat(list.filter((c) => !pinned.has(c)));
    };
    const viewRows = () => {
      const ix = rows.map((_, i) => i);
      if (!sort) return ix;
      const { col, desc } = sort;
      return ix.sort((a, b) => {
        const x = rows[a][col], y = rows[b][col];
        const d = typeof x === "number" ? x - y : x < y ? -1 : x > y ? 1 : 0;
        return desc ? -d : d;
      });
    };
    // Streamlit's grid sizes a column to its widest text plus 16 px and shares the room left over equally
    const natural = (c) => Math.ceil(Math.max(textWidth(columns[c].name), ...rows.map((r) => textWidth(shown(c, r[c]))))) + 16;
    const hits = () => {
      if (!query) return [];
      const out = [], vr = viewRows(), cs = cols();
      vr.forEach((r, i) => cs.forEach((c, j) => { if (shown(c, rows[r][c]).toLowerCase().includes(query.toLowerCase())) out.push([i, j]); }));
      return out;
    };

    function render() {
      const cs = cols(), vr = viewRows(), hs = hits(), isHit = new Set(hs.map((h) => h.join()));
      const avail = wrap.clientWidth, widths = cs.map(natural), index = showIndex ? 40 : 0;
      const growers = cs.map((c, j) => j).filter((j) => !fixed.has(cs[j]));
      const left0 = avail - index - widths.reduce((a, b) => a + b, 0);
      if (left0 > 0 && growers.length) {
        const each = Math.floor(left0 / growers.length);
        growers.forEach((j) => { widths[j] += each; });
        widths[growers[growers.length - 1]] += left0 - each * growers.length;
      }
      const total = widths.reduce((a, b) => a + b, 0) + index;
      const dirs = (c) => (sort && sort.col === c ? (sort.desc ? "↓ " : "↑ ") : "");
      let left = 0;
      const stick = cs.map((c, j) => { const s = pinned.has(c) ? ` pinned" style="left:${left}px` : ""; left += widths[j]; return s; });
      table.style.width = total + "px";
      table.innerHTML = `<colgroup>${showIndex ? '<col style="width:40px">' : ""}${widths.map((w) => `<col style="width:${w}px">`).join("")}</colgroup>` +
        `<thead><tr>${showIndex ? "<th></th>" : ""}${cs.map((c, j) => `<th scope="col" data-c="${c}" class="${sel && sel[1] === j ? "cur" : ""}${stick[j]}">${dirs(c)}${esc(columns[c].name)}` +
          `<button type="button" class="dots" tabindex="-1" aria-label="Column menu" aria-haspopup="menu">${svg("dots")}</button></th>`).join("")}</tr></thead>` +
        `<tbody>${vr.map((r, i) => `<tr>${showIndex ? `<td class="index num">${r}</td>` : ""}${cs.map((c, j) => `<td data-i="${i}" data-j="${j}" class="${columns[c].num ? "num" : ""}` +
          `${isHit.has(i + "," + j) ? " hit" : ""}${sel && sel[0] === i && sel[1] === j ? " sel" : ""}${stick[j]}">${esc(shown(c, rows[r][c]))}</td>`).join("")}</tr>`).join("")}</tbody>`;
      table.dataset.sized = String(avail);
    }

    // ---- headers: click sorts (ascending, descending, off), the dots open the column menu
    table.addEventListener("click", (ev) => {
      const dots = ev.target.closest(".dots");
      if (dots) { openMenu(+dots.parentElement.dataset.c, dots); return; }
      const th = ev.target.closest("th[data-c]");
      if (th) {
        const c = +th.dataset.c;
        sort = !sort || sort.col !== c ? { col: c, desc: false } : !sort.desc ? { col: c, desc: true } : null;
        render();
        return;
      }
      const td = ev.target.closest("td[data-i]");
      if (td) { sel = [+td.dataset.i, +td.dataset.j]; render(); table.focus({ preventScroll: true }); }
    });
    table.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "f") { ev.preventDefault(); openSearch(); return; }
      if (!sel) return;
      const move = { ArrowDown: [1, 0], ArrowUp: [-1, 0], ArrowRight: [0, 1], ArrowLeft: [0, -1] }[ev.key];
      if (move) {
        ev.preventDefault();
        sel = [Math.max(0, Math.min(rows.length - 1, sel[0] + move[0])), Math.max(0, Math.min(cols().length - 1, sel[1] + move[1]))];
        render();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "c") {
        ev.preventDefault();
        navigator.clipboard && navigator.clipboard.writeText(text(rows[viewRows()[sel[0]]][cols()[sel[1]]]));
      } else if (ev.key === "Escape") { sel = null; render(); }
    });
    document.addEventListener("pointerdown", (ev) => { if (sel && !host.contains(ev.target)) { sel = null; render(); } });

    function openMenu(c, dots) {
      const el = document.createElement("div"), num = !!columns[c].num;
      el.className = "st-pop menu";
      el.dataset.testid = "stDataFrameColumnMenu";
      const item = (a, icon, label) => `<div role="menuitem" tabindex="-1" data-a="${a}">${mi(icon)}${label}</div>`;
      const more = (a, icon, label) => `<div role="menuitem" tabindex="-1" aria-haspopup="true" class="more" data-a="${a}"><span>${mi(icon)}${label}</span>${mi("e5cc")}</div>`;
      el.innerHTML = `<div role="menu" aria-label="Dataframe column menu"><div class="name"><span class="kind">${mi(num ? "e9ef" : "e26c")}</span>` +
        `<span class="title"><span class="t">${esc(columns[c].name)}</span><button type="button" aria-label="Copy column name">${mi("e14d")}</button></span></div>` +
        item("asc", "e5d8", "Sort ascending") + item("desc", "e5db", "Sort descending") + "<hr>" + more("stats", "e26b", "Statistics") +
        (num ? more("format", "e242", "Format") : "") + item("auto", "f72c", "Autosize") +
        item("pin", pinned.has(c) ? "e6f9" : "e6aa", pinned.has(c) ? "Unpin column" : "Pin column") + item("hide", "e8f5", "Hide column") + "</div>";
      dots.setAttribute("aria-expanded", "true");
      let sub = null;
      const closeSub = () => { if (sub) { sub.remove(); sub = null; } };
      const th = () => dots.isConnected ? dots.parentElement.getBoundingClientRect() : null;
      const close = popover(el, dots, () => {
        const r = th();
        if (r) placeAt(el, { left: r.right, right: r.right + 1, top: r.bottom - 2.5, bottom: r.bottom - 1, width: 0 }, { gap: 5, align: "right" });
      }, () => { closeSub(); dots.setAttribute("aria-expanded", "false"); });
      menuKeys(el);
      const openSub = (it, html, cls) => {
        closeSub();
        sub = document.createElement("div");
        sub.className = "st-pop " + cls;
        sub.innerHTML = html;
        el.appendChild(sub);  // inside the menu element, so a click in it is not a click outside
        const r = it.getBoundingClientRect(), m = el.getBoundingClientRect(), s = sub.getBoundingClientRect();
        const left = m.right - 5 + s.width <= window.innerWidth - 8 ? m.right - 5 : m.left + 5 - s.width;
        const top = r.top + r.height / 2 - s.height / 2;
        sub.style.left = Math.round(Math.max(8, left)) + "px";
        sub.style.top = Math.round(Math.max(8, Math.min(window.innerHeight - s.height - 8, top))) + "px";
      };
      el.querySelector(".title button").addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText(columns[c].name));
      const open = (it) => {
        const a = it.dataset.a;
        if (a === "stats") openSub(it, statistics(rows.map((r) => r[c]), num), "stats");
        else if (a === "format") {
          openSub(it, `<div role="menu" aria-label="Format">${FORMATS.map((x, i) => `<div role="menuitem" tabindex="-1" data-f="${i}">${mi(x.icon)}${x.label}</div>`).join("")}</div>`, "menu format");
          sub.querySelectorAll("[data-f]").forEach((x) => x.addEventListener("click", () => {
            if (x.dataset.f === "0") formats.delete(c); else formats.set(c, +x.dataset.f);
            fixed.add(c);
            close();
            render();
          }));
        } else closeSub();
      };
      el.querySelectorAll(':scope > [role="menu"] > [role="menuitem"]').forEach((it) => {
        it.addEventListener("pointerenter", () => open(it));
        it.addEventListener("click", () => {
          const a = it.dataset.a;
          if (a === "stats" || a === "format") { open(it); return; }
          close();
          if (a === "asc" || a === "desc") sort = { col: c, desc: a === "desc" };
          else if (a === "auto") fixed.add(c);
          else if (a === "pin") { if (pinned.has(c)) pinned.delete(c); else pinned.add(c); }
          else if (a === "hide") hidden.add(c);
          render();
        });
        it.addEventListener("keydown", (ev) => { if (ev.key === "ArrowRight") open(it); });
      });
      el.querySelector('[role="menuitem"]').focus({ preventScroll: true });
    }

    // ---- toolbar
    act("cols").addEventListener("click", () => {
      const b = act("cols");
      if (b.getAttribute("aria-expanded") === "true") return;
      const el = document.createElement("div");
      el.className = "st-pop cols";
      el.tabIndex = -1;
      const draw = () => {
        const nShown = columns.length - hidden.size + (showIndex ? 1 : 0), all = columns.length + 1;
        const row = (k, label, on) => `<label><input type="checkbox" data-k="${k}"${on ? " checked" : ""}><span class="box" aria-hidden="true">${on ? CHECK : ""}</span><span>${esc(label)}</span></label>`;
        el.innerHTML = `<label><input type="checkbox" data-k="all" aria-label="Select all"${nShown === all ? " checked" : ""}><span class="box" aria-hidden="true">` +
          `${nShown === all ? CHECK : nShown ? DASH : ""}</span><span>Select all</span></label><hr><div>${row("index", "(index)", showIndex)}` +
          columns.map((c, i) => row(i, c.name, !hidden.has(i))).join("") + "</div>";
        el.querySelector('[data-k="all"]').indeterminate = nShown > 0 && nShown < all;
        el.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", () => {
          const k = inp.dataset.k;
          if (k === "all") { const on = nShown !== all; showIndex = on; hidden = new Set(on ? [] : columns.map((_, i) => i)); }
          else if (k === "index") showIndex = inp.checked;
          else if (inp.checked) hidden.delete(+k);
          else hidden.add(+k);
          sel = null;
          render();
          draw();
          el.querySelector(`[data-k="${k}"]`).focus();
        }));
      };
      draw();
      b.setAttribute("aria-expanded", "true");
      bar.classList.add("open");
      popover(el, b, () => placeAt(el, b.getBoundingClientRect(), { gap: 5, align: "right" }),
        () => { b.setAttribute("aria-expanded", "false"); bar.classList.remove("open"); });
      el.focus();
    });
    act("csv").addEventListener("click", () => {
      const q = (v) => { const s = text(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
      const cs = cols(), lines = [cs.map((c) => q(columns[c].name))].concat(viewRows().map((r) => cs.map((c) => q(rows[r][c]))));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob(["﻿" + lines.map((l) => l.join(",")).join("\n") + "\n"], { type: "text/csv;charset=utf-8" }));
      a.download = new Date().toISOString().slice(0, 16).replace(":", "-") + "_export.csv";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    act("search").addEventListener("click", () => (host.querySelector(".st-grid-search") ? closeSearch() : openSearch()));
    act("full").addEventListener("click", () => setFull(!host.classList.contains("fullscreen")));
    function setFull(on) {
      host.classList.toggle("fullscreen", on);
      act("full").innerHTML = svg(on ? "fullExit" : "full");
      act("full").setAttribute("aria-label", on ? "Close fullscreen" : "Fullscreen");
      render();
    }
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && host.classList.contains("fullscreen")) setFull(false); });

    function closeSearch() {
      const s = host.querySelector(".st-grid-search");
      if (s) s.remove();
      query = null;
      render();
    }
    function openSearch() {
      if (host.querySelector(".st-grid-search")) return;
      const el = document.createElement("div");
      el.className = "st-grid-search";
      const ic = (d) => `<svg viewBox="0 0 512 512" aria-hidden="true"><path d="${d}"/></svg>`;
      el.innerHTML = `<div class="row"><input type="text" id="grid-search"><button type="button" aria-label="Previous Result" disabled>${ic("M112 244l144-144 144 144M256 120v292")}</button>` +
        `<button type="button" aria-label="Next Result" disabled>${ic("M112 268l144 144 144-144M256 392V100")}</button><button type="button" aria-label="Close Search">` +
        `${ic("M368 368L144 144M368 144L144 368")}</button></div><div class="status"><label for="grid-search">Type to search</label></div>`;
      host.appendChild(el);
      const input = el.querySelector("input"), [prev, next, shut] = el.querySelectorAll("button"), status = el.querySelector("label");
      const go = (d) => { const hs = hits(); if (!hs.length) return; hitAt = (hitAt + d + hs.length) % hs.length; sel = hs[hitAt]; render(); status.textContent = `${hitAt + 1} of ${hs.length}`; };
      input.addEventListener("input", () => {
        query = input.value || null;
        hitAt = -1;
        const n = hits().length;
        prev.disabled = next.disabled = !n;
        status.textContent = query ? `${n} result${n === 1 ? "" : "s"}` : "Type to search";
        render();
      });
      input.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") go(ev.shiftKey ? -1 : 1);
        else if (ev.key === "Escape") { ev.stopPropagation(); closeSearch(); }
      });
      prev.addEventListener("click", () => go(-1));
      next.addEventListener("click", () => go(1));
      shut.addEventListener("click", closeSearch);
      input.focus();
    }

    new ResizeObserver(() => { if (wrap.clientWidth > 0 && table.dataset.sized !== String(wrap.clientWidth)) render(); }).observe(wrap);
    return { set(r) { rows = r; render(); } };
  }

  // ---------------------------------------------------------------- toolbar menu: print, record screen
  function dialog(title, body, foot) {
    const ov = document.createElement("div");
    ov.className = "st-overlay";
    ov.innerHTML = `<section class="st-dialog" role="dialog" aria-modal="true" aria-label="${esc(title)}"><button type="button" class="close" aria-label="Close">` +
      `<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M1 1l8 8M9 1L1 9"/></svg></button><h2>${esc(title)}</h2><div class="body">${body}</div>` +
      (foot ? `<div class="foot">${foot}</div>` : "") + "</section>";
    document.body.appendChild(ov);
    const before = document.activeElement;
    const close = () => { document.removeEventListener("keydown", onKey, true); ov.remove(); if (before && before.focus) before.focus(); };
    const onKey = (ev) => {
      if (ev.key === "Escape") { ev.stopPropagation(); close(); return; }
      if (ev.key !== "Tab") return;
      const f = [...ov.querySelectorAll("button, input, a[href], video")], i = f.indexOf(document.activeElement);
      if (ev.shiftKey && i <= 0) { ev.preventDefault(); f[f.length - 1].focus(); } else if (!ev.shiftKey && i === f.length - 1) { ev.preventDefault(); f[0].focus(); }
    };
    document.addEventListener("keydown", onKey, true);
    ov.addEventListener("pointerdown", (ev) => { if (ev.target === ov) close(); });
    ov.querySelector(".close").addEventListener("click", close);
    (ov.querySelector(".foot button") || ov.querySelector(".close")).focus();
    return { el: ov, close };
  }

  let recorder = null;
  function recordScreen() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia || !window.MediaRecorder) {
      dialog("Record a screencast", '<div class="st-unsupported"><span role="img" aria-label="Alien Monster">👾</span><p>Due to limitations with some browsers, ' +
        "this feature is only supported on recent desktop versions of Chrome, Firefox, and Edge.</p></div>");
      return;
    }
    const d = dialog("Record a screencast", "<p>This will record a video with the contents of your screen, so you can easily share what you're seeing with others.</p>" +
      '<p><label><input type="checkbox" name="recordAudio" aria-label="Also record audio"> Also record audio</label></p>' +
      "<p>Press <code>Esc</code> any time to stop recording.</p>", '<button type="button" class="st-btn">Start recording!</button>');
    d.el.querySelector(".st-btn").addEventListener("click", async () => {
      const audio = d.el.querySelector("input").checked;
      d.close();
      try {
        const screen = await navigator.mediaDevices.getDisplayMedia({ video: true });
        const mic = audio ? await navigator.mediaDevices.getUserMedia({ audio: true }) : null;
        countdown(3, () => startRecording(screen, mic));
      } catch (e) { /* sharing was declined */ }
    });
  }

  function countdown(n, done) {
    const el = document.createElement("div");
    el.className = "st-countdown";
    document.body.appendChild(el);
    const tick = () => { if (n === 0) { el.remove(); done(); return; } el.textContent = String(n); n--; setTimeout(tick, 1000); };
    tick();
  }

  function startRecording(screen, mic) {
    const stream = new MediaStream([...screen.getTracks(), ...(mic ? mic.getTracks() : [])]), chunks = [];
    recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
    recorder.ondataavailable = (ev) => chunks.push(ev.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      recorder = null;
      const url = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
      const d = dialog("Next steps", '<div class="st-step"><span>Step 1</span><div><p>Preview your video below:</p><video controls></video></div></div>' +
        '<div class="st-step"><span>Step 2</span><div><p><button type="button" class="st-btn">Save video to disk</button></p><p>This video is encoded in the ' +
        '<a href="https://www.webmproject.org/" style="color:#A8D1FF">WebM format</a>, which is only supported by newer video players. You can also play it by dragging the file directly into your browser.</p></div></div>' +
        '<div class="st-step"><span>Step 3</span><div>Share your video with the world on Twitter, LinkedIn, YouTube, or just plain email! <span role="img" aria-label="Happy">😀</span></div></div>');
      d.el.querySelector("video").src = url;
      d.el.querySelector(".st-btn").addEventListener("click", () => {
        const a = document.createElement("a");
        a.href = url;
        a.download = "streamlit-app-" + new Date().toISOString().slice(0, 19).replace(/[T:]/g, "-") + ".webm";
        a.click();
        d.close();
      });
    };
    screen.getVideoTracks()[0].addEventListener("ended", () => { if (recorder && recorder.state !== "inactive") recorder.stop(); });
    recorder.start();
  }
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && recorder && recorder.state !== "inactive") recorder.stop(); });

  function mainMenu(btn) {
    let close = null;
    btn.addEventListener("click", () => {
      if (close) { close(); return; }
      const el = document.createElement("div");
      el.className = "st-menu";
      el.dataset.testid = "stMainMenuPopover";
      el.innerHTML = '<div role="menu" aria-label="Main menu" style="width:177.56px"><button type="button" role="menuitem" data-a="print">Print</button>' +
        '<button type="button" role="menuitem" data-a="record">Record screen</button></div>';
      btn.setAttribute("aria-expanded", "true");
      close = popover(el, btn, () => {
        const r = btn.getBoundingClientRect();
        el.style.left = Math.round(r.right - el.offsetWidth + 0.5) + "px";
        el.style.top = Math.round(r.bottom + 3.75) + "px";
      }, () => { btn.setAttribute("aria-expanded", "false"); close = null; });
      menuKeys(el);
      el.querySelector('[data-a="print"]').addEventListener("click", () => { close(); setTimeout(() => window.print(), 50); });
      el.querySelector('[data-a="record"]').addEventListener("click", () => { close(); recordScreen(); });
    });
  }

  // ---------------------------------------------------------------- small things
  function edgeFade(el) {  // the segmented control fades at an edge that hides more buttons
    const upd = () => {
      const l = el.scrollLeft > 1, r = el.scrollLeft + el.clientWidth < el.scrollWidth - 1;
      el.dataset.fade = l && r ? "both" : l ? "left" : r ? "right" : "none";
    };
    el.addEventListener("scroll", upd, { passive: true });
    new ResizeObserver(upd).observe(el);
    upd();
  }

  function sidebarResize(handle, sidebar, onDone) {
    handle.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      const x0 = ev.clientX, w0 = sidebar.offsetWidth;
      handle.setPointerCapture(ev.pointerId);
      const move = (e) => { sidebar.style.setProperty("--sbw", Math.max(200, Math.min(600, w0 + e.clientX - x0)) + "px"); onDone(); };
      const up = () => { handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", up); onDone(); };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
    });
    handle.addEventListener("dblclick", () => { sidebar.style.setProperty("--sbw", "300px"); onDone(); });
  }

  window.FRAME = { combobox, grid, mainMenu, edgeFade, sidebarResize };
})();

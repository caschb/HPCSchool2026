// Utilidades compartidas por las figuras del cuaderno.
window.B = (() => {
  const $ = id => document.getElementById(id);
  const probe = document.createElement('span');
  probe.style.display = 'none';
  document.body.appendChild(probe);
  let cache = {};
  // Color resuelto de una variable CSS (canvas no entiende var()).
  function col(v) {
    if (cache[v]) return cache[v];
    probe.style.color = `var(${v})`;
    return (cache[v] = getComputedStyle(probe).color);
  }
  function rgba(v, a) {
    const m = col(v).match(/[\d.]+/g) || [0, 0, 0];
    return `rgba(${m[0]},${m[1]},${m[2]},${a})`;
  }
  const draws = [];
  function redrawAll() {
    cache = {};
    for (const f of draws) { try { f(); } catch (e) { console.error(e); } }
  }
  new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redrawAll);

  // Ajusta el lienzo a su tamaño en pantalla y devuelve el contexto.
  function canvas(cv) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = cv.clientWidth || 300, h = cv.clientHeight || 200;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    }
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { c, w, h };
  }
  // Redibuja al cambiar de tamaño y de tema.
  function watch(el, fn) {
    let last = 0;
    const ro = new ResizeObserver(() => {
      const w = el.clientWidth;
      if (w !== last) { last = w; fn(); }
    });
    ro.observe(el);
    draws.push(fn);
  }
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Ciclo de animación que solo corre mientras el elemento está a la vista.
  function loop(el, step) {
    let vis = false, raf = 0, run = true;
    const tick = () => {
      raf = 0;
      if (!vis || !run) return;
      step();
      raf = requestAnimationFrame(tick);
    };
    const io = new IntersectionObserver(es => {
      vis = es[0].isIntersecting;
      if (vis && run && !raf) raf = requestAnimationFrame(tick);
    });
    io.observe(el);
    return {
      set running(v) { run = v; if (v && vis && !raf) raf = requestAnimationFrame(tick); },
      get running() { return run; }
    };
  }

  function nice(min, max, n) {
    const span = max - min || 1, s0 = span / n, mag = 10 ** Math.floor(Math.log10(s0)), f = s0 / mag;
    const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
    const t = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9 * span; v += step) t.push(+v.toFixed(10));
    return t;
  }
  function logTicks(a, b, base = 10) {
    const t = [];
    for (let e = Math.ceil(Math.log(a) / Math.log(base) - 1e-9); base ** e <= b * (1 + 1e-9); e++) t.push(base ** e);
    return t;
  }
  const esN = (x, d = 0) => x.toLocaleString('es-CR', { maximumFractionDigits: d, minimumFractionDigits: d });
  function sci(x) {
    if (x === 0) return '0';
    const e = Math.floor(Math.log10(Math.abs(x)) + 1e-9);
    if (e >= -2 && e <= 3) return esN(x, Math.max(0, -e));
    const sup = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
    return '10' + String(e).split('').map(ch => sup[ch]).join('');
  }

  // Gráfico de líneas en SVG, dibujado al ancho del elemento.
  // o: {x:[a,b], y:[a,b], xlog, ylog, xbase, xl, yl, fx, fy, xt, yt, series:[{pts,c,w,dash,dots,label,area,op}], vl:[{x,c,label}], hl:[{y,c,label}], marks:[{x,y,c,r,label,anchor}]}
  function chart(svg, o) {
    const W = svg.clientWidth || 600, H = svg.clientHeight || 300;
    const m = { l: o.ml ?? 50, r: o.mr ?? 16, t: o.mt ?? 12, b: o.xl ? 46 : 28 };
    const L = (v, lg) => lg ? Math.log(v) : v;
    const X0 = L(o.x[0], o.xlog), X1 = L(o.x[1], o.xlog), Y0 = L(o.y[0], o.ylog), Y1 = L(o.y[1], o.ylog);
    const sx = v => m.l + (L(v, o.xlog) - X0) / (X1 - X0) * (W - m.l - m.r);
    const sy = v => H - m.b - (L(v, o.ylog) - Y0) / (Y1 - Y0) * (H - m.t - m.b);
    const fx = o.fx || (v => o.xlog ? sci(v) : esN(v, Math.abs(v) < 1 && v !== 0 ? 2 : 0));
    const fy = o.fy || (v => o.ylog ? sci(v) : esN(v, Math.abs(v) < 1 && v !== 0 ? 2 : 0));
    const xt = o.xt || (o.xlog ? logTicks(o.x[0], o.x[1], o.xbase || 10) : nice(o.x[0], o.x[1], W < 420 ? 4 : 6));
    const yt = o.yt || (o.ylog ? logTicks(o.y[0], o.y[1], o.ybase || 10) : nice(o.y[0], o.y[1], H < 220 ? 3 : 5));
    let s = '';
    for (const v of yt) {
      const y = sy(v).toFixed(1);
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--line)"/>`;
      s += `<text x="${m.l - 6}" y="${y}" dy="4" text-anchor="end" font-size="12" fill="var(--mut)">${fy(v)}</text>`;
    }
    for (const v of xt) {
      const x = sx(v).toFixed(1);
      s += `<line x1="${x}" x2="${x}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="var(--mut)"/>`;
      s += `<text x="${x}" y="${H - m.b + 17}" text-anchor="middle" font-size="12" fill="var(--mut)">${fx(v)}</text>`;
    }
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--mut)"/>`;
    if (o.xl) s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="13" fill="var(--mut)">${o.xl}</text>`;
    if (o.yl) s += `<text x="${m.l}" y="${m.t - 1}" font-size="13" fill="var(--mut)" dy="-1">${o.yl}</text>`;
    const clip = 'cl' + Math.random().toString(36).slice(2, 8);
    s += `<clipPath id="${clip}"><rect x="${m.l}" y="${m.t - 2}" width="${W - m.l - m.r}" height="${H - m.t - m.b + 4}"/></clipPath><g clip-path="url(#${clip})">`;
    for (const v of o.vl || []) s += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${m.t}" y2="${H - m.b}" stroke="var(${v.c || '--mut'})" stroke-dasharray="4 4"/>`;
    for (const h of o.hl || []) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${sy(h.y)}" y2="${sy(h.y)}" stroke="var(${h.c || '--mut'})" stroke-dasharray="4 4"/>`;
    for (const se of o.series || []) {
      const p = se.pts.filter(q => isFinite(q[1]) && (!o.ylog || q[1] > 0));
      if (!p.length) continue;
      const d = 'M' + p.map(q => sx(q[0]).toFixed(1) + ',' + sy(q[1]).toFixed(1)).join('L');
      if (se.area) s += `<path d="${d}L${sx(p[p.length - 1][0])},${H - m.b}L${sx(p[0][0])},${H - m.b}Z" fill="var(${se.c})" opacity="${se.op ?? .15}"/>`;
      if (se.w !== 0) s += `<path d="${d}" fill="none" stroke="var(${se.c})" stroke-width="${se.w || 2.2}" ${se.dash ? `stroke-dasharray="${se.dash}"` : ''} stroke-linejoin="round" stroke-linecap="round"/>`;
      if (se.dots) for (const q of p) s += `<circle cx="${sx(q[0])}" cy="${sy(q[1])}" r="${se.dots}" fill="var(${se.c})"/>`;
    }
    s += '</g>';
    for (const k of o.marks || []) {
      const x = sx(k.x), y = sy(k.y);
      if (k.r !== 0) s += `<circle cx="${x}" cy="${y}" r="${k.r || 5}" fill="var(${k.c || '--ink'})" stroke="var(--panel)" stroke-width="2"/>`;
      if (k.label) {
        const anc = k.anchor || (x > W * .62 ? 'end' : 'start');
        const dx = anc === 'end' ? -9 : anc === 'start' ? 9 : 0;
        s += `<text x="${x + dx}" y="${y + (k.dy ?? -8)}" text-anchor="${anc}" font-size="13" font-weight="600" fill="var(${k.c || '--ink'})" paint-order="stroke" stroke="var(--panel)" stroke-width="4">${k.label}</text>`;
      }
    }
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    return { sx, sy, W, H, m };
  }

  // Generador pseudoaleatorio con semilla (mulberry32) y normal.
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    u.n = () => { let x = 0, y = 0; while (!x) x = u(); y = u(); return Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * y); };
    return u;
  }
  // Segmento de botones con aria-pressed.
  function seg(ids, onPick) {
    const btns = ids.map($);
    btns.forEach((b, i) => b.addEventListener('click', () => {
      btns.forEach(x => { x.setAttribute('aria-pressed', x === b); x.classList.toggle('alt', x !== b); });
      onPick(i, b);
    }));
  }
  function range(id, outId, fmt, on) {
    const el = $(id), out = outId && $(outId);
    const f = () => { if (out) out.textContent = fmt ? fmt(+el.value) : el.value; on && on(+el.value); };
    el.addEventListener('input', f);
    if (out) out.textContent = fmt ? fmt(+el.value) : el.value;
    return el;
  }
  return { $, col, rgba, canvas, watch, loop, chart, nice, logTicks, esN, sci, rng, seg, range, reduce, draws };
})();

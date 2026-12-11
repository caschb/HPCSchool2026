// Miércoles: Optuna, sesgo de selección, chunks, shuffle, cuantización, Lustre, MPI.

// ---------- Rejilla, azar y TPE ----------
{
  const { $, col, rgba, canvas, watch, chart, esN, rng } = B;
  const cv = $('opCv'), svg = $('opSvg');
  // superficie sintética en [0,1]^2: u = (log10 lr + 5)/4, v = dropout/0.6
  const f = (u, v) => {
    const x = u * 4 - 5, y = v * .6;
    return .3 + .4 * Math.exp(-((x + 3.1) ** 2) / (2 * .32 ** 2) - ((y - .22) ** 2) / (2 * .08 ** 2))
      + .12 * Math.exp(-((x + 1.7) ** 2) / .5 - ((y - .48) ** 2) / .03);
  };
  function sample(kind, n, g) {
    const T = [];
    if (kind === 0) {
      const s = Math.round(Math.sqrt(n));
      for (let i = 0; i < s; i++) for (let j = 0; j < s; j++) T.push([(i + .5) / s, (j + .5) / s]);
      for (let i = T.length - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [T[i], T[j]] = [T[j], T[i]]; }
      return T.map(([u, v]) => [u, v, f(u, v)]);
    }
    const out = [];
    for (let t = 0; t < n; t++) {
      let u, v;
      if (kind === 1 || t < 6) { u = g(); v = g(); }
      else {
        const srt = [...out].sort((a, b) => b[2] - a[2]), ng = Math.max(1, Math.ceil(.25 * srt.length));
        const good = srt.slice(0, ng), bad = srt.slice(ng), h = .16 * srt.length ** (-.2);
        const dens = (S, x, y) => (S.reduce((a, p) => a + Math.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * h * h)), 0) + .3) / (S.length + 1);
        let best = -1;
        for (let c = 0; c < 24; c++) {
          const p = good[Math.floor(g() * good.length)];
          const x = Math.min(1, Math.max(0, p[0] + h * g.n())), y = Math.min(1, Math.max(0, p[1] + h * g.n()));
          const sc = dens(good, x, y) / dens(bad, x, y);
          if (sc > best) { best = sc; u = x; v = y; }
        }
      }
      out.push([u, v, f(u, v)]);
    }
    return out;
  }
  let kind = 2, seed = 1;
  const names = ['Rejilla', 'Azar', 'TPE'], cols = ['--yellow', '--blue', '--red'];
  const off = document.createElement('canvas'), G = 70;
  off.width = G; off.height = G;
  const oc = off.getContext('2d'), img = oc.createImageData(G, G);
  function drawMap() {
    const n = +$('opN').value, T = sample(kind, n, rng(seed * 7919 + kind));
    const { c, w, h } = canvas(cv), ml = 40, mb = 34, pw = w - ml - 6, ph = h - mb - 6;
    const cb = col('--blue').match(/\d+/g).map(Number), bg = col('--bg').match(/\d+/g).map(Number);
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const z = (f((i + .5) / G, 1 - (j + .5) / G) - .3) / .4, o = (j * G + i) * 4, a = Math.min(1, z) * .85;
      for (let ch = 0; ch < 3; ch++) img.data[o + ch] = bg[ch] * (1 - a) + cb[ch] * a;
      img.data[o + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
    c.clearRect(0, 0, w, h);
    c.imageSmoothingEnabled = true;
    c.drawImage(off, ml, 6, pw, ph);
    c.fillStyle = col('--mut'); c.font = '12px Fira Sans, sans-serif'; c.textAlign = 'center';
    ['10⁻⁵', '10⁻⁴', '10⁻³', '10⁻²', '10⁻¹'].forEach((t, i) => { c.textAlign = i === 4 ? 'right' : 'center'; c.fillText(t, ml + i / 4 * pw, h - mb + 16); });
    c.textAlign = 'center';
    c.fillText('tasa de aprendizaje', ml + pw / 2, h - 3);
    c.textAlign = 'right';
    [0, .2, .4, .6].forEach(v => c.fillText(esN(v, 1), ml - 6, 6 + ph - v / .6 * ph + 4));
    c.save(); c.translate(11, 6 + ph / 2); c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.fillText('dropout', 0, 0); c.restore();
    let bi = 0; T.forEach((p, i) => { if (p[2] > T[bi][2]) bi = i; });
    c.textAlign = 'center'; c.font = '600 11px Fira Sans, sans-serif';
    T.forEach((p, i) => {
      const x = ml + p[0] * pw, y = 6 + (1 - p[1]) * ph;
      c.beginPath(); c.arc(x, y, 8, 0, 7); c.fillStyle = col(cols[kind]); c.fill();
      c.fillStyle = '#fff'; c.fillText(i + 1, x, y + 4);
    });
    const b = T[bi], bx = ml + b[0] * pw, by = 6 + (1 - b[1]) * ph;
    c.beginPath(); c.arc(bx, by, 13, 0, 7); c.lineWidth = 2.5; c.strokeStyle = col('--ink'); c.stroke();
    c.textAlign = 'start';
  }
  let curves = null;
  function computeCurves() {
    const n = +$('opN').value;
    curves = [0, 1, 2].map(k => {
      const acc = new Float64Array(n);
      for (let s = 0; s < 40; s++) {
        const T = sample(k, n, rng(1000 + s * 31 + k)); let b = 0;
        T.forEach((p, i) => { b = Math.max(b, p[2]); acc[i] += b / 40; });
      }
      return Array.from(acc, (y, i) => [i + 1, y]);
    });
  }
  function drawChart() {
    if (!curves) computeCurves();
    const n = +$('opN').value;
    const { sx, sy } = chart(svg, {
      x: [1, n], y: [.3, .72], xl: 'ensayo', yl: 'mejor exactitud', ml: 44, mr: 12,
      fy: v => esN(v * 100, 0) + ' %',
      series: curves.map((p, k) => ({ pts: p, c: cols[k], w: k === kind ? 3 : 1.8 }))
    });
    const ends = curves.map((p, k) => ({ k, y: sy(p[p.length - 1][1]) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
    svg.insertAdjacentHTML('beforeend', ends.map(e => `<text x="${sx(n) - 4}" y="${e.y - 6}" text-anchor="end" font-size="13" font-weight="600" fill="var(${cols[e.k]})" paint-order="stroke" stroke="var(--panel)" stroke-width="4">${names[e.k]}</text>`).join(''));
  }
  B.seg(['opG', 'opR', 'opT'], i => { kind = i; drawMap(); drawChart(); });
  $('opN').addEventListener('change', () => { curves = null; drawMap(); drawChart(); });
  $('opNew').addEventListener('click', () => { seed++; drawMap(); });
  watch(cv, drawMap);
  watch(svg, drawChart);
}

// ---------- Sesgo de selección ----------
{
  const { $, chart, watch, esN, rng } = B;
  const svg = $('sbSvg');
  const NS = [1, 2, 4, 8, 16, 32, 64];
  function draw() {
    const m = +$('sbM').value, sd = +$('sbS').value, g = rng(42);
    const rep = [], real = [];
    for (const n of NS) {
      let a = 0, b = 0;
      for (let d = 0; d < 600; d++) {
        let best = -1, bt = 0;
        for (let i = 0; i < n; i++) {
          const t = .65 + sd * g.n(), meas = t + Math.sqrt(t * (1 - t) / m) * g.n();
          if (meas > best) { best = meas; bt = t; }
        }
        a += best / 600; b += bt / 600;
      }
      rep.push([n, a * 100]); real.push([n, b * 100]);
    }
    const lo = Math.floor(Math.min(...real.map(p => p[1]), ...rep.map(p => p[1])) - 1), hi = Math.ceil(Math.max(...rep.map(p => p[1])) + 1);
    const gap = rep[6][1] - real[6][1];
    chart(svg, {
      x: [1, 64], y: [lo, hi], xlog: true, xbase: 2, xt: NS, fx: v => esN(v), fy: v => esN(v) + ' %',
      xl: 'ensayos comparados', yl: 'exactitud del elegido', ml: 48,
      series: [{ pts: rep, c: '--red', dots: 3 }, { pts: real, c: '--blue', dots: 3 }],
      marks: [
        { x: 64, y: rep[6][1], c: '--red', r: 0, label: 'reportada', anchor: 'end', dy: -10 },
        { x: 64, y: real[6][1], c: '--blue', r: 0, label: 'real, en datos nuevos', anchor: 'end', dy: 20 },
        { x: 8, y: (rep[3][1] + real[3][1]) / 2, c: '--ink', r: 0, label: `${esN(gap, 1)} puntos de optimismo con 64`, anchor: 'start', dy: 4 }
      ]
    });
  }
  $('sbM').addEventListener('change', draw);
  $('sbS').addEventListener('change', draw);
  watch(svg, draw);
}

// ---------- Chunks ----------
{
  const { $, col, rgba, canvas, watch, esN } = B;
  const cv = $('chCv'), S = 1000;
  const reads = { b: [0, 100, 0, 100], r: [500, 501, 0, 1000], c: [0, 1000, 500, 501], m: [200, 700, 300, 400] };
  const kb = b => b >= 1e6 ? esN(b / 1e6, 1) + ' MB' : esN(b / 1e3, b < 1e4 ? 1 : 0) + ' kB';
  function draw() {
    const [cr, cc] = $('chC').value.split('x').map(Number), [r0, r1, c0, c1] = reads[$('chR').value];
    const { c, w, h } = canvas(cv), side = Math.min(w, h) - 2, ox = (w - side) / 2, sc = side / S;
    c.clearRect(0, 0, w, h);
    c.fillStyle = col('--bg'); c.fillRect(ox, 0, side, side);
    const ra = Math.floor(r0 / cr), rb = Math.floor((r1 - 1) / cr), ca = Math.floor(c0 / cc), cb = Math.floor((c1 - 1) / cc);
    c.fillStyle = rgba('--blue', .45);
    c.fillRect(ox + ca * cc * sc, ra * cr * sc, (cb - ca + 1) * cc * sc, (rb - ra + 1) * cr * sc);
    c.strokeStyle = col('--soft'); c.lineWidth = 1;
    if (S / cr <= 40) for (let k = 0; k <= S / cr; k++) { c.beginPath(); c.moveTo(ox, k * cr * sc); c.lineTo(ox + side, k * cr * sc); c.stroke(); }
    if (S / cc <= 40) for (let k = 0; k <= S / cc; k++) { c.beginPath(); c.moveTo(ox + k * cc * sc, 0); c.lineTo(ox + k * cc * sc, side); c.stroke(); }
    c.strokeStyle = col('--red'); c.lineWidth = 2.5;
    c.strokeRect(ox + c0 * sc, r0 * sc, Math.max(2, (c1 - c0) * sc), Math.max(2, (r1 - r0) * sc));
    const n = (rb - ra + 1) * (cb - ca + 1), tot = (S / cr) * (S / cc), bytes = n * cr * cc * 8, useful = (r1 - r0) * (c1 - c0) * 8;
    $('chRead').innerHTML =
      `<div class="bl"><b>${esN(n)} de ${esN(tot)}</b>chunks leídos</div>` +
      `<div><b>${kb(bytes)}</b>leídos y descomprimidos</div>` +
      `<div><b>${kb(useful)}</b>útiles</div>` +
      `<div class="${bytes / useful > 4 ? 'r' : 'g'}"><b>${esN(bytes / useful, bytes / useful < 10 ? 1 : 0)}×</b>de más</div>`;
  }
  $('chC').addEventListener('change', draw);
  $('chR').addEventListener('change', draw);
  watch(cv, draw);
}

// ---------- Shuffle ----------
{
  const { $, col, canvas, watch, esN, rng } = B;
  const cv = $('shCv');
  let shuf = false, gz = '';
  const field = (n, noise, g) => Float64Array.from({ length: n }, (_, i) => 300 + 2 * Math.sin(i / 400) + .013 * (i % 8) + noise * g.n());
  const toBytes = (vals, be) => { const dv = new DataView(new ArrayBuffer(vals.length * 8)); vals.forEach((x, i) => dv.setFloat64(i * 8, x, !be)); return new Uint8Array(dv.buffer); };
  const shuffleBytes = (b, n) => { const o = new Uint8Array(b.length); for (let i = 0; i < n; i++) for (let k = 0; k < 8; k++) o[k * n + i] = b[i * 8 + k]; return o; };
  async function gzipSize(u8) {
    const cs = new CompressionStream('gzip'), w = cs.writable.getWriter();
    w.write(u8); w.close();
    const buf = await new Response(cs.readable).arrayBuffer();
    return buf.byteLength;
  }
  async function measure() {
    gz = '';
    if (typeof CompressionStream === 'undefined') return;
    try {
      const n = 16384, vals = field(n, +$('shN').value, rng(8)), raw = toBytes(vals, false);
      const [a, b] = await Promise.all([gzipSize(raw), gzipSize(shuffleBytes(raw, n))]);
      gz = `<div><b>${esN(raw.length / a, 2)}×</b>gzip sin shuffle</div><div class="g"><b>${esN(raw.length / b, 2)}×</b>gzip con shuffle</div>`;
    } catch (e) { gz = ''; }
    draw();
  }
  function draw() {
    const vals = field(8, +$('shN').value, rng(8)), by = toBytes(vals, true);
    const { c, w, h } = canvas(cv), lab = 74, cs = Math.min((w - lab) / 8, (h - 4) / 8);
    c.clearRect(0, 0, w, h);
    c.font = '12px Fira Code, monospace'; c.textBaseline = 'middle';
    let rep = 0, prev = -1;
    for (let r = 0; r < 8; r++) {
      c.fillStyle = col('--mut'); c.textAlign = 'start';
      c.fillText(shuf ? 'byte ' + r : esN(vals[r], 3), 0, r * cs + cs / 2);
      for (let k = 0; k < 8; k++) {
        const bv = shuf ? by[k * 8 + r] : by[r * 8 + k];
        if (bv === prev) rep++;
        prev = bv;
        c.fillStyle = `hsl(${(bv * 137.5) % 360} 55% ${42 + (bv % 3) * 6}%)`;
        c.fillRect(lab + k * cs + 1, r * cs + 1, cs - 2, cs - 2);
        if (cs > 26) { c.fillStyle = '#fff'; c.textAlign = 'center'; c.fillText(bv.toString(16).padStart(2, '0'), lab + k * cs + cs / 2, r * cs + cs / 2 + 1); }
      }
    }
    $('shRead').innerHTML = `<div class="${shuf ? 'g' : ''}"><b>${rep} de 63</b>bytes iguales al anterior, en orden de archivo</div>` + gz;
  }
  B.seg(['shOff', 'shOn'], i => { shuf = !!i; draw(); });
  $('shN').addEventListener('change', () => { draw(); measure(); });
  watch(cv, draw);
  measure();
}

// ---------- Cuantización por bloques ----------
{
  const { $, watch, esN, rng } = B;
  const svg = $('quSvg');
  let bits = 4, seed = 2;
  const OUT = 13;
  function quant(w, b) {
    let amax = 0, mx = 0;
    for (const x of w) if (Math.abs(x) > amax) { amax = Math.abs(x); mx = x; }
    if (b === 4) {
      const d = mx / -8, id = d ? 1 / d : 0;
      const q = w.map(x => Math.min(15, Math.max(0, Math.floor(x * id + 8.5))));
      return { d: Math.abs(d), q, deq: q.map(k => (k - 8) * d), levels: Array.from({ length: 16 }, (_, k) => (k - 8) * d) };
    }
    const d = amax / 127, q = w.map(x => Math.round(x / d));
    return { d, q, deq: q.map(k => k * d), levels: [] };
  }
  const errOthers = (w, r, skip) => {
    let mx = 0, s = 0, n = 0;
    w.forEach((x, i) => { if (i === skip) return; const e = Math.abs(x - r.deq[i]); mx = Math.max(mx, e); s += e; n++; });
    return { mx, mean: s / n };
  };
  function draw() {
    const g = rng(seed), base = Array.from({ length: 32 }, () => .05 * g.n()), out = $('quOut').checked;
    const w = base.slice(); if (out) w[OUT] = 2.3;
    const r = quant(w, bits), r0 = quant(base, bits);
    const e = errOthers(w, r, out ? OUT : -1), e0 = errOthers(base, r0, out ? OUT : -1);
    const W = svg.clientWidth || 500, H = svg.clientHeight || 220, ml = 46, mb = 10, top = 8;
    const ymax = Math.max(...w.map(Math.abs)) * 1.12;
    const sy = v => top + (1 - (v + ymax) / (2 * ymax)) * (H - top - mb), dx = (W - ml - 8) / 32;
    let s = '';
    for (const L of r.levels) s += `<line x1="${ml}" x2="${W - 8}" y1="${sy(L)}" y2="${sy(L)}" stroke="var(--line)"/>`;
    s += `<line x1="${ml}" x2="${W - 8}" y1="${sy(0)}" y2="${sy(0)}" stroke="var(--mut)"/>`;
    [-ymax / 1.12, 0, ymax / 1.12].forEach(v => { s += `<text x="${ml - 6}" y="${sy(v) + 4}" text-anchor="end" font-size="12" fill="var(--mut)">${esN(v, 2)}</text>`; });
    w.forEach((x, i) => {
      const cx = ml + (i + .5) * dx;
      s += `<line x1="${cx}" x2="${cx}" y1="${sy(0)}" y2="${sy(x)}" stroke="var(--soft)" stroke-width="2"/>`;
      s += `<circle cx="${cx}" cy="${sy(x)}" r="3.4" fill="var(--soft)"/>`;
      s += `<circle cx="${cx}" cy="${sy(r.deq[i])}" r="3" fill="var(${i === OUT && out ? '--yellow' : '--red'})"/>`;
    });
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    const used = new Set(r.q).size;
    $('quRead').innerHTML =
      `<div><b>${esN(r.d, 4)}</b>escala del bloque</div>` +
      `<div><b>${used} de ${bits === 4 ? 16 : 255}</b>niveles usados</div>` +
      `<div class="r"><b>${e.mean.toExponential(1).replace('.', ',')}</b>error medio en los otros${out ? ` (sin atípico: ${e0.mean.toExponential(1).replace('.', ',')})` : ''}</div>` +
      `<div><b>${esN(32 * bits / 8 + 2)} B</b>por bloque (float32: 128 B)</div>`;
  }
  B.seg(['quQ8', 'quQ4'], i => { bits = i ? 4 : 8; draw(); });
  $('quOut').addEventListener('change', draw);
  $('quNew').addEventListener('click', () => { seed++; draw(); });
  watch(svg, draw);
}

// ---------- Lustre: colectivo frente a independiente ----------
{
  const { $, esN } = B;
  const data = [['por filas', 'colectivo', 1.59, 2.10, 1.89], ['por filas', 'independiente', 1.15, 1.02, .97],
    ['por columnas', 'colectivo', .55, .90, .77], ['por columnas', 'independiente', .03, .12, .15]];
  let k = 1;
  function draw() {
    $('luBars').innerHTML = data.map(([p, m, ...v]) =>
      `<div class="bar ${m === 'independiente' ? 'red' : ''}"><span>${p}, ${m}</span><div class="t"><i style="width:${v[k] / 2.2 * 100}%"></i><span style="${v[k] < .5 ? 'left:calc(' + v[k] / 2.2 * 100 + '% + 6px);color:var(--ink);text-shadow:none' : ''}">${esN(v[k], 2)} GB/s</span></div></div>`).join('') +
      `<p class="small" style="margin:4px 0 0">Por columnas, el modo colectivo es ${esN(data[2][2 + k] / data[3][2 + k], 1)}× más rápido; por filas, ${esN(data[0][2 + k] / data[1][2 + k], 1)}×.</p>`;
  }
  B.seg(['lu1', 'lu4', 'lu8'], i => { k = i; draw(); });
  draw();
}

// ---------- MPI: colectivas ----------
{
  const { $, watch, rng, reduce } = B;
  const svg = $('mpSvg');
  const codes = {
    ring: 'izq, der = (rank - 1) % size, (rank + 1) % size\ntotal = carry = valor\nfor _ in range(size - 1):\n    carry = comm.sendrecv(carry, dest=der, source=izq)\n    total += carry',
    bcast: 'x = comm.bcast(x, root=0)',
    reduce: 'total = comm.reduce(x, op=MPI.SUM, root=0)',
    allreduce: 'total = comm.allreduce(x, op=MPI.SUM)\n# PyTorch DDP hace esto con los gradientes en cada paso',
    scatter: 'mio = comm.scatter(datos, root=0)   # datos: una lista de size elementos',
    gather: 'todos = comm.gather(x, root=0)'
  };
  let op, p, vals, carry, rounds, ri, anim = null, playing = false, total = 0;
  const show = v => Array.isArray(v) ? `[${v.length}]` : v === null ? '–' : String(v);
  function plan() {
    op = $('mpOp').value; p = +$('mpP').value;
    const g = rng(p * 13 + op.length), rnd = () => Math.floor(g() * (p + 1));
    rounds = []; ri = 0;
    const L = Math.log2(p);
    if (op === 'ring') {
      vals = Array.from({ length: p }, rnd); carry = vals.slice();
      for (let k = 0; k < p - 1; k++) rounds.push({ msgs: () => carry.map((c, r) => ({ f: r, t: (r + 1) % p, v: c })), apply: () => { carry = carry.map((_, r) => carry[(r - 1 + p) % p]); vals = vals.map((v, r) => v + carry[r]); } });
    } else if (op === 'bcast') {
      vals = Array.from({ length: p }, (_, r) => r ? null : 7);
      for (let k = 0; k < L; k++) { const s = 2 ** k; rounds.push({ msgs: () => Array.from({ length: s }, (_, r) => ({ f: r, t: r + s, v: vals[r] })), apply: () => { for (let r = 0; r < s; r++) vals[r + s] = vals[r]; } }); }
    } else if (op === 'reduce') {
      vals = Array.from({ length: p }, rnd);
      for (let k = 0; k < L; k++) {
        const s = 2 ** k, snd = Array.from({ length: p }, (_, r) => r).filter(r => r % (2 * s) === s);
        rounds.push({ msgs: () => snd.map(r => ({ f: r, t: r - s, v: vals[r] })), apply: () => { for (const r of snd) { vals[r - s] += vals[r]; vals[r] = null; } } });
      }
    } else if (op === 'allreduce') {
      vals = Array.from({ length: p }, rnd);
      for (let k = 0; k < L; k++) { const s = 2 ** k; rounds.push({ msgs: () => vals.map((v, r) => ({ f: r, t: r ^ s, v })), apply: () => { vals = vals.map((v, r) => v + vals[r ^ s]); } }); }
    } else if (op === 'scatter') {
      const data = Array.from({ length: p }, rnd);
      vals = Array.from({ length: p }, (_, r) => r ? null : data);
      rounds.push({ msgs: () => data.slice(1).map((v, i) => ({ f: 0, t: i + 1, v })), apply: () => { vals = data.slice(); } });
    } else {
      vals = Array.from({ length: p }, rnd);
      rounds.push({ msgs: () => vals.slice(1).map((v, i) => ({ f: i + 1, t: 0, v })), apply: () => { vals = [vals.slice()].concat(vals.slice(1)); } });
    }
    $('mpCode').textContent = codes[op];
  }
  function geom() {
    const W = svg.clientWidth || 500, H = svg.clientHeight || 330, R = Math.min(W, H) / 2 - 46;
    return { W, H, pos: r => [W / 2 + R * Math.sin(2 * Math.PI * r / p), H / 2 - R * Math.cos(2 * Math.PI * r / p)] };
  }
  function draw(msgs, t) {
    const { W, H, pos } = geom();
    let s = '';
    if (op === 'ring') for (let r = 0; r < p; r++) { const [a, b] = pos(r), [c, d] = pos((r + 1) % p); s += `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="var(--line)" stroke-width="2"/>`; }
    for (const m of msgs || []) { const [a, b] = pos(m.f), [c, d] = pos(m.t); s += `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="4 4"/>`; }
    for (let r = 0; r < p; r++) {
      const [x, y] = pos(r), v = vals[r];
      s += `<circle cx="${x}" cy="${y}" r="25" fill="var(${v === null ? '--line' : r === 0 && op !== 'ring' && op !== 'allreduce' ? '--navy' : '--blue'})"/>`;
      s += `<text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" font-weight="700" fill="${v === null ? 'var(--mut)' : '#fff'}">${show(v)}</text>`;
      s += `<text x="${x}" y="${y - 30}" text-anchor="middle" font-size="12" fill="var(--mut)">rango ${r}</text>`;
    }
    for (const m of msgs || []) {
      const [a, b] = pos(m.f), [c, d] = pos(m.t), dx = c - a, dy = d - b, len = Math.hypot(dx, dy) || 1;
      const off = op === 'allreduce' ? 7 : 0, nx = -dy / len * off, ny = dx / len * off;
      const x = a + dx * t + nx, y = b + dy * t + ny;
      s += `<circle cx="${x}" cy="${y}" r="11" fill="var(--red)"/><text x="${x}" y="${y + 4}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">${show(m.v)}</text>`;
    }
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    const done = ri >= rounds.length;
    const final = !done ? '' : op === 'scatter' ? 'cada rango tiene su elemento' : op === 'gather' ? 'rango 0 tiene: [' + (Array.isArray(vals[0]) ? vals[0] : [vals[0]]).join(', ') + ']' : op === 'bcast' ? 'todos tienen el valor de la raíz' : op === 'reduce' ? 'la suma está en el rango 0' : 'todos tienen la suma';
    $('mpRead').innerHTML = `<div><b>${Math.min(ri, rounds.length)} de ${rounds.length}</b>rondas</div><div><b>${total}</b>mensajes en total</div>` + (done ? `<div class="g"><b>listo</b>${final}</div>` : '');
  }
  function stepRound(then) {
    if (ri >= rounds.length || anim) return;
    const msgs = rounds[ri].msgs(), t0 = performance.now(), dur = reduce ? 0 : 700;
    const fr = now => {
      const t = Math.min(1, dur ? (now - t0) / dur : 1);
      draw(msgs, t);
      if (t < 1) anim = requestAnimationFrame(fr);
      else { anim = null; rounds[ri].apply(); ri++; total += msgs.length; draw(); then && then(); }
    };
    anim = requestAnimationFrame(fr);
  }
  function playAll() { playing = true; const go = () => { if (playing && ri < rounds.length) setTimeout(() => stepRound(go), 250); else playing = false; }; stepRound(go); }
  function reset() { playing = false; if (anim) cancelAnimationFrame(anim); anim = null; total = 0; plan(); draw(); }
  $('mpGo').addEventListener('click', () => { if (ri >= rounds.length) reset(); playAll(); });
  $('mpStep').addEventListener('click', () => { playing = false; stepRound(); });
  $('mpReset').addEventListener('click', reset);
  $('mpOp').addEventListener('change', reset);
  $('mpP').addEventListener('change', reset);
  plan();
  watch(svg, () => { if (!anim) draw(); });
}

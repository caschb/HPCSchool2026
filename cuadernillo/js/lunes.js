// Lunes: portada (calor), Amdahl, caché, sobresuscripción, Arrow, reducción.

// ---------- Portada: difusión de calor ----------
{
  const { $, watch, loop, reduce } = B;
  const cv = $('heroCv');
  const NX = 150, NY = 90;
  let u = new Float32Array(NX * NY), v = new Float32Array(NX * NY), steps = 0, r = 0.22;
  const R = B.rng(11);
  const off = document.createElement('canvas');
  off.width = NX; off.height = NY;
  const oc = off.getContext('2d');
  const img = oc.createImageData(NX, NY);
  const stops = [[0, [2, 26, 51]], [.22, [8, 70, 125]], [.45, [11, 117, 189]], [.66, [236, 238, 240]], [.83, [227, 178, 60]], [1, [190, 60, 55]]];
  const lut = new Uint8Array(256 * 3);
  for (let k = 0; k < 256; k++) {
    const t = k / 255;
    let a = 0;
    while (a < stops.length - 2 && t > stops[a + 1][0]) a++;
    const [t0, c0] = stops[a], [t1, c1] = stops[a + 1], f = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let ch = 0; ch < 3; ch++) lut[k * 3 + ch] = c0[ch] + (c1[ch] - c0[ch]) * f;
  }
  function blob(cx, cy, rad, amp) {
    for (let j = 1; j < NY - 1; j++) for (let i = 1; i < NX - 1; i++) {
      const d = ((i - cx) ** 2 + (j - cy) ** 2) / (rad * rad);
      if (d < 5) { const k = j * NX + i; u[k] = Math.min(1.15, u[k] + amp * Math.exp(-d)); }
    }
  }
  function seed() {
    u.fill(0);
    for (let k = 0; k < 8; k++) blob(12 + R() * (NX - 24), 10 + R() * (NY - 20), 3 + R() * 8, .55 + R() * .6);
    steps = 0;
  }
  function step() {
    for (let j = 1; j < NY - 1; j++) {
      const o = j * NX;
      for (let i = 1; i < NX - 1; i++) {
        const k = o + i;
        v[k] = u[k] + r * (u[k - 1] + u[k + 1] + u[k - NX] + u[k + NX] - 4 * u[k]);
      }
    }
    const t = u; u = v; v = t;
    steps++;
  }
  function draw() {
    const d = img.data;
    let mx = 0;
    for (let k = 0; k < NX * NY; k++) {
      const x = u[k]; if (x > mx) mx = x;
      const q = Math.max(0, Math.min(255, Math.round(x * 255))) * 3;
      d[k * 4] = lut[q]; d[k * 4 + 1] = lut[q + 1]; d[k * 4 + 2] = lut[q + 2]; d[k * 4 + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
    const { c, w, h } = B.canvas(cv);
    c.imageSmoothingEnabled = true;
    c.drawImage(off, 0, 0, w, h);
    $('heroStep').textContent = 'paso ' + steps.toLocaleString('es-CR');
    return mx;
  }
  seed();
  const anim = loop(cv, () => {
    for (let k = 0; k < 5; k++) step();
    const mx = draw();
    if (mx < .12) blob(12 + R() * (NX - 24), 10 + R() * (NY - 20), 4 + R() * 7, .9);
  });
  watch(cv, draw);
  const play = $('heroPlay');
  const setRun = on => { anim.running = on; play.textContent = on ? 'Pausa' : 'Seguir'; play.setAttribute('aria-pressed', on); };
  if (reduce) setRun(false);
  play.addEventListener('click', () => setRun(!anim.running));
  $('heroReset').addEventListener('click', () => { seed(); draw(); });
  B.range('heroR', 'heroRo', x => x.toFixed(2), x => { r = x; });
  let painting = false;
  const paint = e => {
    const b = cv.getBoundingClientRect();
    blob((e.clientX - b.left) / b.width * NX, (e.clientY - b.top) / b.height * NY, 3.5, .35);
    if (!anim.running) draw();
  };
  cv.addEventListener('pointerdown', e => { painting = true; cv.setPointerCapture(e.pointerId); paint(e); });
  cv.addEventListener('pointermove', e => { if (painting) paint(e); });
  cv.addEventListener('pointerup', () => { painting = false; });
  cv.addEventListener('pointercancel', () => { painting = false; });
}

// ---------- Amdahl y Gustafson ----------
{
  const { $, chart, watch, esN } = B;
  const svg = $('amSvg');
  const sEl = B.range('amS', 'amSo', x => esN(x * 100, 1) + ' %', () => draw());
  const pEl = B.range('amP', 'amPo', x => esN(2 ** x), () => draw());
  const am = (s, p) => 1 / (s + (1 - s) / p), gu = (s, p) => p - s * (p - 1);
  function draw() {
    const s = +sEl.value, p = 2 ** +pEl.value;
    const P = []; for (let e = 0; e <= 10; e += .1) P.push(2 ** e);
    const ticks = [1, 4, 16, 64, 256, 1024];
    const A = am(s, p), G = gu(s, p);
    chart(svg, {
      x: [1, 1024], y: [1, 1024], xlog: true, ylog: true, xt: ticks, yt: ticks,
      fx: v => esN(v), fy: v => esN(v) + '×', xl: 'núcleos p', yl: 'aceleración',
      series: [
        { pts: P.map(q => [q, q]), c: '--soft', dash: '5 5', w: 1.6 },
        { pts: P.map(q => [q, gu(s, q)]), c: '--blue' },
        { pts: P.map(q => [q, am(s, q)]), c: '--red' }
      ],
      hl: s > 0 ? [{ y: 1 / s, c: '--red' }] : [],
      marks: [
        { x: p, y: G, c: '--blue', label: 'Gustafson ' + esN(G, G < 10 ? 1 : 0) + '×', dy: -10 },
        { x: p, y: A, c: '--red', label: 'Amdahl ' + esN(A, A < 10 ? 1 : 0) + '×', dy: 20 }
      ]
    });
    $('amRead').innerHTML =
      `<div class="r"><b>${s > 0 ? esN(1 / s, 1) + '×' : 'sin techo'}</b>techo de Amdahl, 1/s</div>` +
      `<div class="r"><b>${esN(A / p * 100, 0)} %</b>eficiencia fuerte con ${esN(p)} núcleos</div>` +
      `<div class="bl"><b>${esN(G / p * 100, 0)} %</b>eficiencia débil</div>`;
  }
  watch(svg, draw);
}

// ---------- Caché: recorrer por filas o por columnas ----------
{
  const { $, col, canvas, watch, reduce } = B;
  const cv = $('moCv');
  const N = 8, CAP = 4;
  let order = 'r', idx = 0, cache = [], st = new Uint8Array(N * N), cur = -1, fresh = -1, hits = 0, miss = 0, timer = 0;
  const cellAt = k => order === 'r' ? [Math.floor(k / N), k % N] : [k % N, Math.floor(k / N)];
  function reset() { idx = 0; cache = []; st.fill(0); cur = -1; fresh = -1; hits = 0; miss = 0; }
  function access() {
    const [i, j] = cellAt(idx);
    const p = cache.indexOf(i);
    if (p >= 0) { cache.splice(p, 1); cache.push(i); st[i * N + j] = 1; hits++; fresh = -1; }
    else { cache.push(i); if (cache.length > CAP) cache.shift(); st[i * N + j] = 2; miss++; fresh = i; }
    cur = i * N + j; idx++;
  }
  function draw() {
    const { c, w, h } = canvas(cv);
    c.clearRect(0, 0, w, h);
    const narrow = w < 430;
    const cs = Math.floor(Math.min((narrow ? w * .52 : w * .5) / N, (h - 28) / N));
    const ox = 2, oy = 24;
    c.font = '13px Fira Sans, sans-serif'; c.fillStyle = col('--mut'); c.textBaseline = 'alphabetic';
    c.fillText('matriz en orden C', ox, 15);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const s = st[i * N + j];
      c.fillStyle = s === 1 ? col('--green') : s === 2 ? col('--red') : col('--line');
      c.fillRect(ox + j * cs + 1, oy + i * cs + 1, cs - 2, cs - 2);
    }
    if (cur >= 0) {
      c.strokeStyle = col('--ink'); c.lineWidth = 2.5;
      c.strokeRect(ox + (cur % N) * cs + .5, oy + Math.floor(cur / N) * cs + .5, cs - 1, cs - 1);
    }
    const cx = ox + N * cs + Math.max(16, w * .05), cw = w - cx - 2;
    c.fillStyle = col('--mut');
    c.fillText('caché: ' + CAP + ' líneas de 64 B', cx, 15);
    const sh = Math.min(cs * 1.6, (N * cs) / CAP - 8);
    for (let k = 0; k < CAP; k++) {
      const y = oy + k * (sh + 8);
      c.fillStyle = col('--bg'); c.fillRect(cx, y, cw, sh);
      const line = cache[k];
      if (line !== undefined) {
        const sub = Math.min((cw - 56) / N, sh - 10);
        c.fillStyle = line === fresh ? col('--red') : col('--blue');
        for (let q = 0; q < N; q++) c.fillRect(cx + 54 + q * sub, y + (sh - sub) / 2, sub - 2, sub - 2);
        c.fillStyle = col('--ink'); c.fillText('fila ' + line, cx + 8, y + sh / 2 + 5);
      } else { c.fillStyle = col('--mut'); c.fillText('vacía', cx + 8, y + sh / 2 + 5); }
    }
    $('moHit').textContent = hits; $('moMiss').textContent = miss + ' de ' + (hits + miss);
  }
  function run() {
    clearInterval(timer); reset();
    if (reduce) { while (idx < N * N) access(); draw(); return; }
    timer = setInterval(() => { access(); draw(); if (idx >= N * N) clearInterval(timer); }, 90);
  }
  B.seg(['mo-r', 'mo-c'], i => { order = i ? 'c' : 'r'; run(); });
  $('mo-go').addEventListener('click', run);
  while (idx < N * N) access();
  cur = -1;
  watch(cv, draw);
}

// ---------- Sobresuscripción ----------
{
  const { $, esN } = B;
  const box = $('osBox');
  const els = ['osC', 'osW', 'osT'].map(id => B.range(id, id + 'o', null, () => draw()));
  function draw() {
    const [C, W, T] = els.map(e => +e.value), tot = W * T;
    const per = Array.from({ length: C }, (_, k) => Math.floor(tot / C) + (k < tot % C ? 1 : 0));
    const cells = per.map(n => {
      const ticks = Array.from({ length: Math.min(n, 16) }, () => `<i style="display:inline-block;width:4px;height:18px;margin:1px;border-radius:1px;background:${n > 1 ? 'var(--red)' : 'var(--blue)'}"></i>`).join('');
      return `<div style="background:var(--bg);border-radius:6px;padding:5px 6px;min-height:38px;min-width:46px;display:flex;flex-wrap:wrap;align-content:center;gap:0" title="${n} hilos">${ticks || '<span class="small">libre</span>'}</div>`;
    }).join('');
    const ratio = tot / C, rec = Math.max(1, Math.floor(C / W));
    const msg = ratio > 1
      ? `<div class="r"><b>${esN(ratio, ratio % 1 ? 1 : 0)}×</b>sobresuscripción: ${tot} hilos en ${C} núcleos</div>`
      : `<div class="g"><b>${tot} de ${C}</b>núcleos ocupados${tot < C ? `, ${C - tot} ociosos` : ''}</div>`;
    box.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px">${cells}</div>
      <div class="read" style="margin-top:10px">${msg}<div class="bl"><b>${rec}</b>hilos por trabajador para llenar sin pasarse</div></div>
      <p class="small" style="margin:6px 0 0">Fíjelo antes de importar NumPy: <code>OMP_NUM_THREADS=${rec}</code>, o <code>threadpoolctl</code>.</p>`;
  }
  draw();
}

// ---------- Arrow: filas frente a columnas ----------
{
  const { $, col, rgba, canvas, watch } = B;
  const cv = $('arCv');
  const names = ['gender', 'lunch', 'math', 'reading', 'writing'];
  const colors = ['--mut', '--yellow', '--red', '--blue', '--green'];
  const rows = [['f', 'std', 72, 72, 74], ['f', 'std', 69, 90, 88], ['f', 'std', 90, 95, 93], ['m', 'f/r', 47, 57, 44],
    ['m', 'std', 76, 78, 75], ['f', 'std', 71, 83, 78], ['f', 'std', 88, 95, 92], ['m', 'f/r', 40, 43, 39]];
  const R = rows.length, Cn = names.length, LINE = 8;
  const need = { m: (i, j) => j === 2, ml: (i, j) => j === 1 || j === 2, r: (i, j) => i === 3 };
  const layouts = [
    { title: 'Por filas (CSV, PostgreSQL)', pos: (i, j) => i * Cn + j },
    { title: 'Por columnas (Arrow, Parquet)', pos: (i, j) => j * R + i }
  ];
  function draw() {
    const q = $('arQ').value, f = need[q];
    const { c, w, h } = canvas(cv);
    c.clearRect(0, 0, w, h);
    c.font = '13px Fira Sans, sans-serif'; c.textBaseline = 'middle';
    // claves de color
    let kx = 0;
    names.forEach((n, j) => {
      c.fillStyle = col(colors[j]); c.fillRect(kx, 6, 11, 11);
      c.fillStyle = col('--ink'); c.fillText(n, kx + 15, 12);
      kx += c.measureText(n).width + 30;
    });
    const gap = Math.max(14, w * .04), bw = (w - gap) / 2, cs = Math.min(bw / LINE, (h - 64) / 5);
    const res = [];
    layouts.forEach((L, b) => {
      const ox = b * (bw + gap), oy = 50;
      c.fillStyle = col('--mut'); c.fillText(L.title, ox, oy - 12);
      const cells = [];
      for (let i = 0; i < R; i++) for (let j = 0; j < Cn; j++) cells[L.pos(i, j)] = [i, j];
      const touched = new Set();
      cells.forEach(([i, j], p) => { if (f(i, j)) touched.add(Math.floor(p / LINE)); });
      for (let l = 0; l < cells.length / LINE; l++) {
        c.fillStyle = touched.has(l) ? rgba('--ink', .55) : 'transparent';
        c.fillRect(ox, oy + l * cs, LINE * cs, cs);
      }
      cells.forEach(([i, j], p) => {
        const x = ox + (p % LINE) * cs, y = oy + Math.floor(p / LINE) * cs, on = f(i, j);
        c.fillStyle = rgba(colors[j], on ? 1 : .32);
        c.fillRect(x + 2, y + 2, cs - 4, cs - 4);
        if (cs > 24) {
          c.fillStyle = on ? '#fff' : col('--ink'); c.textAlign = 'center';
          c.font = (cs > 34 ? '12px' : '10px') + ' Fira Sans, sans-serif';
          c.fillText(String(rows[i][j]), x + cs / 2, y + cs / 2 + 1);
          c.textAlign = 'start'; c.font = '13px Fira Sans, sans-serif';
        }
      });
      res.push(touched.size);
    });
    const useful = rows.reduce((a, _, i) => a + names.filter((__, j) => f(i, j)).length, 0) * 8;
    $('arRead').innerHTML =
      `<div class="${res[0] > res[1] ? 'r' : 'g'}"><b>${res[0]} líneas · ${res[0] * 64} B</b>por filas</div>` +
      `<div class="${res[1] > res[0] ? 'r' : 'g'}"><b>${res[1]} líneas · ${res[1] * 64} B</b>por columnas</div>` +
      `<div><b>${useful} B</b>útiles</div>`;
  }
  $('arQ').addEventListener('change', draw);
  watch(cv, draw);
}

// ---------- Reducción en árbol ----------
{
  const { $, watch, esN } = B;
  const svg = $('trSvg');
  const vals = [72, 69, 90, 47, 76, 71, 88, 40];
  const levels = [vals];
  while (levels[levels.length - 1].length > 1) {
    const p = levels[levels.length - 1], n = [];
    for (let i = 0; i < p.length; i += 2) n.push(p[i] + p[i + 1]);
    levels.push(n);
  }
  let shown = 3;
  const msgs = ['8 valores de math, uno por trozo', 'paso 1: 4 núcleos suman pares', 'paso 2: 2 núcleos', 'paso 3: 1 núcleo · 553 / 8 = 69,125'];
  function draw() {
    const W = svg.clientWidth || 500, H = svg.clientHeight || 170;
    const xs = levels.map((L, l) => L.map((_, i) => (i + .5) * W / L.length));
    const y = l => H - 22 - l * ((H - 44) / 3);
    let s = '';
    for (let l = 1; l <= shown; l++) levels[l].forEach((_, i) => {
      for (const ch of [2 * i, 2 * i + 1]) s += `<line x1="${xs[l][i]}" y1="${y(l)}" x2="${xs[l - 1][ch]}" y2="${y(l - 1)}" stroke="var(--soft)" stroke-width="2"/>`;
    });
    for (let l = 0; l <= shown; l++) levels[l].forEach((v, i) => {
      const last = l === shown && l > 0;
      s += `<rect x="${xs[l][i] - 22}" y="${y(l) - 13}" width="44" height="26" rx="5" fill="var(${l === 3 ? '--red' : last ? '--blue' : '--bg'})"/>`;
      s += `<text x="${xs[l][i]}" y="${y(l) + 5}" text-anchor="middle" font-size="14" font-weight="600" fill="${l === 3 || last ? '#fff' : 'var(--ink)'}">${v}</text>`;
    });
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    $('trMsg').textContent = msgs[shown];
  }
  $('trGo').addEventListener('click', () => { shown = (shown + 1) % 4; draw(); });
  watch(svg, draw);
}

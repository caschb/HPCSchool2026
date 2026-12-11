// Martes: GPU, índices de hilos, ajuste con derivadas, red neuronal, kNN.

const fmtT = t => t >= 1 ? B.esN(t, t < 10 ? 1 : 0) + ' s' : t >= 1e-3 ? B.esN(t * 1e3, t < 1e-2 ? 1 : 0) + ' ms' : B.esN(t * 1e6, t < 1e-5 ? 1 : 0) + ' µs';

// ---------- Punto de equilibrio CPU/GPU ----------
{
  const { $, chart, watch, esN, sci } = B;
  const svg = $('gpSvg');
  const CPU = 65e9, PCIE = 9.9e9, DEV = 638e9, BYTES = 16;
  const sEl = B.range('gpS', 'gpSo', x => esN(Math.round(10 ** x)), () => draw());
  $('gpL').addEventListener('change', () => draw());
  function draw() {
    const S = Math.round(10 ** +sEl.value), L = +$('gpL').value * 1e-6;
    const tc = n => S * n * BYTES / CPU;
    const tg = n => 2 * n * 8 / PCIE + S * (L + n * BYTES / DEV);
    const N = []; for (let e = 3; e <= 9.001; e += .05) N.push(10 ** e);
    const den = BYTES * (S / CPU - S / DEV - 1 / PCIE);
    const nb = den > 0 ? S * L / den : Infinity;
    const lo = Math.min(tc(1e3), tg(1e3)), hi = Math.max(tc(1e9), tg(1e9));
    const y0 = 10 ** Math.floor(Math.log10(lo)), y1 = 10 ** Math.ceil(Math.log10(hi));
    const cTop = tc(1e9) > tg(1e9);
    chart(svg, {
      x: [1e3, 1e9], y: [y0, y1], xlog: true, ylog: true, xl: 'elementos del arreglo', yl: 'tiempo total',
      fy: fmtT, yt: B.logTicks(y0, y1).filter((_, i, a) => a.length < 7 || i % 2 === 0),
      series: [{ pts: N.map(n => [n, tc(n)]), c: '--blue' }, { pts: N.map(n => [n, tg(n)]), c: '--red' }],
      vl: isFinite(nb) && nb > 1e3 && nb < 1e9 ? [{ x: nb, c: '--ink' }] : [],
      marks: [
        { x: 1e9, y: tc(1e9), c: '--blue', r: 0, label: 'CPU', anchor: 'end', dy: cTop ? -8 : 18 },
        { x: 1e9, y: tg(1e9), c: '--red', r: 0, label: 'GPU con copias', anchor: 'end', dy: cTop ? 18 : -8 }
      ]
    });
    const sp = tc(1e8) / tg(1e8);
    $('gpRead').innerHTML = (isFinite(nb)
      ? `<div><b>${nb < 1e3 ? 'menos de 1000' : '≈ ' + sig2(nb)}</b>elementos para que la GPU gane${nb >= 1e3 ? ` (${fmtB(nb * 8)})` : ''}</div>`
      : `<div class="r"><b>nunca</b>con tan pocos pasos, solo copiar cuesta más que todo el cálculo en la CPU</div>`) +
      `<div class="${sp > 1 ? 'g' : 'r'}"><b>${esN(sp, sp < 10 ? 1 : 0)}×</b>con 10⁸ elementos</div>`;
  }
  const sig2 = x => { const e = 10 ** (Math.floor(Math.log10(x)) - 1); return esN(Math.round(x / e) * e); };
  const fmtB = b => b >= 1e9 ? esN(b / 1e9, 1) + ' GB' : b >= 1e6 ? esN(b / 1e6, 1) + ' MB' : esN(b / 1e3, 0) + ' kB';
  watch(svg, draw);
}

// ---------- Malla, bloques e hilos ----------
{
  const { $, watch } = B;
  const svg = $('giSvg');
  const NB = 3;
  let b = 2, t = 1;
  function draw() {
    const BS = +$('giB').value;
    if (t >= BS) t = BS - 1;
    const W = svg.clientWidth || 500, H = svg.clientHeight || 150, n = NB * BS;
    const gap = 10, bw = (W - gap * (NB - 1)) / NB, tw = bw / BS, cw = W / n;
    let s = '';
    for (let k = 0; k < NB; k++) {
      const x0 = k * (bw + gap);
      s += `<rect x="${x0}" y="0" width="${bw}" height="58" rx="7" fill="var(--bg)"/>`;
      s += `<text x="${x0 + 6}" y="15" font-size="12" fill="var(--mut)">bloque ${k}</text>`;
      for (let q = 0; q < BS; q++) {
        const on = k === b && q === t;
        s += `<g data-b="${k}" data-t="${q}" style="cursor:pointer"><rect x="${x0 + q * tw + 3}" y="22" width="${tw - 6}" height="30" rx="4" fill="var(${on ? '--red' : '--blue'})"/>`;
        s += `<text x="${x0 + q * tw + tw / 2}" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="#fff" pointer-events="none">${q}</text></g>`;
      }
    }
    const e = b * BS + t, tx = b * (bw + gap) + t * tw + tw / 2;
    s += `<path d="M${tx},54 C${tx},80 ${e * cw + cw / 2},84 ${e * cw + cw / 2},104" fill="none" stroke="var(--red)" stroke-width="2"/>`;
    for (let k = 0; k < n; k++) {
      const on = k === e;
      s += `<rect x="${k * cw + 1}" y="106" width="${cw - 2}" height="28" rx="3" fill="var(${on ? '--red' : '--line'})"/>`;
      if (cw > 15) s += `<text x="${k * cw + cw / 2}" y="125" text-anchor="middle" font-size="12" fill="${on ? '#fff' : 'var(--ink)'}">${k}</text>`;
    }
    s += `<text x="0" y="148" font-size="12" fill="var(--mut)">elemento del arreglo</text>`;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    $('giOut').textContent = `bloque ${b} × ${BS} + hilo ${t} = ${e}`;
  }
  svg.addEventListener('click', ev => {
    const g = ev.target.closest('g[data-b]');
    if (g) { b = +g.dataset.b; t = +g.dataset.t; draw(); }
  });
  $('giB').addEventListener('change', draw);
  watch(svg, draw);
}

// ---------- Ajustar r derivando a través de la simulación ----------
{
  const { $, chart, watch, esN, rng } = B;
  const N = 40, T = 200, R_TRUE = 0.27, SIG = 0.015;
  const u0 = Float64Array.from({ length: N }, (_, i) => i === 0 || i === N - 1 ? 0 : Math.exp(-(((i - 12) / 3) ** 2)) + .6 * Math.exp(-(((i - 28) / 2) ** 2)));
  // Simulación con su derivada respecto de r (modo directo).
  function sim(r) {
    let u = Float64Array.from(u0), du = new Float64Array(N), un = new Float64Array(N), dn = new Float64Array(N);
    for (let s = 0; s < T; s++) {
      for (let i = 1; i < N - 1; i++) {
        const lap = u[i - 1] - 2 * u[i] + u[i + 1], dlap = du[i - 1] - 2 * du[i] + du[i + 1];
        un[i] = u[i] + r * lap;
        dn[i] = du[i] + lap + r * dlap;
      }
      [u, un] = [un, u]; [du, dn] = [dn, du];
    }
    return { u, du };
  }
  const g = rng(5);
  const obs = Array.from(sim(R_TRUE).u, (x, i) => i === 0 || i === N - 1 ? 0 : x + SIG * g.n());
  function lossGrad(r) {
    const { u, du } = sim(r);
    let L = 0, d = 0;
    for (let i = 0; i < N; i++) { const e = u[i] - obs[i]; L += e * e; d += 2 * e * du[i]; }
    return { L: L / N, d: d / N, u };
  }
  const curve = [];
  for (let r = .01; r <= .4901; r += .007) curve.push([r, lossGrad(r).L]);
  const yMax = Math.max(...curve.map(p => p[1])) * 1.05;
  const sig = x => 1 / (1 + Math.exp(-x)), logit = p => Math.log(p / (1 - p));
  let th, m, v, k, r, hist, timer = 0;
  function init(r0) { r = r0; th = logit(r0 / .5); m = 0; v = 0; k = 0; hist = [r0]; }
  function step() {
    const { d } = lossGrad(r), s = sig(th), gth = d * .5 * s * (1 - s);
    k++; m = .9 * m + .1 * gth; v = .999 * v + .001 * gth * gth;
    const mh = m / (1 - .9 ** k), vh = v / (1 - .999 ** k);
    th -= .12 * mh / (Math.sqrt(vh) + 1e-12);
    r = .5 * sig(th); hist.push(r);
  }
  function draw() {
    const { L, d, u } = lossGrad(r);
    const h = 1e-4, fd = (lossGrad(r + h).L - lossGrad(r - h).L) / (2 * h);
    chart($('fiProf'), {
      x: [0, N - 1], y: [-.05, 1.05], xl: 'celda', ml: 38,
      series: [
        { pts: Array.from(u0, (y, i) => [i, y]), c: '--soft', dash: '4 4', w: 1.5 },
        { pts: obs.map((y, i) => [i, y]), c: '--ink', w: 0, dots: 2.3 },
        { pts: Array.from(u, (y, i) => [i, y]), c: '--red' }
      ],
      marks: [{ x: 12, y: 1, c: '--mut', r: 0, label: 'inicio', anchor: 'middle', dy: -4 },
        { x: 30, y: Math.max(...u.slice(25, 35)) + .03, c: '--red', r: 0, label: 'simulación', anchor: 'start', dy: -6 }]
    });
    const span = .07;
    chart($('fiLoss'), {
      x: [0, .5], y: [0, yMax], xl: 'r', ml: 52, fy: v => v === 0 ? '0' : esN(v * 1e3, 0) + 'e−3',
      series: [
        { pts: curve, c: '--blue' },
        { pts: [[r - span, L - d * span], [r + span, L + d * span]], c: '--red', w: 2.5 },
        { pts: hist.map(x => [x, lossGrad(x).L]), c: '--ink', w: 0, dots: 2.2 }
      ],
      vl: [{ x: R_TRUE, c: '--green' }],
      marks: [{ x: r, y: L, c: '--red', label: 'r = ' + esN(r, 3) }, { x: R_TRUE, y: yMax * .92, c: '--green', r: 0, label: 'r oculto', anchor: 'start' }]
    });
    $('fiRead').innerHTML =
      `<div class="r"><b>${esN(r, 4)}</b>r tras ${k} pasos</div>` +
      `<div><b>${L.toExponential(2).replace('.', ',')}</b>pérdida L(r)</div>` +
      `<div class="bl"><b>${d.toFixed(5).replace('.', ',')}</b>dL/dr automática</div>` +
      `<div><b>${fd.toFixed(5).replace('.', ',')}</b>diferencia finita</div>`;
  }
  function stop() { clearInterval(timer); timer = 0; $('fiGo').textContent = 'Ajustar'; }
  $('fiGo').addEventListener('click', () => {
    if (timer) return stop();
    $('fiGo').textContent = 'Detener';
    timer = setInterval(() => {
      const r0 = r; step(); draw();
      if (Math.abs(r - r0) < 2e-6 || k > 400) stop();
    }, B.reduce ? 0 : 40);
  });
  $('fiStep').addEventListener('click', () => { stop(); step(); draw(); });
  const pick = rng(9);
  $('fiNew').addEventListener('click', () => {
    stop();
    let r0; do r0 = .03 + pick() * .44; while (Math.abs(r0 - R_TRUE) < .1);
    init(r0); draw();
  });
  init(.06);
  for (let i = 0; i < 6; i++) step();
  watch($('fiProf'), draw);
  watch($('fiLoss'), draw);
}

// ---------- Red neuronal en el navegador ----------
{
  const { $, col, rgba, canvas, watch, loop, esN, rng } = B;
  const cv = $('nnCv');
  const NP = 240, g = rng(3), X = [], Y = [];
  for (let i = 0; i < NP; i++) {
    const c = i % 2, t = (i >> 1) / (NP / 2) * 1.35 * Math.PI * 2 * .62 + .3, rad = .1 + .82 * (i >> 1) / (NP / 2);
    const a = t + c * Math.PI;
    X.push([rad * Math.cos(a) * 1.25 + .05 * g.n(), rad * Math.sin(a) + .05 * g.n()]);
    Y.push(c);
  }
  let H, P, V, epoch, updates, lossHist, frame = 0;
  const mk = (n, s) => Float64Array.from({ length: n }, () => g.n() * s);
  function init() {
    H = +$('nnH').value;
    P = { W1: mk(H * 2, Math.sqrt(1 / 2)), b1: new Float64Array(H), W2: mk(H * H, Math.sqrt(1 / H)), b2: new Float64Array(H), W3: mk(2 * H, Math.sqrt(1 / H)), b3: new Float64Array(2) };
    V = {}; for (const k in P) V[k] = new Float64Array(P[k].length);
    epoch = 0; updates = 0; lossHist = [];
  }
  function fwd(x, keep) {
    const a1 = new Float64Array(H), a2 = new Float64Array(H), z = [0, 0];
    for (let h = 0; h < H; h++) a1[h] = Math.tanh(P.W1[h * 2] * x[0] + P.W1[h * 2 + 1] * x[1] + P.b1[h]);
    for (let h = 0; h < H; h++) { let s = P.b2[h]; for (let q = 0; q < H; q++) s += P.W2[h * H + q] * a1[q]; a2[h] = Math.tanh(s); }
    for (let o = 0; o < 2; o++) { let s = P.b3[o]; for (let q = 0; q < H; q++) s += P.W3[o * H + q] * a2[q]; z[o] = s; }
    const mx = Math.max(z[0], z[1]), e0 = Math.exp(z[0] - mx), e1 = Math.exp(z[1] - mx), p1 = e1 / (e0 + e1);
    return keep ? { a1, a2, p: [1 - p1, p1] } : p1;
  }
  function trainEpoch() {
    const Bs = Math.min(+$('nnB').value, NP), lr = +$('nnLr').value;
    const idx = Array.from({ length: NP }, (_, i) => i);
    for (let i = NP - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    let tot = 0;
    for (let s0 = 0; s0 < NP; s0 += Bs) {
      const G = {}; for (const k in P) G[k] = new Float64Array(P[k].length);
      const batch = idx.slice(s0, s0 + Bs);
      for (const i of batch) {
        const x = X[i], y = Y[i], { a1, a2, p } = fwd(x, true);              // 1 · predecir
        tot += -Math.log(Math.max(p[y], 1e-12));                              // 2 · pérdida
        const dz3 = [p[0] - (y === 0), p[1] - (y === 1)], dz2 = new Float64Array(H), dz1 = new Float64Array(H);
        for (let o = 0; o < 2; o++) { G.b3[o] += dz3[o]; for (let q = 0; q < H; q++) G.W3[o * H + q] += dz3[o] * a2[q]; }
        for (let q = 0; q < H; q++) dz2[q] = (P.W3[q] * dz3[0] + P.W3[H + q] * dz3[1]) * (1 - a2[q] * a2[q]);
        for (let h = 0; h < H; h++) { G.b2[h] += dz2[h]; for (let q = 0; q < H; q++) G.W2[h * H + q] += dz2[h] * a1[q]; }
        for (let q = 0; q < H; q++) { let s = 0; for (let h = 0; h < H; h++) s += P.W2[h * H + q] * dz2[h]; dz1[q] = s * (1 - a1[q] * a1[q]); }
        for (let h = 0; h < H; h++) { G.b1[h] += dz1[h]; G.W1[h * 2] += dz1[h] * x[0]; G.W1[h * 2 + 1] += dz1[h] * x[1]; }
      }
      for (const k in P) for (let j = 0; j < P[k].length; j++) {                // 5 · actualizar (SGD con momento)
        V[k][j] = .9 * V[k][j] + G[k][j] / batch.length;
        P[k][j] -= lr * V[k][j];
      }
      updates++;
    }
    epoch++;
    lossHist.push(tot / NP);
  }
  const off = document.createElement('canvas'), GX = 64, GY = 40;
  off.width = GX; off.height = GY;
  const oc = off.getContext('2d'), img = oc.createImageData(GX, GY);
  const XR = 1.45, YR = 1.05;
  function draw() {
    const { c, w, h } = canvas(cv);
    const cb = col('--blue').match(/\d+/g).map(Number), cr = col('--red').match(/\d+/g).map(Number), bg = col('--panel').match(/\d+/g).map(Number);
    for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
      const p = fwd([(i + .5) / GX * 2 * XR - XR, YR - (j + .5) / GY * 2 * YR]), q = (j * GX + i) * 4, a = .38;
      for (let ch = 0; ch < 3; ch++) img.data[q + ch] = bg[ch] * (1 - a) + (cb[ch] * (1 - p) + cr[ch] * p) * a;
      img.data[q + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
    c.imageSmoothingEnabled = true;
    c.drawImage(off, 0, 0, w, h);
    let ok = 0;
    for (let i = 0; i < NP; i++) {
      const px = (X[i][0] + XR) / (2 * XR) * w, py = (YR - X[i][1]) / (2 * YR) * h, pr = fwd(X[i]);
      if ((pr > .5) === (Y[i] === 1)) ok++;
      c.beginPath(); c.arc(px, py, 3.6, 0, 7);
      c.fillStyle = Y[i] ? col('--red') : col('--blue'); c.fill();
      c.lineWidth = 1.2; c.strokeStyle = col('--bg'); c.stroke();
    }
    // curva de pérdida pequeña
    const lw = Math.min(160, w * .3), lh = 46, lx = w - lw - 8, ly = 8;
    c.fillStyle = rgba('--bg', .85); c.fillRect(lx - 4, ly - 4, lw + 8, lh + 22);
    c.fillStyle = col('--mut'); c.font = '12px Fira Sans, sans-serif'; c.fillText('pérdida por época', lx, ly + lh + 14);
    if (lossHist.length > 1) {
      const mx = Math.max(...lossHist), n = lossHist.length;
      c.beginPath();
      lossHist.forEach((L, i) => { const x = lx + i / (n - 1) * lw, y = ly + lh - L / mx * lh; i ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.strokeStyle = col('--ink'); c.lineWidth = 1.5; c.stroke();
    }
    $('nnRead').innerHTML = `<div><b>${epoch}</b>épocas</div><div><b>${esN(updates)}</b>actualizaciones</div>` +
      `<div class="r"><b>${lossHist.length ? esN(lossHist[lossHist.length - 1], 3) : '—'}</b>pérdida</div><div class="g"><b>${esN(ok / NP * 100, 0)} %</b>exactitud</div>`;
  }
  const spans = [...$('nnLoop').children];
  const anim = loop(cv, () => {
    if (epoch >= 1500) { setRun(false); return; }
    trainEpoch(); frame++;
    if (frame % 2 === 0) draw();
    spans.forEach((s, i) => s.classList.toggle('on', i === Math.floor(frame / 5) % 5));
  });
  const btn = $('nnGo');
  function setRun(on) { anim.running = on; btn.textContent = on ? 'Pausa' : 'Entrenar'; btn.setAttribute('aria-pressed', on); if (!on) spans.forEach(s => s.classList.remove('on')); }
  btn.addEventListener('click', () => { if (epoch >= 1500) { init(); } setRun(!anim.running); });
  $('nnReset').addEventListener('click', () => { init(); draw(); });
  $('nnH').addEventListener('change', () => { init(); draw(); });
  init();
  for (let i = 0; i < 60; i++) trainEpoch();
  if (B.reduce) setRun(false);
  watch(cv, draw);
}

// ---------- kNN ----------
{
  const { $, col, rgba, canvas, watch, esN, rng } = B;
  const cv = $('knCv');
  const XR = 1.6, YR = 1;
  const centers = [[[-.6, -.35], [.5, .5]], [[.45, -.4], [-.5, .45]]];
  let pts = [], q = [.05, .02];
  function gen() {
    const g = rng(21), s = +$('knN').value * .32;
    pts = [];
    for (let i = 0; i < 140; i++) {
      const c = i % 2, ce = centers[c][(i >> 1) % 2];
      pts.push([ce[0] + g.n() * s * 1.3, ce[1] + g.n() * s, c]);
    }
  }
  function nearest(x, y, k) {
    const d = pts.map((p, i) => [(p[0] - x) ** 2 + (p[1] - y) ** 2, i]);
    d.sort((a, b) => a[0] - b[0]);
    return d.slice(0, k);
  }
  const off = document.createElement('canvas'), GX = 80, GY = 50;
  off.width = GX; off.height = GY;
  const oc = off.getContext('2d'), img = oc.createImageData(GX, GY);
  function bgMap() {
    const k = +$('knK').value;
    const cb = col('--blue').match(/\d+/g).map(Number), cr = col('--red').match(/\d+/g).map(Number), bg = col('--panel').match(/\d+/g).map(Number);
    for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
      const nn = nearest((i + .5) / GX * 2 * XR - XR, YR - (j + .5) / GY * 2 * YR, k);
      const v = nn.reduce((a, [, id]) => a + pts[id][2], 0) / k, o = (j * GX + i) * 4, a = .3;
      const cc = v > .5 ? cr : cb;
      for (let ch = 0; ch < 3; ch++) img.data[o + ch] = bg[ch] * (1 - a) + cc[ch] * a;
      img.data[o + 3] = 255;
    }
    oc.putImageData(img, 0, 0);
  }
  const P = (x, y, w, h) => [(x + XR) / (2 * XR) * w, (YR - y) / (2 * YR) * h];
  function draw(full = true) {
    if (full) bgMap();
    const { c, w, h } = canvas(cv), k = +$('knK').value;
    c.imageSmoothingEnabled = false;
    c.drawImage(off, 0, 0, w, h);
    const nn = nearest(q[0], q[1], k), [qx, qy] = P(q[0], q[1], w, h);
    const far = P(pts[nn[k - 1][1]][0], pts[nn[k - 1][1]][1], w, h);
    c.beginPath(); c.arc(qx, qy, Math.hypot(far[0] - qx, far[1] - qy), 0, 7);
    c.setLineDash([4, 4]); c.strokeStyle = col('--ink'); c.lineWidth = 1; c.stroke(); c.setLineDash([]);
    for (const [, id] of nn) {
      const [x, y] = P(pts[id][0], pts[id][1], w, h);
      c.beginPath(); c.moveTo(qx, qy); c.lineTo(x, y); c.strokeStyle = rgba('--ink', .5); c.stroke();
    }
    const near = new Set(nn.map(n => n[1]));
    pts.forEach((p, i) => {
      const [x, y] = P(p[0], p[1], w, h);
      c.beginPath(); c.arc(x, y, near.has(i) ? 5.5 : 3.8, 0, 7);
      c.fillStyle = p[2] ? col('--red') : col('--blue'); c.fill();
      c.lineWidth = near.has(i) ? 2 : 1; c.strokeStyle = near.has(i) ? col('--ink') : col('--bg'); c.stroke();
    });
    c.beginPath(); c.arc(qx, qy, 8, 0, 7); c.fillStyle = col('--yellow'); c.fill(); c.lineWidth = 2.5; c.strokeStyle = col('--ink'); c.stroke();
    const red = nn.filter(([, id]) => pts[id][2] === 1).length;
    $('knRead').innerHTML = `<div class="bl"><b>${k - red}</b>votos azules</div><div class="r"><b>${red}</b>votos rojos</div>` +
      `<div><b>${red > k - red ? 'roja' : 'azul'}</b>predicción para el punto amarillo</div>`;
  }
  B.range('knK', 'knKo', null, () => draw());
  $('knN').addEventListener('input', () => { gen(); draw(); });
  let drag = false;
  const move = e => {
    const b = cv.getBoundingClientRect();
    q = [(e.clientX - b.left) / b.width * 2 * XR - XR, YR - (e.clientY - b.top) / b.height * 2 * YR];
    draw(false);
  };
  cv.addEventListener('pointerdown', e => { drag = true; cv.setPointerCapture(e.pointerId); move(e); });
  cv.addEventListener('pointermove', e => { if (drag) move(e); });
  cv.addEventListener('pointerup', () => { drag = false; });
  gen();
  watch(cv, () => draw());
}

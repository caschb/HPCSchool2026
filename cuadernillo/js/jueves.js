// Jueves: historia con datos, agregación, zonemaps, HNSW; viernes: retos.

// ---------- De la figura por defecto a la figura para la comisión ----------
{
  const { $, watch, esN } = B;
  const svg = $('stSvg');
  // ICE, costa-rica-electricity.csv (GWh): renovable = hidro + geo + eólica + bagazo + solar
  const raw = [[2015, 8066.58, 1375.63, 1079.51, 82.28, 1.53, 108.12, 10607.31], [2016, 8025.95, 1339.51, 1147.29, 74.51, 1.41, 193.03, 10932.08],
    [2017, 8676.96, 1117.83, 1287.68, 87.52, 2.70, 37.42, 11019.32], [2018, 8342.90, 968.57, 1798.87, 76.67, 9.89, 158.55, 11114.70],
    [2019, 7826.66, 1512.58, 1796.34, 72.05, 9.59, 95.64, 11334.11], [2020, 8294.32, 1689.17, 1459.44, 58.57, 9.00, 23.73, 11019.86],
    [2021, 9285.71, 1601.73, 1573.30, 67.31, 9.16, 2.86, 11522.53], [2022, 9448.71, 1618.69, 1369.23, 55.51, 8.04, 92.12, 11869.06],
    [2023, 8327.02, 1479.25, 1461.25, 55.18, 8.95, 608.07, 12291.12], [2024, 8412.33, 1498.10, 1239.47, 59.91, 25.84, 1331.03, 12790.60],
    [2025, 10098.59, 1430.18, 1550.36, 55.91, 36.62, 181.27, 12995.44]];
  const D = raw.map(r => ({ y: r[0], ren: r[1] + r[2] + r[3] + r[4] + r[5], dem: r[7], th: r[6] }));
  const steps = ['Por defecto', 'Sin desorden', 'Rótulos en el lugar', 'Un solo foco', 'Título con el mensaje'];
  const caps = [
    'Lo que sale sin pensar: caja, rejilla en los dos ejes, marcadores, leyenda lejos de las líneas y un título que solo dice qué hay.',
    'Fuera la caja, la rejilla vertical y los marcadores: nada de eso ayuda a leer la diferencia.',
    'Cada línea lleva su nombre al final: el ojo ya no viaja a la leyenda.',
    'Gris para el contexto, color solo para la brecha. Se rotulan los dos años que la comisión compara.',
    'El título dice la conclusión. La figura queda como prueba de la oración, que es la Gran Idea.'
  ];
  let st = 4;
  $('stSeg').innerHTML = steps.map((s, i) => `<button id="st${i}" class="${i === st ? '' : 'alt'}" aria-pressed="${i === st}">${i + 1} · ${s}</button>`).join('');
  B.seg(steps.map((_, i) => 'st' + i), i => { st = i; draw(); });
  function draw() {
    const W = svg.clientWidth || 700, H = svg.clientHeight || 360, narrow = W < 520;
    const m = { l: 54, r: st >= 2 ? (narrow ? 70 : 96) : 16, t: st === 4 ? (narrow ? 80 : 88) : st === 0 ? 34 : 14, b: 28 };
    const x0 = 2015, x1 = 2025, y0 = 10400, y1 = 13400;
    const sx = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), sy = y => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);
    const line = k => 'M' + D.map(d => sx(d.y).toFixed(1) + ',' + sy(d[k]).toFixed(1)).join('L');
    const cRen = st >= 3 ? '--soft' : '--blue', cDem = st >= 3 ? 'var(--mut)' : 'var(--yellow)';
    let s = '';
    if (st === 0) s += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="none" stroke="var(--ink)"/>`;
    for (let y = 10500; y <= 13000; y += 500) {
      if (st <= 2 || y % 1000 === 0) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${sy(y)}" y2="${sy(y)}" stroke="var(${st === 0 ? '--soft' : '--line'})"/>`;
      if (st === 0 || y % 1000 === 0 || !narrow) s += `<text x="${m.l - 6}" y="${sy(y) + 4}" text-anchor="end" font-size="12" fill="var(--mut)">${esN(y)}</text>`;
    }
    for (let x = 2015; x <= 2025; x++) {
      if (st === 0) s += `<line x1="${sx(x)}" x2="${sx(x)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--soft)"/>`;
      if (x % (narrow ? 2 : 1) === 1 || !narrow) s += `<text x="${sx(x)}" y="${H - m.b + 17}" text-anchor="middle" font-size="12" fill="var(--mut)">${x}</text>`;
    }
    // brecha: polígonos donde la demanda supera a la renovable
    if (st >= 3) {
      const polys = []; let cur = null;
      for (let i = 0; i < D.length; i++) {
        const d = D[i], gap = d.dem - d.ren;
        if (i > 0) {
          const p = D[i - 1], gp = p.dem - p.ren;
          if ((gp > 0) !== (gap > 0)) {
            const t = gp / (gp - gap), xc = p.y + t * (d.y - p.y), yc = p.ren + t * (d.ren - p.ren);
            if (cur) { cur.push([xc, yc, yc]); polys.push(cur); cur = null; } else cur = [[xc, yc, yc]];
          }
        }
        if (gap > 0) { if (!cur) cur = []; cur.push([d.y, d.dem, d.ren]); }
      }
      if (cur) polys.push(cur);
      for (const P of polys) {
        const top = P.map(q => `${sx(q[0])},${sy(q[1])}`), bot = P.slice().reverse().map(q => `${sx(q[0])},${sy(q[2])}`);
        s += `<path d="M${top.join('L')}L${bot.join('L')}Z" fill="var(--red)" opacity=".28"/>`;
      }
    }
    s += `<path d="${line('ren')}" fill="none" stroke="var(${cRen})" stroke-width="${st >= 3 ? 3 : 2.4}"/>`;
    s += `<path d="${line('dem')}" fill="none" stroke="${cDem}" stroke-width="${st >= 3 ? 2 : 2.4}"/>`;
    if (st === 0) for (const d of D) {
      s += `<circle cx="${sx(d.y)}" cy="${sy(d.ren)}" r="3.5" fill="var(--blue)"/><rect x="${sx(d.y) - 3.5}" y="${sy(d.dem) - 3.5}" width="7" height="7" fill="var(--yellow)"/>`;
    }
    if (st <= 1) {
      const lx = m.l + 12, ly = m.t + 10;
      s += `<rect x="${lx}" y="${ly}" width="196" height="50" fill="var(--panel)" stroke="var(--soft)"/>`;
      s += `<line x1="${lx + 10}" x2="${lx + 34}" y1="${ly + 17}" y2="${ly + 17}" stroke="var(--blue)" stroke-width="2.4"/><text x="${lx + 42}" y="${ly + 21}" font-size="12" fill="var(--ink)">renewable_gwh</text>`;
      s += `<line x1="${lx + 10}" x2="${lx + 34}" y1="${ly + 36}" y2="${ly + 36}" stroke="var(--yellow)" stroke-width="2.4"/><text x="${lx + 42}" y="${ly + 40}" font-size="12" fill="var(--ink)">demand_gwh</text>`;
    } else {
      const L = D[D.length - 1], ex = sx(2025) + 7, yr = sy(L.ren), yd = Math.max(sy(L.dem), yr + 16);
      s += `<text x="${ex}" y="${yr + 4}" font-size="13" font-weight="600" fill="var(${st >= 3 ? '--mut' : '--blue'})">renovable</text>`;
      s += `<text x="${ex}" y="${yd + 4}" font-size="13" font-weight="600" fill="${st >= 3 ? 'var(--mut)' : 'var(--yellow)'}">demanda</text>`;
    }
    if (st >= 3) {
      for (const yr of [2019, 2024]) {
        const d = D.find(q => q.y === yr), xx = sx(yr), g = d.dem - d.ren;
        s += `<line x1="${xx}" x2="${xx}" y1="${sy(d.dem)}" y2="${sy(d.ren)}" stroke="var(--red)" stroke-width="2.5"/>`;
        s += `<circle cx="${xx}" cy="${sy(d.dem)}" r="3.5" fill="var(--red)"/><circle cx="${xx}" cy="${sy(d.ren)}" r="3.5" fill="var(--red)"/>`;
        const anc = yr === 2024 ? 'end' : 'middle', lx = yr === 2024 ? xx - 8 : xx;
        s += `<text x="${lx}" y="${sy(d.dem) - 10}" text-anchor="${anc}" font-size="14" font-weight="700" fill="var(--red)" paint-order="stroke" stroke="var(--panel)" stroke-width="4">${esN(Math.round(g))} GWh</text>`;
      }
      const d21 = D.find(q => q.y === 2021);
      s += `<text x="${sx(2021)}" y="${sy(d21.ren) - 10}" text-anchor="middle" font-size="12" fill="var(--mut)" paint-order="stroke" stroke="var(--panel)" stroke-width="4">excedente ${esN(Math.round(d21.ren - d21.dem))}</text>`;
    }
    if (st === 0) s += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="14" fill="var(--ink)">Generación y demanda 2015-2025</text>`;
    if (st === 4) {
      const t1 = 'La renovable no creció desde 2019:', t2 = 'en 2024 la demanda la superó por 1 555 GWh', fs = narrow ? 16 : 18;
      s += `<text x="0" y="18" font-size="${fs}" font-weight="800" fill="var(--ink)">${t1}</text><text x="0" y="${18 + fs * 1.2}" font-size="${fs}" font-weight="800" fill="var(--ink)">${t2}</text>` +
        `<text x="0" y="${22 + fs * 2.3}" font-size="12" fill="var(--mut)">${narrow ? 'GWh por año. La brecha se cubrió con térmica e importación.' : 'GWh por año. En 2024 la brecha se cubrió con 1 331 GWh de térmica y 224 de importación.'}</text>`;
    }
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    $('stCap').textContent = caps[st] + ' Datos: ICE, costa-rica-electricity.csv del cuaderno.';
  }
  watch(svg, draw);
}

// ---------- Un millón de puntos: dibujar o agregar ----------
{
  const { $, col, canvas, watch, esN, rng } = B;
  const cv = $('dsCv');
  let mode = 2, xs, ys, have = 0;
  const XR = 1.6, YR = 1;
  function gen(n) {
    if (have === n) return;
    const g = rng(77); xs = new Float32Array(n); ys = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const u = g();
      let x, y;
      if (u < .4) { x = -.55 + .33 * g.n(); y = .05 + .3 * g.n(); }
      else if (u < .48) { x = -.7 + .05 * g.n(); y = .2 + .05 * g.n(); }
      else if (u < .9) { x = .6 + .28 * g.n(); y = -.15 + .32 * g.n(); }
      else { const a = g() * 2 * Math.PI, rr = .62 + .012 * g.n(); x = .25 + rr * Math.cos(a) * 1.3; y = rr * Math.sin(a); }
      xs[i] = x; ys[i] = y;
    }
    have = n;
  }
  function draw() {
    const n = +$('dsN').value; gen(n);
    const t0 = performance.now();
    const { c, w, h } = canvas(cv), dpr = cv.width / w, PW = cv.width, PH = cv.height;
    const cnt = new Uint32Array(PW * PH);
    const sx = PW / (2 * XR), sy = PH / (2 * YR);
    for (let i = 0; i < n; i++) {
      const px = ((xs[i] + XR) * sx) | 0, py = ((YR - ys[i]) * sy) | 0;
      if (px >= 0 && px < PW && py >= 0 && py < PH) cnt[py * PW + px]++;
    }
    let mx = 0; for (let k = 0; k < cnt.length; k++) if (cnt[k] > mx) mx = cnt[k];
    const img = c.createImageData(PW, PH), d = img.data;
    const bg = col('--panel').match(/\d+/g).map(Number), bl = col('--blue').match(/\d+/g).map(Number), hot = col('--yellow').match(/\d+/g).map(Number);
    const lm = Math.log1p(mx), rad = Math.max(1, Math.round(dpr));
    for (let k = 0; k < cnt.length; k++) {
      let a = 0, cc = bl;
      const v = cnt[k];
      if (mode === 2) { if (v) { const t = Math.log1p(v) / lm; a = .25 + .75 * Math.min(1, t * 1.6); if (t > .62) { const f = (t - .62) / .38; cc = bl.map((q, i) => q + (hot[i] - q) * f); } } }
      else if (mode === 1) a = 1 - Math.pow(.96, v);
      else a = v ? 1 : 0;
      const o = k * 4;
      d[o] = bg[0] + (cc[0] - bg[0]) * a; d[o + 1] = bg[1] + (cc[1] - bg[1]) * a; d[o + 2] = bg[2] + (cc[2] - bg[2]) * a; d[o + 3] = 255;
    }
    if (mode === 0 && rad > 1) {
      // puntos de más de un píxel, como un scatter de verdad
      const base = new Uint8Array(cnt.length); for (let k = 0; k < cnt.length; k++) base[k] = cnt[k] ? 1 : 0;
      for (let y = 0; y < PH; y++) for (let x = 0; x < PW; x++) if (base[y * PW + x]) for (let q = 0; q < rad; q++) for (let r = 0; r < rad; r++) {
        const xx = x + r, yy = y + q; if (xx < PW && yy < PH) { const o = (yy * PW + xx) * 4; d[o] = bl[0]; d[o + 1] = bl[1]; d[o + 2] = bl[2]; }
      }
    }
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.putImageData(img, 0, 0);
    const ms = performance.now() - t0;
    $('dsRead').innerHTML = `<div><b>${esN(n)}</b>puntos</div><div><b>${esN(mx)}</b>máximo por píxel</div><div><b>${esN(ms, 0)} ms</b>para pintar en su navegador</div>`;
  }
  B.seg(['dsP', 'dsA', 'dsG'], i => { mode = i; draw(); });
  $('dsN').addEventListener('change', draw);
  watch(cv, draw);
}

// ---------- Zonemaps ----------
{
  const { $, watch, esN, rng } = B;
  const svg = $('zmSvg');
  const g = rng(31), meses = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic'];
  const sorted = [];
  for (let mth = 0; mth < 12; mth++) {
    const mu = 23 + 4.5 * Math.sin(2 * Math.PI * (mth - 1) / 12), grp = [];
    for (let i = 0; i < 600; i++) grp.push(mu + 1.8 * g.n());
    sorted.push(grp);
  }
  const all = sorted.flat();
  for (let i = all.length - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [all[i], all[j]] = [all[j], all[i]]; }
  const shuffled = Array.from({ length: 12 }, (_, k) => all.slice(k * 600, k * 600 + 600));
  let useSorted = true;
  const thr = B.range('zmT', 'zmTo', x => esN(x, 1) + ' °C', () => draw());
  function draw() {
    const T = +thr.value, G = useSorted ? sorted : shuffled;
    const W = svg.clientWidth || 500, H = svg.clientHeight || 300, ml = 44, mr = 12, mt = 6, mb = 26, t0 = 12, t1 = 34;
    const sx = v => ml + (v - t0) / (t1 - t0) * (W - ml - mr), rh = (H - mt - mb) / 12;
    let s = '', lab = '', read = 0, rows = 0;
    for (let v = 15; v <= 30; v += 5) s += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${mt}" y2="${H - mb}" stroke="var(--line)"/><text x="${sx(v)}" y="${H - 8}" text-anchor="middle" font-size="12" fill="var(--mut)">${v} °C</text>`;
    G.forEach((grp, k) => {
      const lo = Math.min(...grp), hi = Math.max(...grp), on = hi > T, y = mt + k * rh;
      if (on) { read++; rows += grp.filter(v => v > T).length; }
      s += `<text x="${ml - 6}" y="${y + rh / 2 + 4}" text-anchor="end" font-size="12" fill="var(--mut)">${useSorted ? meses[k] : 'g' + (k + 1)}</text>`;
      s += `<rect x="${sx(lo)}" y="${y + rh * .18}" width="${sx(hi) - sx(lo)}" height="${rh * .64}" rx="3" fill="var(${on ? '--blue' : '--line'})"/>`;
      if (!on && W > 380) lab += `<text x="${sx(hi) + 6}" y="${y + rh / 2 + 4}" font-size="12" fill="var(--mut)" paint-order="stroke" stroke="var(--panel)" stroke-width="4">se salta</text>`;
    });
    s += `<line x1="${sx(T)}" x2="${sx(T)}" y1="${mt - 2}" y2="${H - mb}" stroke="var(--red)" stroke-width="2.5"/>` + lab;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
    $('zmRead').innerHTML = `<div class="${read < 12 ? 'g' : 'r'}"><b>${read} de 12</b>row groups leídos</div><div><b>${esN(rows)}</b>filas cumplen el filtro</div>`;
  }
  B.seg(['zmS', 'zmU'], i => { useSorted = !i; draw(); });
  watch(svg, draw);
}

// ---------- HNSW: búsqueda voraz en un grafo ----------
{
  const { $, col, rgba, canvas, watch, esN, rng } = B;
  const cv = $('hnCv');
  const N = 1200, K = 10, XR = 1.6, YR = 1;
  const g = rng(55), P = [];
  const cent = Array.from({ length: 9 }, () => [(g() * 2 - 1) * 1.3, (g() * 2 - 1) * .8]);
  for (let i = 0; i < N; i++) {
    if (g() < .15) P.push([(g() * 2 - 1) * XR * .95, (g() * 2 - 1) * YR * .95]);
    else { const c = cent[Math.floor(g() * cent.length)]; P.push([c[0] + .16 * g.n(), c[1] + .12 * g.n()]); }
  }
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  let nb = [], q = [.1, .05];
  function build() {
    const M = +$('hnM').value, Mmax = 2 * M;
    nb = Array.from({ length: N }, () => []);
    for (let i = 1; i < N; i++) {
      const cand = [];
      for (let j = 0; j < i; j++) cand.push([d2(P[i], P[j]), j]);
      cand.sort((a, b) => a[0] - b[0]);
      for (const [, j] of cand.slice(0, M)) {
        nb[i].push(j); nb[j].push(i);
        if (nb[j].length > Mmax) { nb[j].sort((a, b) => d2(P[j], P[a]) - d2(P[j], P[b])); nb[j].length = Mmax; }
      }
    }
  }
  function search(qq, ef) {
    const vis = new Set([0]), d0 = d2(qq, P[0]);
    let C = [[d0, 0]], Wl = [[d0, 0]];
    while (C.length) {
      C.sort((a, b) => a[0] - b[0]);
      const [dc, c] = C.shift();
      if (dc > Wl[Wl.length - 1][0] && Wl.length >= ef) break;
      for (const e of nb[c]) {
        if (vis.has(e)) continue;
        vis.add(e);
        const de = d2(qq, P[e]);
        if (Wl.length < ef || de < Wl[Wl.length - 1][0]) {
          C.push([de, e]); Wl.push([de, e]); Wl.sort((a, b) => a[0] - b[0]);
          if (Wl.length > ef) Wl.pop();
        }
      }
    }
    return { res: Wl.slice(0, K).map(x => x[1]), vis };
  }
  const exact = qq => P.map((p, i) => [d2(qq, p), i]).sort((a, b) => a[0] - b[0]).slice(0, K).map(x => x[1]);
  let meanR = 0;
  function avgRecall() {
    const ef = +$('hnE').value, g2 = rng(99); let s = 0, dist = 0;
    for (let t = 0; t < 150; t++) {
      const qq = [(g2() * 2 - 1) * XR * .9, (g2() * 2 - 1) * YR * .9], ex = new Set(exact(qq)), r = search(qq, ef);
      s += r.res.filter(i => ex.has(i)).length / K; dist += r.vis.size;
    }
    meanR = [s / 150, dist / 150];
  }
  const Px = (p, w, h) => [(p[0] + XR) / (2 * XR) * w, (YR - p[1]) / (2 * YR) * h];
  function draw() {
    const ef = Math.max(K, +$('hnE').value), { c, w, h } = canvas(cv);
    c.clearRect(0, 0, w, h);
    c.strokeStyle = rgba('--ink', .09); c.lineWidth = 1; c.beginPath();
    for (let i = 0; i < N; i++) for (const j of nb[i]) if (j > i) { const a = Px(P[i], w, h), b = Px(P[j], w, h); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); }
    c.stroke();
    const { res, vis } = search(q, ef), ex = exact(q), found = new Set(res), exs = new Set(ex);
    for (let i = 0; i < N; i++) {
      const [x, y] = Px(P[i], w, h);
      c.fillStyle = vis.has(i) ? rgba('--ink', .55) : rgba('--mut', .35);
      c.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
    for (const i of res) { const [x, y] = Px(P[i], w, h); c.beginPath(); c.arc(x, y, 4.5, 0, 7); c.fillStyle = col('--blue'); c.fill(); }
    for (const i of ex) if (!found.has(i)) { const [x, y] = Px(P[i], w, h); c.beginPath(); c.arc(x, y, 6, 0, 7); c.strokeStyle = col('--red'); c.lineWidth = 2.2; c.stroke(); }
    const e0 = Px(P[0], w, h);
    c.fillStyle = col('--ink'); c.font = '12px Fira Sans, sans-serif'; c.fillText('entrada', e0[0] + 7, e0[1] - 6);
    c.beginPath(); c.arc(e0[0], e0[1], 4, 0, 7); c.fill();
    const [qx, qy] = Px(q, w, h);
    c.beginPath(); c.arc(qx, qy, 7, 0, 7); c.fillStyle = col('--yellow'); c.fill(); c.lineWidth = 2; c.strokeStyle = col('--ink'); c.stroke();
    const rec = res.filter(i => exs.has(i)).length / K;
    $('hnRead').innerHTML = `<div class="${rec < 1 ? 'r' : 'g'}"><b>${esN(rec, 1)}</b>recall@10 de esta consulta</div>` +
      `<div><b>${vis.size} de ${N}</b>distancias calculadas</div>` +
      `<div class="bl"><b>${esN(meanR[0], 2)}</b>recall medio, 150 consultas (${esN(meanR[1], 0)} distancias)</div>`;
  }
  B.range('hnE', 'hnEo', null, () => { avgRecall(); draw(); });
  $('hnM').addEventListener('change', () => { build(); avgRecall(); draw(); });
  let drag = false;
  const move = e => { const b = cv.getBoundingClientRect(); q = [(e.clientX - b.left) / b.width * 2 * XR - XR, YR - (e.clientY - b.top) / b.height * 2 * YR]; draw(); };
  cv.addEventListener('pointerdown', e => { drag = true; cv.setPointerCapture(e.pointerId); move(e); });
  cv.addEventListener('pointermove', e => { if (drag) move(e); });
  cv.addEventListener('pointerup', () => { drag = false; });
  build(); avgRecall();
  watch(cv, draw);
}

// ---------- Benchmark medido de DuckDB ----------
{
  const { $, esN } = B;
  const rows = [['exacta', 83.1, 1], ['HNSW, ef = 10', 2.56, .376], ['HNSW, ef = 64', 2.77, .796], ['HNSW, ef = 200', 3.26, .914]];
  $('hbBars').innerHTML = rows.map(([n, ms, r]) =>
    `<div class="bar ${r < 1 ? '' : 'mut'}"><span>${n}</span><div class="t"><i style="width:${r * 100}%"></i><span style="${r < .5 ? `left:calc(${r * 100}% + 6px);color:var(--ink);text-shadow:none` : ''}">recall ${esN(r, 3)} · ${esN(ms, 1)} ms</span></div></div>`).join('');
}

// ---------- Retos del viernes ----------
{
  const R = [
    ['Un atlas de olas de calor marinas para Costa Rica', '¿Se están alargando las olas de calor marinas al mismo ritmo en el Pacífico y en el Caribe?', 'NOAA OISST, diario, 1982–2025', ['Numba o JAX', 'HoloViews']],
    ['El valor b a lo largo de la Fosa Mesoamericana', '¿Cambia la proporción entre sismos pequeños y grandes a lo largo de la costa pacífica, y cambió con el terremoto de Nicoya de 2012?', 'catálogo sísmico del USGS', ['JAX: grad y vmap']],
    ['Dengue y clima: un modelo epidémico ajustado con gradientes', '¿Predice mejor un modelo cuya transmisión depende de la temperatura y la lluvia que uno que solo conoce la época del año?', 'OpenDengue, Open-Meteo', ['JAX: diferenciación automática']],
    ['Dónde faltan registros de biodiversidad en Costa Rica', '¿Qué partes del país están poco muestreadas, y se explica por la distancia a un camino más que por lo que vive ahí?', 'GBIF', ['Datashader', 'HoloViews']],
    ['¿Cuándo se paga solo un modelo sustituto?', '¿Cuántas simulaciones hay que necesitar para que entrenar una red que las imite salga más barato que correrlas?', 'generados con el solucionador del curso', ['JAX', 'PyTorch', 'medición de tiempos', 'GPU']],
    ['Exactitud contra energía', '¿Cuánta energía cuesta cada punto de exactitud, y cambia la respuesta de un equipo a otro?', 'CIFAR-10', ['Optuna', 'PyTorch', 'GPU']],
    ['Cambio de cobertura en la zona norte con Sentinel-2', '¿Dónde cambió la cobertura vegetal de la zona norte entre 2019 y 2025, y cuánto de ese cambio parece expansión de monocultivos?', 'Sentinel-2 en Planetary Computer', ['Dask', 'Datashader', 'riesgo alto']]
  ];
  B.$('retos').innerHTML = R.map(([t, q, d, tags], i) =>
    `<div class="reto${i === 6 ? ' risk' : ''}"><span class="num">${i + 1}</span><h4>${t}</h4><p class="qq">${q}</p><p class="small">Datos: ${d}</p><div class="tags">${tags.map(x => `<span>${x}</span>`).join('')}</div></div>`).join('');
}

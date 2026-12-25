// India listing forecast, in the browser. Checked against src/production/india.py in tests/test_india.py.
globalThis.INDIA = (() => {
  const M = globalThis.INDIA_MODEL, L = M.line;
  const ym = d => d.getUTCFullYear() * 12 + d.getUTCMonth();
  function heat(m) {
    const av = back => { let n = 0, s = 0; for (let k = m - back; k <= m; k++) { const q = M.months[k]; if (q) { n += q[0]; s += q[1]; } } return n >= 3 ? s / n : null; };
    const h12 = av(12) ?? 0.10; return [av(3) ?? h12, h12];
  }
  function check(d) {
    const e = [], n = { price: 'Issue price', size: 'Issue size', qib: 'QIB subscription', nii: 'NII subscription', retail: 'Retail subscription' };
    for (const k in n) if (!Number.isFinite(d[k])) e.push(n[k] + ' needs a number.');
    if (e.length) return e;
    if (d.price <= 0 || d.price > 1e5) e.push('The issue price should be between ₹1 and ₹100,000.');
    if (d.size <= 0 || d.size > 1e5) e.push('The issue size should be in ₹ crore, above zero.');
    if ([d.qib, d.nii, d.retail].some(v => v < 0 || v > 5000)) e.push('Subscription should be between 0 and 5,000 times.');
    if (d.gmp != null && !(d.gmp / d.price > -1 && d.gmp / d.price < 4)) e.push('The grey-market premium should be in rupees per share, next to the issue price.');
    return e;
  }
  const band = (f, k) => { const h = M.width[k] * (Math.max(f, 0) + M.floor[k]); return { gain: f, low: Math.max(f - h, -1), high: f + h }; };
  function forecast(d, when = new Date()) {
    const h = heat(ym(when)), x = [...h, Math.log(d.size), Math.log1p(d.qib), Math.log1p(d.nii), Math.log1p(d.retail), +(d.qib >= 50)];
    const push = x.map((v, i) => (v - L.mean[i]) * L.slope[i]), f = L.base + push.reduce((a, b) => a + b, 0);
    return { heat: h, push, subscription: band(f, 'subscription'), grey: d.gmp == null ? null : band(d.gmp / d.price, 'grey') };
  }
  return { model: M, heat, check, forecast };
})();
if (globalThis.document) {
  const M = INDIA.model, R = M.record, $ = i => document.getElementById(i), E = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const pc = (v, k = 0) => { const t = (Math.abs(v) * 100).toFixed(k); return (Number(t) === 0 ? '' : v < 0 ? '−' : '+') + t + '%'; }, rs = v => '₹' + v.toLocaleString('en-IN', { maximumFractionDigits: v < 100 ? 2 : 0 });
  const EX = [['Example: heavy demand', 600, 1500, 120, 90, 25, ''], ['Example: the same deal, grey-market price known', 600, 1500, 120, 90, 25, 210], ['Example: middling demand', 300, 800, 18, 9, 4, ''], ['Example: weak demand', 450, 2500, 1.4, 0.6, 0.9, ''], ['My own numbers']];
  $('pick').innerHTML = EX.map((x, i) => `<option value="${i}">${x[0]}</option>`).join('');
  const F = ['px', 'sz', 'qib', 'nii', 'ret', 'gmp'], num = i => $(i).value.trim() === '' ? NaN : Number($(i).value);
  const bucket = (v, cuts) => cuts.findIndex(c => v < c);
  function draw() {
    const g = num('gmp'), d = { price: num('px'), size: num('sz'), qib: num('qib'), nii: num('nii'), retail: num('ret'), gmp: Number.isNaN(g) ? null : g }, bad = INDIA.check(d);
    $('flags').innerHTML = bad.map(t => `<p>${E(t)}</p>`).join('');
    if (bad.length) { $('r-ret').textContent = '–'; $('r-at').textContent = 'Something needs fixing first.'; for (const i of ['r-range', 'r-plain', 'gauge', 'strips', 'steps', 'w-text']) $(i).textContent = ''; return; }
    const r = INDIA.forecast(d), a = r.grey ?? r.subscription, s = r.subscription;
    $('r-at').textContent = r.grey ? 'Expected listing gain, from the grey-market price' : 'Expected listing gain, from subscription';
    $('r-ret').textContent = pc(a.gain); $('r-range').innerHTML = `Nine times in ten, between <b>${pc(a.low)}</b> and <b>${pc(a.high)}</b>.`;
    $('r-plain').textContent = a.gain > .25 ? 'A strong opening looks likely.' : a.gain > .08 ? 'A modest gain looks likely.' : a.gain > .02 ? 'Close to the issue price. It could open either side.' : 'It could well open below the issue price.';
    const gx = v => Math.min(100, Math.max(0, (v + .5) / 1.9 * 100));
    $('gauge').innerHTML = `<i style="left:${gx(a.low)}%;width:${gx(a.high) - gx(a.low)}%"></i><u style="left:${gx(0)}%"></u><b style="left:${gx(a.gain)}%"></b><span style="left:${gx(0)}%">issue price</span>`;
    const q = R.by_qib[bucket(d.qib, [5, 30, 100, Infinity])], w = d.gmp == null ? null : R.by_grey[bucket(d.gmp / d.price, [1e-9, .05, .2, .5, Infinity])];
    const out = [['Likely opening price', rs(d.price * (1 + a.gain))], ['From subscription', pc(s.gain)], ['From the grey market', r.grey ? pc(r.grey.gain) : 'Not given'], ['Similar QIB demand opened below issue', `${q.below} of ${q.n}`], ['Similar premium opened below issue', w ? `${w.below} of ${w.n}` : 'Not given'], ['Recent average listing', pc(r.heat[0])]];
    $('strips').innerHTML = out.map(x => `<div><span>${x[0]}</span><b class="num">${x[1]}</b></div>`).join('');
    const L = M.line, p1 = v => (v < 0 ? '−' : '+') + Math.abs(v * 100).toFixed(1), tm = v => v.toFixed(v < 10 ? 1 : 0) + ' times', back = i => Math.exp(L.mean[i]) - 1;
    const rows = [['Typical listing', 'Average gain, with recent listings counting most', L.base], ['Recent market', `Last three months averaged ${pc(r.heat[0])}, the last year ${pc(r.heat[1])}`, r.push[0] + r.push[1]], ['Issue size', `${rs(d.size)} crore, against a typical ${rs(Math.exp(L.mean[2]))} crore`, r.push[2]],
      ['QIB demand', `${tm(d.qib)}, against a typical ${tm(back(3))}`, r.push[3]], ['QIB over 50 times', d.qib >= 50 ? 'Yes. Demand this strong has its own effect' : 'No', r.push[6]], ['NII demand', `${tm(d.nii)}, against a typical ${tm(back(4))}`, r.push[4]], ['Retail demand', `${tm(d.retail)}, against a typical ${tm(back(5))}`, r.push[5]]];
    $('steps').innerHTML = rows.map(x => `<tr><td>${x[0]}</td><td>${x[1]}</td><td>${p1(x[2])}</td></tr>`).join('') + `<tr class="on"><td>Forecast from subscription</td><td>All of the above added up</td><td>${p1(s.gain)}</td></tr>` + (r.grey ? `<tr class="on"><td>Forecast from the grey market</td><td>${rs(d.gmp)} ÷ ${rs(d.price)}</td><td>${p1(r.grey.gain)}</td></tr>` : '');
    $('w-text').textContent = r.grey ? 'The headline uses the grey-market price, which has been far more accurate. The subscription forecast is worked out below as a cross-check.' : 'Each line adds or takes away points. If you know the grey-market premium the day before listing, enter it: it has been far more accurate.';
  }
  const pick = () => { const e = EX[Number($('pick').value)]; if (e.length === 1) return; F.forEach((i, k) => { $(i).value = e[k + 1]; }); draw(); };
  $('pick').addEventListener('change', pick); F.forEach(i => $(i).addEventListener('input', () => { $('pick').value = String(EX.length - 1); draw(); }));
  const line = (n, q, held) => `<tr><td>${n}</td><td>${q.n}</td><td>${(q.miss * 100).toFixed(1)} points</td><td>${Math.round(q.r2 * 100)}%</td><td>${Math.round(q.held * 100)}%</td></tr>`;
  $('rec').innerHTML = line('Subscription', R.subscription) + line('Grey-market price', R.grey);
  $('rec-text').textContent = `Every main-board listing from ${R.period} in the source, each forecast using only earlier listings. Guessing the last year's average missed by ${(R.market_miss * 100).toFixed(1)} points. With the grey-market price, ${Math.round(R.grey.within10 * 100)}% of forecasts landed within 10 points.`;
  const grp = a => a.map(x => `<tr><td>${x.group}</td><td>${x.n}</td><td>${pc(x.average)}</td><td>${x.below}</td></tr>`).join(''); $('by-qib').innerHTML = grp(R.by_qib); $('by-grey').innerHTML = grp(R.by_grey);
  const day = d => new Date(d + 'T12:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }), f = M.fresh, pt = v => (v * 100).toFixed(1);
  if (f) $('added').innerHTML = `<h3 style="margin-top:32px">Newest listings, added after the model was built</h3><p class="lead">${f.n} listings from ${day(f.first)} to ${day(f.last)}. Subscription missed by ${pt(f.subscription)} points on average${f.grey == null ? '' : `, the grey-market price by ${pt(f.grey)} (${f.grey_n} listings)`}, and guessing the year's average by ${pt(f.average)}.${f.n < 100 ? ' A small sample, so read it as a check and not as proof.' : ''}</p><div class="tall" tabindex="0" aria-label="Newest listings" style="margin-top:14px"><table><thead><tr><th scope="col">Company</th><th scope="col">Subscription forecast</th><th scope="col">Grey market</th><th scope="col">Actual</th></tr></thead><tbody>${[...M.added].reverse().map(x => `<tr><td>${E(x.company)}<br><small>${E(x.date)}</small></td><td>${pc(x.subscription)}</td><td>${x.grey == null ? '–' : pc(x.grey)}</td><td>${pc(x.actual)}</td></tr>`).join('')}</tbody></table></div>`;
  $('lim').innerHTML = [['The grey-market price comes late.', 'These quotes are from the day before listing, after applications have closed. They cannot help you decide whether to apply.'], ['It is unofficial.', 'Nobody regulates grey-market quotes, and they can be pushed around, most easily on small issues.'], ['Subscription alone is much weaker.', `It misses by ${(R.subscription.miss * 100).toFixed(0)} points on average. It ranks listings well but often overshoots on the hottest ones.`], ['It forecasts the opening price only.', 'The share can move a long way in either direction after it opens.'], ['It covers main-board issues, not SME.', 'SME listings have different lot sizes, price limits and far thinner trading.'], ['The next test is locked.', M.test.verdict === 'WAITING' ? `The first ${M.test.needed} main-board listings from 28 December 2026. ${M.test.n} are in, and no score is shown until all are.` : `On the first ${M.test.n} listings from 28 December 2026 the verdict was: ${M.test.verdict.toLowerCase()}.`]].map(t => `<div><h3>${t[0]}</h3><p>${t[1]}</p></div>`).join('');
  const age = Math.floor((Date.now() - Date.parse(M.last)) / 864e5);
  $('build').textContent = `Learned from ${M.listings} listings, the last on ${new Date(M.last + 'T12:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })}${age > 45 ? `, ${age} days ago. Newer listings need adding` : ''}.`;
  pick();
}

// Forecast and listing rules, in the browser. Checked against Python in tests/test_web.py.
globalThis.IPO = (() => {
  const M = globalThis.IPO_MODEL, S = M.state;
  const pos = (p, lo, hi) => p > hi + 1e-9 ? 'above' : p < lo - 1e-9 ? 'below' : 'within';

  const spread = f => Math.max(f, 0) + M.range.floor;

  function forecast(rev, where, market) {
    const c = S.curve, l = S.line;
    let s = 0;
    for (let i = 0; i < c.x.length; i++) { const r = Math.sqrt(5) * Math.abs(c.x[i] - rev) / c.ls;
      s += c.c * (1 + r + r * r / 3) * Math.exp(-r) * c.alpha[i]; }
    const f = { market, history: market * S.multipliers[where],
      line: l.intercept + l.slope * Math.min(Math.max(rev, l.lo), l.hi), curve: s * c.std + c.mean };
    return { ...f, forecast: (f.market + f.history + f.line + f.curve) / 4 };
  }

  // d: { price, lo, hi, shares (number), market (fraction) }
  function check(d) {
    const e = [], n = { price: 'Price the book supports', lo: 'Range low', hi: 'Range high', shares: 'Shares offered', market: 'Market average pop' };
    for (const k in n) if (!Number.isFinite(d[k])) e.push(n[k] + ' needs a number.');
    if (e.length) return e;
    if (d.lo <= 0 || d.lo > d.hi) e.push('The range low must be above zero and no higher than the range high.');
    if (d.price < 5 || d.price > 1000) e.push('The model covers offer prices from $5 to $1,000.');
    if (d.shares <= 0 || d.shares > 5e9) e.push('Shares offered looks like a typo.');
    else if (d.price * d.shares < 1e8) e.push('Too small: the model covers deals raising $100M or more.');
    if (d.market < -0.2 || d.market > 1) e.push('Market average pop should be between -20% and 100%.');
    if (!e.length && Math.abs(d.price / ((d.lo + d.hi) / 2) - 1) > 0.75) e.push('The price is more than 75% from the middle of the range. Check the range.');
    return e;
  }

  function price(d) {
    const rev = d.price / ((d.lo + d.hi) / 2) - 1, where = pos(d.price, d.lo, d.hi), f = forecast(rev, where, d.market);
    const wide = spread(f.forecast), half = M.range.k * wide;      // the range grows with the forecast
    const close = d.price * (1 + f.forecast), lo = Math.max(d.price * (1 + f.forecast - half), 0), hi = d.price * (1 + f.forecast + half);
    const at = p => ({ price: p, ret: close / p - 1, lo: lo / p - 1, hi: hi / p - 1, raise: p * d.shares, left: (close - p) * d.shares,
      breaks: M.errors.filter(e => close + d.price * wide * e < p).length / M.errors.length });
    const near = [...M.deals].sort((a, b) => Math.abs(a.rev - rev) - Math.abs(b.rev - rev)).slice(0, 6);
    return { ...f, rev, where, close, lo, hi, half, wide, at, near, outside: rev < S.line.lo || rev > S.line.hi };
  }

  // Second opinion: four linear experts, and a gate that decides how much each counts. Same sums as src/production/network.py
  function second(d, vc) {
    const N = M.network, h = N.heat, mid = (d.lo + d.hi) / 2, cl = (v, a, b) => v == null ? null : Math.min(Math.max(v, a), b);
    const v = { rev: cl(d.price / mid - 1, -.4, .4), above: +(d.price > d.hi + 1e-9), below: +(d.price < d.lo - 1e-9), up: cl(d.price / d.hi - 1, 0, .4), dn: cl(1 - d.price / d.lo, 0, .4),
      width: cl((d.hi - d.lo) / mid, 0, .3), size: Math.log(d.price * d.shares), price: Math.log(d.price), vc, m30: cl(h.m30, -.1, .8), m90: cl(h.m90, -.1, .8), m365: cl(h.m365, -.1, .8), h90: h.h90 };
    const z = N.inputs.map((k, i) => Math.min(Math.max(((v[k] ?? N.fill[k]) - N.mean[i]) / N.sd[i], -4), 4)).concat(1), dot = (W, j) => W.reduce((a, r, i) => a + r[j] * z[i], 0);
    const f = N.nets.reduce((a, [E, G]) => { const g = E[0].map((_, j) => dot(G, j)), m = Math.max(...g), w = g.map(x => Math.exp(x - m)), t = w.reduce((p, q) => p + q, 0);
      return a + w.reduce((p, q, j) => p + q / t * dot(E, j), 0); }, 0) / N.nets.length;
    const half = N.range.k * (Math.max(f, 0) + N.range.floor);
    return { forecast: f, low: Math.max(f - half, -1), high: f + half };
  }

  // c: { home, cap, raise, revenue, profit3, profit1 (US$ millions), profitable (each of 3 years), dual, biotech, innovative }
  function venues(c) {
    const fx = M.venues.fx, hk = v => v * fx.HKD, cr = v => v * fx.INR / 10, gbp = v => v * fx.GBP, india = c.home === 'india';
    const float = c.raise / c.cap, out = {};
    const abroad = 'An Indian company cannot list its shares here directly. It would need a holding company outside India, with tax and exchange-control advice.';
    const ny = [];
    if (c.profitable && c.profit3 >= 10 && c.profit1 >= 2) ny.push('earnings test');
    if (c.cap >= 200) ny.push('$200M market value test');
    out.nyse = { ok: ny.length > 0 && c.raise >= 40, why: ny.length ? 'Meets the ' + ny.join(' and the ') + '.' : 'Needs $10M of pre-tax profit over three profitable years, or a $200M market value.',
      also: c.raise < 40 ? 'Needs $40M of shares in public hands.' : 'Founder shares with extra votes are allowed.' };
    const nq = [];
    if (c.profitable && c.profit3 >= 11 && c.profit1 >= 2.2) nq.push('earnings test');
    if (c.cap >= 850 && c.revenue >= 90) nq.push('market value and revenue test');
    out.nasdaq = { ok: nq.length > 0 && c.raise >= 45, check: !nq.length && c.cap >= 160 && c.raise >= 45,
      why: nq.length ? 'Meets the ' + nq.join(' and the ') + '.' : c.cap >= 160 ? 'Could still qualify with $80M of assets and $55M of equity. Check the balance sheet.'
        : 'Below the Global Select tests. The lower Nasdaq tiers have easier ones.',
      also: c.raise < 45 ? 'Needs $45M of freely tradable shares.' : 'Founder shares with extra votes are allowed.' };
    out.lse = { ok: gbp(c.cap) >= 30 && float >= 0.1, why: gbp(c.cap) < 30 ? 'Needs a market value of at least £30M.' : float < 0.1 ? 'Needs 10% of the shares in public hands; this deal sells ' + Math.round(float * 100) + '%.'
        : 'Clears £30M of market value and 10% in public hands. No profit or track-record test.', also: 'Founder shares with extra votes are allowed.' };
    const h = [], cap = hk(c.cap), rev = hk(c.revenue);
    if (c.profitable && hk(c.profit1) >= 35 && hk(c.profit3 - c.profit1) >= 45 && cap >= 500) h.push('profit test');
    if (rev >= 500 && cap >= 4000) h.push('market value and revenue test');
    if (c.biotech && cap >= 1500) h.push('biotech route (with a core product past concept stage)');
    const wvr = cap >= 20000 || (cap >= 6000 && rev >= 600);
    out.hkex = { ok: h.length > 0 && !(c.dual && !wvr), check: h.length > 0 && c.dual && wvr, why: h.length ? 'Meets the ' + h.join(' and the ') + '.' : 'Needs HK$80M of profit over three years, or HK$500M of revenue with a HK$4B market value.',
      also: c.dual ? (wvr ? 'Extra founder votes are open to innovative companies of this size.' : 'Too small for extra founder votes: needs HK$20B, or HK$6B with HK$600M of revenue.') : 'Public float of 10% to 25%, depending on size.' };
    const m = cr(c.cap), mpo = m <= 1600 ? 0.25 : m <= 4000 ? 400 / m : m <= 50000 ? 0.10 : m <= 100000 ? Math.max(0.08, 1000 / m) : m <= 500000 ? Math.max(0.0275, 6250 / m) : Math.max(0.025, 15000 / m);
    const route = c.profitable && cr(c.profit3) / 3 >= 15;
    out.india = india ? { ok: float >= mpo - 1e-9, why: (route ? 'Profit route: averages ₹15 crore a year or more.' : 'No three-year profit record, so 75% of the offer must go to institutions.')
        + ' Must sell at least ' + (mpo * 100).toFixed(mpo < 0.1 ? 1 : 0) + '% to the public' + (float < mpo ? '; this deal sells ' + (float * 100).toFixed(1) + '%.' : '.'),
      also: 'The top of the price band can be at most 120% of the bottom, so a hot deal cannot reprice as freely as in the US.' }
      : { ok: false, shut: true, why: 'The mainboard is for companies incorporated in India.', also: '' };
    out.gift = india ? { ok: false, check: true, why: 'The one place an Indian company can list its shares directly on an international exchange.', also: 'New and thinly used. Indian residents cannot buy there. Treat as a second step.' }
      : { ok: false, shut: true, why: 'The direct-listing scheme is for Indian companies.', also: '' };
    // Amsterdam, Singapore, Tokyo, Sydney, Riyadh
    const pct = x => Math.round(x * 100) + '%', eur = c.cap * fx.EUR, sg = c.cap * fx.SGD, yen = v => v * fx.JPY / 1000, au = v => v * fx.AUD, sar = c.cap * fx.SAR;
    out.euronext = { ok: eur >= 1 && float >= 0.25, check: float >= 0.1, why: float >= 0.25 ? 'Clears the traditional 25% public float. No profit test.'
      : float >= 0.1 ? 'Sells ' + pct(float) + '. The EU minimum fell from 25% to 10% in June 2026, but each country has to adopt it.' : 'Needs at least 10% of the shares in public hands; this deal sells ' + pct(float) + '.',
      also: 'Whether founders can keep extra votes depends on the country where the company is registered.' };
    const s = [], need = sg < 300 ? .25 : sg < 400 ? .20 : sg < 1000 ? .15 : .12;
    if (c.profitable && c.profit1 * fx.SGD >= 10) s.push('profit test');
    if (c.profitable && sg >= 150) s.push('S$150M market value test');
    if (c.revenue > 0 && sg >= 300) s.push('S$300M market value test');
    out.sgx = { ok: s.length > 0 && float >= need, check: !s.length && c.biotech && sg >= 300 && float >= need, why: !s.length ? (c.biotech && sg >= 300 ? 'Could use the life science route: a product past concept stage and institutional money raised six months earlier.' : 'Needs S$10M of profit last year, or a S$300M market value with some revenue.')
      : float < need ? 'Must put ' + pct(need) + ' of the shares in public hands at this size; this deal sells ' + pct(float) + '.' : 'Meets the ' + s.join(' and the ') + '.',
      also: c.dual ? 'Extra founder votes are allowed, up to 10 per share, with safeguards.' : 'The profit test fell from S$30M to S$10M in October 2025.' };
    const j = [], jcap = yen(c.cap);
    if (yen(c.profit1) >= 2.5 && c.profitable) j.push('profit test');
    if (yen(c.revenue) >= 10 && jcap >= 100) j.push('sales and market value test');
    const jok = jcap >= 25 && yen(c.raise) >= 10 && float >= .35;
    out.tse = { ok: j.length > 0 && jok, why: !j.length ? 'Needs ¥2.5B of profit over two years, or ¥10B of sales with a ¥100B market value.' : float < .35 ? 'Meets the ' + j.join(' and the ') + ', but 35% of the shares must be freely tradable; this deal sells ' + pct(float) + '.'
      : jok ? 'Meets the ' + j.join(' and the ') + '.' : 'Needs a ¥25B market value with ¥10B freely tradable.', also: 'Also needs ¥5B of net assets and 800 shareholders.' };
    const a = [];
    if (au(c.profit3) >= 1 && au(c.profit1) >= .5 && c.profitable) a.push('profit test');
    if (au(c.cap) >= 15) a.push('A$15M market value test');
    out.asx = { ok: a.length > 0 && float >= .2 && !c.dual, check: a.length > 0 && float >= .2 && c.dual, why: !a.length ? 'Needs a A$15M market value or A$1M of profit over three years.' : float < .2 ? 'Meets the ' + a.join(' and the ') + ', but 20% must be in free float; this deal sells ' + pct(float) + '.' : 'Meets the ' + a.join(' and the ') + '.',
      also: c.dual ? 'ASX normally expects one vote per ordinary share, so extra founder votes are a problem.' : 'Low entry bar, and used to companies without profits. Needs 300 holders.' };
    out.saudi = c.home === 'saudi' ? { ok: sar >= 300 && float >= .3, why: sar < 300 ? 'Needs a market value of SAR 300M.' : float < .3 ? 'Must offer 30% to the public; this deal sells ' + pct(float) + '.' : 'Clears SAR 300M of market value and 30% offered to the public.', also: 'Open to all foreign investors since February 2026. Needs 200 public holders.' }
      : { ok: false, check: sar >= 300, why: sar >= 300 ? 'Foreign companies can come only as a cross or dual listing, next to a main listing elsewhere.' : 'Needs a market value of SAR 300M.', also: 'Think of it as a second step for a company with real Gulf business.' };
    if (india) for (const k of ['nyse', 'nasdaq', 'lse', 'hkex', 'euronext', 'sgx', 'tse', 'asx', 'saudi']) out[k] = { ...out[k], ok: false, check: out[k].ok || out[k].check, also: abroad };
    const list = a => a.length < 3 ? a.join(' and the ') : a.slice(0, -1).join(', the ') + ' and the ' + a[a.length - 1];
    if (s.length > 2 && out.sgx.ok) out.sgx.why = 'Meets the ' + list(s) + '.';
    return M.venues.list.map(v => ({ ...v, ...out[v.id], left: v.pop == null ? null : v.pop / 100 * c.raise }))
      .map(v => ({ ...v, state: v.ok ? 'yes' : v.check ? 'check' : 'no' }));
  }
  const HOME = { us: ['nasdaq', 'nyse'], india: ['india'], uk: ['lse'], hk: ['hkex'], eu: ['euronext'], sg: ['sgx'], jp: ['tse'], au: ['asx'], saudi: ['saudi'] };
  // Which venue to lead with. A stated rule of thumb: where the closest listed peers trade, if the
  // company qualifies there; the home market next; then the cheapest venue it clears.
  function pitch(c) {
    const v = venues(c), by = Object.fromEntries(v.map(x => [x.id, x])), open = k => (HOME[k] || []).map(i => by[i]).find(x => x.state === 'yes') || (HOME[k] || []).map(i => by[i]).find(x => x.state === 'check');
    const peer = open(c.peers), home = open(c.home), rest = v.filter(x => x.state === 'yes' && x.left != null).sort((a, b) => a.left - b.left);
    const lead = peer?.state === 'yes' ? peer : home?.state === 'yes' ? home : peer || home || rest[0] || null;
    const back = [home, peer, ...rest].find(x => x && lead && x.id !== lead.id && x.country !== lead.country && x.state !== 'no') || null;
    return { lead, back, venues: v, reason: !lead ? 'none' : lead === peer ? (lead === home ? 'both' : 'peers') : lead === home ? 'home' : 'cost' };
  }

  // IPO, direct listing or SPAC for a US listing. a = result of price(d).at(p); d.shares in units.
  function routes(d, a, cap) {
    const R = M.venues.routes, small = a.raise <= R.ipo.small_limit * 1e6, fee = a.raise * (small ? R.ipo.spread_small : R.ipo.spread_large) / 100;
    const direct = a.raise >= R.direct.min_auction * 1e6;
    return { fee, feePct: small ? R.ipo.spread_small : R.ipo.spread_large, ipoCost: fee + Math.max(a.left, 0), ipoShare: (fee + Math.max(a.left, 0)) / a.raise, direct,
      spacKept: 1 - R.spac.redemption / 100 };
  }
  // The same deal, brought to market in another year.
  const inYear = (d, y) => { const rev = d.price / ((d.lo + d.hi) / 2) - 1; return forecast(rev, pos(d.price, d.lo, d.hi), M.levels[y]).forecast; };
  // The curve, opened up: how much each past deal pulls on this forecast.
  function pull(rev) {
    const c = S.curve; return c.x.map((x, i) => { const r = Math.sqrt(5) * Math.abs(x - rev) / c.ls; return { deal: M.deals[i], like: (1 + r + r * r / 3) * Math.exp(-r) }; }).sort((a, b) => b.like - a.like);
  }
  return { model: M, second, spread, pitch, routes, inYear, pull, forecast, check, price, venues, pos };
})();

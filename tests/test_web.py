"""All-years and self-updating forecasts, and the page that runs them."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.production import allyears as A
from src.production import online as O

ROOT = Path(__file__).resolve().parents[1]
JS = """
const fs=require('fs'),vm=require('vm');
for(const f of ['web/model.js','web/engine.js'])vm.runInThisContext(fs.readFileSync(f,'utf8'));
const q=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(q.deals?q.deals.map(d=>{const e=IPO.check(d);return e.length?{refused:e}:(({at,near,...r})=>({...r,ladder:at(d.price*0.95)}))(IPO.price(d))}):q.pitch?q.pitch.map(c=>{const p=IPO.pitch(c);return [p.lead&&p.lead.id,p.back&&p.back.id,p.reason]}):q.route?q.route.map(d=>{const r=IPO.price(d);return {...IPO.routes(d,r.at(d.price)),y99:IPO.inYear(d,1999),y01:IPO.inYear(d,2001)}}):q.firms.map(c=>Object.fromEntries(IPO.venues(c).map(v=>[v.id,v.state])))));
"""


def run_js(q):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    p = subprocess.run(["node", "-e", JS], cwd=ROOT, input=json.dumps(q), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_history_tables_match_published_totals():
    a = pd.read_csv(A.HIST / "ipo_year_averages.csv")
    assert a["n"].sum() == 9434
    assert (a["n"] * a["mean_return_pct"]).sum() / 9434 == pytest.approx(19.0, abs=0.05)
    assert A.history_check()["above_beats_within_beats_below"]


def test_market_level_uses_only_earlier_years():
    a = pd.read_csv(A.HIST / "ipo_year_averages.csv")
    b = a.copy()
    b.loc[b["year"] >= 2020, "mean_return_pct"] = 999
    assert A.market_level(2020, a) == A.market_level(2020, b)


def test_v2_spec_is_tamper_evident_and_fresh_score_reproduces(tmp_path, monkeypatch):
    r = A.score_fresh(O.FRESH.parent / "ipos_2026_jun_nov.csv")
    saved = json.loads((ROOT / "reports" / "production" / "fresh_test_v2.json").read_text())
    if r["n"] == saved["n"]:
        assert r["r2"] == pytest.approx(saved["r2"], abs=1e-9) and saved["verdict"] == "PASS"
    s = json.loads(A.SPEC.read_text())
    s["line"]["slope"] += 0.01
    (tmp_path / "s.json").write_text(json.dumps(s))
    monkeypatch.setattr(A, "SPEC", tmp_path / "s.json")
    with pytest.raises(RuntimeError, match="edited"):
        A.load_spec()


def test_backtest_cannot_see_the_future(monkeypatch):
    """Changing a later deal must not move any earlier forecast."""
    base = O.backtest()["forecasts"]
    d = O.all_deals()
    d.loc[d.index[-1], ["ret", "rev"]] = [5.0, 0.9]
    monkeypatch.setattr(O, "all_deals", lambda: d)
    for a, b in zip(base[:-1], O.backtest()["forecasts"][:-1]):
        assert (a["equal"], a["learned"]) == (b["equal"], b["learned"])


def test_weights_move_toward_the_forecaster_that_was_right():
    w = O.update(np.full(4, 0.25), np.array([0.0, 0.5, 0.1, 0.9]), actual=0.5)
    assert w.argmax() == 1 and w.sum() == pytest.approx(1) and w.min() > 0


def test_add_deal_updates_and_refuses_bad_rows(tmp_path):
    p = tmp_path / "f.csv"
    shutil.copy(O.FRESH, p)
    row = O.add_deal("ZZZZ", "Test Co", "2026-12-01", 22.0, 18.0, 20.0, 30.0, path=p)
    assert row["position"] == "above" and len(pd.read_csv(p)) == len(pd.read_csv(O.FRESH)) + 1
    for bad in (("ZZZZ", 22.0, 18.0, 20.0, 30.0), ("YYYY", 22.0, 21.0, 20.0, 30.0), ("YYYY", 22.0, 18.0, 20.0, float("nan"))):
        with pytest.raises(ValueError):
            O.add_deal(bad[0], "x", "2026-12-01", *bad[1:], path=p)


def test_page_matches_python():
    rng, st = np.random.default_rng(3), O.current_state()
    deals = [{"lo": lo, "hi": lo * w, "price": lo * z, "shares": 4e7, "market": mk} for lo, w, z, mk in zip(
        rng.uniform(8, 60, 200), rng.uniform(1, 1.3, 200), rng.uniform(0.5, 1.7, 200), rng.uniform(0, 0.6, 200))]
    n = 0
    for d, j in zip(deals, run_js({"deals": deals})):
        if "refused" in j:
            continue
        n += 1
        rev = d["price"] / ((d["lo"] + d["hi"]) / 2) - 1
        f = O.forecast(st, rev, A.position(d["price"], d["lo"], d["hi"]), d["market"])
        for k in ("market", "history", "line", "curve", "forecast"):
            assert j[k] == pytest.approx(f[k], abs=1e-4)      # refitted here; optimisers differ a little between machines
        assert j["ladder"]["ret"] == pytest.approx((1 + j["forecast"]) / 0.95 - 1, abs=1e-9)
    assert n > 120


def test_page_refuses_junk():
    ok = {"price": 22, "lo": 18, "hi": 20, "shares": 2e7, "market": 0.2}
    bad = [{**ok, "price": None}, {**ok, "lo": 30}, {**ok, "shares": 1e6}, {**ok, "price": 2}, {**ok, "market": 9}, {**ok, "price": 90}]
    out = run_js({"deals": [ok, *bad]})
    assert "refused" not in out[0] and all("refused" in o for o in out[1:])


def test_venue_rules():
    base = dict(home="us", cap=1000, raise_=150, revenue=200, profit3=60, profit1=25, profitable=True, dual=False, biotech=False)
    mk = lambda **k: {("raise" if a == "raise_" else a): b for a, b in {**base, **k}.items()}  # noqa: E731
    us, ind, tiny, bio, dual, small = run_js({"firms": [
        mk(), mk(home="india"), mk(cap=100, raise_=20, revenue=10, profit3=0, profit1=0, profitable=False),
        mk(cap=400, revenue=0, profit3=-90, profit1=-40, profitable=False, biotech=True),
        mk(dual=True, cap=600, revenue=70), mk(home="india", cap=1000, raise_=50)]})
    assert us["nyse"] == us["nasdaq"] == us["lse"] == us["hkex"] == "yes" and us["india"] == "no"
    assert ind["india"] == "yes" and ind["nyse"] == "check" and ind["gift"] == "check"
    assert tiny["nyse"] == tiny["nasdaq"] == tiny["hkex"] == "no" and tiny["lse"] == "yes"
    assert bio["hkex"] == "yes" and bio["nyse"] == "yes" and bio["nasdaq"] == "check"
    assert dual["hkex"] == "no"
    assert small["india"] == "no"          # 5% offered; the rule asks for 10% at this size


def test_new_venues_and_pitch():
    base = {"home": "us", "peers": "us", "cap": 1000, "raise": 360, "revenue": 200, "profit3": 60, "profit1": 25, "profitable": True, "dual": False, "biotech": False}
    big, thin, dual, saudi = run_js({"firms": [base, {**base, "raise": 110}, {**base, "dual": True}, {**base, "home": "saudi"}]})
    assert all(big[k] == "yes" for k in ("euronext", "sgx", "tse", "asx")) and big["saudi"] == "check"
    assert thin["tse"] == thin["asx"] == thin["sgx"] == "no" and thin["euronext"] == "check"
    assert dual["asx"] == "check" and saudi["saudi"] == "yes"
    p = run_js({"pitch": [base, {**base, "home": "uk"}, {**base, "home": "india"}, {**base, "home": "jp", "peers": "none"},
                          {**base, "cap": 20, "raise": 1, "revenue": 0, "profit1": -5, "profit3": -20, "profitable": False}]})
    assert p[0][0] in ("nyse", "nasdaq") and p[0][2] == "both"
    assert p[1][0] in ("nyse", "nasdaq") and p[1][1] == "lse" and p[1][2] == "peers"
    assert p[2][0] == "india" and p[2][2] == "home" and p[3][0] == "tse"
    assert p[4][0] is None


def test_routes_and_other_years():
    small, big = run_js({"route": [{"price": 20, "lo": 18, "hi": 20, "shares": 6e6, "market": 0.2}, {"price": 22, "lo": 18, "hi": 20, "shares": 15e6, "market": 0.2}]})
    assert small["fee"] == pytest.approx(0.07 * 120e6) and big["fee"] == pytest.approx(0.05 * 330e6)
    assert big["ipoCost"] > big["fee"] and small["direct"] and big["y01"] > big["y99"]


def test_v3_answers_the_same_nine_questions():
    v1 = json.loads((ROOT / "reports" / "production" / "stress_test.json").read_text())["tests"]
    v3 = json.loads((ROOT / "reports" / "production" / "stress_test_v3.json").read_text())["tests"]
    assert [t["name"] for t in v1] == [t["name"] for t in v3]


def test_gap_test_was_frozen_and_reproduces():
    from src.production import gap_test as G
    saved = json.loads((ROOT / "reports" / "production" / "gap_test_v3.json").read_text())
    r = G.run()
    assert r["verdict"] == saved["verdict"] == "PASS" and r["n"] == 67
    assert r["r2"] == pytest.approx(saved["r2"], abs=1e-9)
    d = pd.read_csv(G.GAP)
    assert d["date"].min() > "2025-08-14" and d["date"].max() < "2026-06-03" and d["ticker"].is_unique
    assert ((d["close"] / d["price"] - 1) - d["recap_return"]).abs().max() < 0.011      # the two sources agree
    assert not set(d["ticker"]) & set(pd.read_csv(O.FRESH)["ticker"])


def test_range_grows_with_the_forecast_and_holds_on_hot_deals():
    r = O.range_check(O.backtest()["forecasts"])
    for g in r["new"]["groups"].values():
        assert g["held"] / g["n"] >= 0.80
    assert r["old"]["groups"]["over 30%"]["held"] < r["new"]["groups"]["over 30%"]["held"]
    cold, hot = run_js({"deals": [{"price": p, "lo": 18, "hi": 20, "shares": 4e7, "market": 0.2} for p in (17, 22)]})
    assert hot["half"] > 1.5 * cold["half"]


def test_forward_test_is_locked_and_hides_early_results(tmp_path, monkeypatch):
    from src.production import forward_test as F
    s = F.load_frozen()
    assert s["written_at_utc"][:10] < s["first_day"] and s["state"]["last_deal"] < s["first_day"]
    row = "T{0},x,2027-01-{1:02d},20,{2},{3},{4},x\n"
    head = "ticker,company,date,price,vs_midpoint,position,close,position_source_words\n"
    body = [row.format(i, 1 + i % 28, *((0.2, "above", 27 + i % 5) if i % 2 else (-0.2, "below", 19 + i % 3))) for i in range(41)]
    p = tmp_path / "d.csv"
    p.write_text(head + "".join(body[:39]))
    assert F.run(p) == {"verdict": "WAITING", "n": 39, "needed": 40, "first_day": s["first_day"]}
    p.write_text(head + "".join(body))
    r = F.run(p)
    assert r["n"] == 40 and r["verdict"] in ("PASS", "FAIL")
    s["deals_needed"] = 5
    (tmp_path / "s.json").write_text(json.dumps(s))
    monkeypatch.setattr(F, "FROZEN", tmp_path / "s.json")
    with pytest.raises(RuntimeError, match="edited"):
        F.load_frozen()


def _bank_file(path, seed, strength, n=120):
    from src.production import bank_pilot as B
    g = np.random.default_rng(seed)
    rev, signal = g.normal(0.03, 0.12, n).clip(-0.3, 0.4), g.normal(0, 1, n)
    d = pd.DataFrame({"ticker": [f"S{i}" for i in range(n)], "date": pd.date_range("2027-01-04", periods=n, freq="2D").strftime("%Y-%m-%d"),
                      "lo": 18.0, "hi": 20.0, "price": 19 * (1 + rev), "close": 1.0, "demand": signal})
    p = B.public_forecasts(d)
    d["close"] = d["price"] * (1 + (p + O.spread(p) * (strength * signal + g.normal(0, 0.4, n))).clip(-0.9))
    d.to_csv(path, index=False)


def test_bank_pilot_finds_a_real_signal_and_ignores_noise(tmp_path):
    from src.production import bank_pilot as B
    p = tmp_path / "b.csv"
    _bank_file(p, 1, 0.5)
    assert B.run(p)["verdict"] == "THE BOOK HELPS"
    _bank_file(p, 1, 0.0)
    assert B.run(p)["verdict"] == "NOT PROVEN"
    assert B.run(ROOT / "examples" / "bank_pilot_template.csv")["verdict"] == "TOO FEW DEALS"


def test_bank_pilot_cannot_see_the_future_and_refuses_bad_files(tmp_path):
    from src.production import bank_pilot as B
    p = tmp_path / "b.csv"
    _bank_file(p, 2, 0.5, n=75)
    d = pd.read_csv(p)
    a = B.walk(d, ["demand"])[2]
    d.loc[60:, "close"] = 900.0
    b = B.walk(d, ["demand"])[2]
    assert np.array_equal(a[:61], b[:61], equal_nan=True) and not np.allclose(a[61:], b[61:])
    for bad in (d.drop(columns="demand"), d.drop(columns="hi"), d.assign(demand="n/a"), d.assign(ticker="A")):
        bad.to_csv(p, index=False)
        with pytest.raises(ValueError):
            B.read(p)

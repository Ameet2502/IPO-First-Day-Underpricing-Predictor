"""The India model, the US network, their pages and their locked tests."""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.production import india as I
from src.production import network as N
from src.production import second_test as S
from src.production.online import all_deals

ROOT = Path(__file__).resolve().parents[1]
ROW = dict(company="Test Co", date="2027-01-20", issue_price=100.0, listing_price=130.0, size_cr=900.0, qib=70.0, nii=30.0, retail=9.0, gmp=25.0)


def js(files, expr, q):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    code = f"const fs=require('fs'),vm=require('vm');for(const f of {json.dumps(files)})vm.runInThisContext(fs.readFileSync(f,'utf8'));const q=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(q.map({expr})))"
    p = subprocess.run(["node", "-e", code], cwd=ROOT, input=json.dumps(q), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_india_page_matches_python():
    rng, s, day = np.random.default_rng(4), I.state()[0], date.today().isoformat()
    q = [dict(price=float(p), size=float(z), qib=float(a), nii=float(b), retail=float(c), gmp=None if i % 3 else float(p * g)) for i, (p, z, a, b, c, g) in enumerate(zip(
        rng.uniform(50, 2000, 60), rng.uniform(50, 9000, 60), rng.exponential(60, 60), rng.exponential(40, 60), rng.exponential(12, 60), rng.uniform(-.1, .9, 60)))]
    for d, j in zip(q, js(["web/india-model.js", "web/india.js"], f"d=>INDIA.forecast(d,new Date('{day}T00:00:00Z'))", q)):
        f = I.forecast(s, day, d["price"], d["size"], d["qib"], d["nii"], d["retail"], d["gmp"])
        for k in f:
            for a in ("gain", "low", "high"):
                assert j[k][a] == pytest.approx(f[k][a], abs=1e-6)
        assert (j["grey"] is None) == (d["gmp"] is None)


def test_india_demand_moves_the_forecast_the_right_way():
    s = I.state()[0]
    f = [I.forecast(s, "2026-12-25", 500, 1000, q, q, q / 4)["subscription"]["gain"] for q in (1, 5, 20, 49, 60, 150)]
    assert all(b > a for a, b in zip(f, f[1:]))


def test_india_learns_after_a_listing_but_not_before(tmp_path, monkeypatch):
    p = tmp_path / "l.csv"
    shutil.copy(I.NEW, p)
    monkeypatch.setattr(I, "NEW", p)
    base, before = I.state()
    monkeypatch.setattr(I, "Date", type("D", (date,), {"today": classmethod(lambda c: date(2027, 3, 1))}))
    I.add_listing(**ROW, path=p)
    one, rows = I.state()
    I.add_listing(**{**ROW, "company": "Same Day", "size_cr": 950.0, "listing_price": 380.0}, path=p)
    _, both = I.state()
    assert len(before) == base["listings"] - json.loads(I.BASE.read_text())["listings"]
    assert one["listings"] == base["listings"] + 1 and one["moments"]["n"] != base["moments"]["n"]
    a, b = (next(r for r in x if r["company"] == "Test Co")["subscription"] for x in (rows, both))
    assert a == b                                            # a listing on the same day changes nothing
    for bad in ({"company": "test co"}, {"company": "B", "listing_price": 0}, {"company": "B", "qib": 9e9}, {"company": "B", "listing_price": 900}, {"company": "B", "date": "2099-01-01"}, {"company": "B", "date": "2020-01-01"}, {"company": "B", "gmp": 900}):
        with pytest.raises(ValueError):
            I.add_listing(**{**ROW, **bad}, path=p)


def test_running_sums_equal_a_direct_fit():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(50, len(I.NAMES))), rng.normal(size=50)
    k = len(I.NAMES)
    m = {"day": "2025-01-01", "n": 0.0, "sx": [0.0] * k, "sy": 0.0, "xx": [[0.0] * k] * k, "xy": [0.0] * k}
    days = pd.date_range("2025-01-01", periods=50, freq="9D").strftime("%Y-%m-%d")
    for x, v, d in zip(X, y, days):
        m = I.learn(m, x, float(v), d)
    w = 0.5 ** ((pd.to_datetime(days[-1]) - pd.to_datetime(days)).days.to_numpy() / 365 / I.HALF_LIFE)
    mx, y1 = np.average(X, 0, w), np.minimum(y, I.CAP)
    sd = np.sqrt(np.average((X - mx) ** 2, 0, w))
    Z = (X - mx) / sd
    b = np.linalg.solve(Z.T @ (Z * w[:, None]) + I.PENALTY * np.eye(k), Z.T @ (w * (y1 - np.average(y1, weights=w))))
    assert np.allclose(I.solve(m)["slope"], b / sd)


def test_network_page_matches_python_and_rises_with_demand():
    w, h = N.load(), N.heat(all_deals(), date.today().isoformat())
    rng = np.random.default_rng(8)
    q = [dict(lo=float(a), hi=float(a * b), price=float(a * c), shares=2e7, vc=[None, 0, 1][i % 3]) for i, (a, b, c) in enumerate(zip(rng.uniform(8, 60, 60), rng.uniform(1, 1.3, 60), rng.uniform(.6, 1.6, 60)))]
    page = js(["web/model.js", "web/engine.js"], "d=>({...IPO.second(d,d.vc),heat:IPO.model.network.heat})", q)
    for d, j in zip(q, page):
        f = N.predict(w, N.inputs(d["price"], d["lo"], d["hi"], d["shares"], d["vc"], j["heat"], w["fill"]))
        assert all(j[k] == pytest.approx(f[k], abs=1e-6) for k in f)
    up = [N.predict(w, N.inputs(p, 18, 20, 15e6, None, h, w["fill"]))["forecast"] for p in (16, 18, 19, 20, 21, 22, 24)]
    assert all(b > a for a, b in zip(up, up[1:]))


def test_market_heat_uses_only_earlier_days():
    d = all_deals()
    a = N.heat(d, "2026-06-10")
    d.loc[d["date"] >= "2026-06-10", "ret"] = 9.0
    assert N.heat(d, "2026-06-10") == a


def test_second_tests_are_locked_and_wait(tmp_path, monkeypatch):
    s = S.load_lock()
    assert s["written_at_utc"][:10] < s["first_day"]
    head, row = "ticker,company,date,price,vs_midpoint,position,close,position_source_words,lo,hi,shares,vc\n", "T{0},x,2027-01-{1:02d},{2},{3},{4},{5},x,18,20,15000000,{6}\n"
    body = "".join(row.format(i, 1 + i % 28, *((22, .158, "above", 30 + i % 5) if i % 2 else (16, -.158, "below", 15 + i % 3)), ["", 1, 0][i % 3]) for i in range(41))
    p = tmp_path / "d.csv"
    p.write_text(head + "".join(body.splitlines(True)[:39]))
    assert S.run_us(p) == {"verdict": "WAITING", "n": 39, "needed": 40}
    p.write_text(head + body)
    r = S.run_us(p)
    assert r["n"] == 40 and r["verdict"] in ("USE THE NETWORK", "KEEP 3.2")
    rng = np.random.default_rng(0)
    l = tmp_path / "l.csv"
    qib = rng.exponential(50, 40)
    pd.DataFrame({"company": [f"C{i}" for i in range(40)], "date": pd.date_range("2027-01-01", periods=40).strftime("%Y-%m-%d"), "issue_price": 100.0, "listing_price": 95 + qib * .4,
                  "size_cr": 800.0, "qib": qib, "nii": qib / 2, "retail": qib / 6, "gmp": np.where(np.arange(40) % 2, 10.0, np.nan)}).to_csv(l, index=False)
    monkeypatch.setattr(I, "NEW", l)
    r = S.run_india()
    assert r["verdict"] == "PASS" and r["n"] == 40 and r["grey_n"] == 20
    s["deals_needed"] = 5
    (tmp_path / "s.json").write_text(json.dumps(s))
    monkeypatch.setattr(S, "LOCK", tmp_path / "s.json")
    with pytest.raises(RuntimeError, match="edited"):
        S.load_lock()


def test_fresh_score_uses_the_average_known_before_them():
    from src.production.export_web import fresh_score
    rows = [{"date": "2027-01-20", "actual": 0.1, "subscription": 0.2, "grey": None}, {"date": "2027-01-21", "actual": 0.3, "subscription": 0.2, "grey": 0.25}]
    f = fresh_score(rows)
    assert f["n"] == 2 and f["grey_n"] == 1 and f["subscription"] == pytest.approx(0.1) and f["grey"] == pytest.approx(0.05) and fresh_score([]) is None


def test_several_listings_are_saved_together_or_not_at_all(tmp_path):
    p = tmp_path / "new.csv"
    p.write_text(",".join(I.COLUMNS) + "\n")
    good = "Alpha Works Ltd,2026-10-20,100,110,500,20,10,5,12; Beta (India) Ltd,2026-10-21,200,190,700,2,1,1,"
    assert len(I.add_listings(good, path=p)) == 2
    saved = p.read_text()
    for bad in ("Gamma,2026-10-22,100,120,500,1,1,1; Alpha Works Limited,2026-10-20,100,110,500,20,10,5", "Gamma,2026-10-22,100,120", "Gamma,2026-10-22,abc,1,1,1,1,1",
                "=Gamma,2026-10-22,100,120,500,1,1,1", ";"):
        with pytest.raises(ValueError):
            I.add_listings(bad, path=p)
        assert p.read_text() == saved


def test_no_source_rows_are_published():
    b = json.loads(I.BASE.read_text())
    assert set(b) == {"months", "moments", "misses", "listings", "last"} and pd.read_csv(I.NEW).columns.tolist() == I.COLUMNS


@pytest.mark.parametrize("width", [360, 1280])
def test_india_page_in_a_browser(width):
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no browser: {type(e).__name__}")
        page, errors = b.new_page(viewport={"width": width, "height": 900}), []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((ROOT / "web" / "index.html").as_uri())
        page.wait_for_selector("#steps tr")
        hot = page.text_content("#r-ret")
        assert hot.startswith("+") and "subscription" in page.text_content("#r-at")
        page.select_option("#pick", "1")
        assert page.text_content("#r-ret") == "+35%" and "grey-market" in page.text_content("#r-at")
        page.fill("#gmp", "")
        assert page.text_content("#r-ret") == hot
        page.fill("#qib", "1")
        assert page.text_content("#r-ret") != hot
        page.fill("#qib", "")
        assert "needs a number" in page.text_content("#flags")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth") and not errors
        b.close()

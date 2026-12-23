"""Open the page in a real browser, as a visitor would."""
from pathlib import Path

import pytest

sync = pytest.importorskip("playwright.sync_api")
PAGE = (Path(__file__).resolve().parents[1] / "web" / "index.html").as_uri()


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no browser: {type(e).__name__}")
        yield b
        b.close()


@pytest.mark.parametrize("width", [360, 768, 1440])
def test_page_works(browser, width):
    errors, page = [], browser.new_page(viewport={"width": width, "height": 900})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE)
    page.wait_for_selector("#steps tr")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    before = page.text_content("#r-ret")
    page.fill("#px", "17")
    assert page.text_content("#r-ret") != before and "below the range" in page.input_value("#note")
    page.fill("#px", "")
    assert "needs a number" in page.text_content("#flags")
    page.fill("#px", "22")
    assert page.text_content("#r-ret") == before
    page.select_option("#v-home", "india")
    page.select_option("#v-peers", "us")
    assert page.text_content("#pitch h3").startswith("Pitch NSE and BSE")
    assert page.locator("#venues .venue").count() == 11 and page.locator("#nine tr").count() == 9
    assert not errors
    page.close()

"""Exercise the actual static site on localhost or a deployed URL."""

import argparse
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@contextmanager
def serve(url):
    if url:
        yield url
        return
    handler = partial(QuietHandler, directory=str(Path("docs").resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


def exercise(browser, url, preview):
    page = browser.new_page(
        viewport={"width": 1440, "height": 960}, device_scale_factor=1
    )
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))

    def check_request(req):
        if req.method != "GET" or urlsplit(req.url).netloc != urlsplit(url).netloc:
            problems.append(f"Unexpected request {req.method} {req.url}")

    def check_response(res):
        if res.status >= 400:
            problems.append(f"HTTP {res.status} {res.url}")

    page.on("request", check_request)
    page.on("response", check_response)
    page.goto(url, wait_until="load")
    find = page.locator
    expect(find("#desk")).to_have_attribute("aria-busy", "false", timeout=20_000)
    page.evaluate("document.fonts.ready")
    expect(find("#samples button")).to_have_count(32)
    expect(find("#pathCount")).to_have_text("11 strokes")
    expect(find(".pair:first-child .name")).to_have_text("Cat")
    expect(find(".pair:first-child .percent")).to_have_text("87.0%")
    expect(find(".row").first).to_contain_text("+2.38")
    if preview:
        page.screenshot(path=preview, full_page=True, animations="disabled")

    # Contrast, exact sum, single-stroke removal and history.
    find("#help").click()
    expect(find("#check")).to_contain_text("Cat vs Dog")
    expect(find("#check")).to_contain_text("1.9271")
    page.keyboard.press("Escape")
    find("#flip").click()
    expect(find("#winner")).to_contain_text("Dog")
    expect(find(".off")).to_have_count(1)
    expect(find("#restore")).to_be_visible()
    find("#undo").click()
    expect(find(".off")).to_have_count(0)
    find("#redo").click()
    expect(find(".off")).to_have_count(1)
    find("#restore").click()
    find("#classes select").select_option(label="Fish")
    expect(find("#legend")).to_contain_text("Favors Fish")
    find(".row").first.click()
    expect(find(".masked")).to_have_count(1)
    with page.expect_download() as download:
        find("#download").click()
    svg = download.value.path().read_text()
    assert "CC BY 4.0" in svg and svg.count("<path ") == 10
    assert "masked" not in svg and "data-hit" not in svg
    find(".off").click()
    expect(find(".masked")).to_have_count(0)
    print("Verified prediction, exact sum, deletion, comparison, history and SVG.")

    # Every category has a real example with an inspection result.
    labels = find("#samples button").evaluate_all(
        "items => items.map(b => b.dataset.label)"
    )
    for label in labels:
        find("#browse").click()
        find(f'#samples [data-label="{label}"]').click()
        expect(find(".pair:first-child .name")).to_have_text(label.capitalize())
        assert find(".row").count() == find("#ink .line").count() > 0
    print("Verified all 32 gallery examples.")

    # The same pointer path should work in the extra area of a tall SVG.
    for width, height in [(1050, 860), (840, 1024), (390, 844), (320, 690)]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        find("#new").click()
        expect(find("#waiting")).to_be_visible()
        find("#drawing").scroll_into_view_if_needed()
        rect = find("#drawing").bounding_box()
        x, y, w, h = [rect[k] for k in ("x", "y", "width", "height")]
        for start in (0.15, 0.65):
            page.mouse.move(x + w * start, y + 12)
            page.mouse.down()
            page.mouse.move(x + w * (start + 0.2), y + h * 0.8, steps=5)
            page.mouse.up()
        expect(find("#pathCount")).to_have_text("2 strokes")
        # Project the center of the first path back to screen coordinates.
        # The path's bounding box includes the variable-width round cap.
        origin_y = find("#ink .line").first.evaluate(
            "line => line.getPointAtLength(0).matrixTransform(line.getScreenCTM()).y"
        )
        assert abs(origin_y - y - 12) < 2, (width, origin_y, rect)
        find("#inspect").click()
        find(".row").first.click()
        expect(find("#pathCount")).to_have_text("1 visible stroke")
        find("#undo").click()
        expect(find("#pathCount")).to_have_text("2 strokes")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    print("Verified freehand input, inspection and layout down to 320 px.")

    find("#lift").click()
    find('[data-demo="clock"]').click()
    table = find("#lift-results tbody tr")
    expect(table).to_have_count(2)
    expect(table.first).to_contain_text("Clock")
    expect(table.first).to_contain_text("Pizza")
    expect(table.last.locator("td")).to_have_count(2, timeout=15_000)
    print("Clock intervention:", find("#lift-results tbody").inner_text())
    find('[data-variant="longest"]').click()
    expect(find("#pair-of-drawings circle")).to_have_count(1)
    find('[data-variant="reverse"]').click()
    expect(find("#key")).to_contain_text("starting point")
    for dialog in ["experiment", "method", "gallery"]:
        if dialog != "experiment":
            find("#help" if dialog == "method" else "#browse").click()
        assert find(f"#{dialog}").evaluate("d => d.scrollWidth <= d.clientWidth + 1"), (
            dialog
        )
        find(f"#{dialog} .close").click()
    page.close()
    assert not problems, problems
    print("Verified pen-lift comparison and same-origin read-only requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", help="deployed URL, defaults to a temporary localhost server"
    )
    parser.add_argument("--channel", help="e.g. chrome for a locally installed browser")
    parser.add_argument(
        "--preview", type=Path, help="save a screenshot of the first view"
    )
    args = parser.parse_args()
    with serve(args.url) as url, sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        try:
            exercise(browser, url, args.preview)
        finally:
            browser.close()


if __name__ == "__main__":
    main()

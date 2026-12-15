"""Optional Chromium end-to-end test with a prerecorded, looping virtual mic."""
import argparse
from pathlib import Path
import tempfile
import time
import wave

from playwright.sync_api import sync_playwright


def run(opts):
    errors, submissions = [], []
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=opts.browser, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            "--use-file-for-fake-audio-capture=" + str(opts.wav.resolve()),
        ])
        page = browser.new_page(viewport={"width": 1200, "height": 920})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda req: submissions.append(req.url) if req.method == "POST" else None)
        page.set_default_timeout(25000)
        page.goto(opts.url)
        if opts.preview:
            page.wait_for_selector("#primary:enabled")
            page.wait_for_timeout(800)
            page.screenshot(path=str(opts.preview), full_page=True)
        page.click("#primary")
        page.get_by_text("考官读题", exact=True).wait_for()
        assert page.inner_text("#timer") == "01:00"
        page.get_by_text("准备中", exact=True).wait_for()
        prep = time.monotonic()
        page.fill("#notes", "lake, walk, sister")
        if not opts.realtime:
            page.click("#primary")
        page.get_by_text("开始提示", exact=True).wait_for(timeout=70000)
        elapsed = time.monotonic() - prep
        if opts.realtime:
            assert 58 < elapsed < 63, elapsed
        page.get_by_text("正在录音", exact=True).wait_for()
        start = time.monotonic()
        print("Recording after preparation", round(elapsed, 2), flush=True)
        if not opts.realtime:
            page.wait_for_timeout(10000)
            assert not submissions
            page.click("#primary")
        page.get_by_text("考官追问", exact=True).wait_for(timeout=130000)
        elapsed = time.monotonic() - start
        if opts.realtime:
            assert 118 < elapsed < 123, elapsed
        page.wait_for_selector(".take audio")
        page.wait_for_selector(".transcript:not(:empty)", timeout=185000)
        assert len(submissions) == 1 and page.locator(".take").count() == 1
        print("One answer", round(elapsed, 2), page.inner_text(".result"), flush=True)
        page.locator("audio").evaluate("a => a.play()")
        page.wait_for_timeout(500)
        assert page.locator("audio").evaluate("a => a.currentTime > 0")
        with page.expect_download() as click:
            page.click(".take a")
        path = Path(tmp) / "take.wav"
        click.value.save_as(path)
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            seconds = wav.getnframes() / 16000
            assert 0 < seconds <= 120 and abs(seconds - elapsed) < 1.0, seconds
        print("WAV seconds", seconds)
        if opts.scoring:
            import json
            import re
            assert page.locator(".skill").count() == 4
            assert page.locator(".skill.focus").count() == 1
            assert page.locator(".markers .seek").count() > 0
            with page.expect_download() as click:
                page.click(".report .export")
            review = Path(tmp) / "review.json"
            click.value.save_as(review)
            result = json.loads(review.read_bytes())["review"]
            assert result["status"] == "estimated"
            assert result["overall"] and result["metrics"]["agreement"] is not None
            print("Overall", result["overall"], "Agreement", result["metrics"]["agreement"])
            marker = page.locator(".seek").first
            mm, ss = map(int, re.search(r"(\d+):(\d+)", marker.inner_text()).groups())
            marker.click()
            page.wait_for_timeout(300)
            now = page.locator("audio").evaluate("a => a.currentTime")
            assert abs(mm * 60 + ss - now) < 2
            page.locator("audio").evaluate("a => a.pause()")
            if opts.report:
                page.locator("#review").screenshot(path=str(opts.report))
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.set_viewport_size({"width": 1200, "height": 920})
        page.select_option("#topic", "practical-skills")
        assert page.input_value("#notes") == "" and not page.is_visible("#review")
        page.select_option("#topic", "green-spaces")
        assert page.input_value("#notes") == "lake, walk, sister"
        page.click(".take button")
        assert not page.is_visible("#review")
        page.click("#secondary")
        page.get_by_text("考官读题", exact=True).wait_for()
        page.click("#secondary")
        assert page.is_enabled("#topic") and len(submissions) == 1
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("wav", type=Path, help="Use a non-silent English recording")
    parser.add_argument("--browser")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--scoring", action="store_true", help="Expect a long scored answer with a pause")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--realtime", action="store_true", help="Wait through both full countdowns")
    run(parser.parse_args())

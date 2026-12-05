"""Record the README screenshots and demo GIF from the real running app.

    pip install playwright pillow
    python scripts/record_demo.py                 # uses Microsoft Edge (already on Windows)
    python scripts/record_demo.py --browser chromium   # after: playwright install chromium

It starts the app on a spare port with your normal settings (OPENAI_API_KEY, or
LLM_PROVIDER=ollama), asks two questions, and saves into docs/images/:
  demo.gif          the answer streaming in, then a follow-up question
  chat.png          a finished answer with its sources opened
  key-screen.png    what visitors of a public link see first (REQUIRE_OWN_KEY=1)

    python scripts/record_demo.py --tour     # only docs/images/tour.gif: a follow-up
                                             # question, then one it should refuse
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
QUESTIONS = ["What did the president say about insulin prices in 2023?", "and in 2024?"]
# --tour: a longer GIF with a follow-up and a question the speeches can't answer.
TOUR = ["What did the president say about jobs in 2023?", "what about 2022?",
        "Who won the 2018 football World Cup?"]
GIF_WIDTH = 960


def start_app(port: int, **env: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
         f"--server.port={port}", "--server.headless=true",
         "--browser.gatherUsageStats=false", "--client.toolbarMode=minimal"],
        cwd=ROOT, env={**os.environ, "USE_TF": "0", **env},
    )
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise SystemExit("The app did not start.")


class Recorder:
    def __init__(self, page):
        self.page = page
        self.frames: list[tuple[Image.Image, float]] = []

    def snap(self) -> None:
        img = Image.open(BytesIO(self.page.screenshot())).convert("RGB")
        img = img.resize((GIF_WIDTH, round(img.height * GIF_WIDTH / img.width)), Image.LANCZOS)
        self.frames.append((img, time.monotonic()))

    def hold(self, seconds: float) -> None:
        self.snap()
        self.frames.append((self.frames[-1][0], time.monotonic() + seconds))

    def save(self, path: Path) -> None:
        images, durations = [], []
        for (img, t), (_, t_next) in zip(self.frames, self.frames[1:] + [(None, None)]):
            images.append(img)
            durations.append(int(1000 * ((t_next or t + 2.5) - t)) or 100)
        # One shared palette keeps the file small and stops colours flickering.
        palette = images[len(images) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                       loop=0, optimize=True)
        print(f"saved {path} ({len(frames)} frames, {path.stat().st_size // 1024} KB)")


def ask(page, rec: Recorder | None, question: str, n_answers: int) -> None:
    box = page.get_by_test_id("stChatInputTextArea")
    box.click()
    for ch in question:
        box.type(ch, delay=35)
        if rec and ch == " ":
            rec.snap()
    if rec:
        rec.snap()
    box.press("Enter")
    # Done when the n-th answer is there, its spinner is gone and its text has stopped
    # changing. (Counting Sources boxes is not enough: while Streamlit reruns, a stale box
    # from the previous answer can show up, and an "I don't know" answer may have none.)
    last_text = None
    stable_since = time.monotonic()
    deadline = time.monotonic() + 120
    while True:
        if time.monotonic() > deadline:
            raise SystemExit("No answer after 2 minutes. Check the key / Ollama.")
        state = page.evaluate("""(n) => {
            const msgs = document.querySelectorAll('[data-testid="stChatMessage"]');
            if (msgs.length < 2 * n) return null;
            const last = msgs[msgs.length - 1];
            if (last.querySelector('[data-testid="stSpinner"]')) return null;
            const text = last.innerText.trim();
            return text || null;
        }""", n_answers)
        if state != last_text:
            last_text, stable_since = state, time.monotonic()
        elif state and time.monotonic() - stable_since > 1.5:
            break
        if rec:
            rec.snap()
        time.sleep(0.15)
    page.wait_for_timeout(300)


def show_last_answer(page, offset: int = 2) -> None:
    """Scroll so the last question (or, with offset=1, the last answer) is at the top."""
    for _ in range(3):  # Streamlit may nudge the chat back to the bottom; insist a bit
        page.evaluate("""(offset) => {
            const msgs = document.querySelectorAll('[data-testid="stChatMessage"]');
            const target = msgs[Math.max(msgs.length - offset, 0)];
            let box = target.parentElement;
            while (box && box.scrollHeight <= box.clientHeight + 1) box = box.parentElement;
            if (box) box.scrollTop += target.getBoundingClientRect().top
                                      - box.getBoundingClientRect().top - 16;
        }""", offset)
        page.wait_for_timeout(400)


def scroll_to_bottom(page) -> None:
    for _ in range(3):
        page.evaluate("""() => {
            const msgs = document.querySelectorAll('[data-testid="stChatMessage"]');
            if (!msgs.length) return;
            // scroll the chat's own box all the way down, so the last answer clears the
            // chat input bar that floats over the bottom of the page
            let box = msgs[msgs.length - 1].parentElement;
            while (box && box.scrollHeight <= box.clientHeight + 1) box = box.parentElement;
            if (box) box.scrollTop = box.scrollHeight;
        }""")
        page.wait_for_timeout(300)


def record_tour(page, port: int) -> None:
    app = start_app(port)
    try:
        page.goto(f"http://localhost:{port}")
        page.get_by_test_id("stChatInputTextArea").wait_for(timeout=180_000)
        page.wait_for_timeout(1500)
        rec = Recorder(page)
        rec.hold(1.0)
        for n, question in enumerate(TOUR, start=1):
            ask(page, rec, question, n)
            scroll_to_bottom(page)
            if n == 1:  # peek at the sources of the first answer, then close them
                summary = page.get_by_test_id("stExpander").last.locator("summary")
                summary.click()
                page.wait_for_timeout(700)
                show_last_answer(page, offset=1)
                rec.hold(3.0)
                summary.click()
                page.wait_for_timeout(500)
                scroll_to_bottom(page)
            rec.hold(2.5 if n < len(TOUR) else 4.0)
        rec.save(OUT / "tour.gif")
    finally:
        app.terminate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default="msedge", help="msedge, chrome or chromium")
    parser.add_argument("--executable", help="path to a Chromium-based browser to use instead")
    parser.add_argument("--port", type=int, default=8599)
    parser.add_argument("--tour", action="store_true", help="record only tour.gif")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        launch = {"channel": args.browser} if args.browser != "chromium" else {}
        if args.executable:
            launch = {"executable_path": args.executable}
        browser = p.chromium.launch(**launch)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        if args.tour:
            record_tour(page, args.port)
            browser.close()
            return

        # 1. Normal app: GIF of two questions, then a still with sources open.
        app = start_app(args.port)
        try:
            page.goto(f"http://localhost:{args.port}")
            page.get_by_test_id("stChatInputTextArea").wait_for(timeout=180_000)
            page.wait_for_timeout(1500)
            rec = Recorder(page)
            rec.hold(1.2)
            ask(page, rec, QUESTIONS[0], 1)
            rec.hold(2.0)
            ask(page, rec, QUESTIONS[1], 2)
            page.get_by_test_id("stExpander").last.locator("summary").click()
            page.wait_for_timeout(800)
            show_last_answer(page)
            rec.hold(3.5)
            rec.save(OUT / "demo.gif")
            page.screenshot(path=str(OUT / "chat.png"))
            print(f"saved {OUT / 'chat.png'}")
        finally:
            app.terminate()

        # 2. Public-link mode: the "bring your own key" screen.
        app = start_app(args.port + 1, REQUIRE_OWN_KEY="1")
        try:
            page.goto(f"http://localhost:{args.port + 1}")
            page.get_by_text("Your OpenAI API key").wait_for(timeout=60_000)
            page.wait_for_timeout(800)
            page.screenshot(path=str(OUT / "key-screen.png"))
            print(f"saved {OUT / 'key-screen.png'}")
        finally:
            app.terminate()
        browser.close()


if __name__ == "__main__":
    main()

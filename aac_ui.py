import ctypes
import io
import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk

from gtts import gTTS
import pygame

if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(BASE_DIR, "vocab.json")
DEFAULT_LANG = "en"

DWELL_SECONDS = 0.90     # Hover duration required to activate a tile
GRACE_SECONDS = 0.15     # Brief exit tolerance before resetting dwell progress
GAP_PX = 20              # Spacing between tiles
FPS_MS = 16              # ~60 Hz UI refresh

LANGUAGES = {
    "en": {
        "button_label": "English",
        "tts_lang": "en",
        "rtl": False,
        "speak": "SPEAK",
        "clear": "CLEAR",
        "backspace": "BACK",
        "more_cats": "MORE",
        "prev_page": "← PREV",
        "next_page": "NEXT →",
        "placeholder": "Hover over tiles to build a phrase...",
    },
    "he": {
        "button_label": "עברית",
        "tts_lang": "iw",
        "rtl": True,
        "speak": "דבר",
        "clear": "נקה",
        "backspace": "מחק",
        "more_cats": "עוד",
        "prev_page": "הקודם →",
        "next_page": "← הבא",
        "placeholder": "העבירו את הסמן על הלחצנים לבניית משפט...",
    },
    "ru": {
        "button_label": "Русский",
        "tts_lang": "ru",
        "rtl": False,
        "speak": "СКАЗАТЬ",
        "clear": "ОЧИСТИТЬ",
        "backspace": "НАЗАД",
        "more_cats": "ЕЩЁ",
        "prev_page": "← НАЗАД",
        "next_page": "ДАЛЕЕ →",
        "placeholder": "Наведите курсор на кнопки для фразы...",
    },
}

LANG_ORDER = ["en", "he", "ru"]


class SpeechEngine:
    """Runs gTTS synthesis + pygame-ce playback with in-memory audio caching."""

    def __init__(self):
        pygame.mixer.init()
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._cache: dict[tuple[str, str], bytes] = {}
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def speak(self, text: str, tts_lang: str):
        cleaned = text.strip()
        if cleaned:
            self._queue.put((cleaned, tts_lang))

    def shutdown(self):
        self._queue.put(None)

    def _worker(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            text, tts_lang = item
            try:
                key = (tts_lang, text)
                if key not in self._cache:
                    buf = io.BytesIO()
                    gTTS(text=text, lang=tts_lang, slow=False).write_to_fp(buf)
                    self._cache[key] = buf.getvalue()

                audio_stream = io.BytesIO(self._cache[key])
                pygame.mixer.music.load(audio_stream, "mp3")
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(20)
                pygame.mixer.music.unload()
            except Exception as exc:
                print(f"[TTS Error] {exc}")


class DwellTile:
    """Interactive canvas tile with dwell timer, grace period, and cooldown lock."""

    def __init__(self, tile_id: str, action_type: str, payload: dict, bg: str):
        self.tile_id = tile_id
        self.action_type = action_type  # "lang_set" | "word" | "speak" | "clear" | "back" | "cat" | "cat_more" | "prev_page" | "next_page" | "noop"
        self.payload = payload
        self.bg = bg
        self.rect = (0, 0, 0, 0)

        self.dwell_elapsed = 0.0
        self.outside_elapsed = 0.0
        self.locked_until_exit = False
        self.flash_until = 0.0

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2

    @property
    def progress(self) -> float:
        return min(1.0, self.dwell_elapsed / DWELL_SECONDS)


class TrilingualAACApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Trilingual AAC")
        self.root.configure(bg="#0F172A")
        self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", lambda _e: self.on_close())

        self.categories = self._load_vocab(VOCAB_PATH)
        self.active_cat_idx = 0
        self.cat_page_idx = 0
        self.word_page_idx = 0
        self.lang = DEFAULT_LANG
        self.sentence_tokens: list[dict] = []
        self.speech = SpeechEngine()
        self.last_tick = time.monotonic()

        self.canvas = tk.Canvas(root, bg="#0F172A", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.lang_tiles: list[DwellTile] = []
        self.action_tiles: list[DwellTile] = []
        self.grid_tiles: list[DwellTile] = []
        self._rebuild_tiles()

        self.root.update_idletasks()
        self._layout_tiles()
        self.canvas.bind("<Configure>", lambda _e: self._layout_tiles())

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(FPS_MS, self._update_loop)

    @staticmethod
    def _load_vocab(path: str) -> list[dict]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Could not find {path}.")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["categories"]

    def _total_cat_pages(self) -> int:
        if len(self.categories) <= 4:
            return 1
        return max(1, math.ceil(len(self.categories) / 3))

    def _total_word_pages(self) -> int:
        items = self.categories[self.active_cat_idx]["items"]
        if len(items) <= 8:
            return 1
        return max(1, math.ceil(len(items) / 6))

    def _rebuild_tiles(self):
        # 1. Top 3 language buttons
        self.lang_tiles = [
            DwellTile(
                f"lang_{code}",
                "lang_set",
                {"lang": code},
                "#4338CA" if code == self.lang else "#1E293B",
            )
            for code in LANG_ORDER
        ]

        # 2. 3 Action buttons: Speak / Back / Clear
        self.action_tiles = [
            DwellTile("ctrl_speak", "speak", {}, "#0F766E"),
            DwellTile("ctrl_back", "back", {}, "#334155"),
            DwellTile("ctrl_clear", "clear", {}, "#991B1B"),
        ]

        # 3. Row 0: Category tabs (all 4 if <=4 categories, else 3 tabs + MORE button)
        grid = []
        if len(self.categories) <= 4:
            for idx, cat in enumerate(self.categories):
                is_active = idx == self.active_cat_idx
                bg = "#0284C7" if is_active else "#1E293B"
                grid.append(DwellTile(f"cat_{cat['id']}", "cat", {"idx": idx, "cat": cat}, bg))
            for empty_i in range(4 - len(self.categories)):
                grid.append(DwellTile(f"cat_empty_{empty_i}", "noop", {}, "#0F172A"))
        else:
            total_cat_pages = self._total_cat_pages()
            self.cat_page_idx %= total_cat_pages
            start = self.cat_page_idx * 3
            visible_cats = self.categories[start : start + 3]

            for offset, cat in enumerate(visible_cats):
                real_idx = start + offset
                is_active = real_idx == self.active_cat_idx
                bg = "#0284C7" if is_active else "#1E293B"
                grid.append(
                    DwellTile(f"cat_{cat['id']}", "cat", {"idx": real_idx, "cat": cat}, bg)
                )

            for empty_i in range(3 - len(visible_cats)):
                grid.append(DwellTile(f"cat_empty_{empty_i}", "noop", {}, "#0F172A"))

            grid.append(
                DwellTile(
                    "cat_more",
                    "cat_more",
                    {"page": self.cat_page_idx + 1, "total": total_cat_pages},
                    "#334155",
                )
            )

        # 4. Rows 1..2: Vocabulary words (all 8 if <=8 words, else 6 words + PREV/NEXT)
        active_cat = self.categories[self.active_cat_idx]
        cat_color = active_cat.get("color", "#1E293B")
        items = active_cat["items"]

        if len(items) <= 8:
            for item in items:
                grid.append(DwellTile(item["id"], "word", item, cat_color))
        else:
            total_word_pages = self._total_word_pages()
            self.word_page_idx %= total_word_pages
            start = self.word_page_idx * 6
            page_items = items[start : start + 6]

            for item in page_items:
                grid.append(DwellTile(item["id"], "word", item, cat_color))

            for empty_i in range(6 - len(page_items)):
                grid.append(DwellTile(f"word_empty_{empty_i}", "noop", {}, "#0F172A"))

            grid.append(
                DwellTile(
                    "nav_prev",
                    "prev_page",
                    {"page": self.word_page_idx + 1, "total": total_word_pages},
                    "#334155",
                )
            )
            grid.append(
                DwellTile(
                    "nav_next",
                    "next_page",
                    {"page": self.word_page_idx + 1, "total": total_word_pages},
                    "#334155",
                )
            )

        self.grid_tiles = grid

    @property
    def all_tiles(self) -> list[DwellTile]:
        return self.lang_tiles + self.action_tiles + self.grid_tiles

    def _layout_tiles(self):
        w = max(self.canvas.winfo_width(), 800)
        h = max(self.canvas.winfo_height(), 600)
        usable_w = w - 2 * GAP_PX
        is_rtl = LANGUAGES[self.lang]["rtl"]

        # Row A: Top 3 language buttons
        lang_top = GAP_PX
        lang_h = int(h * 0.10)
        lang_w = (usable_w - 2 * GAP_PX) / 3
        for idx, tile in enumerate(self.lang_tiles):
            x1 = GAP_PX + idx * (lang_w + GAP_PX)
            tile.rect = (x1, lang_top, x1 + lang_w, lang_top + lang_h)

        # Row B: Sentence display bar
        bar_top = lang_top + lang_h + GAP_PX
        bar_h = int(h * 0.12)
        self.bar_rect = (GAP_PX, bar_top, w - GAP_PX, bar_top + bar_h)

        # Row C: 3 Action buttons (Speak / Back / Clear)
        act_top = bar_top + bar_h + GAP_PX
        act_h = int(h * 0.11)
        act_w = (usable_w - 2 * GAP_PX) / 3
        for idx, tile in enumerate(self.action_tiles):
            col = (2 - idx) if is_rtl else idx
            x1 = GAP_PX + col * (act_w + GAP_PX)
            tile.rect = (x1, act_top, x1 + act_w, act_top + act_h)

        # Row D: 3x4 Grid (1 category row + 2 vocabulary rows)
        grid_top = act_top + act_h + GAP_PX
        grid_h = h - grid_top - GAP_PX
        cols, rows = 4, 3
        tile_w = (usable_w - GAP_PX * (cols - 1)) / cols
        tile_h = (grid_h - GAP_PX * (rows - 1)) / rows

        for idx, tile in enumerate(self.grid_tiles):
            r = idx // cols
            c = idx % cols
            if is_rtl:
                c = (cols - 1) - c
            x1 = GAP_PX + c * (tile_w + GAP_PX)
            y1 = grid_top + r * (tile_h + GAP_PX)
            tile.rect = (x1, y1, x1 + tile_w, y1 + tile_h)

    def get_pointer_xy(self) -> tuple[int, int]:
        px, py = self.root.winfo_pointerxy()
        return px - self.canvas.winfo_rootx(), py - self.canvas.winfo_rooty()

    def _tile_label(self, tile: DwellTile) -> str:
        meta = LANGUAGES[self.lang]
        if tile.action_type == "lang_set":
            return LANGUAGES[tile.payload["lang"]]["button_label"]
        if tile.action_type == "word":
            return tile.payload[self.lang]
        if tile.action_type == "cat":
            return tile.payload["cat"]["label"][self.lang]
        if tile.action_type == "cat_more":
            return f"{meta['more_cats']} ↻\n({tile.payload['page']}/{tile.payload['total']})"
        if tile.action_type == "speak":
            return meta["speak"]
        if tile.action_type == "clear":
            return meta["clear"]
        if tile.action_type == "back":
            return meta["backspace"]
        if tile.action_type == "prev_page":
            return f"{meta['prev_page']}\n({tile.payload['page']}/{tile.payload['total']})"
        if tile.action_type == "next_page":
            return f"{meta['next_page']}\n({tile.payload['page']}/{tile.payload['total']})"
        return ""

    def _sentence_text(self) -> str:
        return " ".join(tok[self.lang] for tok in self.sentence_tokens)

    def _lock_rebuilt_tile(self, tile_id: str, now: float):
        for t in self.grid_tiles:
            if t.tile_id == tile_id:
                t.locked_until_exit = True
                t.flash_until = now + 0.25

    def _trigger_tile(self, tile: DwellTile, now: float):
        if tile.action_type == "noop":
            return

        tile.flash_until = now + 0.25
        tile.locked_until_exit = True
        tile.dwell_elapsed = 0.0

        tts_lang = LANGUAGES[self.lang]["tts_lang"]

        if tile.action_type == "lang_set":
            chosen = tile.payload["lang"]
            if chosen != self.lang:
                self.lang = chosen
                for lt in self.lang_tiles:
                    lt.bg = "#4338CA" if lt.payload["lang"] == self.lang else "#1E293B"
                self._layout_tiles()
        elif tile.action_type == "word":
            self.sentence_tokens.append(tile.payload)
            self.speech.speak(tile.payload[self.lang], tts_lang)
        elif tile.action_type == "speak":
            self.speech.speak(self._sentence_text(), tts_lang)
        elif tile.action_type == "back":
            if self.sentence_tokens:
                self.sentence_tokens.pop()
        elif tile.action_type == "clear":
            self.sentence_tokens.clear()
        elif tile.action_type == "cat":
            new_idx = tile.payload["idx"]
            if new_idx != self.active_cat_idx:
                self.active_cat_idx = new_idx
                self.word_page_idx = 0
                self._rebuild_tiles()
                self._layout_tiles()
                self._lock_rebuilt_tile(tile.tile_id, now)
        elif tile.action_type == "cat_more":
            self.cat_page_idx = (self.cat_page_idx + 1) % self._total_cat_pages()
            self.active_cat_idx = self.cat_page_idx * 3
            self.word_page_idx = 0
            self._rebuild_tiles()
            self._layout_tiles()
            self._lock_rebuilt_tile("cat_more", now)
        elif tile.action_type == "prev_page":
            self.word_page_idx = (self.word_page_idx - 1) % self._total_word_pages()
            self._rebuild_tiles()
            self._layout_tiles()
            self._lock_rebuilt_tile("nav_prev", now)
        elif tile.action_type == "next_page":
            self.word_page_idx = (self.word_page_idx + 1) % self._total_word_pages()
            self._rebuild_tiles()
            self._layout_tiles()
            self._lock_rebuilt_tile("nav_next", now)

    def _update_loop(self):
        now = time.monotonic()
        dt = min(0.1, now - self.last_tick)
        self.last_tick = now

        px, py = self.get_pointer_xy()

        for tile in self.all_tiles:
            if tile.action_type == "noop":
                continue
            if tile.contains(px, py):
                tile.outside_elapsed = 0.0
                if not tile.locked_until_exit:
                    tile.dwell_elapsed += dt
                    if tile.dwell_elapsed >= DWELL_SECONDS:
                        self._trigger_tile(tile, now)
                        break
            else:
                tile.outside_elapsed += dt
                if tile.outside_elapsed >= GRACE_SECONDS:
                    tile.dwell_elapsed = 0.0
                    tile.locked_until_exit = False

        self._render(px, py, now)
        self.root.after(FPS_MS, self._update_loop)

    def _render(self, px: int, py: int, now: float):
        self.canvas.delete("all")
        meta = LANGUAGES[self.lang]

        # 1. Sentence bar
        bx1, by1, bx2, by2 = self.bar_rect
        self.canvas.create_rectangle(
            bx1, by1, bx2, by2, fill="#1E293B", outline="#475569", width=3
        )
        sentence = self._sentence_text()
        display_text = sentence if sentence else meta["placeholder"]
        text_color = "#F8FAFC" if sentence else "#94A3B8"
        pad = 28
        anchor = "e" if meta["rtl"] else "w"
        tx = (bx2 - pad) if meta["rtl"] else (bx1 + pad)
        self.canvas.create_text(
            tx,
            (by1 + by2) / 2,
            text=display_text,
            fill=text_color,
            anchor=anchor,
            font=("Arial", 24, "bold"),
        )

        # 2. All tiles
        for tile in self.all_tiles:
            if tile.action_type == "noop":
                continue
            x1, y1, x2, y2 = tile.rect
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            is_flashing = now < tile.flash_until
            fill_color = "#22C55E" if is_flashing else tile.bg
            is_selected = (
                (tile.action_type == "cat" and tile.payload["idx"] == self.active_cat_idx)
                or (tile.action_type == "lang_set" and tile.payload["lang"] == self.lang)
            )
            border_color = "#38BDF8" if (tile.progress > 0 or is_selected) else "#475569"
            border_w = 5 if (tile.progress > 0 or is_selected) else 2

            self.canvas.create_rectangle(
                x1, y1, x2, y2, fill=fill_color, outline=border_color, width=border_w
            )
            self.canvas.create_text(
                cx,
                cy,
                text=self._tile_label(tile),
                fill="#F8FAFC",
                justify="center",
                font=("Arial", 21, "bold"),
            )

            if tile.progress > 0 and not tile.locked_until_exit:
                r = min(x2 - x1, y2 - y1) * 0.34
                self.canvas.create_arc(
                    cx - r,
                    cy - r,
                    cx + r,
                    cy + r,
                    start=90,
                    extent=-360.0 * tile.progress,
                    style="arc",
                    outline="#38BDF8",
                    width=8,
                )

        # 3. Mouse reticle
        self.canvas.create_oval(
            px - 10, py - 10, px + 10, py + 10, outline="#FACC15", width=3
        )

    def on_close(self):
        self.speech.shutdown()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TrilingualAACApp(root)
    root.mainloop()

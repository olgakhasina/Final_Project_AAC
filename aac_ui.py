import argparse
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

from gaze_tracker import Calibration, GazeTracker, OneEuroFilter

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

# Eye gaze is less steady than a mouse, so it gets more forgiving settings
GAZE_DWELL_SECONDS = 1.2
GAZE_GRACE_SECONDS = 0.35
RECALIBRATE_DWELL_SECONDS = 2.5   # Longer, so calibration is not restarted by accident
GAZE_SNAP = 0.02         # Gaze this close to a tile still counts (fraction of height)
GAZE_STICKY = 0.035      # Gaze must leave the current tile by this much to switch
GAZE_OFFSCREEN = 0.15    # Further outside the screen than this = looking away
GAZE_HOLD_SECONDS = 0.3  # Keep the last gaze position through a blink
GOOD_ERROR = 0.10        # Average calibration error above this triggers one retry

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
        "recalibrate": "RECALIBRATE",
        "cal_intro": "Look at the screen and keep your head still.\nDots will appear. Follow them with your eyes.",
        "cal_no_face": "I can't see your face.\nSit in front of the camera, with light on your face.",
        "cal_retry": "Calibration was not accurate. Let's try once more.",
        "no_camera": "Camera unavailable. Using the mouse instead.",
        "no_eyes": "Eyes not detected",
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
        # \u200f (right-to-left mark) keeps the final full stop on the left
        "recalibrate": "כיול מחדש",
        "cal_intro": "הביטו במסך והחזיקו את הראש יציב.\u200f\nיופיעו נקודות. עקבו אחריהן עם העיניים.\u200f",
        "cal_no_face": "הפנים שלך לא נראות.\u200f\nיש לשבת מול המצלמה, עם אור על הפנים.\u200f",
        "cal_retry": "הכיול לא היה מדויק. ננסה פעם נוספת.\u200f",
        "no_camera": "המצלמה אינה זמינה. משתמשים בעכבר.\u200f",
        "no_eyes": "העיניים לא זוהו",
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
        "recalibrate": "КАЛИБРОВКА",
        "cal_intro": "Смотрите на экран и не двигайте головой.\nПоявятся точки. Следите за ними глазами.",
        "cal_no_face": "Лица не видно.\nСядьте перед камерой, чтобы свет падал на лицо.",
        "cal_retry": "Калибровка неточная. Попробуем ещё раз.",
        "no_camera": "Камера недоступна. Используется мышь.",
        "no_eyes": "Глаза не обнаружены",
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

    def __init__(self, tile_id: str, action_type: str, payload: dict, bg: str,
                 dwell_seconds: float | None = None):
        self.tile_id = tile_id
        self.action_type = action_type  # "lang_set" | "word" | "speak" | "clear" | "back" | "cat" | "cat_more" | "prev_page" | "next_page" | "noop"
        self.payload = payload
        self.bg = bg
        self.dwell_seconds = dwell_seconds   # None = the default for the input mode
        self.rect = (0, 0, 0, 0)

        self.dwell_elapsed = 0.0
        self.outside_elapsed = 0.0
        self.locked_until_exit = False
        self.flash_until = 0.0

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def distance(self, x: float, y: float) -> float:
        """Distance in pixels from a point to the tile (0 when inside)."""
        x1, y1, x2, y2 = self.rect
        return math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2))

    @property
    def progress(self) -> float:
        return min(1.0, self.dwell_elapsed / (self.dwell_seconds or DWELL_SECONDS))


class TrilingualAACApp:
    def __init__(self, root: tk.Tk, tracker: GazeTracker | None = None):
        self.root = root
        self.root.title("Trilingual AAC")
        self.root.configure(bg="#0F172A")
        self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", lambda _e: self.on_close())
        # Shortcuts for a helper: F2 = recalibrate, F3 = switch between eyes and mouse
        self.root.bind("<F2>", lambda _e: self.start_calibration())
        self.root.bind("<F3>", lambda _e: self.toggle_input_mode())

        self.categories = self._load_vocab(VOCAB_PATH)
        self.active_cat_idx = 0
        self.cat_page_idx = 0
        self.word_page_idx = 0
        self.lang = DEFAULT_LANG
        self.sentence_tokens: list[dict] = []
        self.speech = SpeechEngine()
        self.last_tick = time.monotonic()

        # Eye-gaze state
        self.tracker = tracker
        self.gaze_mode = False
        self.calibration: Calibration | None = None
        self.calibration_retry = False
        self.gaze_mapper = None
        self.gaze_filter = OneEuroFilter()
        self.gaze_xy: tuple[float, float] | None = None
        self.gaze_seq = -1
        self.gaze_seen_at = 0.0
        self.target_id: str | None = None
        self.notice_key: str | None = None
        self.notice_until = 0.0

        self.canvas = tk.Canvas(root, bg="#0F172A", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.lang_tiles: list[DwellTile] = []
        self.system_tiles: list[DwellTile] = []
        self.action_tiles: list[DwellTile] = []
        self.grid_tiles: list[DwellTile] = []
        self._rebuild_tiles()

        self.root.update_idletasks()
        self._layout_tiles()
        self.canvas.bind("<Configure>", lambda _e: self._layout_tiles())

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if self.tracker is not None:
            self.tracker.start()
            self._set_gaze_mode(True)
            self.start_calibration()
        self.root.after(FPS_MS, self._update_loop)

    @staticmethod
    def _load_vocab(path: str) -> list[dict]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Could not find {path}.")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["categories"]

    # --- Eye-gaze input ---
    def _set_gaze_mode(self, enabled: bool):
        self.gaze_mode = enabled
        self.canvas.configure(cursor="none" if enabled else "")
        self.target_id = None
        self._rebuild_tiles()
        self._layout_tiles()

    def toggle_input_mode(self):
        if self.gaze_mode:
            self.calibration = None
            self._set_gaze_mode(False)
        elif self.tracker is not None and self.tracker.error is None:
            self._set_gaze_mode(True)
            if self.gaze_mapper is None:
                self.start_calibration()

    def start_calibration(self, is_retry: bool = False):
        if self.tracker is None or self.tracker.error is not None:
            return
        if not self.gaze_mode:
            self._set_gaze_mode(True)
        self.calibration = Calibration(time.monotonic())
        self.calibration_retry = is_retry

    def _update_calibration(self, now: float):
        cal = self.calibration
        cal.update(self.tracker.latest, now)
        if cal.state not in ("done", "failed"):
            return

        accurate = False
        if cal.mapper is not None:
            accurate = max(cal.mapper.error_x, cal.mapper.error_y) <= GOOD_ERROR
            print(f"[Gaze] Calibration error: {cal.mapper.error_x:.1%} of screen width, "
                  f"{cal.mapper.error_y:.1%} of screen height")
        if cal.mapper is None or (not accurate and not self.calibration_retry):
            # No usable result: keep trying. Inaccurate result: one more attempt.
            self.start_calibration(is_retry=True)
            self._show_notice("cal_retry", now)
            return
        self.gaze_mapper = cal.mapper
        self.gaze_filter.reset()
        self.gaze_xy = None
        self.calibration = None
        self._set_gaze_mode(True)     # Fresh tiles, so no old dwell progress remains

    def _show_notice(self, key: str, now: float):
        self.notice_key = key
        self.notice_until = now + 6.0

    def _update_gaze(self, now: float):
        """Refresh self.gaze_xy (canvas pixels), or set it to None if not on the screen."""
        sample = self.tracker.latest
        if sample is not None and sample.seq != self.gaze_seq:
            self.gaze_seq = sample.seq
            if sample.features is not None and self.gaze_mapper is not None:
                raw = self.gaze_mapper.predict(sample.features).clip(-0.5, 1.5)
                x, y = self.gaze_filter(raw, sample.time)
                self.gaze_seen_at = sample.time
                low, high = -GAZE_OFFSCREEN, 1 + GAZE_OFFSCREEN
                if low <= x <= high and low <= y <= high:
                    self.gaze_xy = (
                        min(max(x, 0.0), 1.0) * self.canvas.winfo_width(),
                        min(max(y, 0.0), 1.0) * self.canvas.winfo_height(),
                    )
                else:
                    self.gaze_xy = None
        if now - self.gaze_seen_at > GAZE_HOLD_SECONDS:
            self.gaze_xy = None
            self.gaze_filter.reset()

    def _find_target(self, pointer: tuple[float, float] | None) -> DwellTile | None:
        """The tile being pointed at. Gaze snaps to nearby tiles and sticks to the current one."""
        tiles = [t for t in self.all_tiles if t.action_type != "noop"]
        if pointer is None:
            return None
        if not self.gaze_mode:
            return next((t for t in tiles if t.contains(*pointer)), None)

        height = self.canvas.winfo_height()
        for tile in tiles:
            if tile.tile_id == self.target_id and tile.distance(*pointer) <= GAZE_STICKY * height:
                return tile
        nearest = min(tiles, key=lambda t: t.distance(*pointer))
        return nearest if nearest.distance(*pointer) <= GAZE_SNAP * height else None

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

        self.system_tiles = []
        if self.gaze_mode:
            self.system_tiles.append(
                DwellTile("recalibrate", "recalibrate", {}, "#1E293B", RECALIBRATE_DWELL_SECONDS)
            )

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
        if self.gaze_mode:
            for tile in self.all_tiles:
                tile.dwell_seconds = tile.dwell_seconds or GAZE_DWELL_SECONDS

    @property
    def all_tiles(self) -> list[DwellTile]:
        return self.lang_tiles + self.system_tiles + self.action_tiles + self.grid_tiles

    def _layout_tiles(self):
        w = max(self.canvas.winfo_width(), 800)
        h = max(self.canvas.winfo_height(), 600)
        usable_w = w - 2 * GAP_PX
        is_rtl = LANGUAGES[self.lang]["rtl"]

        # Row A: Language buttons (plus recalibrate in gaze mode)
        lang_top = GAP_PX
        lang_h = int(h * 0.10)
        top_tiles = self.lang_tiles + self.system_tiles
        lang_w = (usable_w - (len(top_tiles) - 1) * GAP_PX) / len(top_tiles)
        for idx, tile in enumerate(top_tiles):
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
        if tile.action_type == "recalibrate":
            return meta["recalibrate"]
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
        elif tile.action_type == "recalibrate":
            self.start_calibration()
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

        if self.gaze_mode and self.tracker.error is not None:
            self.calibration = None
            self._set_gaze_mode(False)
            self._show_notice("no_camera", now)

        if self.calibration is not None:
            self._update_calibration(now)
        if self.calibration is not None:
            self._render_calibration(now)
            self.root.after(FPS_MS, self._update_loop)
            return

        if self.gaze_mode:
            self._update_gaze(now)
            pointer = self.gaze_xy
        else:
            pointer = self.get_pointer_xy()
        target = self._find_target(pointer)
        self.target_id = target.tile_id if target else None
        grace = GAZE_GRACE_SECONDS if self.gaze_mode else GRACE_SECONDS

        for tile in self.all_tiles:
            if tile.action_type == "noop":
                continue
            if tile is target:
                tile.outside_elapsed = 0.0
                if not tile.locked_until_exit:
                    tile.dwell_elapsed += dt
                    if tile.progress >= 1.0:
                        self._trigger_tile(tile, now)
                        break
            else:
                tile.outside_elapsed += dt
                if tile.outside_elapsed >= grace:
                    tile.dwell_elapsed = 0.0
                    tile.locked_until_exit = False

        self._render(pointer, now)
        self.root.after(FPS_MS, self._update_loop)

    def _render_calibration(self, now: float):
        self.canvas.delete("all")
        meta = LANGUAGES[self.lang]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        cal = self.calibration
        sample = self.tracker.latest

        if cal.state == "position":
            visible = sample is not None and sample.face_visible
            text = meta["cal_intro"] if visible or sample is None else meta["cal_no_face"]
            if now < self.notice_until:
                text = f"{meta[self.notice_key]}\n\n{text}"
            self.canvas.create_text(
                w / 2, h / 2, text=text, fill="#F8FAFC" if visible else "#FACC15",
                justify="center", width=w * 0.8, font=("Arial", 30, "bold"),
            )
            return

        # A shrinking ring draws the eye to the centre of the dot
        x, y = cal.point[0] * w, cal.point[1] * h
        r = 12 + 38 * (1 - cal.point_progress(now))
        self.canvas.create_oval(x - r, y - r, x + r, y + r, outline="#38BDF8", width=5)
        self.canvas.create_oval(x - 8, y - 8, x + 8, y + 8, fill="#FACC15", outline="")

    def _render(self, pointer: tuple[float, float] | None, now: float):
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
        if now < self.notice_until:
            display_text, text_color = meta[self.notice_key], "#FACC15"
        elif self.gaze_mode and now - self.gaze_seen_at > 1.0:
            display_text, text_color = meta["no_eyes"], "#FACC15"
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

        # 3. Pointer: full reticle for the mouse, a small faint dot for gaze (less distracting)
        if pointer is not None:
            px, py = pointer
            if self.gaze_mode:
                self.canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#94A3B8", outline="")
            else:
                self.canvas.create_oval(
                    px - 10, py - 10, px + 10, py + 10, outline="#FACC15", width=3
                )

    def on_close(self):
        self.speech.shutdown()
        if self.tracker is not None:
            self.tracker.stop()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trilingual AAC board controlled by eye gaze")
    parser.add_argument("--mouse", action="store_true", help="use mouse hover, camera stays off")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    args = parser.parse_args()

    root = tk.Tk()
    app = TrilingualAACApp(root, None if args.mouse else GazeTracker(args.camera))
    root.mainloop()

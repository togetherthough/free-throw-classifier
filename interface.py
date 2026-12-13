"""Free-throw classifier GUI: drop a clip, watch it, get the call (made or missed)."""
import ctypes
import logging
import os
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD

from bench import log as bench_log
from bench.classifier import DEFAULT_PATH, Classifier

logger = logging.getLogger("gui")

# Palette, taken from the court
MAPLE = "#D6A86E"     # hardwood floor: window background
LANE = "#1E3462"      # painted key: video frame, buttons, working state
LINE = "#F7F5EF"      # court-line white: text on paint
NET = "#2F6B45"       # made
RIM = "#C4441A"       # missed
WALNUT = "#3B2A17"    # small text on maple
LANE_LIT = "#2B4782"  # lane under a dragged file, hovered buttons
LINE_MUTED = "#9AA6C4"  # secondary text on paint
TRACK = "#3A5490"     # unplayed part of the playback bar
MAPLE_DARK = "#C4935A"  # empty call plate
CALL_COLORS = {"Made": NET, "Missed": RIM}

FAMILY = "Bahnschrift"
FONT_CALL = (f"{FAMILY} SemiBold Condensed", 40)
FONT_SURE = (FAMILY, 16)
FONT_STATUS = (FAMILY, 16)
FONT_BODY = (FAMILY, 12)
FONT_BUTTON = (f"{FAMILY} SemiBold", 12)

PAD = 24
UI_SCALE = 1.0  # screen pixels per design pixel; set from the display's DPI when the app starts


def px(n):
    """A design size in pixels (at 96 dpi) scaled to this screen."""
    return round(n * UI_SCALE)


def make_dpi_aware():
    """Draw at the screen's real resolution on Windows instead of being bitmap-stretched (blurry)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass  # not Windows, or Windows older than 8.1


VIDEO_TYPES = [("Video files", "*.mp4 *.avi *.mov")]


def clock(seconds):
    """Seconds as m:ss."""
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def flat_button(parent, text, command, width=0):
    b = tk.Button(parent, text=text, command=command, font=FONT_BUTTON, width=width,
                  bg=LANE, fg=LINE, activebackground=LANE_LIT, activeforeground=LINE,
                  disabledforeground="#7D8AA8", relief=tk.FLAT, bd=0, padx=px(18), pady=px(7),
                  cursor="hand2", highlightthickness=px(2), highlightbackground=MAPLE,
                  highlightcolor=WALNUT, takefocus=True)
    # Lighten under the pointer, but not while disabled
    b.bind("<Enter>", lambda e: b.config(bg=LANE_LIT) if str(b["state"]) != tk.DISABLED else None)
    b.bind("<Leave>", lambda e: b.config(bg=LANE))
    return b


def basketball_icon(size):
    """The window and taskbar icon: a basketball, drawn large and scaled down for clean edges."""
    big = size * 8
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    m, seam = big // 16, max(1, big // 22)
    ball = (m, m, big - m, big - m)
    d.ellipse(ball, fill="#D9692B")
    c = big // 2
    d.line((c, m, c, big - m), fill=WALNUT, width=seam)
    d.line((m, c, big - m, c), fill=WALNUT, width=seam)
    # the two curved seams, arcs of circles centred off the ball's left and right
    r = big * 0.5
    d.arc((c - big * 0.72 - r, c - r, c - big * 0.72 + r, c + r), -60, 60, fill=WALNUT, width=seam)
    d.arc((c + big * 0.72 - r, c - r, c + big * 0.72 + r, c + r), 120, 240, fill=WALNUT, width=seam)
    # keep the seams inside the ball, then draw its outline over the cut
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse(ball, fill=255)
    img.putalpha(mask)
    ImageDraw.Draw(img).ellipse(ball, outline=WALNUT, width=seam)
    return img.resize((size, size), Image.LANCZOS)


class VideoUploadFrame(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg=MAPLE)
        self.master = master
        self.pack(fill=tk.BOTH, expand=True, padx=px(PAD), pady=px(PAD))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # Video, framed by the painted lane
        self.lane = tk.Frame(self, bg=LANE, padx=px(10), pady=px(10))
        self.lane.grid(row=0, column=0, sticky="nsew")
        self.video_label = tk.Label(self.lane, bg=LANE)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Playback bar under the video, shown once a clip is loaded: click or drag to seek
        self.seek_row = tk.Frame(self.lane, bg=LANE)
        self.seek = tk.Canvas(self.seek_row, height=px(16), bg=LANE, highlightthickness=0, cursor="hand2")
        self.seek.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.time_label = tk.Label(self.seek_row, bg=LANE, fg=LINE_MUTED, font=FONT_BODY, width=11, anchor="e")
        self.time_label.pack(side=tk.RIGHT, padx=(px(10), 0))
        self.seek.bind("<Configure>", lambda e: self.draw_seek())
        self.seek.bind("<Button-1>", self.seek_to)
        self.seek.bind("<B1-Motion>", self.seek_to)

        # Empty state: what to do, centred in the lane; clicking it opens a clip too
        self.empty = tk.Frame(self.lane, bg=LANE, cursor="hand2")
        self.empty.place(relx=0.5, rely=0.5, anchor="center")
        self.empty_icon = ImageTk.PhotoImage(basketball_icon(px(56)))
        self.empty_title = tk.Label(self.empty, text="Drop a free-throw clip here",
                                    bg=LANE, fg=LINE, font=(FAMILY, 16))
        self.empty_hint = tk.Label(self.empty, text="MP4, AVI or MOV   ·   or press Ctrl+O to browse",
                                   bg=LANE, fg=LINE_MUTED, font=FONT_BODY)
        tk.Label(self.empty, image=self.empty_icon, bg=LANE).pack(pady=(0, px(14)))
        self.empty_title.pack()
        self.empty_hint.pack(pady=(px(6), 0))
        for w in (self.empty, *self.empty.winfo_children()):
            w.configure(cursor="hand2")
            w.bind("<Button-1>", lambda e: self.upload_video())

        # The call: the one loud element
        # Fixed height from the call font so the plate doesn't jump between states
        plate_h = tkfont.Font(font=FONT_CALL).metrics("linespace") + px(12)
        self.plate = tk.Frame(self, bg=MAPLE_DARK, height=plate_h)
        self.plate.grid(row=1, column=0, sticky="ew", pady=(px(14), 0))
        self.plate.pack_propagate(False)
        self.call_label = tk.Label(self.plate, font=FONT_CALL, anchor="w", justify=tk.LEFT, padx=px(18))
        self.call_label.pack(side=tk.LEFT, fill=tk.Y)
        self.sure_label = tk.Label(self.plate, font=FONT_SURE, anchor="e", padx=px(18))
        self.sure_label.pack(side=tk.RIGHT, fill=tk.Y)
        # Shown in place of the confidence while the model loads or classifies.
        # clam is the one built-in ttk theme whose bar colours can be set.
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Plate.Horizontal.TProgressbar", troughcolor=LANE_LIT, background=LINE,
                        bordercolor=LANE, lightcolor=LINE, darkcolor=LINE, thickness=px(6))
        self.progress = ttk.Progressbar(self.plate, style="Plate.Horizontal.TProgressbar",
                                        mode="indeterminate", length=px(160))
        self.plate.bind("<Configure>", lambda e: self.call_label.config(wraplength=max(px(100), e.width - px(40))))
        self.set_call("No clip yet", bg=MAPLE_DARK, fg=WALNUT, font=FONT_STATUS)

        # Quiet controls row
        controls = tk.Frame(self, bg=MAPLE)
        controls.grid(row=2, column=0, sticky="ew", pady=(px(14), 0))
        self.file_label = tk.Label(controls, text="", bg=MAPLE, fg=WALNUT, font=FONT_BODY, anchor="w")
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.play_button = flat_button(controls, "Play", self.toggle_play, width=5)  # fits "Pause", so nothing shifts
        self.play_button.config(state=tk.DISABLED)
        self.play_button.pack(side=tk.RIGHT)
        self.open_button = flat_button(controls, "Open clip", self.upload_video)
        self.open_button.pack(side=tk.RIGHT, padx=(0, px(10)))

        # Drag and drop anywhere in the window; keyboard shortcuts
        master.drop_target_register(DND_FILES)
        master.dnd_bind('<<Drop>>', self.drop)
        master.dnd_bind('<<DropEnter>>', self.drag_enter)
        master.dnd_bind('<<DropLeave>>', self.drag_leave)
        master.bind("<Control-o>", lambda e: self.upload_video())
        master.bind("<space>", self.on_space)

        # Video playback variables
        self.video_path = None
        self.cap = None
        self.is_playing = False
        self.frame_job = None
        self.last_frame = None
        self.fps = 30.0
        self.frames = 0  # frame count, 0 when the container doesn't say
        self.pos = 0     # index of the frame on screen
        self.video_label.bind("<Configure>", lambda e: self.render(self.last_frame))

        # Classification runs in a worker thread; results come back through a queue
        self.classifier = None
        self.request_id = 0
        self.results = queue.Queue()
        self.lock = threading.Lock()  # one model load / prediction at a time
        self.after(100, self.poll_results)

    # --- loading clips -------------------------------------------------

    def upload_video(self):
        file_path = filedialog.askopenfilename(filetypes=VIDEO_TYPES)
        if file_path:
            self.process_video(file_path)

    def light_lane(self, color, title):
        for w in (self.lane, self.video_label, self.seek_row, self.seek, self.time_label,
                  self.empty, *self.empty.winfo_children()):
            w.configure(bg=color)
        self.empty_title.configure(text=title)

    def drag_enter(self, event):
        self.light_lane(LANE_LIT, "Release to load the clip")
        return event.action

    def drag_leave(self, event):
        self.light_lane(LANE, "Drop a free-throw clip here")
        return event.action

    def drop(self, event):
        self.drag_leave(event)
        # Tk wraps paths containing spaces in braces; splitlist unwraps them
        paths = self.tk.splitlist(event.data)
        file_path = paths[0] if paths else None
        if file_path:
            self.process_video(file_path)

    def process_video(self, file_path):
        self.video_path = file_path
        self.empty.place_forget()
        self.file_label.config(text=os.path.basename(file_path))
        self.pause_video()
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(file_path)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0
        self.frames = max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if self.frames > 1:
            self.seek_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(px(10), 0), before=self.video_label)
        else:
            self.seek_row.pack_forget()
        self.show_frame()
        self.play_button.config(state=tk.NORMAL)
        self.classify(file_path)

    # --- the call --------------------------------------------------------

    def set_call(self, text, sure="", bg=LANE, fg=LINE, font=FONT_CALL, busy=False):
        self.plate.config(bg=bg)
        self.call_label.config(text=text, bg=bg, fg=fg, font=font)
        self.sure_label.config(text=sure, bg=bg, fg=fg)
        if busy:
            self.sure_label.pack_forget()
            self.progress.pack(side=tk.RIGHT, padx=px(18))
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self.sure_label.pack(side=tk.RIGHT, fill=tk.Y)

    def classify(self, file_path):
        self.request_id += 1
        working = "Loading the model…" if self.classifier is None else "Classifying…"
        self.set_call(working, font=FONT_STATUS, busy=True)
        threading.Thread(target=self.classify_worker, args=(self.request_id, file_path), daemon=True).start()

    def classify_worker(self, request_id, file_path):
        try:
            with self.lock:
                if self.classifier is None:
                    if not os.path.exists(DEFAULT_PATH):
                        raise FileNotFoundError(
                            "No trained model yet. Run python -m bench.classifier first.")
                    self.classifier = Classifier.from_file()
                pred = self.classifier.predict(file_path)
            logger.info("%s -> %s (p_made %.3f)", os.path.basename(file_path), pred.label, pred.p_made)
            self.results.put((request_id, pred, None))
        except Exception as e:  # report any failure in the window instead of a dead thread
            logger.exception("could not classify %s", os.path.basename(file_path))
            self.results.put((request_id, None, e))

    def poll_results(self):
        while not self.results.empty():
            request_id, pred, err = self.results.get()
            if request_id != self.request_id:
                continue  # a newer clip was loaded since; drop the stale result
            if err is not None:
                self.set_call(f"Couldn't classify this clip: {err}", font=FONT_BODY)
            else:
                self.set_call(pred.label, f"{pred.confidence:.0%} sure", bg=CALL_COLORS[pred.label])
        self.after(100, self.poll_results)

    # --- playback ----------------------------------------------------------

    def render(self, frame):
        """Draw an RGB frame letterboxed into the video area, keeping its aspect ratio."""
        if frame is None:
            return
        w, h = self.video_label.winfo_width(), self.video_label.winfo_height()
        if w < 2 or h < 2:
            return
        fh, fw = frame.shape[:2]
        s = min(w / fw, h / fh)
        img = Image.fromarray(frame).resize((max(1, int(fw * s)), max(1, int(fh * s))), Image.BILINEAR)
        photo = ImageTk.PhotoImage(image=img)
        self.video_label.config(image=photo, text="")
        self.video_label.image = photo

    def show_frame(self):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                self.last_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.render(self.last_frame)
                self.pos = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                self.draw_seek()
                return True
        return False

    def draw_seek(self):
        c = self.seek
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if self.frames < 2 or w < 2:
            return
        r, y, thick = px(6), h // 2, px(4)
        x0, x1 = r, w - r
        x = x0 + (x1 - x0) * min(1.0, self.pos / (self.frames - 1))
        c.create_line(x0, y, x1, y, fill=TRACK, width=thick, capstyle=tk.ROUND)
        c.create_line(x0, y, x, y, fill=LINE, width=thick, capstyle=tk.ROUND)
        c.create_oval(x - r, y - r, x + r, y + r, fill=LINE, outline="")
        self.time_label.config(text=f"{clock(self.pos / self.fps)} / {clock(self.frames / self.fps)}")

    def seek_to(self, event):
        if self.cap is None or self.frames < 2:
            return
        r = px(6)
        frac = (event.x - r) / max(1, self.seek.winfo_width() - 2 * r)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, round(min(1.0, max(0.0, frac)) * (self.frames - 1)))
        self.show_frame()

    def on_space(self, event):
        # A focused button already handles Space itself
        if self.cap is not None and not isinstance(event.widget, tk.Button):
            self.toggle_play()

    def toggle_play(self):
        if self.is_playing:
            self.pause_video()
        else:
            self.play_video()

    def play_video(self):
        self.is_playing = True
        self.play_button.config(text="Pause")
        self.play_next_frame()

    def play_next_frame(self):
        if self.is_playing:
            ret = self.show_frame()
            if ret:
                # at the clip's own frame rate
                self.frame_job = self.master.after(max(1, round(1000 / self.fps)), self.play_next_frame)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop from the start
                if self.show_frame():
                    self.frame_job = self.master.after(max(1, round(1000 / self.fps)), self.play_next_frame)
                else:
                    self.pause_video()  # unreadable clip: stop instead of looping forever

    def pause_video(self):
        self.is_playing = False
        if self.frame_job is not None:
            self.master.after_cancel(self.frame_job)
            self.frame_job = None
        self.play_button.config(text="Play")


class App(TkinterDnD.Tk):
    def __init__(self):
        make_dpi_aware()
        super().__init__()
        global UI_SCALE
        UI_SCALE = self.winfo_fpixels("1i") / 96
        self.title("Free-throw classifier")
        # Open centred and a little high, small enough to clear the taskbar
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(px(800), int(sw * 0.9)), min(px(620), int(sh * 0.8))
        x, y = (sw - w) // 2, (sh - h) // 4
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(px(560), px(460))
        self.icons = [ImageTk.PhotoImage(basketball_icon(size)) for size in (64, 32, 16)]
        self.iconphoto(True, *self.icons)
        self.configure(bg=MAPLE)
        self.frame = VideoUploadFrame(self)
        self.build_menu()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)

    def build_menu(self):
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open clip…", accelerator="Ctrl+O", underline=0,
                              command=self.frame.upload_video)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", accelerator="Ctrl+Q", underline=0, command=self.quit_app)
        menubar.add_cascade(label="File", menu=file_menu, underline=0)
        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="About", underline=0, command=self.show_about)
        menubar.add_cascade(label="Help", menu=help_menu, underline=0)
        self.config(menu=menubar)
        self.bind("<Control-q>", lambda e: self.quit_app())

    def show_about(self):
        messagebox.showinfo(
            "About Free-throw classifier",
            "Free-throw classifier\n\n"
            "Labels a free-throw clip as made or missed with frozen CLIP-B/32 "
            "frame features and a logistic-regression probe.",
            parent=self)

    def report_callback_exception(self, exc_type, exc, tb):
        """Tk calls this when an event handler raises; log it instead of only printing to stderr."""
        logger.error("error in a Tk callback", exc_info=(exc_type, exc, tb))
        super().report_callback_exception(exc_type, exc, tb)

    def quit_app(self):
        self.frame.pause_video()
        if self.frame.cap is not None:
            self.frame.cap.release()
        self.destroy()


if __name__ == "__main__":
    bench_log.setup("gui", log_dir=bench_log.user_log_dir(), filename="gui.log")
    logger.info("starting")
    app = App()
    app.mainloop()

import queue
import threading
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import os
from tkinterdnd2 import DND_FILES, TkinterDnD
import cv2

from bench.classifier import DEFAULT_PATH, Classifier

RESULT_COLORS = {"Made": "#1E7B34", "Missed": "#A12622"}

class VideoUploadFrame(tk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.master = master
        self.pack(fill=tk.BOTH, expand=True)
        self.sand_color = '#C2B888'

        self.master.configure(bg=self.sand_color)

        # Create video display area
        self.video_label = tk.Label(self, bg='black')
        self.video_label.place(relx=0.5, rely=0.35, anchor="center", relwidth=0.8, relheight=0.56)

        # Create upload button
        self.upload_button = tk.Button(self, text="Upload Video", fg=self.sand_color, bg='white', command=self.upload_video)
        self.upload_button.place(relx=0.5, rely=0.78, anchor="center")

        # Create file name label
        self.file_label = tk.Label(self, text="", bg=self.sand_color)
        self.file_label.place(relx=0.5, rely=0.84, anchor="center")

        # Create prediction label
        self.result_label = tk.Label(self, text="", bg=self.sand_color, font=("Segoe UI", 16, "bold"))
        self.result_label.place(relx=0.5, rely=0.7, anchor="center")

        # Create playback control buttons
        self.play_button = tk.Button(self, text="Play", command=self.play_video, state=tk.DISABLED)
        self.play_button.place(relx=0.45, rely=0.91, anchor="center")
        
        self.pause_button = tk.Button(self, text="Pause", command=self.pause_video, state=tk.DISABLED)
        self.pause_button.place(relx=0.55, rely=0.91, anchor="center")

        # Configure drag and drop
        self.drop_target_register(DND_FILES)
        self.dnd_bind('<<Drop>>', self.drop)

        # Video playback variables
        self.video_path = None
        self.cap = None
        self.is_playing = False

        # Classification runs in a worker thread; results come back through a queue
        self.classifier = None
        self.request_id = 0
        self.results = queue.Queue()
        self.lock = threading.Lock()  # one model load / prediction at a time
        self.after(100, self.poll_results)

    def upload_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if file_path:
            self.process_video(file_path)

    def drop(self, event):
        # Tk wraps paths containing spaces in braces; splitlist unwraps them
        paths = self.tk.splitlist(event.data)
        file_path = paths[0] if paths else None
        if file_path:
            self.process_video(file_path)

    def process_video(self, file_path):
        self.video_path = file_path
        file_name = os.path.basename(file_path)
        self.file_label.config(text=f"Selected video: {file_name}")
        
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(file_path)
        self.show_frame()

        # Enable playback buttons
        self.play_button.config(state=tk.NORMAL)
        self.pause_button.config(state=tk.NORMAL)

        self.classify(file_path)

    def classify(self, file_path):
        self.request_id += 1
        first = self.classifier is None
        self.result_label.config(fg="black",
                                 text="Loading model and classifying…" if first else "Classifying…")
        threading.Thread(target=self.classify_worker, args=(self.request_id, file_path), daemon=True).start()

    def classify_worker(self, request_id, file_path):
        try:
            with self.lock:
                if self.classifier is None:
                    if not os.path.exists(DEFAULT_PATH):
                        raise FileNotFoundError("No trained model found. Run: python -m bench.classifier")
                    self.classifier = Classifier.from_file()
                pred = self.classifier.predict(file_path)
            self.results.put((request_id, pred, None))
        except Exception as e:  # report any failure in the window instead of a dead thread
            self.results.put((request_id, None, e))

    def poll_results(self):
        while not self.results.empty():
            request_id, pred, err = self.results.get()
            if request_id != self.request_id:
                continue  # a newer clip was loaded since; drop the stale result
            if err is not None:
                self.result_label.config(fg="black", text=f"Could not classify: {err}")
            else:
                self.result_label.config(fg=RESULT_COLORS[pred.label],
                                         text=f"{pred.label} ({pred.confidence:.0%} confident)")
        self.after(100, self.poll_results)

    def show_frame(self):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                img = img.resize((int(self.video_label.winfo_width()), int(self.video_label.winfo_height())))
                photo = ImageTk.PhotoImage(image=img)
                self.video_label.config(image=photo)
                self.video_label.image = photo
                return True
        return False

    def play_video(self):
        self.is_playing = True
        self.play_next_frame()

    def play_next_frame(self):
        if self.is_playing:
            ret = self.show_frame()
            if ret:
                self.master.after(33, self.play_next_frame)  # ~30 fps
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
                self.play_next_frame()

    def pause_video(self):
        self.is_playing = False

# Main application class
class App(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("Basketball Shot Classifier")
        self.geometry("800x600")
        
        self.frame = VideoUploadFrame(self)

if __name__ == "__main__":
    app = App()
    app.mainloop()
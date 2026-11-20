from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

from detector import RTDETRDetector, Renderer


DEFAULT_MODEL = Path(__file__).parent / "models" / "rtdetr_model.pt"


class AutoGuardApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Detection Portal")
        self.root.geometry("1180x720")
        self.root.minsize(980, 620)
        self.root.configure(bg="#f4f7fb")

        self.detector: RTDETRDetector | None = None
        self.renderer = Renderer()
        self.confidence = tk.DoubleVar(value=0.50)
        self.source_running = False
        self.capture: cv2.VideoCapture | None = None
        self.latest_upload: Path | None = None
        self.history_channels: set[str] = set()
        self.history_events: list[tuple[str, str, str, int, str]] = []

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=28, pady=(18, 20))

        upload_tab = tk.Frame(notebook, bg="#f4f7fb")
        live_tab = tk.Frame(notebook, bg="#f4f7fb")
        history_tab = tk.Frame(notebook, bg="#f4f7fb")
        notebook.add(upload_tab, text="  Upload Detection  ")
        notebook.add(live_tab, text="  Live RTSP Camera  ")
        notebook.add(history_tab, text="  History  ")

        self._create_upload_tab(upload_tab)
        self._create_live_tab(live_tab)
        self._create_history_tab(history_tab)

    def _create_upload_tab(self, parent: tk.Frame) -> None:
        cards = tk.Frame(parent, bg="#f4f7fb")
        cards.pack(fill="both", expand=True, pady=16)

        left = tk.Frame(cards, bg="#ffffff", highlightbackground="#dde3ec", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        tk.Label(left, text="Upload Detection", bg="#ffffff", fg="#1f2937", font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=24, pady=(20, 12))

        drop = tk.Frame(left, bg="#fdfefe", highlightbackground="#8da7c7", highlightthickness=1, height=220)
        drop.pack(fill="x", padx=24)

        tk.Label(drop, text="☁", bg="#fdfefe", fg="#5574a7", font=("Segoe UI", 30)).pack(pady=(42, 8))
        tk.Label(drop, text="Drag and drop vehicle damage images or videos here", bg="#fdfefe", fg="#30343b", font=("Segoe UI", 10)).pack()
        tk.Label(drop, text="(JPG, PNG, MP4)", bg="#fdfefe", fg="#30343b", font=("Segoe UI", 9)).pack(pady=(4, 10))
        tk.Button(drop, text="Choose file", command=self.choose_upload, bg="#edf3ff", fg="#315b9b", relief="flat", padx=14, pady=6, cursor="hand2").pack()

        controls = tk.Frame(left, bg="#ffffff")
        controls.pack(fill="x", padx=24, pady=(18, 12))

        tk.Label(controls, text="Active Model:", bg="#ffffff", fg="#30343b", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
        model_name = "RT-DETR (Production)" if DEFAULT_MODEL.exists() else "RT-DETR (Model not loaded)"
        model_label = ttk.Combobox(controls, values=[model_name], state="readonly", width=34)
        model_label.set(model_name)
        model_label.grid(row=1, column=0, sticky="w", pady=(5, 10))

        tk.Label(controls, text="Confidence Threshold:", bg="#ffffff", fg="#30343b", font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w")
        scale_row = tk.Frame(controls, bg="#ffffff")
        scale_row.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        tk.Scale(scale_row, from_=0.05, to=0.95, resolution=0.05, orient="horizontal", variable=self.confidence, length=280, showvalue=False, troughcolor="#d8e3f3", highlightthickness=0).pack(side="left")
        self.confidence_label = tk.Label(scale_row, text="0.50", bg="#ffffff", fg="#30343b")
        self.confidence_label.pack(side="left", padx=8)
        self.confidence.trace_add("write", lambda *_: self.confidence_label.config(text=f"{self.confidence.get():.2f}"))

        tk.Button(controls, text="Run Detection", command=self.run_upload, bg="#316ac5", fg="#ffffff", relief="flat", font=("Segoe UI", 9, "bold"), padx=22, pady=10, cursor="hand2").grid(row=3, column=1, padx=(20, 0), sticky="e")
        controls.columnconfigure(1, weight=1)

        right = tk.Frame(cards, bg="#ffffff", highlightbackground="#dde3ec", highlightthickness=1, width=400)
        right.pack(side="left", fill="both", padx=(12, 0))
        right.pack_propagate(False)

        tk.Label(right, text="Quick Live RTSP Stream", bg="#ffffff", fg="#1f2937", font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=20, pady=(20, 14))

        source_box = tk.Frame(right, bg="#ffffff", highlightbackground="#dde3ec", highlightthickness=1)
        source_box.pack(fill="x", padx=20)
        tk.Label(source_box, text="RTSP URL / Camera index", bg="#ffffff", fg="#7a8290", font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(10, 4))
        self.source_entry = tk.Entry(source_box, font=("Segoe UI", 10), relief="flat")
        self.source_entry.insert(0, "0")
        self.source_entry.pack(fill="x", padx=12, pady=(0, 10), ipady=7)

        status_row = tk.Frame(right, bg="#ffffff")
        status_row.pack(fill="x", padx=20, pady=14)
        tk.Label(status_row, text="●", fg="#27a85a", bg="#ffffff", font=("Segoe UI", 9)).pack(side="left")
        tk.Label(status_row, text="  Ready", fg="#667085", bg="#ffffff", font=("Segoe UI", 9)).pack(side="left")
        self.live_button = tk.Button(status_row, text="Connect", command=self.toggle_live, bg="#eef3fa", fg="#44546a", relief="flat", padx=16, pady=6, cursor="hand2")
        self.live_button.pack(side="right")

        self.preview = tk.Label(right, text="Camera preview", bg="#edf1f6", fg="#8a94a3", font=("Segoe UI", 10))
        self.preview.pack(padx=20, pady=(4, 16), fill="both", expand=True)

    def _create_live_tab(self, parent: tk.Frame) -> None:
        tk.Label(parent, text="Live Camera", bg="#f4f7fb", fg="#1f2937", font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=6, pady=(16, 8))
        self.live_full = tk.Label(parent, text="Connect to a webcam or RTSP stream from the Upload tab", bg="#dfe6ef", fg="#667085", font=("Segoe UI", 11))
        self.live_full.pack(fill="both", expand=True, padx=6, pady=(0, 6))

    def _create_history_tab(self, parent: tk.Frame) -> None:
        header = tk.Frame(parent, bg="#f4f7fb")
        header.pack(fill="x", pady=(18, 10))
        tk.Label(header, text="Detection History", bg="#f4f7fb", fg="#1f2937", font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(header, text="Channel", bg="#f4f7fb", fg="#667085", font=("Segoe UI", 9)).pack(side="right", padx=(0, 8))
        self.channel_filter = ttk.Combobox(header, values=["All channels"], state="readonly", width=18)
        self.channel_filter.set("All channels")
        self.channel_filter.pack(side="right")
        self.channel_filter.bind("<<ComboboxSelected>>", self.filter_history_channel)

        columns = ("time", "channel", "source", "persons", "status")
        self.history = ttk.Treeview(parent, columns=columns, show="headings", height=18)
        for column, heading, width in (("time", "Time", 150), ("channel", "Channel", 120), ("source", "Source", 430), ("persons", "Persons", 100), ("status", "Status", 150)):
            self.history.heading(column, text=heading)
            self.history.column(column, width=width)
        self.history.pack(fill="both", expand=True)

    def filter_history_channel(self, _event=None) -> None:
        selected = self.channel_filter.get()

        def rebuild() -> None:
            for iid in self.history.get_children():
                self.history.delete(iid)
            for event in self.history_events:
                event_time, event_channel, source, persons, status = event
                if selected == "All channels" or event_channel == selected:
                    self.history.insert("", "end", values=(event_time, event_channel, source, persons, status))

        self.root.after(0, rebuild)

    def update_history_channel(self, channel: str, source: str, persons: int, status: str) -> None:
        event = (time.strftime("%H:%M:%S"), channel, source, persons, status)

        def insert_row() -> None:
            self.history_events.insert(0, event)
            self.history_channels.add(channel)
            channels = ["All channels"] + sorted(self.history_channels)
            self.channel_filter.configure(values=channels)
            self.filter_history_channel()

        self.root.after(0, insert_row)

    def ensure_detector(self) -> RTDETRDetector:
        if self.detector is not None:
            return self.detector
        detector = RTDETRDetector(DEFAULT_MODEL, conf_threshold=self.confidence.get(), imgsz=480)
        detector.load()
        self.detector = detector
        return detector

    def choose_upload(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Images and videos", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov")])
        if not path:
            return
        self.latest_upload = Path(path)
        frame = cv2.imread(str(path))
        if frame is not None:
            self.show_frame(frame, self.preview)

    def run_upload(self) -> None:
        if self.latest_upload is None:
            self.choose_upload()
        if self.latest_upload is None:
            return

        def process() -> None:
            try:
                detector = self.ensure_detector()
                detector.conf_threshold = self.confidence.get()
                frame = cv2.imread(str(self.latest_upload))
                if frame is None:
                    cap = cv2.VideoCapture(str(self.latest_upload))
                    ok, frame = cap.read()
                    cap.release()
                    if not ok:
                        raise RuntimeError("Could not read the selected file")

                detections = detector.detect_persons(frame)
                display = self.renderer.draw(frame, detections, 0.0, detector.status.value, "File", detector.device)
                self.root.after(0, lambda: self.show_frame(display, self.preview))
                self.update_history_channel("Upload", self.latest_upload.name, len(detections), "Completed")
            except Exception as exc:
                self.update_history_channel("Upload", str(self.latest_upload), 0, f"Error: {exc}")

        threading.Thread(target=process, daemon=True).start()

    def set_live_button(self, running: bool) -> None:
        def update_button() -> None:
            self.live_button.configure(
                text="Stop" if running else "Connect",
                bg="#fde8e8" if running else "#eef3fa",
                fg="#b42318" if running else "#44546a",
            )
        self.root.after(0, update_button)

    def toggle_live(self) -> None:
        if self.source_running:
            self.source_running = False
            self.set_live_button(False)
            raw = self.source_entry.get().strip()
            channel = f"Camera {raw}" if raw.isdigit() else "RTSP Stream"
            self.update_history_channel(channel, raw, 0, "Disconnected")
            return

        raw = self.source_entry.get().strip()
        source = int(raw) if raw.isdigit() else raw
        channel = f"Camera {raw}" if raw.isdigit() else "RTSP Stream"
        self.source_running = True
        self.set_live_button(True)

        def process() -> None:
            try:
                detector = self.ensure_detector()
                detector.conf_threshold = self.confidence.get()
                self.capture = cv2.VideoCapture(source)
                if not self.capture.isOpened():
                    raise RuntimeError("Could not open webcam or RTSP stream")

                self.update_history_channel(channel, raw, 0, "Connected")
                last_history_time = 0.0
                frame_times: list[float] = []
                while self.source_running:
                    ok, frame = self.capture.read()
                    if not ok:
                        time.sleep(0.05)
                        continue

                    now = time.perf_counter()
                    frame_times.append(now)
                    frame_times = [timestamp for timestamp in frame_times if now - timestamp <= 1.0]
                    detections = detector.detect_persons(frame)
                    display = self.renderer.draw(frame, detections, float(len(frame_times)), detector.status.value, "Connected", detector.device)
                    self.root.after(0, lambda image=display: self.show_frame(image, self.preview))
                    self.root.after(0, lambda image=display: self.show_frame(image, self.live_full))

                    if now - last_history_time >= 2.0:
                        last_history_time = now
                        self.update_history_channel(channel, raw, len(detections), "Live")
            except Exception as exc:
                self.source_running = False
                self.set_live_button(False)
                self.update_history_channel(channel, raw, 0, f"Error: {exc}")
                self.root.after(0, lambda: self.preview.config(text=f"Connection error: {exc}", image=""))
                self.root.after(0, lambda: self.live_full.config(text=f"Connection error: {exc}", image=""))
            finally:
                if self.capture is not None:
                    self.capture.release()
                self.capture = None
                self.source_running = False
                self.set_live_button(False)

        threading.Thread(target=process, daemon=True).start()

    def show_frame(self, frame: cv2.typing.MatLike, widget: tk.Widget) -> None:
        height = 300 if widget == self.preview else 520
        h, w = frame.shape[:2]
        width = max(320, int(w * height / h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        widget.configure(image=photo, text="")
        if widget == self.preview:
            self.preview_photo = photo
        else:
            self.live_photo = photo


def main() -> None:
    root = tk.Tk()
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TNotebook", background="#f4f7fb", borderwidth=0)
    style.configure("TNotebook.Tab", padding=(18, 10), font=("Segoe UI", 10), background="#edf1f6", foreground="#536173")
    style.map("TNotebook.Tab", background=[("selected", "#ffffff")], foreground=[("selected", "#316ac5")])
    app = AutoGuardApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (setattr(app, "source_running", False), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()

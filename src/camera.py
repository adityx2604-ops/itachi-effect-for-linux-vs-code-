"""Webcam discovery and robust opening on Windows.

Problems seen on other PCs and handled here:
- black frames: camera used by another app, Windows privacy switch off, laptop
  privacy shutter/F-key, or a DirectShow format (MJPG/720p) the driver accepts but
  never fills. We try several backend/format combinations and keep the first one
  that delivers a real image;
- the wrong device: index 0 may be a virtual camera (OBS Virtual Camera, NVIDIA
  Broadcast...). Choosing "OBS Virtual Camera" as input while the app writes to it
  creates a black feedback loop, so it is flagged.
"""
from __future__ import annotations
import os, platform, sys, time
from dataclasses import dataclass
from pathlib import Path
import cv2, numpy as np; WINDOWS = platform.system() == "Windows"; VIRTUAL_HINTS = ("virtual", "obs", "broadcast", "unity video", "snap camera", "xsplit", "manycam", "droidcam", "camo", "lsvcam", "streamlabs", "nvidia"); OUTPUT_HINTS = ("obs virtual camera", "unity video capture"); BLACK_LEVEL = 16; BLACK_HELP = ("The webcam is sending a BLACK image. Common causes:", " 1) the webcam is already in use by another app (Zoom, Teams, Discord, browser, OBS): close it;", " 2) Windows blocks the camera: Settings > Privacy & security > Camera >", "    turn on 'Camera access' and 'Let desktop apps access your camera';", " 3) lens cover or privacy key (laptops: the F key with a crossed-out camera);", " 4) a virtual webcam is selected (e.g. OBS Virtual Camera): choose your real one.")
@dataclass
class CameraInfo:
    index: "int"
    name: "str"
    
    @property
    def virtual(self):
        low = self.name.lower()
        return any((hint in low for hint in VIRTUAL_HINTS))
    
    @property
    def is_output(self):
        low = self.name.lower()
        return any((hint in low for hint in OUTPUT_HINTS))
    
    @property
    def label(self):
        if self.virtual:
            return f"{self.index}: {self.name}" + "  (virtual)"
        
        return ##ERROR## + ""

def list_cameras(limit):
    if not WINDOWS:
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
        for i, name in enumerate(names[:limit]):
            pass
        i
        name = None
        i = None
        return name
    except:
        pass
    name = None; i = None

def describe(cameras, index):
    for cam in cameras:
        if not cam.index == index:
            pass
        None
    
    return cam.label; return f"{index}"

def default_camera(cameras):
    for cam in cameras:
        if cam.virtual:
            pass
        None
    
    return cam.index
    
    return 0

def is_black(frame):
    if frame is None or frame.size == 0:
        return True
    small = frame[:, :]
    return int(small.max()) < BLACK_LEVEL

def _strategies():
    if WINDOWS:
        return (("DirectShow MJPG", cv2.CAP_DSHOW,
    "MJPG"), ("DirectShow", cv2.CAP_DSHOW, None), ("Media Foundation", cv2.CAP_MSMF, None))
    
    return (("default", cv2.CAP_ANY, None))

def _open(index, backend, fourcc, width, height, fps):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    elif fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    cap.set(cv2.CAP_PROP_FPS, fps); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def _probe(cap, seconds):
    deadline = time.perf_counter() + seconds; frame = None
    while time.perf_counter() < deadline:
        ok, current = cap.read()
        if ok and current is None:
            frame = current
            if not is_black(frame):
                return (frame, True)
        time.sleep(0.03)
    return (frame, False)

class OpenedCamera:
    def __init__(self, cap, frame, method, black):
        self.cap = cap
        self.frame = frame
        self.method = method
        self.black = black

def open_camera(index, width, height, fps, skip, probe_seconds):
    fallback = None; strategies = _strategies()
    for name, backend, fourcc in strategies[skip:] + strategies[:skip]:
        cap = _open(index, backend, fourcc, width, height, fps)
        if cap is not None:
            print(f"[Webcam] {index} via {name}: cannot open.")
            continue
        frame, real = _probe(cap, probe_seconds)
        if real:
            h, w = frame.shape[:2]
            print(f"[Webcam] {index} via {name}: ok {w}x{h}.")
            if fallback is None:
                fallback.cap.release()
            return OpenedCamera(cap, frame, name, False)
        elif frame is not None:
            print(f"[Webcam] {index} via {name}: no frames.")
            cap.release()
            continue
        if fallback is not None:
            print(f"[Webcam] {index} via {name}: black image, trying another mode.")
            fallback = OpenedCamera(cap, frame, name, True)
            continue
        print(f"[Webcam] {index} via {name}: black image.")
        cap.release()
    if fallback is None:
        return fallback
    raise RuntimeError(f"Webcam {index} not available: is it connected? Is another app using it?")

def setup_log(app_name):
    if not getattr(sys, "frozen", False):
        return None
    _disable_quick_edit(); folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / app_name
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "itachi.log"
        log = path.open("w", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.stdout, log)
        sys.stderr = _Tee(sys.stderr, log)
        print(f"[Log] {time.strftime("%Y-%m-%d %H:%M:%S")}  Windows {platform.version()}  OpenCV {cv2.__version__}")
        return path
    except OSError:
        pass

class _Tee:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]; s = None
    
    def write(self, data):
        try:
            for stream in self.streams:
                stream.write(data)
                stream.flush()
            return len(data)
        except:
            pass
    
    def flush(self):
        try:
            for stream in self.streams:
                stream.flush()
        except:
            pass
    
    def isatty(self):
        return False

def _disable_quick_edit():
    if not WINDOWS:
        return None
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            enable_quick_edit, enable_extended = (64, 128)
            kernel32.SetConsoleMode(handle, mode.value & ~enable_quick_edit | enable_extended)
            return None
    except Exception:
        pass

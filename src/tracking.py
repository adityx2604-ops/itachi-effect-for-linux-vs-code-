"""MediaPipe trackers: person segmentation, chest hand seal and iris/eyelids."""
from __future__ import annotations
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision; MODEL_DIR = (Path(__file__).resolve().parent) / "models"; SEGMENTER_MODEL = MODEL_DIR / "selfie_segmenter_landscape.tflite"; HAND_MODEL = MODEL_DIR / "hand_landmarker.task"; FACE_MODEL = MODEL_DIR / "face_landmarker.task"

EYES = (dict(corners=(33, 133), upper=159, lower=145),
    
    dict(corners=(362, 263), upper=386, lower=374)); IRISES = ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477)))
class _Clock:
    """Strictly increasing millisecond timestamps for VIDEO-mode tasks."""
    def __init__(self):
        self.last = -1
    
    def __call__(self, ms):
        self.last = max(ms, (self.last) + 1)
        return self.last

def to_mp(frame_bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

class Segmenter:
    def __init__(self):
        options = vision.ImageSegmenterOptions(base_options=mp_python.BaseOptions(model_asset_path=str(SEGMENTER_MODEL)), running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True, output_category_mask=False); self.task = vision.ImageSegmenter.create_from_options(options); self.clock = _Clock(); self.history = []
    
    def __call__(self, frame_bgr, ms, width, height, dilate_frac):
        sw = 512; sh = max(16, round(sw * height / width)); small_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (sw,
    sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB); image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
        
        result = self.task.segment_for_video(image, self.clock(ms))
        
        if not result.confidence_masks:
            small = np.zeros((sh, sw), np.float32)
        
        else:
            small = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
        self.history = (self.history + [small])[-3:]
        
        steady = np.max(np.stack(self.history), axis=0); sh, sw = small.shape
        
        k = max(3, min(25, int(round(sw * dilate_frac)) * 2 + 1))  # cap ~25px
        
        dil = cv2.dilate((steady > 0.25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        
        dil = cv2.GaussianBlur(dil.astype(np.float32), (0, 0), k / 4); dil = np.clip(dil * 1.6, 0, 1); soft = np.clip((cv2.GaussianBlur(small, (0, 0), 0.7) - 0.15) / 0.65, 0.0, 1.0)
        
        dil = np.maximum(dil, soft)
        
        mask = cv2.resize(soft, (width,
    height), interpolation=cv2.INTER_LINEAR); dil = cv2.resize(dil, (width,
    height), interpolation=cv2.INTER_LINEAR)
        return (mask, dil)
    
    def close(self):
        self.task.close()

def _largest_person(mask):
    binary = (mask > 0.48).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count < 2:
        return None
    comp = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[comp])
    if area < mask.size * 0.025 or w < 20 or h < 35:
        return None
    return (x, y, w, h)

def hands_touch_at_chest(hands, mask):
    """'Bye' wave: at least one open hand with fingers extended."""
    if not hands:
        return False
    for hand in hands:
        if len(hand) < 21:
            continue
        extended = 0
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            if hand[tip].y < hand[pip].y - 0.008:
                extended += 1
        if extended >= 4:
            return True
    return False

class HandSeal:
    """Hand landmarks (VIDEO) with a cropped IMAGE retry for overlapping hands."""
    def __init__(self):
        opts = vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)), running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.35, min_tracking_confidence=0.45); self.video = vision.HandLandmarker.create_from_options(opts)
        
        self.image = vision.HandLandmarker.create_from_options(replace(opts, running_mode=vision.RunningMode.IMAGE))
        
        self.clock = _Clock(); self.next_retry = 0; self.last_hand_count = 0; self.last_landmarks = []
    
    def __call__(self, image, ms, mask):
        hands = self.video.detect_for_video(image, self.clock(ms)).hand_landmarks
        self.last_hand_count = len(hands)
        self.last_landmarks = hands
        if hands_touch_at_chest(hands, mask):
            return True
        if ms < self.next_retry:
            return False
        self.next_retry = ms + 170
        rgb = image.numpy_view()
        x1 = round(image.width * 0.18)
        x2 = round(image.width * 0.82)
        y1 = round(image.height * 0.16)
        y2 = round(image.height * 0.95)
        crop = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb[y1:y2, x1:x2]))
        recovered = self.image.detect(crop).hand_landmarks
        self.last_hand_count = max(self.last_hand_count, len(recovered))
        mapped = [[SimpleNamespace(x=(x1 + p.x * crop.width) / image.width,
                                   y=(y1 + p.y * crop.height) / image.height)
                   for p in hand] for hand in recovered]
        return hands_touch_at_chest(mapped, mask)

    def close(self):
        self.video.close(); self.image.close()

@dataclass
class GestureGate:
    """Fire once per seal; the hands must part for a moment before re-arming."""
    armed: "bool" = True
    release_started: "float | None" = None
    
    def update(self, pose, now):
        if not pose:
            if self.release_started is None:
                self.release_started = now
            if now - (self.release_started) >= 0.3:
                self.armed = True
            return False
        self.release_started = None
        if self.armed:
            self.armed = False
            return True
        return False
    
    def reset(self, armed):
        self.armed = armed; self.release_started = None

class EyeTracker:
    """Iris centre/radius + eyelid geometry from FaceLandmarker (478 pts)."""
    def __init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        self.task = vision.FaceLandmarker.create_from_options(opts)
        self.clock = _Clock()
        self.smoothed = None
        self.face_center = None
        self.misses = 0

    def __call__(self, image, ms):
        result = self.task.detect_for_video(image, self.clock(ms))
        if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
            self.misses += 1
            if self.misses > 4:
                return None
            return self.smoothed
        self.misses = 0
        lm = result.face_landmarks[0]
        w, h = image.width, image.height
        specs = (
            (33, 133, 159, 145, 468, (469, 470, 471, 472)),
            (362, 263, 386, 374, 473, (474, 475, 476, 477)),
        )
        eyes = []
        for c1, c2, up, lo, ic, ring in specs:
            ax, ay = lm[c1].x * w, lm[c1].y * h
            bx, by = lm[c2].x * w, lm[c2].y * h
            cx, cy = (ax + bx) * 0.5, (ay + by) * 0.5
            half_width = max(1.0, math.hypot(bx - ax, by - ay) * 0.5)
            angle = math.atan2(by - ay, bx - ax)
            ix, iy = lm[ic].x * w, lm[ic].y * h
            radii = [math.hypot(lm[r].x * w - ix, lm[r].y * h - iy) for r in ring]
            radius = max(2.0, sum(radii) / len(radii) * 1.15)
            upper = max(2.0, cy - lm[up].y * h)
            lower = max(2.0, lm[lo].y * h - cy)
            eyes.append(dict(iris=(ix, iy), radius=radius, center=(cx, cy),
                             half_width=half_width, angle=angle,
                             upper=upper, lower=lower))
        self.smoothed = eyes
        return eyes

    def close(self):
        self.task.close()

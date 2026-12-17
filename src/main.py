"""Itachi Cam 3D — Linux port."""
from __future__ import annotations
import argparse, time
import cv2
import numpy as np

from renderer import Renderer
from effect import ItachiEffect, QUALITY, TOTAL, APPEAR_SPEED
from tracking import Segmenter, HandSeal, EyeTracker, GestureGate, to_mp
from audio import SoundPlayer

WINDOW = "Itachi Cam 3D"
CALIBRATION_SECONDS = 4.0
SAMPLE_SECONDS = 0.6


def parse_args():
    ap = argparse.ArgumentParser(description="Itachi 3D crow effect")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", choices=list(QUALITY), default="high")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--virtual-device", default="/dev/video10")
    ap.add_argument("--gesture-debug", action="store_true")
    return ap.parse_args()


def hud_text(img, text):
    if not text:
        return img
    out = img.copy()
    scale = max(0.5, out.shape[0] / 720 * 0.8)
    org = (20, out.shape[0] - 20)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(scale * 2) + 3, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (230, 230, 240), max(1, int(scale * 2)), cv2.LINE_AA)
    return out


def main():
    args = parse_args()
    q = QUALITY[args.quality]

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        raise SystemExit(f"[!] Camera {args.camera} not available")

    vcam = None
    if args.virtual_device:
        try:
            import pyvirtualcam
            vcam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=int(args.fps), device=args.virtual_device)
            print(f"[Itachi] Virtual camera: {vcam.device}")
        except Exception as e:
            print(f"[Itachi] Virtual camera unavailable ({e}) — preview only")
            vcam = None

    renderer = Renderer(args.width, args.height, q.supersample, q.msaa, q.motion_samples)
    print(f"[Itachi] GPU: {renderer.ctx.info['GL_RENDERER']}  quality={args.quality}")

    segmenter = Segmenter()
    hands = HandSeal()
    eyes_tracker = EyeTracker()
    gate = GestureGate()
    sound = SoundPlayer(not args.no_sound)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(args.width, 1280), min(args.height, 720))

    phase = "calibrating"
    phase_started = time.perf_counter()
    samples = []
    plate = None
    effect = None
    mask = None
    dilated = None
    face_center = None
    last_check = 0.0
    last_debug = 0.0
    show_hud = not args.no_hud
    t_start = time.perf_counter()
    last_frame_t = t_start
    fps_est = args.fps

    print(f"[Itachi] Step out of frame for {int(CALIBRATION_SECONDS)}s: capturing background.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01); continue
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != args.width or frame.shape[0] != args.height:
                frame = cv2.resize(frame, (args.width, args.height))

            now = time.perf_counter()
            dt = now - last_frame_t
            last_frame_t = now
            if dt > 0:
                fps_est = fps_est * 0.9 + 0.1 / dt
            ms = int((now - t_start) * 1000)

            status = ""
            output = frame

            if phase == "calibrating":
                elapsed = now - phase_started
                if elapsed >= CALIBRATION_SECONDS - SAMPLE_SECONDS:
                    samples.append(frame.copy())
                if elapsed >= CALIBRATION_SECONDS and samples:
                    plate = np.median(np.stack(samples[-20:]), axis=0).astype(np.uint8)
                    samples.clear()
                    renderer.upload_plate(plate)
                    phase = "ready"
                    gate.reset(True)
                    print("[Itachi] Background ready. Hands together at chest to vanish.")
                output = frame
                status = f"CAPTURING BACKGROUND: step out ({max(0, int(CALIBRATION_SECONDS - elapsed))}s)"

            elif phase in ("ready", "vanished"):
                need_check = (now - last_check) >= 0.085
                if phase == "vanished" or need_check:
                    mask, dilated = segmenter(frame, ms, args.width, args.height, 0.09)
                if need_check:
                    last_check = now
                    pose = hands(to_mp(frame), ms, mask)
                    if args.gesture_debug and now - last_debug > 1.0:
                        last_debug = now
                        print(f"[Debug] hands={hands.last_hand_count} seal={pose}")
                    if gate.update(pose, now):
                        appearing = (phase == "vanished")
                        try:
                            effect = ItachiEffect(renderer, frame, mask, q, face_center, None)
                            phase_started = now
                            phase = "appearing" if appearing else "disappearing"
                            sound.play("appear" if appearing else "disappear")
                            print("[Itachi] Appearing." if appearing else "[Itachi] Dispersing into crows.")
                        except ValueError:
                            effect = None
                if phase == "ready":
                    output = frame
                    status = "READY: hands together at chest (or V) to vanish"
                else:
                    renderer.upload_frame(frame, mask, dilated)
                    renderer.render_birds([])
                    u = {'u_tau': float(TOTAL), 'u_ink_lead': 0.42, 'u_grade': 0.0, 'u_flash': 0.0,
                         'u_eye_on': 0.0, 'u_eye_morph': 0.0, 'u_eye_spin': 0.0, 'u_live_plate': 0.0,
                         'u_shake_x': 0.0, 'u_shake_y': 0.0, 'u_chroma': 0.0,
                         'u_eye': np.zeros((2, 4), np.float32), 'u_lid': np.zeros((2, 4), np.float32),
                         'u_lid_h': np.zeros((2, 2), np.float32)}
                    output = renderer.composite(u)
                    status = "INVISIBLE: hands together at chest (or R) to reappear"

            elif phase in ("disappearing", "appearing"):
                appearing = (phase == "appearing")
                age = now - phase_started
                tau = (TOTAL - age * APPEAR_SPEED) if appearing else age
                mask, dilated = segmenter(frame, ms, args.width, args.height, 0.09)
                eyes = eyes_tracker(to_mp(frame), ms)
                if effect is not None:
                    output = effect.render(tau, -1.0 if appearing else 1.0, frame, mask, dilated, eyes, False, True, now - t_start, fps_est)
                else:
                    output = frame
                status = ""
                done = (tau <= 0) if appearing else (tau >= TOTAL)
                if done:
                    phase = "ready" if appearing else "vanished"
                    gate.reset(False)
                    if appearing:
                        output = frame; effect = None

            if vcam is not None:
                vcam.send(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            cv2.imshow(WINDOW, hud_text(output, status) if show_hud else output)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            elif key == ord(' '):
                phase = "calibrating"; phase_started = time.perf_counter(); samples.clear()
                effect = None; sound.stop()
                print("[Itachi] New background: step out of frame.")
            elif key == ord('v') and phase == "ready":
                try:
                    effect = ItachiEffect(renderer, frame, mask, q, face_center, None)
                    phase_started = time.perf_counter(); phase = "disappearing"; sound.play("disappear")
                except ValueError: pass
            elif key == ord('r') and phase == "vanished":
                try:
                    effect = ItachiEffect(renderer, frame, mask, q, face_center, None)
                    phase_started = time.perf_counter(); phase = "appearing"; sound.play("appear")
                except ValueError: pass
            elif key == ord('h'):
                show_hud = not show_hud
    finally:
        if vcam is not None: vcam.close()
        cap.release()
        segmenter.close(); hands.close(); eyes_tracker.close(); renderer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

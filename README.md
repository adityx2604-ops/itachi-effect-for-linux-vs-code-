# ItachiCam 3D — Linux port

3D crow substitution effect on webcam (ported from ItachiCam.exe).

## run
    cd src
    python3 main.py --camera 0 --quality high

## controls
    open hand (4+ fingers) = vanish / reappear (toggle, lower hand ~0.5s to re-arm)
    V = vanish   R = reappear   SPACE = recapture background
    H = toggle HUD   Q / ESC = quit

## pipeline
    webcam -> MediaPipe Segmenter / HandSeal / EyeTracker / GestureGate
           -> ItachiEffect (120 crows + 130 feathers, 5s timeline)
           -> Renderer (moderngl, 5 GLSL 3.30 shaders)
           -> preview + /dev/video10 (ItachiCam virtual cam)

## requirements
    pip install --break-system-packages moderngl opencv-python mediapipe numpy pyvirtualcam
    modprobe v4l2loopback video_nr=10 card_label="ItachiCam" exclusive_caps=0   # optional virtual cam

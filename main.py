"""Hand Tracking Efek Gestur v3 - semua efek DI BELAKANG badan user.

Pakai MediaPipe HandLandmarker + ImageSegmenter (selfie) supaya efek
(lampu club, asap konser, hujan hati, badai) tampil di latar, wajah dan
badan user tetap bersih di depan.

Gestur:
- Metal (jempol+telunjuk+kelingking): lampu club menyapu + semburan asap
  konser dari bawah + laser ujung jari
- Jempol bawah: latar gelap mendung, hujan deras + petir (user tidak ikut gelap)
- Love dua tangan: hati memantul naik dari jari + aura hati di belakang badan
- Telunjuk atas: petir dari ujung telunjuk
- Dua telapak terbuka: aura api di tepi layar
Q = keluar. Model diunduh otomatis saat pertama jalan.
"""
import math
import os
import random
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
               (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
COLORS = [(255,0,255),(0,255,255),(0,255,0),(255,255,0),(0,128,255),(255,0,128)]


def ensure_models():
    for name, url in MODELS.items():
        path = os.path.join(BASE, name)
        if not os.path.exists(path):
            print(f"Mengunduh {name} ...")
            urllib.request.urlretrieve(url, path)


def fingers_up(lm, label):
    up = set()
    if (label == "Right" and lm[4].x < lm[3].x) or (label != "Right" and lm[4].x > lm[3].x):
        up.add("jempol")
    for name, tip in [("telunjuk",8),("tengah",12),("manis",16),("kelingking",20)]:
        if lm[tip].y < lm[tip-2].y:
            up.add(name)
    return up


def gesture_of(lm, label):
    up = fingers_up(lm, label)
    if lm[4].y > lm[0].y + 0.12 and lm[4].y > lm[3].y and not (up - {"jempol"}):
        return "Jempol bawah"
    if up == {"jempol","telunjuk","kelingking"}:
        return "Metal"
    if up == {"telunjuk"}:
        return "Telunjuk atas"
    if len(up) == 5:
        return "Telapak terbuka"
    return None


def draw_heart(img, cx, cy, size, color):
    pts = []
    for t in np.linspace(0, 2*math.pi, 40):
        x = 16*math.sin(t)**3
        y = 13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t)
        pts.append([int(cx+x*size/16), int(cy-y*size/16)])
    cv2.fillPoly(img, [np.array(pts)], color)


def lightning(img, start, length=260):
    x, y = start
    pts = [(x, y)]
    for _ in range(8):
        x += random.randint(-28, 28); y += length//8
        pts.append((x, y))
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (255,255,255), 3)
        cv2.line(img, a, b, (255,255,0), 1)


def bloom(img, strength=0.85):
    """Glow: blur terang ditambahkan ke gambar."""
    glow = cv2.GaussianBlur(img, (0, 0), 9)
    return cv2.addWeighted(img, 1.0, glow, strength, 0)


def main():
    ensure_models()
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(BASE,"hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.7, min_tracking_confidence=0.7)
    seg_opts = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(BASE,"selfie_segmenter.tflite")),
        running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True)

    cap = cv2.VideoCapture(0)
    hearts, rain, smoke, sparks, confetti, splashes = [], [], [], [], [], []
    ts = 0
    with vision.HandLandmarker.create_from_options(hand_opts) as landmarker, \
         vision.ImageSegmenter.create_from_options(seg_opts) as segmenter:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts += 33
            result = landmarker.detect_for_video(mp_image, ts)
            seg = segmenter.segment_for_video(mp_image, ts)
            mask = seg.confidence_masks[0].numpy_view()  # 1 = orang, 0 = latar
            person = (mask > 0.5).astype(np.float32)
            person = cv2.GaussianBlur(person, (7,7), 0)[..., None]

            gestures, tips = [], []
            if result.hand_landmarks:
                for i, lm in enumerate(result.hand_landmarks):
                    pts = [(int(p.x*w), int(p.y*h)) for p in lm]
                    label = result.handedness[i][0].category_name
                    gestures.append(gesture_of(lm, label))
                    tips.append(pts)
            love = len(tips) == 2 and math.dist(tips[0][8], tips[1][8]) < 90
            now = time.time()

            # ===== LAPISAN LATAR: semua efek digambar di sini =====
            bg = frame.copy()
            effect_on = love or any(gestures)
            if effect_on:
                # latar sedikit digelapkan biar efeknya menonjol, user tetap terang
                bg = cv2.addWeighted(bg, 0.62, np.zeros_like(bg), 0.38, 0)

            if "Metal" in gestures:
                # lampu club menyapu
                overlay = bg.copy()
                for k in range(6):
                    ox = int(w*(k+0.5)/6)
                    sweep = math.sin(now*1.8 + k*1.1) * w*0.45
                    beam = np.array([[ox,0],[int(ox+sweep-80),h],[int(ox+sweep+80),h]])
                    cv2.fillPoly(overlay, [beam], COLORS[k % len(COLORS)])
                    cv2.circle(overlay, (ox,12), 10, COLORS[k % len(COLORS)], -1)
                bg = cv2.addWeighted(bg, 0.4, overlay, 0.7, 0)
                # semburan asap konser dari bawah
                for _ in range(14):
                    smoke.append([random.randint(0,w), h+10, random.uniform(4,9),
                                  random.randint(18,42), random.choice(COLORS)])
                smoke = [s for s in smoke if s[1] > -60]
                for s in smoke:
                    s[1] -= s[2]; s[0] += random.uniform(-1.5,1.5); s[3] += 0.7
                    cv2.circle(bg, (int(s[0]),int(s[1])), int(s[3]), s[4], -1)
                bg = cv2.GaussianBlur(bg, (0,0), 6)
                if int(now*6) % 4 == 0:
                    bg = cv2.add(bg, 40)
                # bola disko di atas tengah + kilau berputar
                bx, by, br = w//2, 64, 46
                cv2.circle(bg, (bx, by), br, (200, 200, 220), -1)
                for k in range(26):
                    ang = now*2.4 + k*(2*math.pi/26)
                    px = int(bx + math.cos(ang)*br*random.uniform(0.3, 1.0))
                    py = int(by + math.sin(ang)*br*random.uniform(0.3, 1.0))
                    cv2.circle(bg, (px, py), 4, random.choice(COLORS), -1)
                cv2.line(bg, (bx, 0), (bx, by-br), (180,180,180), 2)
                # confetti jatuh berputar
                for _ in range(10):
                    confetti.append([random.randint(0,w), -10, random.uniform(-1,1),
                                     random.uniform(2.5,5), random.choice(COLORS), random.uniform(0,6.28)])
                confetti = [c for c in confetti if c[1] < h+20]
                for c in confetti:
                    c[0] += c[2] + math.sin(now*6+c[5])*2; c[1] += c[3]; c[5] += 0.25
                    sz = int(6*abs(math.cos(c[5])))+2
                    cv2.rectangle(bg, (int(c[0]),int(c[1])), (int(c[0])+sz, int(c[1])+10), c[4], -1)
                # sparkle bintang di seluruh latar
                for _ in range(36):
                    x, y = random.randint(0,w), random.randint(0,h)
                    cv2.drawMarker(bg, (x,y), random.choice(COLORS), cv2.MARKER_STAR, 14, 1)
                bg = bloom(bg, 0.9)
            else:
                smoke.clear()

            if "Jempol bawah" in gestures and not love:
                # latar gelap mendung kebiruan, user tetap terang
                bg = cv2.addWeighted(bg, 0.35, np.zeros_like(bg), 0.65, 0)
                bg[:, :, 0] = cv2.add(bg[:, :, 0], 30)
                while len(rain) < 600:
                    rain.append([random.randint(0,w), random.randint(-h,0), random.randint(18,32)])
                for d in rain:
                    d[1] += d[2]
                    if d[1] > h:
                        d[0], d[1] = random.randint(0,w), random.randint(-80,0)
                    cv2.line(bg, (d[0],d[1]), (d[0]-3,d[1]+24), (255,225,190), 1)
                # kabut di bawah
                fog = bg.copy()
                for k in range(8):
                    fx = int((now*30*(k+1)) % (w+300)) - 150
                    cv2.ellipse(fog, (fx, h-30-k*8), (190, 34), 0, 0, 360, (170,170,190), -1)
                bg = cv2.addWeighted(bg, 0.72, cv2.GaussianBlur(fog,(0,0),14), 0.38, 0)
                # cipratan air di lantai
                for _ in range(16):
                    splashes.append([random.randint(0,w), random.randint(h-70,h-6), 2])
                splashes = [sp for sp in splashes if sp[2] < 16]
                for sp in splashes:
                    sp[2] += 1.6
                    cv2.ellipse(bg, (sp[0],sp[1]), (int(sp[2]), int(sp[2]*0.35)), 0, 0, 360, (255,230,200), 1)
                if random.random() < 0.16:
                    bg = cv2.add(bg, 95)
                    lx = random.randint(0, w)
                    lightning(bg, (lx, 0), h//2)
                    lightning(bg, (lx+random.randint(-60,60), h//4), h//3)
            else:
                rain.clear()

            if love:
                # aura hati besar berdenyut di belakang badan
                pulse = 150 + int(35*math.sin(now*5))
                draw_heart(bg, w//2, h//2, pulse, (90,60,200))
                draw_heart(bg, w//2, h//2, int(pulse*0.72), (120,90,255))
                # hati memantul naik dari ujung jari kedua tangan
                for pts in tips:
                    for tip in (4, 8):
                        if random.random() < 0.55:
                            hearts.append([pts[tip][0], pts[tip][1],
                                           random.uniform(-1.6,1.6), random.uniform(-7,-4.5),
                                           random.randint(16,34)])
            hearts = [ht for ht in hearts if ht[1] > -70]
            for ht in hearts:
                ht[3] += 0.22              # gravitasi: naik lalu memantul turun
                ht[0] += ht[2] + math.sin(now*4+ht[4])*1.2; ht[1] += ht[3]
            if love:
                for _ in range(26):
                    x, y = random.randint(0,w), random.randint(0,h)
                    cv2.drawMarker(bg, (x,y), (180,150,255), cv2.MARKER_STAR, 12, 1)
                bg = bloom(bg, 0.7)

            if gestures.count("Telapak terbuka") == 2:
                for _ in range(22):
                    sparks.append([random.randint(0,w), h+6, random.uniform(-1,1), random.uniform(-6,-3)])
                sparks = [sp for sp in sparks if sp[1] > -20]
                for sp in sparks:
                    sp[0] += sp[2] + math.sin(now*7+sp[1]*0.05)*1.6; sp[1] += sp[3]
                    cv2.circle(bg, (int(sp[0]),int(sp[1])), random.randint(2,5), (0,random.randint(120,220),255), -1)
                for _ in range(70):
                    x = random.randint(0,w)
                    y = random.choice([random.randint(0,45), random.randint(h-45,h)])
                    cv2.circle(bg, (x,y), random.randint(6,22), (0,random.randint(80,180),255), -1)

            # ===== KOMPOSIT: orang di depan, efek di belakang =====
            out = (frame*person + bg*(1-person)).astype(np.uint8)

            # hati kecil di lapisan DEPAN biar tidak ketutupan badan
            for ht in hearts:
                shade = 120 + int(90*abs(math.sin(now*3+ht[4])))
                draw_heart(out, int(ht[0]), int(ht[1]), ht[4], (shade, 90, 255))
                draw_heart(out, int(ht[0])-ht[4]//4, int(ht[1])-ht[4]//4, ht[4]//3, (220,200,255))
            # kerangka tangan + label + petir telunjuk di lapisan depan
            for i, pts in enumerate(tips):
                for a, b in CONNECTIONS:
                    cv2.line(out, pts[a], pts[b], (255,255,255), 1)
                for p in pts:
                    cv2.circle(out, p, 3, (0,0,255), -1)
                cv2.putText(out, gestures[i] or "-", (pts[0][0]-40, pts[0][1]+30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                if gestures[i] == "Telunjuk atas" and random.random() < 0.7:
                    lightning(out, pts[8], 200)
            if "Jempol bawah" in gestures and not love:
                cv2.putText(out, "BADAI PETIR!", (w//2-170, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 4)
            cv2.putText(out, "Metal=club | Jempol bawah=badai | Love=hati | Q=keluar",
                        (15, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.imshow("Hand Tracking Efek - Dodo", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

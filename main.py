"""Hand Tracking dengan OpenCV + MediaPipe.

Fitur:
- Deteksi tangan real-time dari webcam (21 titik landmark)
- Garis neon mengikuti ujung telunjuk (pensil udara), tekan C untuk hapus
- Hitung jari yang terangkat dan tampilkan di layar
- Tekan Q untuk keluar
"""
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

FINGERTIPS = [4, 8, 12, 16, 20]  # jempol, telunjuk, tengah, manis, kelingking


def count_fingers(hand_landmarks, handedness_label):
    """Hitung jari terangkat dari posisi landmark."""
    lm = hand_landmarks.landmark
    count = 0
    # Jempol: bandingkan posisi x terhadap buku jari, tergantung tangan kiri/kanan
    if handedness_label == "Right":
        if lm[4].x < lm[3].x:
            count += 1
    else:
        if lm[4].x > lm[3].x:
            count += 1
    # Empat jari lain: ujung lebih tinggi (y lebih kecil) dari buku jari tengah
    for tip in FINGERTIPS[1:]:
        if lm[tip].y < lm[tip - 2].y:
            count += 1
    return count


def main():
    cap = cv2.VideoCapture(0)
    trail = []  # jejak ujung telunjuk untuk efek pensil udara

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # cermin biar natural
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            fingers = 0
            if result.multi_hand_landmarks:
                for i, hand_landmarks in enumerate(result.multi_hand_landmarks):
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    label = result.multi_handedness[i].classification[0].label
                    fingers += count_fingers(hand_landmarks, label)

                    # Pensil udara: simpan posisi ujung telunjuk tangan pertama
                    if i == 0:
                        tip = hand_landmarks.landmark[8]
                        h, w, _ = frame.shape
                        trail.append((int(tip.x * w), int(tip.y * h)))
                        trail = trail[-60:]

            # Gambar jejak neon
            for j in range(1, len(trail)):
                cv2.line(frame, trail[j - 1], trail[j], (255, 255, 0), 4)

            cv2.putText(
                frame, f"Jari terangkat: {fingers}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3,
            )
            cv2.putText(
                frame, "C = hapus jejak | Q = keluar", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

            cv2.imshow("Hand Tracking - Dodo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                trail.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

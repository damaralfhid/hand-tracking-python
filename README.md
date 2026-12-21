# Hand Tracking Efek Gestur 🖐️✨

Efek visual real-time yang dipicu gestur tangan, pakai webcam.
Dibuat dengan **OpenCV** + **MediaPipe** (HandLandmarker + Selfie Segmenter),
jadi semua efek tampil **di belakang badan** dan wajah tetap bersih.

## Gestur & Efek

| Gestur | Efek |
|---|---|
| 🤟 Metal (jempol+telunjuk+kelingking) | Lampu club menyapu, bola disko, asap konser, confetti |
| 👎 Jempol bawah | Latar mendung gelap, hujan deras, kabut, petir bercabang |
| 🫶 Love dua tangan | Hati memantul dari jari + aura hati berdenyut |
| ☝️ Telunjuk atas | Petir menyambar dari ujung telunjuk |
| 🖐️🖐️ Dua telapak terbuka | Aura api + bara beterbangan |

Setiap efek aktif, latar sedikit digelapkan biar efeknya menonjol.
Tekan `Q` untuk keluar.

## Cara Menjalankan

```bash
git clone https://github.com/damaralfhid/hand-tracking-python.git
cd hand-tracking-python
pip install -r requirements.txt
python main.py
```

Butuh Python 3.9+ dan webcam. Model AI diunduh otomatis saat pertama jalan.
Ruangan cukup terang biar gestur terbaca stabil.

Dibuat oleh [Muhammad Damar Alfharidzy](https://github.com/damaralfhid) —
karyawan minimarket, mahasiswa Computer Science. Terinspirasi tren hand
tracking di TikTok.

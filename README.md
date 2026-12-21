# Hand Tracking Python 🖐️

Deteksi tangan real-time pakai webcam, dibuat dengan **OpenCV** dan **MediaPipe**.
Ikut tren hand tracking versi coding, tapi versi sendiri.

## Fitur

- Deteksi hingga 2 tangan, 21 titik landmark per tangan
- Garis neon mengikuti ujung telunjuk (pensil udara)
- Hitung otomatis jari yang terangkat
- Tekan `C` untuk menghapus jejak, `Q` untuk keluar

## Cara Menjalankan

```bash
git clone https://github.com/damaralfhid/hand-tracking-python.git
cd hand-tracking-python
pip install -r requirements.txt
python main.py
```

Butuh Python 3.9+ dan webcam. Izinkan akses kamera saat diminta.

## Cara Kerja

1. OpenCV menangkap frame dari webcam.
2. MediaPipe (model AI dari Google) mendeteksi tangan dan mengembalikan
   21 titik koordinat: ujung jari, buku jari, pergelangan.
3. Titik dan garis digambar di atas frame, mengikuti gerakan tangan.
4. Jumlah jari dihitung dari posisi ujung jari terhadap buku jarinya.

Dibuat oleh [Muhammad Damar Alfharidzy](https://github.com/damaralfhid) —
karyawan minimarket, mahasiswa Computer Science.

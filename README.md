# Teachable Machine Python

Aplikasi desktop untuk melatih model machine learning langsung dari kamera laptop. Kamu rekam contoh sendiri, tekan tombol latih, lalu model langsung menebak apa yang ada di depan kamera. Semuanya berjalan di komputermu. Tidak ada data yang dikirim ke internet.

Aplikasi ini punya tiga mode.

- Benda: mengenali benda yang kamu pegang di depan kamera, misalnya botol minum atau buku.
- Gestur tangan: mengenali bentuk tangan, misalnya telapak terbuka atau tangan mengepal.
- Ekspresi wajah: mengenali empat ekspresi, yaitu senang, sedih, terkejut, dan netral.

Di mode gestur, aplikasi juga bisa menampilkan stiker reaksi dan memutar efek suara setiap kali gestur berubah. Telapak terbuka memunculkan "HELLO!", tangan mengepal memunculkan "POWER MODE!", jempol memunculkan "NICE!", dan dua jari memunculkan "PEACE!".

## Cara kerja

Setiap mode mengubah gambar dari kamera menjadi deretan angka (disebut fitur), lalu memberikannya ke model yang sama.

| Mode | Fitur yang diambil | Jumlah angka |
| --- | --- | --- |
| Benda | Pola tepi (HOG) dan histogram warna (HSV) dari kotak di tengah layar, yang mencakup 72% sisi terpendek frame | 4.612 (4.356 HOG + 256 warna) |
| Gestur | 21 titik landmark tangan dari MediaPipe, dihitung relatif terhadap pergelangan tangan dan diskalakan dengan ukuran tangan | 63 |
| Wajah | 52 skor blendshape wajah dari MediaPipe, misalnya seberapa lebar mulut tersenyum atau seberapa tinggi alis terangkat | 52 |

Modelnya adalah SVM dengan kernel RBF (C = 4) dari scikit-learn. Sebelum masuk ke SVM, angka-angka distandarkan dengan `StandardScaler`. Model juga menghitung probabilitas, sehingga aplikasi bisa menampilkan skor keyakinan. Kalau skornya di bawah 55%, aplikasi menulis "Belum yakin" dan tidak memaksa menebak. Model yang sudah dilatih disimpan sebagai file `.joblib` di folder `models/`, jadi tidak perlu dilatih ulang setiap kali aplikasi dibuka.

Satu kali rekam berlangsung 3 detik. Tiap kelas butuh minimal 10 sampel. Mode benda dan gestur bisa memakai berapa pun kelas asal minimal dua. Mode wajah selalu memakai tepat empat kelas.

## Hasil pengujian

Skrip `benchmark_eval.py` merekam data latih (2 sesi per kelas), lalu data uji yang terpisah, dan menghitung metriknya. Hasilnya disimpan di file `hasil_uji_*.txt`.

| Pengujian | Kelas | Data latih | Data uji | Akurasi | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| Benda, latar belakang sama | 2 | 100 | 51 | 78,43% | 78,30% |
| Benda, latar belakang beda | 2 | 100 | 46 | 50,00% | 33,33% |
| Gestur tangan | 2 | 109 | 56 | 73,21% | 70,50% |
| Ekspresi wajah | 4 | 216 | 108 | 60,19% | 56,40% |

Kecepatan dan ukuran model, diukur pada 100 frame:

| Mode | FPS end-to-end | Ekstraksi fitur | Inferensi SVM | Waktu latih | Ukuran model |
| --- | --- | --- | --- | --- | --- |
| Benda | 15,13 | 1,97 ms | 2,32 ms | 165 ms | 3,2 MB |
| Gestur | 14,98 | 36,07 ms | 0,99 ms | 29 ms | 7,8 KB |
| Wajah | 15,09 | 28,70 ms | 1,21 ms | 34 ms | 40 KB |

Angka-angka itu menunjukkan beberapa hal.

- Mode benda gagal saat latar belakang berubah. Pada uji latar beda, semua 23 sampel botol minum ditebak sebagai buku. Fitur pola tepi dan warna ikut mempelajari latar belakang, bukan hanya bendanya. Latih dan pakai model di tempat dengan latar yang mirip.
- Mode gestur mengenali telapak terbuka dengan baik (recall 100%), tetapi hanya 12 dari 27 tangan mengepal yang ditebak benar. Sisanya ditebak sebagai telapak terbuka. Sebanyak 25% sampel uji juga berada di bawah ambang keyakinan 55%.
- Mode wajah paling kuat pada ekspresi sedih (F1 0,90) dan terkejut (F1 0,84). Ekspresi netral hampir selalu salah. Dari 27 sampel netral, 26 ditebak senang.
- Perhitungan model cepat. Inferensi SVM hanya 1 sampai 2 milidetik per frame. Aplikasi berjalan di sekitar 15 FPS.

Jumlah data ujinya kecil (46 sampai 108 sampel), direkam dari satu orang dengan satu kamera. Anggap angka ini sebagai gambaran perilaku model, bukan klaim akurasi umum.

## Cara menjalankan

Kamu butuh Python 3.12, webcam, dan koneksi internet untuk mengunduh model MediaPipe satu kali. Proyek ini diuji di Windows 10 dan 11.

```bash
git clone https://github.com/Pahriyann/Project-1.git
cd Project-1
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
python app.py
```

`download_models.py` mengunduh dua file ke folder `models/`, yaitu `hand_landmarker.task` untuk tangan dan `face_landmarker.task` untuk wajah. File `download_hand_model.py` hanya mengunduh model tangan, jadi tidak perlu dijalankan kalau kamu sudah menjalankan `download_models.py`.

Kalau kamu memakai [uv](https://docs.astral.sh/uv/), cukup jalankan `uv sync`, lalu `uv run app.py`.

Efek suara dibaca dari `assets/sfx/pop.wav`, `boing.wav`, dan `sparkle.wav`. Jalankan aplikasi dari folder proyek agar file itu terbaca. Kalau filenya tidak ada, aplikasi tetap jalan tanpa suara.

## Cara memakai

1. Pilih tab yang kamu mau: Benda, Gestur tangan, atau Ekspresi wajah.
2. Di tab gestur dan wajah, tekan tombol aktifkan pelacak lebih dulu.
3. Beri nama tiap kelas. Di tab benda dan gestur, tombol tambah kelas membuat kelas baru.
4. Tekan tombol rekam, lalu tunjukkan benda, gestur, atau ekspresinya ke kamera selama 3 detik. Ulangi beberapa kali dengan posisi dan jarak yang sedikit berbeda.
5. Tekan tombol latih model.
6. Prediksi muncul langsung di bawah tampilan kamera.

Untuk mode benda, taruh bendanya di dalam kotak hijau di tengah layar. Untuk gestur, cukup satu tangan. Untuk wajah, cukup satu wajah di tengah frame.

## Mengulang pengujian

```bash
python benchmark_eval.py
```

Pilih mode, tentukan nama kelas, lalu ikuti petunjuk di layar. Tekan SPASI untuk mulai merekam tiap sesi dan ESC untuk batal. Untuk mode benda, kamu bisa melanjutkan ke uji latar belakang berbeda di akhir. Hasilnya ditulis ke `hasil_uji_<mode>.txt`.

## Struktur proyek

```
.
├── app.py                  # Jendela utama dan seluruh antarmuka (PySide6)
├── ml_engine.py            # Pelatihan, prediksi, simpan, dan muat model SVM
├── object_features.py      # Ekstraksi fitur HOG dan warna untuk mode benda
├── hand_tracker.py         # Deteksi tangan dan normalisasi 21 landmark
├── face_tracker.py         # Deteksi wajah dan pengambilan 52 blendshape
├── benchmark_eval.py       # Skrip pengujian akurasi dan kecepatan
├── download_models.py      # Unduh model tangan dan wajah MediaPipe
├── download_hand_model.py  # Unduh model tangan saja
├── hasil_uji_*.txt         # Hasil pengujian per mode
├── assets/sfx/             # Efek suara untuk reaksi gestur
├── models/                 # Model MediaPipe dan hasil latihan (.joblib)
├── requirements.txt
├── pyproject.toml
└── uv.lock
```

## Keterbatasan

- Aplikasi memperkirakan ekspresi yang terlihat di wajah, bukan perasaan seseorang.
- Model benda sangat bergantung pada latar belakang dan pencahayaan saat merekam.
- Hasil terbaik muncul kalau data latih mencakup variasi posisi, jarak, dan cahaya yang akan dipakai saat prediksi.
- Aplikasi hanya melacak satu tangan dan satu wajah dalam satu waktu.

## Teknologi

Python, PySide6 untuk antarmuka, MediaPipe untuk landmark tangan dan wajah, OpenCV untuk pengolahan gambar, serta scikit-learn dan joblib untuk model.

## Tim

- Fachrian Rizkyansyah Putra ([@Pahriyann](https://github.com/Pahriyann))
- - Mutiara Sekar Kinasih[@mskinasih](https://github.com/mskinasih)

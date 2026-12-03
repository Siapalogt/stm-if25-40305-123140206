# 🫁 Respiratory Tracking dari Gerak Bahu (Webcam Live)

> **Tugas 3 — Sistem Teknologi Multimedia (IF25-40305)**  
> Program Studi Teknik Informatika · Institut Teknologi Sumatera (ITERA)

Aplikasi web real-time berbasis webcam untuk melacak naik-turunnya bahu saat bernapas, mengonversinya menjadi sinyal pernapasan $y(t)$, membersihkan sinyal dari *drift* dan *noise*, serta menghitung laju napas (**napas/menit**). Dilengkapi toggle langsung untuk membandingkan **Metode Klasik (Optical Flow Lucas-Kanade)** dan **Metode Pose (MediaPipe Pose Landmarker)** dalam satu antarmuka.

---

## 🔗 Tautan Penting

- 🌐 **URL Aplikasi Live (GitHub Pages):** `https://siapalogt.github.io/stm-if25-40305-123140206/03_respiratory_tracking/`
- 🎥 **Video Demo (1–3 menit):** `https://youtu.be/<id-video-unlisted>` *(isi setelah mengunggah video demo)*

---

## 📖 Cara Pakai Aplikasi

1. Buka **URL Aplikasi Live** melalui browser modern (Chrome, Edge, atau Firefox) di laptop/HP.
2. Klik **▶ Mulai Kamera** dan berikan izin akses webcam pada browser.
3. Ikuti petunjuk di layar:
   - Duduk tegak dan rileks menghadap kamera (jarak sekitar **50–80 cm**).
   - Pastikan pencahayaan cukup dari arah depan dan **kedua bahu terlihat jelas** di dalam frame.
4. Tunggu **12 detik pertama** hingga status berubah dari *"Mengumpulkan data awal..."* menjadi angka laju napas (**napas/menit**) pada jendela geser 30 detik.
5. Gunakan tombol **Toggle Metode** untuk berpindah secara langsung antara:
   - **Metode B · Pose (MediaPipe 11 & 12)**
   - **Metode A · Klasik (Optical Flow Lucas-Kanade)** *(Anda juga dapat mengklik langsung area bahu di video untuk menyesuaikan ROI secara manual atau menekan **🎯 Auto-ROI**).*
6. Ubah **Pipeline Preprocessing** dan **Estimator Laju** untuk melihat perbedaannya secara langsung, lalu klik **📸 Unduh Grafik Before/After (PNG)** atau **💾 Unduh Data Sinyal (CSV)** untuk mendokumentasikan hasil uji.

---

## 🏗️ Rancangan Pipeline

```mermaid
flowchart TD
    Cam["📷 01. Webcam Live\nMirror 640×480 + Timestamp t"] --> Switch{"🔘 02. Toggle Metode Tracking"}

    Switch -->|"Metode A: Klasik"| Klasik["Auto-ROI dari Detektor Wajah\n(atau klik manual bahu)\n→ Resize 320×240 + Grayscale\n→ CLAHE Lokal + Gaussian Blur 3×3\n→ Sudut Shi-Tomasi (fallback kisi 4×4)\n→ Pyramidal Lucas-Kanade (3 level)\n→ Median dy / Lebar Wajah"]
    Switch -->|"Metode B: Pose"| Pose["MediaPipe Pose Landmarker\n(RunningMode VIDEO)\n→ Landmark Bahu 11 & 12\n→ Filter visibility ≥ 0,5\n→ Rata-rata y / Lebar Bahu"]

    Klasik --> Raw["📈 03. Sinyal Mentah y_norm(t)\n(Inversi sumbu Y, jendela 30 dtk)"]
    Pose --> Raw

    Raw --> Resample["⚙️ 04a. Uniform Resampling\nInterpolasi linear ke 15 Hz"]
    Resample --> Detrend["⚙️ 04b. Linear Detrending\nBuang drift posisi duduk"]
    Detrend --> Bandpass["⚙️ 04c. Butterworth Band-Pass\nZero-phase filtfilt (0,12 – 0,65 Hz)"]
    Bandpass --> Smooth["⚙️ 04d. Savitzky-Golay 7-titik\nHaluskan tanpa meratakan puncak"]

    Smooth --> Est{"🫁 05. Estimasi Laju Napas"}
    Est -->|"Peak Detection"| Peak["Jarak min 1,5 dtk + Prominence 0,35·σ\n→ 60 / median(Δt)"]
    Est -->|"FFT Spektrum"| FFT["Hann Window + FFT 1024-pt\n→ Puncak 0,12–0,65 Hz × 60\n+ Skor Keyakinan Spektral"]
```

### Alasan Tiap Langkah dalam Pipeline

1. **Inversi & Normalisasi Skala ($y_{\text{norm}} = -y_{\text{bahu}} / W_{\text{ref}}$):**  
   Pada citra digital, koordinat $y$ membesar ke bawah. Tanda minus membalik sinyal agar saat bahu naik (tarik napas), grafik ikut naik. Pembagian terhadap lebar bahu (Metode Pose) atau lebar kotak wajah (Metode Klasik) menjaga amplitudo sinyal tetap konsisten meski jarak pengguna ke kamera berbeda (prinsip *scale-invariance*).
2. **Preprocessing Frame Sebelum Tracking Klasik (`Grayscale + CLAHE + Gaussian Blur 3×3`):**  
   *CLAHE lokal* pada area bahu menonjolkan tepi pakaian/kerah dalam pencahayaan redup, sementara *Gaussian Blur 3×3* meredam noise sensor kamera agar gradien spasial ($I_x, I_y$) pada Lucas-Kanade tidak memicu pergeseran palsu.
3. **Median + Filter Outlier pada Optical Flow (`Metode A`):**  
   Titik fitur di sekitar bahu berisiko menempel pada rambut atau bayangan latar. Penggunaan **median** perpindahan vertikal dan penolakan *outlier* berbasis MAD (*Median Absolute Deviation*) mencegah titik nyasar merusak sinyal napas.
4. **Uniform Resampling (`15 Hz`):**  
   FPS webcam browser bersifat fluktuatif (mis. 15–30 FPS). Filter IIR Butterworth dan FFT membutuhkan interval antar-sampel yang konstan, sehingga dilakukan interpolasi linear ke grid waktu `15 Hz` terlebih dahulu.
5. **Linear Detrending:**  
   Gerak badan yang perlahan merosot atau condong menimbulkan tren kemiringan lambat (*drift*) yang jauh lebih besar daripada amplitudo napas (~beberapa piksel). *Detrending* menghilangkan kemiringan linear tersebut sebelum masuk filter.
6. **Zero-Phase Butterworth Band-Pass (`0,10 – 0,75 Hz`):**  
   Frekuensi napas manusia berada di kisaran `6 – 45 napas/menit` (`0,10 – 0,75 Hz`). Filter *forward-backward* (`filtfilt`) membuang *drift* sangat lambat di bawah `0,10 Hz` dan getaran/jitter deteksi di atas `0,75 Hz` tanpa menggeser fase puncak gelombang.
7. **Savitzky-Golay 7-Titik:**  
   Berbeda dengan *moving average* biasa yang cenderung meratakan tinggi puncak, filter polinomial Savitzky-Golay merapikan riak kecil di sekitar puncak gelombang sehingga tidak muncul puncak ganda (*double peak*).
8. **Peak Detection vs FFT + Keyakinan Spektral:**  
   *Peak Detection* intuitif untuk menghitung siklus napas nyata secara adaptif (`prominence >= 0.35 * std`, jarak antar puncak $\ge 1{,}15$ detik), sedangkan *FFT* (`1024-pt` dengan *Hann window*) mengukur frekuensi dominan keseluruhan jendela 20 detik sekaligus menghasilkan skor **keyakinan spektral** (rasio energi puncak terhadap total energi pita napas).

---

## 🔧 Parameter Penting

| Komponen | Parameter | Nilai | Keterangan |
|---|---|---|---|
| **Buffer Sinyal** | `DEFAULT_WINDOW_SEC` | `20.0 dtk` | Panjang jendela geser analisis |
| **Kalibrasi Awal** | `MIN_READY_SEC` | `10.0 dtk` | Durasi minimum sebelum BPM ditampilkan |
| **Resampling** | `DEFAULT_FS` | `15.0 Hz` | Frekuensi sampling seragam setelah interpolasi |
| **Band-Pass** | `RESP_LOW_HZ` – `RESP_HIGH_HZ` | `0,10 – 0,75 Hz` | Setara `6,0 – 45,0 napas/menit` |
| **Peak Detection** | `minDistanceSec` / `minProminence` | `1,15 dtk` / `0,35 × σ` | Batas maks ~50 BPM & tolak riak noise kecil |
| **FFT** | `fftSize` / `window` | `1024` / `Hann` | Resolusi frekuensi `≈ 0,88 BPM/bin` |
| **Pose (Metode B)** | `visibility` threshold | `≥ 0,5` | Abaikan landmark bahu 11/12 jika tertutup |
| **Klasik (Metode A)** | `PROC_W × PROC_H` / `LK Pyramid` | `320×240` / `3 level, r=6` | Ukuran kerja & parameter Pyramidal Lucas-Kanade |

---

## 📉 Bukti Pengaruh Preprocessing (Sebelum vs Sesudah)

### A. Metode Klasik (Optical Flow Lucas-Kanade)
![Bukti Sinyal Klasik](assets/before_after_klasik.png)

### B. Metode Pose (MediaPipe 11 & 12)
![Bukti Sinyal Pose](assets/before_after_pose.png)

| Metode | Sebelum Preprocessing (Mentah) | Sesudah Preprocessing (Optimal) | Keyakinan Spektral FFT | Pengamatan |
|---|---|---|---|---|
| **Metode A · Klasik (LK)** | **56,3 BPM** | **Peak: 16,4 BPM · FFT: 14,1 BPM** | 55% | Sinyal mentah (`12,3 dtk`) memiliki *drift* menurun dan riak *jitter* (`56,3 BPM`). Setelah preprocessing (`Resample 15Hz + Detrend + Bandpass 0,10–0,75 Hz + SavGol`), *drift* terhapus dan 4 puncak siklus napas terbaca konsisten (`14,1–16,4 BPM`). |
| **Metode B · Pose (MediaPipe)** | **50,0 BPM** | **Peak: 13,7 BPM · FFT: 6,2 BPM** | 55% | Sinyal mentah (`20,0 dtk`) mengalami *drift* miring turun + *jitter* (`50,0 BPM`) serta satu pergeseran tubuh di ~detik 16–18. Setelah preprocessing, **Peak Detection** membaca ritme napas secara wajar (**13,7 BPM** dari 5 puncak), sementara **FFT** ikut tertarik ke frekuensi rendah (**6,2 BPM**) akibat energi pergeseran postur di akhir jendela. |


## 🧪 Tabel Uji Mandiri (1 Menit per Kondisi)

Hitung napas secara manual selama **1 menit penuh** sambil menjalankan aplikasi pada masing-masing kecepatan napas dan kedua metode:

| Kondisi Napas | Metode Tracking | Hitungan Manual (napas/menit) | Hasil App — Peak (BPM) | Hasil App — FFT (BPM) | Error Absolut (BPM) | Catatan Pengamatan |
|---|---|---|---|---|---|---|
| **Napas Pelan** | Metode A · Klasik (LK) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | *Mis. butuh 15 dtk untuk stabil* |
| **Napas Pelan** | Metode B · Pose (MediaPipe) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | *Mis. stabil mengikuti bahu* |
| **Napas Normal** | Metode A · Klasik (LK) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | |
| **Napas Normal** | Metode B · Pose (MediaPipe) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | |
| **Napas Cepat** | Metode A · Klasik (LK) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | |
| **Napas Cepat** | Metode B · Pose (MediaPipe) | *Isi hasil uji* | *Isi* | *Isi* | *Isi* | |

---

## 🏆 Kesimpulan & Keterbatasan

### Kesimpulan (Sesuaikan dengan hasil uji mandirimu)
- **Metode Tracking Terbaik:** **Metode B (MediaPipe Pose Landmarker)** umumnya lebih tahan terhadap perubahan postur kecil dan pakaian polos karena melacak titik anatomi 11 & 12 secara langsung, sedangkan **Metode A (Klasik Lucas-Kanade)** sangat sensitif terhadap tekstur pakaian dan bisa mengalami akumulasi *drift* saat badan bergeser, meskipun tetap ringan pada area ROI yang jelas.
- **Preprocessing Terbaik:** Kombinasi **Resampling 15 Hz + Linear Detrend + Zero-Phase Butterworth Band-Pass (0,10–0,75 Hz) + Savitzky-Golay 7-titik** terbukti paling efektif memisahkan gelombang napas beramplitudo kecil dari *drift* postur dan *jitter* deteksi.

### Keterbatasan
1. Gerak bahu saat napas sangat kecil (~beberapa milimeter), sehingga gerakan besar (menggaruk kepala, menoleh tajam, menggeser kursi) akan mengganggu estimasi hingga jendela 20 detik pulih.
2. Metode Klasik membutuhkan kontras/tekstur di area bahu dan pencahayaan yang stabil; pakaian polos serba gelap menyulitkan deteksi sudut tanpa penyesuaian ROI.
3. Jendela geser 20 detik menimbulkan latensi transisi (~8–12 detik) saat pengguna tiba-tiba mengubah ritme dari napas pelan ke napas cepat.

---

## 🤖 Bagian yang Dibantu AI

Sesuai ketentuan kejujuran akademik, berikut rincian bagian yang dibantu oleh AI dalam proyek ini:
- **Perancangan Arsitektur & Struktur Kode Web:** Penyusunan modul JavaScript (`index.html`, `styles.css`, `js/app.js`) dan integrasi `@mediapipe/tasks-vision` agar aplikasi dapat berjalan langsung di browser via GitHub Pages.
- **Implementasi Filter Digital & Optical Flow JS:** Penulisan implementasi *zero-phase biquad Butterworth filter* (`filtfilt`), *Radix-2 FFT*, dan *Pyramidal Lucas-Kanade Optical Flow* di browser beserta unit test Node.js (`tests/signal.test.mjs`).
- **Penyusunan Awal Dokumentasi:** Kerangka struktur `README.md` dan diagram Mermaid, sedangkan **pemilihan desain pipeline final, penulisan penjelasan alasan tiap langkah, pengujian mandiri 1 menit, pengumpulan bukti grafik, serta pembuatan video demo dilakukan oleh mahasiswa**.

---

## 🔒 Privasi

Aplikasi ini berjalan **100% di sisi klien (browser pengguna)**. Tidak ada frame kamera, audio, ataupun data pribadi yang dikirim, diunggah, atau disimpan ke server mana pun. Semua pemrosesan MediaPipe dan Optical Flow terjadi secara lokal di memori perangkat Anda.

---

## 🚀 Panduan Menjalankan Lokal & Deploy Gratis ke GitHub Pages

### Menjalankan Lokal & Unit Test
```bash
# 1. Jalankan unit test algoritma sinyal & Optical Flow (butuh Node.js >= 18)
node --test tests/signal.test.mjs

# 2. Jalankan server lokal agar webcam & ES Module berjalan
python -m http.server 8000
# Lalu buka http://localhost:8000 di browser
```

### Deploy Gratis ke GitHub Pages (2 Menit)
1. Buat repositori baru di GitHub dan `push` seluruh isi folder proyek ini ke branch `main`.
2. Buka **Settings → Pages** di repositori GitHub Anda.
3. Pada **Build and deployment → Source**, pilih **Deploy from a branch**, pilih branch `main` dan folder `/ (root)`, lalu klik **Save**.
4. Tunggu ~1 menit, URL HTTPS publik (`https://<username>.github.io/<nama-repo>/`) akan aktif dan siap dibuka siapa saja.

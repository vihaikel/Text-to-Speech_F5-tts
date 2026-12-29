# Text-to-Speech_F5-tts

Text to Speech dengan voice cloning memakai [F5-TTS](https://github.com/SWivid/F5-TTS). Script membaca sebuah rekaman suara referensi, lalu mengucapkan teks baru dengan suara yang mirip rekaman tersebut.

Model yang dipakai adalah `E2TTS_Base`, dijalankan lewat library `f5-tts`.

> Model ini dilatih untuk bahasa Inggris dan Mandarin. Teks bahasa Indonesia tetap bisa diproses, tetapi pelafalannya bisa terdengar beraksen asing atau kurang jelas.

## Cara Kerja

```
audio referensi + transkripnya + teks baru  ->  E2TTS_Base  ->  vocoder Vocos  ->  output/output1.wav
```

## Kebutuhan

- GPU NVIDIA dengan dukungan CUDA (diuji pada RTX 3050 Laptop 6 GB, Windows 11)
- [uv](https://docs.astral.sh/uv/) untuk mengelola Python dan dependensi
- Python 3.14
- Koneksi internet saat pertama kali dijalankan, untuk mengunduh model dari Hugging Face

## Struktur Projek

```
.
├── audio/test.wav       # rekaman suara referensi
├── output/output1.wav   # hasil generate
├── src/                 # package bawaan uv
├── code.py              # script utama
├── pyproject.toml       # dependensi dan index PyTorch CUDA
├── uv.lock              # versi dependensi yang dikunci
└── .python-version
```

## Menjalankan dari Repository

```bash
git clone https://github.com/vihaikel/Text-to-Speech_T5.git
cd Text-to-Speech_T5
uv sync
uv run python code.py
```

Hasilnya tersimpan di `output/output1.wav`.

## Materi Dasar

Konsep yang perlu dipahami sebelum membuat ulang projek ini.

### 1. Text to Speech dan voice cloning

TTS mengubah teks menjadi suara. TTS biasa memakai suara bawaan model, sedangkan **zero-shot voice cloning** meniru suara dari rekaman pendek tanpa melatih ulang model. Karena itu projek ini hanya melakukan *inferensi*, tanpa training.

### 2. Waveform, sample rate, dan mel spectrogram

- **Waveform** adalah deretan nilai amplitudo suara terhadap waktu, isi dari file `.wav`.
- **Sample rate** adalah jumlah sampel per detik. Output model ini 24.000 Hz.
- **Mel spectrogram** adalah gambaran kekuatan tiap frekuensi dari waktu ke waktu, pada skala yang mendekati pendengaran manusia. Model menghasilkan mel spectrogram, bukan waveform langsung.

### 3. E2 TTS dan F5-TTS

Keduanya bekerja dengan cara **mengisi bagian audio yang kosong**:

1. Audio referensi diubah menjadi mel spectrogram.
2. Transkrip referensi digabung dengan teks baru.
3. Ruang kosong ditambahkan setelah mel referensi, sepanjang perkiraan durasi suara baru.
4. Model mengisi ruang kosong itu dengan suara yang senada dengan referensi.

Teks dipakai langsung per karakter, tanpa konversi ke fonem. Inilah sebabnya `REFERENCE_TEXT` harus akurat: model memakainya untuk mencocokkan huruf dengan suara dan menaksir durasi.

`E2TTS_Base` berarsitektur Transformer dengan sambungan mirip U-Net. F5-TTS adalah pengembangannya yang memakai Diffusion Transformer (DiT). Library `f5-tts` mendukung keduanya.

### 4. Flow matching

Model berangkat dari noise acak, lalu mengubahnya sedikit demi sedikit menjadi mel spectrogram. `nfe_step` adalah jumlah langkah perubahan tersebut. Nilai `seed` yang sama menghasilkan noise awal yang sama, sehingga hasilnya bisa diulang.

### 5. Vocoder

Vocoder mengubah mel spectrogram menjadi waveform yang bisa diputar. Projek ini memakai **Vocos**, yang diunduh otomatis.

### 6. GPU, CUDA, dan PyTorch

Model dijalankan dengan PyTorch. **CUDA** memungkinkan PyTorch memakai GPU NVIDIA. PyTorch harus versi build CUDA (berakhiran `+cu134` di projek ini), bukan versi CPU.

### 7. uv

`uv` mengelola versi Python, virtual environment (`.venv`), dan dependensi. `pyproject.toml` mencatat kebutuhan projek, `uv.lock` mengunci versi persisnya, dan `uv sync` memasang semuanya.

### Bacaan lanjutan

- [Paper F5-TTS](https://arxiv.org/abs/2410.06885)
- [Paper E2 TTS](https://arxiv.org/abs/2406.18009)
- [Paper Flow Matching](https://arxiv.org/abs/2210.02747)
- [Paper Vocos](https://arxiv.org/abs/2306.00814)
- [Repository F5-TTS](https://github.com/SWivid/F5-TTS)
- [Dokumentasi uv](https://docs.astral.sh/uv/)

## Membuat Ulang Projek dari Nol

### 1. Buat projek

```bash
uv init --package --python 3.14 project-4-text-to-speech
cd project-4-text-to-speech
```

### 2. Atur dependensi

Di `pyproject.toml`, ganti bagian `requires-python` dan `dependencies`, lalu tambahkan konfigurasi index PyTorch berikut:

```toml
requires-python = ">=3.14,<3.15"
dependencies = [
    "f5-tts>=1.2.1",
    "torch==2.15.0",
    "torchvision==0.29.2",
    "torchaudio==2.11.1",
]

[tool.uv.sources]
torch = { index = "pytorch-cu134" }
torchvision = { index = "pytorch-cu134" }
torchaudio = { index = "pytorch-cu134" }

[[tool.uv.index]]
name = "pytorch-cu134"
url = "https://download.pytorch.org/whl/cu134"
explicit = true
```

Tanpa konfigurasi index ini, yang terpasang bisa jadi PyTorch versi CPU sehingga `device="cuda"` gagal.

```bash
uv sync
```

Pastikan CUDA terbaca (harus mencetak `True`):

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Siapkan audio referensi

Simpan rekaman di `audio/test.wav`. Gunakan satu pembicara, suara jernih tanpa musik atau noise, durasi sekitar 3–10 detik.

### 4. Buat `code.py`

```python
import os
from f5_tts.api import F5TTS

MODEL = "E2TTS_Base"
REFERENCE_AUDIO = "audio/test.wav"

# harus sama persis dengan ucapan di audio referensi
REFERENCE_TEXT = "Latihan bikin project text to speech"

GENERATE_TEXT = "perut agus sakit karena lapar, bu"

os.makedirs("output", exist_ok=True)

tts = F5TTS(model=MODEL, device="cuda")

wav, sr, speech = tts.infer(
    ref_file=REFERENCE_AUDIO,
    ref_text=REFERENCE_TEXT,
    gen_text=GENERATE_TEXT,
    nfe_step=48,
    speed=0.5,
    file_wave="output/output1.wav",
)

print("audio berhasil dibuat!")
```

### 5. Jalankan

```bash
uv run python code.py
```

## Pengaturan

| Parameter | Fungsi |
|---|---|
| `REFERENCE_AUDIO` | Rekaman suara yang ditiru |
| `REFERENCE_TEXT` | Transkrip rekaman referensi |
| `GENERATE_TEXT` | Teks yang akan diucapkan |
| `nfe_step` | Jumlah langkah inferensi. Makin besar makin lambat, umumnya makin halus |
| `speed` | Kecepatan bicara. Di bawah 1.0 membuat audio lebih panjang dan lambat |
| `fix_duration` | (opsional) Total durasi dalam detik, **termasuk** durasi audio referensi |

## Pemecahan Masalah

| Gejala | Penyebab dan solusi |
|---|---|
| Output sangat pendek atau hening | `REFERENCE_TEXT` lebih panjang daripada ucapan di audio referensi. Samakan persis |
| Huruf dieja satu per satu | Jangan menulis `GENERATE_TEXT` dengan huruf kapital semua |
| Bicara terlalu cepat | Turunkan `speed` |
| `cuda` tidak terdeteksi | Periksa driver NVIDIA dan konfigurasi index PyTorch di `pyproject.toml` |

Durasi output kira-kira dihitung dari kecepatan bicara di audio referensi:

```
durasi output ≈ durasi referensi × (panjang gen_text / panjang ref_text) / speed
```

## Catatan Penggunaan

- Model pretrained F5-TTS / E2-TTS berlisensi CC-BY-NC (non-komersial).
- Gunakan hanya suara milik sendiri atau suara orang yang sudah memberi izin.

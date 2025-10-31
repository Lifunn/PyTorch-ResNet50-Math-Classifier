# Klasifikasi Simbol Matematika menggunakan ResNet50 & PyTorch

Proyek ini adalah implementasi model *deep learning* untuk tugas klasifikasi gambar, yang secara spesifik dilatih untuk mengenali 14 kelas simbol matematika tulisan tangan.

Dengan memanfaatkan *transfer learning* menggunakan arsitektur ResNet50 (via library `timm`), model ini berhasil mencapai **akurasi validasi sebesar 99.72%** setelah dilatih hanya selama 5 epoch.

---

## Tumpukan Teknologi (Tech Stack)

* **Framework:** PyTorch
* **Model:** ResNet50 (dimuat menggunakan `timm`)
* **Utilitas:** Torchvision, Scikit-learn (untuk evaluasi), Matplotlib (untuk visualisasi)
* **Lingkungan:** Jupyter Notebook

---

## Dataset

Model ini dilatih menggunakan dataset **Mathematics Symbols Data** dari Kaggle. Dataset ini terdiri dari gambar-gambar yang telah dibagi ke dalam folder `train`, `val`, dan `test`.

Terdapat 14 kelas simbol yang diklasifikasikan:
* `add`
* `divide`
* `eight`
* `five`
* `four`
* `multiply`
* `nine`
* `one`
* `seven`
* `six`
* `subtract`
* `three`
* `two`
* `zero`

---

## Metodologi

Alur kerja proyek ini mengikuti langkah-langkah standar dalam *computer vision*:

1.  **Preprocessing Data:**
    * Gambar diubah ukurannya menjadi `224x224` piksel.
    * Transformasi `ToTensor()` diterapkan untuk konversi ke tensor.
    * Normalisasi data dilakukan menggunakan *mean* dan *std deviation* standar dari ImageNet.
    * Data dimuat menggunakan `ImageFolder` dan `DataLoader` dari Torchvision.

2.  **Arsitektur Model (Transfer Learning):**
    * Model dasar `resnet50` yang sudah dilatih (pretrained) pada ImageNet dimuat menggunakan library `timm`.
    * Lapisan klasifikasi (fully-connected layer) terakhir diganti dengan lapisan `nn.Linear` baru yang memiliki 14 output, sesuai dengan jumlah kelas dataset.

3.  **Pelatihan:**
    * Model dilatih (`fine-tuned`) selama 5 epoch menggunakan perangkat `cuda` (GPU).
    * **Loss Function:** `nn.CrossEntropyLoss` (Cross-Entropy Loss).
    * **Optimizer:** `optim.Adam` dengan *learning rate* `0.001`.

---

## Hasil & Evaluasi

Model menunjukkan performa yang sangat kuat dan konvergen dengan cepat, mencapai akurasi **99.72%** pada set data validasi.

### Kurva Pelatihan & Validasi

Visualisasi *loss* menunjukkan bahwa model tidak mengalami *overfitting* yang signifikan dan belajar secara efektif.

<img width="993" height="620" alt="image" src="https://github.com/user-attachments/assets/3fd93c15-c5e3-44b3-a07a-84e919cc754c" />

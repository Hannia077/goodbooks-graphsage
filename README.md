# Prediksi Buku yang Diminati Pembaca Menggunakan Graph Neural Network dengan Pendekatan Link Prediction

Proyek UAS mata kuliah **Graf Sains Data**, S1 Sains Data, FMIPA Universitas Negeri Surabaya (Gasal 2026/2027).

Data rating Goodreads dimodelkan sebagai **graf heterogen bipartit** antara pembaca dan buku. Model **GraphSAGE** belajar dari tetangga setiap simpul untuk menebak apakah seorang pembaca akan **menyukai** sebuah buku, lalu menyusun daftar rekomendasi **Top-10** untuk pembaca baru.

## Hasil Utama

Diuji pada **5.339 pembaca baru** yang tidak pernah dilihat model saat pelatihan (*inductive*):

| Model | ROC-AUC | PR-AUC | F1 | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|---|---|---|---|
| B0 Popularitas | 0,571 | 0,442 | 0,567 | 0,0006 | 0,0007 | 0,0009 | 0,0053 |
| B1 MLP fitur dasar | 0,771 | 0,675 | 0,653 | 0,0020 | 0,0049 | 0,0037 | 0,0172 |
| B2 MLP fitur lengkap | 0,780 | 0,686 | 0,659 | 0,0030 | 0,0064 | 0,0051 | 0,0226 |
| G1 GraphSAGE fitur dasar | 0,825 | 0,739 | 0,697 | 0,0081 | 0,0174 | 0,0137 | 0,0654 |
| **G2 GraphSAGE fitur lengkap** | **0,845** | **0,763** | **0,716** | 0,0130 | **0,0288** | 0,0214 | 0,0943 |
| G2-P GraphSAGE tanpa statistik Goodreads | 0,838 | 0,752 | 0,712 | **0,0139** | 0,0287 | **0,0228** | **0,0971** |

- **Struktur graf membantu:** dengan fitur yang sama, GraphSAGE selalu lebih baik daripada MLP. Recall@10 G2 sekitar **4,5×** B2.
- **Jauh di atas tebakan acak:** Precision@10 acak hanya ±0,00065, sehingga G2 sekitar **20×** lebih baik. Nilai @10 tampak kecil karena model harus menemukan rata-rata 6,5 buku relevan di antara ±10.000 buku.
- **Tidak sekadar mengandalkan popularitas:** tanpa statistik popularitas Goodreads (G2-P), kinerja hampir sama.
- **Membantu pembaca cold-start:** untuk pembaca dengan ≤ 5 rating, Recall@10 G2 = 0,039, sekitar **4×** B2 (0,009).

![Perbandingan metrik](notebooks/output/evaluation/figures/baseline_metrics_comparison.png)

## Graf

| Komponen | Keterangan |
|---|---|
| Simpul `User` | 53.424 pembaca, **9 fitur**: jumlah rating (log), rata-rata & simpangan baku rating, proporsi rating 1–5, jumlah buku "ingin dibaca" |
| Simpul `Book` | 10.000 buku, **30 fitur**: 6 fitur numerik dari `books.csv` + 24 genre (multi-hot dari `book_tags`) |
| Busur | `(User, rates, Book)` dan kebalikannya `(Book, rev_rates, User)`, total **979.478** rating |
| Label | **diminati (1)** jika rating ≥ 4; **tidak diminati (0)** jika rating ≤ 3 atau pasangan acak yang tidak pernah dirating (*pseudo-negative*, rasio 1:1) |
| Sparsity | 99,82% (setiap pembaca rata-rata hanya merating 18 dari 10.000 buku) |

**Pembagian data (inductive):** pembaca dibagi 80/10/10 (train 42.705 · validation 5.338 · test 5.339). Pada pembaca train, 70% rating dipakai untuk *message passing* dan 30% sebagai target. Pada pembaca validation/test, 50% rating menjadi konteks dan 50% sisanya ditebak.

## Model

![Arsitektur](notebooks/output/models/gnn_architecture.png)

- Proyeksi linear per tipe simpul → **2 lapis HeteroSAGEConv** (mean aggregation, residual + LayerNorm) → decoder MLP pada `[h_u ‖ h_b ‖ h_u ⊙ h_b]`
- Mini-batch sampling tetangga dengan `SubgraphFallbackLoader` (sampler k-hop berbasis CSR, fan-out **[20, 10]**, batch 16.384), dipakai karena backend `LinkNeighborLoader` (pyg-lib/torch-sparse) tidak tersedia; validasi dan uji memakai graf penuh
- Adam (lr 0,001), gradient clipping 1,0, `BCEWithLogitsLoss`, 15 epoch
- Konfigurasi terbaik: **G2, hidden 128, dropout 0,2, decoder MLP** (ROC-AUC validasi 0,848)

| Varian | Fitur User | Fitur Book |
|---|---|---|
| G1 | 8 (dasar) | 6 numerik |
| G2 | 9 (lengkap) | 30 (numerik + genre) |
| G2-P | 9 | 27 (tanpa `average_rating`, `ratings_count`, `work_ratings_count`) |

Baseline: **B0** rekomendasi buku terpopuler, **B1/B2** MLP tanpa graf dengan fitur yang sama seperti G1/G2.

## Struktur Repositori

```
├── data/
│   ├── raw/                         # CSV asli goodbooks-10k dari Kaggle
│   ├── clean/                       # hasil pembersihan Notebook 01
│   └── processed/quarantine/        # baris yang dikeluarkan saat cleaning (duplikat, dll.)
├── notebooks/
│   ├── 01_preprocessing.ipynb       # audit dataset & pembersihan data
│   ├── 02_graph_features.ipynb      # fitur simpul, konstruksi graf, split, negative sampling
│   ├── 03_model_training.ipynb      # arsitektur & pelatihan GraphSAGE, tuning hyperparameter
│   ├── 04_evaluation.ipynb          # baseline B0–B2, evaluasi seluruh model, analisis cold-start
│   ├── 05_exploratory_network_analysis.ipynb  # ENA: derajat, sentralitas/PageRank, heterophily, genre, subgraf
│   └── output/
│       ├── graph_features/          # fitur simpul, busur per split, ringkasan graf
│       ├── models/                  # checkpoint .pt, embedding, kurva latihan, hasil tuning
│       └── evaluation/              # metrik, cold-start, contoh Top-10, grafik
├── requirements.txt
└── README.md
```

## Cara Menjalankan

1. Clone repositori:
   ```bash
   git clone https://github.com/Hannia077/goodbooks-graphsage.git
   cd goodbooks-graphsage
   pip install -r requirements.txt
   ```
2. Data mentah sudah tersedia di `data/raw/`. Jika ingin mengunduh ulang: [Kaggle goodbooks-10k](https://www.kaggle.com/zygmunt/goodbooks-10k).
3. Jalankan notebook **berurutan** dari folder `notebooks/`: `01` → `02` → `03` → `04`.
   - Notebook 02 membuat file graf `graph_features_*.pt` (tidak diunggah karena besar) yang dibutuhkan Notebook 03 dan 04.
   - Pelatihan GraphSAGE (Notebook 03) disarankan memakai GPU, misalnya Google Colab.
   - Notebook 04 dapat langsung memakai checkpoint di `notebooks/output/models/` tanpa melatih ulang.
4. Notebook `05_exploratory_network_analysis.ipynb` (ENA) berdiri sendiri dan dapat dijalankan kapan saja. Notebook ini membaca file Kaggle `ratings.csv.zip`, `books.csv.zip`, `book_tags.csv.zip`, `to_read.csv.zip`, dan `tags.csv` dari folder kerjanya (misalnya diunggah ke sesi Google Colab).

## Metrik Evaluasi

- **Klasifikasi link:** ROC-AUC, PR-AUC, F1 (ambang dipilih pada data validasi)
- **Kualitas rekomendasi:** Precision@10, Recall@10, NDCG@10, HitRate@10, dihitung dengan meranking seluruh 10.000 buku (kecuali buku konteks) untuk 4.696 pembaca uji yang memiliki minimal satu buku diminati
- **Cold-start:** metrik ranking per kelompok pembaca (≤ 5, 6–10, > 10 rating konteks)

## Keterbatasan & Pengembangan

- Model dilatih 15 epoch dan kurva validasi masih naik, sehingga **belum konvergen**. Tidak terjadi overfitting (loss validasi < loss latih).
- Nilai rating belum dipakai di dalam *message passing* (SAGEConv standar). Varian **edge-aware (G2-E)** belum dijalankan.
- Rencana lanjutan: menambah epoch dengan early stopping, tuning learning rate & fan-out, evaluasi per genre, dan dashboard interaktif.

## Dataset

**goodbooks-10k** oleh Zygmunt Zając, [Kaggle](https://www.kaggle.com/zygmunt/goodbooks-10k) · [GitHub](https://github.com/zygmuntz/goodbooks-10k). File yang digunakan: `ratings.csv`, `books.csv`, `to_read.csv`, `book_tags.csv`, `tags.csv`.

## Anggota Tim

| Nama | NIM | Bagian |
|---|---|---|
| Bintang Prananda Putra | 23031554131 | Data & EDA |
| Tsalma Masytha Zahwa | 23031554103 | Graf & Fitur |
| Hafiz Ramadhan | 23031554049 | Model GraphSAGE |
| Hannia Hary Putri | 23031554077 | Evaluasi, Repo & Laporan |

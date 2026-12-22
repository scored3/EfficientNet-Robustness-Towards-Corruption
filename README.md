# EfficientNet-B0 Robustness: AugMix & JS-Loss (Z) on CIFAR-10 / CIFAR-10-C

[Bahasa Indonesia](#bahasa-indonesia) | [English](#english)

---

## Bahasa Indonesia

Eksperimen klasifikasi multi-kelas (10 kelas) menggunakan EfficientNet-B0 (dilatih dari awal / `weights=None`) untuk membandingkan Tanpa AugMix vs. AugMix serta Generalized Jensen-Shannon Loss (JS-Loss) vs. Cross-Entropy Loss pada proporsi data bersih/kotor `90/10`, `80/20`, dan `70/30`.

### Ringkasan Eksperimen

- **Dataset:** CIFAR-10 (60.000 citra bersih) & CIFAR-10-C (15 korupsi × 5 *severity* berbasis `test_batch`).
- **Pembagian Data:** 90% Training (54.000 citra) dan 10% Testing (6.000 citra).
- **Metode:**
  - **Tanpa AugMix:** baseline tanpa augmentasi.
  - **AugMix:** augmentasi geometris + 9 operasi resmi AugMix + *3-way JSD consistency loss*.
- **Loss & Konfigurasi Utama:**
  - **JS-Loss** (Englesson & Azizpour, 2021): bobot $\lambda_{\text{JSD}} = 4.0$.
  - **Cross-Entropy:** standar, bobot default $\lambda_{\text{JSD}} = 12.0$ (plus ablasi $\lambda = 4.0, 8.0$).
  - `EPOCHS = 20`, `INIT_LR = 1e-3` (Adam + CosineDecay), `BATCH_SIZE`: 128 (baseline) / 32×3 (AugMix), `SEED = 42`, presisi `float32`.

### Hasil Utama

Seluruh nilai dalam persen (**semakin rendah semakin baik**):

| Metode | Loss | Skenario | E_clean (%) | E_corr (%) | E_total (%) | mCE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Tanpa AugMix | JS-Loss | 90/10 | 35.24 | 44.17 | 36.13 | 43.27 |
| Tanpa AugMix | JS-Loss | 80/20 | 37.33 | 43.00 | 38.47 | 44.23 |
| Tanpa AugMix | JS-Loss | 70/30 | 37.90 | 44.06 | 39.75 | 43.99 |
| Tanpa AugMix | Cross-Entropy | 90/10 | 50.11 | 58.17 | 50.92 | 54.37 |
| Tanpa AugMix | Cross-Entropy | 80/20 | 46.69 | 53.58 | 48.07 | 52.62 |
| Tanpa AugMix | Cross-Entropy | 70/30 | 49.69 | 53.33 | 50.78 | 52.48 |
| AugMix ($\lambda=4$) | JS-Loss | 90/10 | 40.96 | 46.67 | 41.53 | 46.06 |
| **AugMix ($\lambda=4$)** | **JS-Loss** | **80/20** | **32.75** | **39.92** | **34.17** | **40.16** |
| AugMix ($\lambda=4$) | JS-Loss | 70/30 | 41.07 | 45.44 | 42.38 | 45.51 |
| AugMix ($\lambda=12$) | Cross-Entropy | 90/10 | 49.09 | 56.00 | 49.78 | 53.44 |
| AugMix ($\lambda=12$) | Cross-Entropy | 80/20 | 53.31 | 56.67 | 53.98 | 56.88 |
| AugMix ($\lambda=12$) | Cross-Entropy | 70/30 | 57.67 | 59.83 | 58.32 | 60.70 |

**Ablasi AugMix + Cross-Entropy ($\lambda = 4, 8, 12$):**

| Skenario | $\lambda$ | E_clean (%) | E_corr (%) | E_total (%) | mCE (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 90/10 | 4.0 | 62.31 | 65.50 | 62.63 | 65.43 |
| 90/10 | 8.0 | 42.43 | 50.33 | 43.22 | 48.43 |
| 90/10 | 12.0 | 49.09 | 56.00 | 49.78 | 53.44 |
| 80/20 | 4.0 | 46.10 | 49.33 | 46.73 | 50.55 |
| 80/20 | 8.0 | 63.35 | 65.00 | 63.68 | 64.97 |
| 80/20 | 12.0 | 53.31 | 56.67 | 53.98 | 56.88 |
| 70/30 | 4.0 | 42.10 | 47.22 | 43.63 | 46.84 |
| **70/30** | **8.0** | **37.21** | **42.72** | **38.87** | **42.42** |
| 70/30 | 12.0 | 57.67 | 59.83 | 58.32 | 60.70 |

Performa terbaik secara keseluruhan diraih oleh **AugMix + JS-Loss ($\lambda = 4$)** pada skenario **80/20** dengan **mCE = 40.16%** (`E_total = 34.17%`).

### Struktur Repositori

```text
.
├── Model Training.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── results/
    ├── hasil_efficientnet_proporsi_jsz_cifar10c.csv
    ├── hasil_ce_augmix_lambda_4_8_proporsi_jsz.csv
    └── summary_ce_augmix_lambda_4_8_12_proporsi_jsz.csv
```

> Dataset `cifar-10-batches-py/`, `CIFAR-10-C/`, dan `CIFAR-10-C.tar` tidak ikut diunggah karena ukurannya melebihi batas file GitHub.

### Referensi

- Englesson, E., & Azizpour, H. (2021). *Generalized Jensen-Shannon Divergence Loss for Learning with Noisy Labels*.
- Hendrycks, D., & Dietterich, T. (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*.
- Hendrycks, D., et al. (2020). *AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty*.

---

## English

Multi-class classification experiment (10 classes) using EfficientNet-B0 (trained from scratch / `weights=None`) to compare Without AugMix vs. AugMix and Generalized Jensen-Shannon Loss (JS-Loss) vs. Cross-Entropy Loss across `90/10`, `80/20`, and `70/30` clean/corrupted data ratios.

### Experiment Summary

- **Datasets:** CIFAR-10 (60,000 clean images) & CIFAR-10-C (15 corruptions × 5 severity levels based on `test_batch`).
- **Data Split:** 90% Training (54,000 images) and 10% Testing (6,000 images).
- **Methods:**
  - **Without AugMix:** baseline without data augmentation.
  - **AugMix:** geometric augmentations + 9 official AugMix operations + *3-way JSD consistency loss*.
- **Loss & Key Configuration:**
  - **JS-Loss** (Englesson & Azizpour, 2021): weight $\lambda_{\text{JSD}} = 4.0$.
  - **Cross-Entropy:** standard, default weight $\lambda_{\text{JSD}} = 12.0$ (plus ablation $\lambda = 4.0, 8.0$).
  - `EPOCHS = 20`, `INIT_LR = 1e-3` (Adam + CosineDecay), `BATCH_SIZE`: 128 (baseline) / 32×3 (AugMix), `SEED = 42`, `float32` precision.

### Main Results

All values are reported in percent (**lower is better**):

| Method | Loss | Scenario | E_clean (%) | E_corr (%) | E_total (%) | mCE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Without AugMix | JS-Loss | 90/10 | 35.24 | 44.17 | 36.13 | 43.27 |
| Without AugMix | JS-Loss | 80/20 | 37.33 | 43.00 | 38.47 | 44.23 |
| Without AugMix | JS-Loss | 70/30 | 37.90 | 44.06 | 39.75 | 43.99 |
| Without AugMix | Cross-Entropy | 90/10 | 50.11 | 58.17 | 50.92 | 54.37 |
| Without AugMix | Cross-Entropy | 80/20 | 46.69 | 53.58 | 48.07 | 52.62 |
| Without AugMix | Cross-Entropy | 70/30 | 49.69 | 53.33 | 50.78 | 52.48 |
| AugMix ($\lambda=4$) | JS-Loss | 90/10 | 40.96 | 46.67 | 41.53 | 46.06 |
| **AugMix ($\lambda=4$)** | **JS-Loss** | **80/20** | **32.75** | **39.92** | **34.17** | **40.16** |
| AugMix ($\lambda=4$) | JS-Loss | 70/30 | 41.07 | 45.44 | 42.38 | 45.51 |
| AugMix ($\lambda=12$) | Cross-Entropy | 90/10 | 49.09 | 56.00 | 49.78 | 53.44 |
| AugMix ($\lambda=12$) | Cross-Entropy | 80/20 | 53.31 | 56.67 | 53.98 | 56.88 |
| AugMix ($\lambda=12$) | Cross-Entropy | 70/30 | 57.67 | 59.83 | 58.32 | 60.70 |

**AugMix + Cross-Entropy Ablation ($\lambda = 4, 8, 12$):**

| Scenario | $\lambda$ | E_clean (%) | E_corr (%) | E_total (%) | mCE (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 90/10 | 4.0 | 62.31 | 65.50 | 62.63 | 65.43 |
| 90/10 | 8.0 | 42.43 | 50.33 | 43.22 | 48.43 |
| 90/10 | 12.0 | 49.09 | 56.00 | 49.78 | 53.44 |
| 80/20 | 4.0 | 46.10 | 49.33 | 46.73 | 50.55 |
| 80/20 | 8.0 | 63.35 | 65.00 | 63.68 | 64.97 |
| 80/20 | 12.0 | 53.31 | 56.67 | 53.98 | 56.88 |
| 70/30 | 4.0 | 42.10 | 47.22 | 43.63 | 46.84 |
| **70/30** | **8.0** | **37.21** | **42.72** | **38.87** | **42.42** |
| 70/30 | 12.0 | 57.67 | 59.83 | 58.32 | 60.70 |

The best overall performance is achieved by **AugMix + JS-Loss ($\lambda = 4$)** under the **80/20** scenario with **mCE = 40.16%** (`E_total = 34.17%`).

### Repository Structure

```text
.
├── Model Training.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── results/
    ├── hasil_efficientnet_proporsi_jsz_cifar10c.csv
    ├── hasil_ce_augmix_lambda_4_8_proporsi_jsz.csv
    └── summary_ce_augmix_lambda_4_8_12_proporsi_jsz.csv
```

> The `cifar-10-batches-py/`, `CIFAR-10-C/`, and `CIFAR-10-C.tar` datasets are excluded from this repository because they exceed GitHub's file size limits.

### References

- Englesson, E., & Azizpour, H. (2021). *Generalized Jensen-Shannon Divergence Loss for Learning with Noisy Labels*.
- Hendrycks, D., & Dietterich, T. (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*.
- Hendrycks, D., et al. (2020). *AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty*.

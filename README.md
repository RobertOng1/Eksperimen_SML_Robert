# Eksperimen_SML_Robert — Hotel Reservations Cancellation (Data Preprocessing)

Repository untuk **Kriteria 1 (Advanced)** pada submission Dicoding **Membangun Sistem Machine Learning**.

## Struktur Repositori

```text
Eksperimen_SML_Robert/
├── README.md
├── .github/
│   └── workflows/
│       └── preprocessing.yml
├── hotelreservations_raw.csv
└── preprocessing/
    ├── Eksperimen_Robert.ipynb
    ├── automate_Robert.py
    └── hotelreservations_preprocessing/
        ├── train.csv
        └── test.csv
```

## Ringkasan Dataset

- **Sumber**: [Hotel Reservations Classification Dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset) (`ahsan81/hotel-reservations-classification-dataset`), disimpan sebagai `hotelreservations_raw.csv`.
- **Ukuran data mentah**: 36.275 baris × 19 kolom (`Booking_ID`, 17 fitur, dan 1 target `booking_status`).
- **Tipe masalah**: Klasifikasi biner untuk memprediksi pembatalan reservasi hotel (`Not_Canceled` = `0`, `Canceled` = `1`).
- **Distribusi target awal**: `Not_Canceled` sebanyak 24.390 (67,24%) dan `Canceled` sebanyak 11.885 (32,76%).

### Output Dataset Hasil Preprocessing

| File | Shape | Missing Values | Distribusi `booking_status` |
| :--- | :--- | :---: | :--- |
| `preprocessing/hotelreservations_preprocessing/train.csv` | `(28945, 31)` | `0` | `0`: 19.474, `1`: 9.471 |
| `preprocessing/hotelreservations_preprocessing/test.csv` | `(7237, 31)` | `0` | `0`: 4.869, `1`: 2.368 |

## Ringkasan EDA

- **Missing values**: 0.
- **Duplikasi**: 0 duplikat berdasarkan `Booking_ID` maupun seluruh kolom (10.275 baris identik di luar `Booking_ID` dipertahankan karena dianggap reservasi terpisah).
- **Catatan anomali**: 37 baris memiliki tanggal kalender tidak valid (`2018-02-29`), dan 139 baris memiliki `no_of_adults == 0` (seluruhnya tetap memiliki anak; 0 baris dengan dewasa dan anak keduanya 0).

## Tahapan Preprocessing

Pipeline di `preprocessing/automate_Robert.py` merupakan konversi 1:1 dari `preprocessing/Eksperimen_Robert.ipynb`:

1. Menghapus baris dengan *missing values* (`dropna`).
2. Menghapus duplikat berdasarkan `Booking_ID` (`keep="first"`), lalu menghapus kolom `Booking_ID`.
3. Encoding target `booking_status` (`Not_Canceled` → `0`, `Canceled` → `1`).
4. Menghapus outlier ekstrem menggunakan metode **IQR (`3.0 × IQR`)** pada `lead_time` dan `avg_price_per_room` sebelum `train_test_split`:
   - `lead_time` (`[-310.00, 453.00]`): 0 baris dihapus.
   - `avg_price_per_room` (`[-38.80, 239.10]`): 93 baris dihapus (tersisa 36.182 baris).
5. *One-Hot Encoding* (`dtype=int`) pada `type_of_meal_plan`, `room_type_reserved`, dan `market_segment_type`.
6. *Stratified Train-Test Split* (`test_size=0.2`, `random_state=42`).
7. Standarisasi **12 kolom numerik non-biner** menggunakan `StandardScaler` yang di-*fit* pada `X_train` setelah split (`required_car_parking_space`, `repeated_guest`, dan fitur *one-hot* tetap bernilai `0/1`):
   `no_of_adults`, `no_of_children`, `no_of_weekend_nights`, `no_of_week_nights`, `lead_time`, `arrival_year`, `arrival_month`, `arrival_date`, `no_of_previous_cancellations`, `no_of_previous_bookings_not_canceled`, `avg_price_per_room`, `no_of_special_requests`.
8. Menyimpan hasil ke `preprocessing/hotelreservations_preprocessing/train.csv` dan `test.csv` dengan `booking_status` sebagai kolom terakhir.

## Tahapan GitHub Actions

Workflow `.github/workflows/preprocessing.yml` berjalan otomatis saat `push` ke `main` (perubahan pada `hotelreservations_raw.csv`, `preprocessing/automate_Robert.py`, atau `.github/workflows/preprocessing.yml`) maupun manual melalui `workflow_dispatch`:

1. Checkout repositori (`actions/checkout@v7`).
2. Menyiapkan Python `3.12.7` (`actions/setup-python@v7`).
3. Memasang dependensi (`pandas==2.3.3`, `numpy==2.5.5`, `scikit-learn==1.10.0`).
4. Menjalankan `python preprocessing/automate_Robert.py`.
5. Memverifikasi hasil preprocessing (`train.csv` dan `test.csv` tidak kosong, 0 missing values, kolom identik, dan kolom `booking_status` tersedia).
6. Mengunggah hasil ke GitHub Actions Artifact (`hotelreservations-preprocessing`).
7. Meng-commit dan mem-push pembaruan pada `preprocessing/hotelreservations_preprocessing/` dengan pesan `chore: update preprocessed dataset [skip ci]` apabila terdapat perubahan.

## GitHub Secrets yang Diperlukan

Atur melalui **Settings → Secrets and variables → Actions**:

- `username` — nilai `git config user.name` untuk commit otomatis dataset hasil preprocessing.
- `email` — nilai `git config user.email` untuk commit otomatis dataset hasil preprocessing.

## Reproduksi Lokal

```bash
pip install pandas==2.3.3 numpy==2.5.5 scikit-learn==1.10.0
python preprocessing/automate_Robert.py
```

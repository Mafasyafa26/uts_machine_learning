# UTS Machine Learning - Regresi Linear dan Naive Bayes

Mata Kuliah : Machine Learning  
Kelas       : IFD12  
Prodi       : Informatika PJJ S1  
Nama        : Mafasyafa Annisa Zukhruff  
NIM         : 230401010036  
Dosen       : Syahid Abdullah, S.Si., M.Kom.

---

Repository ini berisi pengerjaan UTS Machine Learning yang terdiri dari dua tugas utama: regresi linear menggunakan data Social Network Ads dan klasifikasi Naive Bayes menggunakan data Iris. Semua hasil visualisasi dan evaluasi otomatis disimpan pada folder outputs.

---

## 1. Regresi Linear (Age ke Estimated Salary)

Pada bagian pertama, dataset Social_Network_Ads.csv digunakan untuk memprediksi EstimatedSalary berdasarkan Age.  
Tahapan yang dilakukan:

- Memuat dataset
- Memisahkan data menjadi train-test (80:20)
- Melakukan standardisasi fitur Age
- Melatih model Linear Regression
- Menghitung nilai MSE, R², koefisien, dan intercept
- Membuat grafik garis regresi dan menyimpannya ke folder outputs

Hasil utama muncul di terminal ketika program dijalankan, sedangkan grafik tersimpan sebagai nomor1_regresi.png.

---

## 2. Klasifikasi Naive Bayes (Iris Dataset)

Bagian kedua menggunakan dataset Iris untuk mengklasifikasikan tiga jenis bunga.  
Tahapan pengerjaan:

- Menghapus kolom Id (jika ada)
- Memisahkan data train-test dengan stratify
- Melakukan standardisasi empat fitur
- Melatih Gaussian Naive Bayes
- Menghasilkan akurasi, confusion matrix, dan classification report
- Menyimpan visualisasi confusion matrix ke folder outputs

Visualisasi tersimpan sebagai nomor2_confusion_matrix.png dan laporan lengkap ada di nomor2_results.txt.

---

## Cara Menjalankan Program

Pastikan Python sudah terinstall.  
Install library yang diperlukan:
'pip install pandas numpy matplotlib seaborn scikit-learn'

Terdapat dua cara untuk menjalankan file uts_ml.py:

### A. Via VS Code
1. Buka folder project di VS Code  
2. Buka Terminal → New Terminal  
3. Jalankan:
   'python uts_ml.py'

### B. Via CMD atau PowerShell
1. Buka CMD/PowerShell  
2. Arahkan ke folder project:
   'cd C:\Users\NamaUser\Documents\UTS_ML'
3. Jalankan:
   'python uts_ml.py'

Setelah dijalankan:
- Hasil regresi dan Naive Bayes tampil di terminal  
- Semua grafik dan file hasil evaluasi otomatis tersimpan pada folder outputs

---

## Struktur Folder
UTS_ML/
│
├── uts_ml.py
├── Social_Network_Ads.csv
├── Iris.csv
│
├── outputs/
│ ├── nomor1_regresi.png
│ ├── nomor1_results.txt
│ ├── nomor2_confusion_matrix.png
│ └── nomor2_results.txt
│
└── README.md

---

## Catatan

Kode ditulis dengan alur yang sederhana supaya mudah dipahami saat diperiksa maupun saat presentasi. Proses pemodelan dilakukan secara bertahap tanpa library tambahan di luar kebutuhan machine learning.

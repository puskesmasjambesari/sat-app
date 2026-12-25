# SPEC.md — Statistikian Analytic Tools (SAT) v1.0

Dokumen ini adalah kontrak arsitektur tunggal (*Single Source of Truth*) untuk pengembangan, integrasi modul ST Engine, pengujian di GitHub Pages, dan migrasi hosting **SAT (Statistikian Analytic Tools)**. Seluruh pengembangan lintas sesi wajib mematuhi spesifikasi ini.

---

## 1. Identitas & Prinsip Arsitektur

- **Nama Aplikasi:** SAT (Statistikian Analytic Tools)
- **Konsep Utama:** Aplikasi analitik statistik berbasis web bergaya JASP (*Single Dataset, Multiple Analyses*) yang berjalan 100% di sisi klien (*client-side SPA*) tanpa pemrosesan *backend* server.
- **Stack Teknologi:** Vanilla JavaScript (ES6+ Modules), HTML5, dan CSS3 murni. Tanpa *framework* (React/Vue/Angular) dan tanpa *build tools* (Webpack/Vite/Node.js) agar berkas statis dapat langsung diunggah ke GitHub Pages maupun *shared hosting* standar.
- **Kebijakan Eksekusi:** Kalkulasi hanya dijalankan saat pengguna menekan tombol **Run Analysis** (tanpa *real-time auto-preview*) untuk mencegah *UI freeze* dan menjaga konsumsi memori browser.
- **Kebijakan Output:** Murni menyajikan hasil komputasi statistik (tabel berstandar APA, matriks, grafik vektor SVG, dan catatan teknis estimasi). **Dilarang menyertakan** kolom kesimpulan otomatis, narasi interpretasi hasil, atau penjelasan teori.

---

## 2. Struktur Direktori Proyek

```text
sat-app/
├── .nojekyll                   # Wajib: menonaktifkan filter Jekyll di GitHub Pages
├── index.html                  # Entry point tunggal (App Shell bergaya JASP)
├── SPEC.md                     # Dokumen kontrak arsitektur ini
├── assets/
│   └── icons/                  # Ikon SVG lokal (Scale, Ordinal, Nominal, Ribbon)
├── css/
│   ├── tokens.css              # Variabel tema, warna, tipografi, spasi
│   ├── layout.css              # Tata letak: Top Bar, Ribbon, Split Pane, Modal
│   ├── datagrid.css            # Gaya Data View (Virtual Scroll) & Variable Summary
│   └── output-apa.css          # Gaya tabel akademik APA, grafik SVG, & format cetak
├── data/
│   └── presets/
│       ├── manifest.json       # Indeks metadata seluruh Master Preset
│       └── general_cross_section.csv  # Master Preset Tahap 1 (ditambah bertahap)
├── libs/
│   └── xlsx.mjs                # SheetJS ES Module lokal (dimuat secara Lazy Load)
└── js/
    ├── app.js                  # Bootstrapper & penghubung seluruh komponen inti
    ├── core/
    │   ├── eventBus.js         # Sistem pub/sub komunikasi antar komponen
    │   ├── dataStore.js        # Single Source of Truth dataset & precomputed metadata
    │   ├── resultStore.js      # Penyimpanan tumpukan Analysis Instances
    │   ├── registry.js         # Pendaftaran kategori Ribbon & lazy loader modul
    │   ├── runner.js           # Execution Adapter seragam (js-sync, js-worker, webr)
    │   ├── webrRuntime.js      # Lazy Singleton WebR (jalan terakhir, PostMessage)
    │   └── math/               # Shared Math Core untuk seluruh modul Vanilla JS
    │       ├── linalg.js       # Operasi matriks, QR, Cholesky, SVD, Eigen
    │       ├── distributions.js# PDF, CDF (p-value), Quantile (Z, t, Chi2, F)
    │       └── optimizers.js   # IRLS, BFGS/Nelder-Mead MLE, Bootstrap utilitas
    ├── ui/
    │   ├── ribbon.js           # Top Bar, menu Ribbon, & modal Data Library/Import
    │   ├── dataView.js         # Spreadsheet Virtual Scroll, viewIndices, Variable Summary
    │   ├── configPanel.js      # Generator otomatis panel kiri (Slots & Options)
    │   ├── outputRenderer.js   # Pencetak tunggal Output JSON -> Tabel APA & SVG
    │   └── exportEngine.js     # Ekspor terpusat (Copy APA/TSV, Word, Excel, SVG/PNG)
    ├── workers/
    │   └── computeWorker.js    # Web Worker generik untuk komputasi Vanilla JS berat
    └── modules/                # Seluruh modul ST Engine (dimuat via Lazy Load)
        ├── descriptives/
        ├── hypothesis/
        ├── regression/
        ├── panel/
        ├── timeseries/
        ├── sem/
        └── datatools/
```

---

## 3. Kebijakan Komputasi: Vanilla JS First, WebR Last Resort

Saat mengintegrasikan modul ST Engine lama, konversi ke Vanilla JS murni adalah prioritas utama agar aplikasi tetap instan, ringan, dan bebas unduhan biner besar.

### 3.1 Hirarki Pemilihan Engine
1. **`js-sync` (Prioritas 1):** Vanilla JS langsung di *main thread* untuk kalkulasi cepat (di bawah ~200 ms).
2. **`js-worker` (Prioritas 2):** Vanilla JS dieksekusi melalui `js/workers/computeWorker.js` di *background thread*. Pilihan utama pengganti WebR untuk kalkulasi berat/iteratif (bootstrapping, MLE, matriks instrumen besar, simulasi IRF/FEVD) agar UI tidak membeku.
3. **`webr` (Jalan Terakhir):** Hanya digunakan apabila suatu modul ST Engine sangat bergantung pada algoritma internal paket R yang terlalu kompleks untuk ditulis ulang tanpa mengorbankan akurasi desimal terhadap LISREL/AMOS/R (misalnya variasi tertentu pada CB-SEM).

### 3.2 Shared Math Core (`js/core/math/`)
Modul analisis dilarang menduplikasi fungsi inversi matriks atau *p-value* secara terpisah. Seluruh modul Vanilla JS wajib mengimpor fungsi bersama dari:
- `linalg.js`: Matriks dasar, dekomposisi QR, Cholesky, SVD (tahan multikolinearitas), dan pemecah *eigenvalue/eigenvector*.
- `distributions.js`: Perhitungan eksak PDF, CDF, dan kuantil untuk distribusi $Z$, $t$, $\chi^2$, dan $F$ berbasis fungsi Gamma/Beta tak lengkap.
- `optimizers.js`: Kerangka IRLS, optimasi numerik (BFGS / Nelder-Mead), dan mesin *bootstrap* terpusat.

### 3.3 Spesifikasi Teknis WebR (`js/core/webrRuntime.js`)
- **Jalur Komunikasi Wajib:** Dikunci secara eksplisit ke `ChannelType.PostMessage` agar berjalan 100% stabil di GitHub Pages dan hosting standar tanpa membutuhkan header `COOP`/`COEP` (`SharedArrayBuffer`) dan tanpa skrip `coi-serviceworker`.
- **Lazy Singleton:** WebR tidak diinisialisasi saat aplikasi dibuka (*zero initial cost*). Biner R-WASM hanya diunduh dan diaktifkan pada detik pengguna menekan **Run** pada modul bertanda `engine: "webr"`.
- **Versi Terkunci:** Menggunakan versi rilis WebR spesifik (pin version, bukan `/latest/`) pada tahap uji coba GitHub Pages, dengan opsi `baseUrl`/`repoUrl` yang dapat diarahkan ke direktori lokal saat migrasi ke hosting mandiri.
- **Pembersihan Memori:** Setiap selesai satu eksekusi analisis, *runtime* menjalankan `rm(list = ls())` pada lingkungan R untuk mencegah pembengkakan RAM.

---

## 4. Manajemen Aset Lokal, Path Relatif & Deployment

1. **SheetJS Lokal (`./libs/xlsx.mjs`):**
   - Menggunakan berkas ES Module lokal (bukan CDN eksternal).
   - Dimuat secara **Lazy Loading** menggunakan `await import(new URL('../../libs/xlsx.mjs', import.meta.url))` hanya saat pengguna mengunggah file `.xlsx`/`.xls` atau menekan **Export Excel**. Pengguna file `.csv` atau preset tidak dibebani unduhan library Excel.
2. **Aturan Path Relatif:**
   - Dilarang keras memakai path berawalan `/` (misalnya `/libs/...` atau `/data/...`) karena akan error 404 pada sub-direktori GitHub Pages (`https://user.github.io/repo/`). Selalu gunakan `./` atau `new URL(..., import.meta.url)`.
3. **Pengujian Lokal & Hosting:**
   - Pengujian di komputer lokal wajib melalui HTTP server lokal (misal VS Code Live Server atau `python -m http.server`), bukan protokol `file://`.
   - Saat migrasi ke hosting mandiri (Apache/LiteSpeed), pastikan `.htaccess` menetapkan MIME Type `application/wasm .wasm` serta `application/javascript .mjs`, dan nonaktifkan *JS Minify/Combine* khusus pada folder SAT.

---

## 5. Taksonomi Menu Top Ribbon & Pemetaan Modul (v1.1 — 34 Modul)

Seluruh kategori Ribbon berstatus *disabled* sebelum dataset dimuat, kecuali kategori bertanda `requiresData: false` (**Utilities**).

| Kategori Ribbon | Cakupan Sub-Menu Analisis (1 Bawaan + 33 ST Engine) | Target Engine Utama |
|---|---|---|
| **Descriptives** | Descriptive Statistics (`ready`), Normalitas, Validitas | `js-sync` |
| **Hypothesis** | Independent T & Mann-Whitney, Paired T & Wilcoxon, ANOVA & MANOVA, Chi-Square, Spearman & Kendall Tau | `js-sync` |
| **Regression** | *Linear & IV:* Regresi Linear Sederhana, Regresi Linear Berganda, Curve Estimasi, TSLS / 2SLS<br>*Categorical & Limited:* Regresi Logistik, Regresi Ordinal, Regresi Multinomial, Probit & Tobit<br>*GLM & Survival:* Generalized Linear Model (GLM), Analisis Survival | `js-sync` / `js-worker` |
| **Panel Data** | Regresi Data Panel (CEM / FEM / REM), GMM (Dynamic Panel) | `js-worker` |
| **Time Series** | Stasioneritas, ARIMA, ECM, ARDL, VAR, VECM | `js-worker` |
| **Multivariate** | Analisis Faktor, Analisis Diskriminan, Kluster K-Means, Kluster Hirarki | `js-sync` / `js-worker` |
| **SEM & Path** | Path Analysis, PLS-SEM, CB-SEM | `js-worker` *(CB-SEM: evaluasi `js-worker` vs `webr`)* |
| **Utilities** (`requiresData: false`) | Sampel Minimal (tanpa perlu memuat dataset) | `js-sync` |

---

## 6. Arsitektur `DataStore` & Strategi Master Preset

### 6.1 Skema `DataStore` (Single Source of Truth)
Data disimpan dalam format *columnar array* (berbasis kolom) yang bersifat **imutable** untuk nilai barisnya, dilengkapi statistik metadata yang dihitung satu kali (*single-pass* $O(N)$) tepat saat file selesai diimpor.

```json
{
  "meta": {
    "id": "ds_1735140000",
    "name": "general_cross_section.csv",
    "source": "preset | upload",
    "sheetName": null,
    "rowCount": 150,
    "colCount": 9,
    "totalMissingCells": 4,
    "varsWithMissing": 2,
    "loadedAt": "2026-12-26T00:00:00Z"
  },
  "variables": [
    {
      "id": "v_0",
      "name": "Income",
      "label": "Income",
      "dataType": "number",
      "measure": "scale",
      "validCount": 148,
      "missingCount": 2,
      "missingPct": 1.33,
      "uniqueCount": 141,
      "min": 2.4,
      "max": 48.9
    }
  ],
  "columns": {
    "Income": [12.5, 18.2, null, 24.0]
  }
}
```

**Aturan Normalisasi `DataStore`:**
- **Parser CSV:** Deteksi otomatis pemisah kolom (`,` vs `;` vs tab) dan penanganan nilai bertanda kutip (*quoted strings*).
- **Parser Excel:** Jika berkas `.xlsx`/`.xls` memiliki lebih dari satu *worksheet*, tampilkan modal pemilih *sheet* sebelum memuat ke `DataStore`.
- **Nilai Hilang:** Sel kosong, `NA`, `N/A`, `#N/A`, `NaN`, atau tanda `-` tunggal pada kolom numerik dinormalisasi menjadi `null`.
- **Skala Pengukuran (`measure`):** `scale`, `ordinal`, atau `nominal`. Dideteksi otomatis saat impor, tetapi dapat diubah manual oleh pengguna kapan saja tanpa membaca ulang data.
- **DataContext Helper:** Modul menerima objek `dataContext` yang menyediakan metode siap pakai seperti `getColumn(name)`, `getMatrix(names, { missing: "listwise" })`, dan `getVariableMeta(name)`.

### 6.2 Strategi Master Preset (`data/presets/manifest.json`)
Dataset preset ditambahkan secara inkremental berbasis struktur data (bukan satu preset per satu modul):
1. `general_cross_section.csv` *(Tahap 1)*: Campuran *Scale*, *Ordinal*, *Nominal* (2 & >2 grup), biner `0/1`, plus beberapa sel *missing* — melayani Deskriptif, Uji Beda, Regresi, Logistik, GLM, Diskriminan, dan Path.
2. `macro_panel_data.csv` *(Sesi Panel)*: `Entity_ID`, `Year`, dan variabel makro untuk CEM/FEM/REM, Diff/Sys-GMM, dan GMM PVAR.
3. `macro_time_series.csv` *(Sesi Time Series)*: `Period` dan seri waktu berkointegrasi untuk ARIMA, ARDL, dan VECM.
4. `survey_latent_sem.csv` *(Sesi SEM)*: Indikator kuesioner Likert multi-konstruk untuk PLS-SEM dan CB-SEM.
5. `survival_experiment.csv` *(Opsional — Sesi Survival/Eksperimen)*: `Time`, `Status`, faktor perlakuan, dan kovariat.

---

## 7. Spesifikasi Antarmuka (UI/UX) & Data View

### 7.1 Empat Zona Utama Layout
1. **Top Bar:** Tombol **File/Data** (Open CSV/Excel, Data Library, Close Data, Export All Results), lencana dataset aktif (`nama_file — N × K`), dan tombol sakelar **Data View** / **Analysis View**.
2. **Analysis Ribbon:** Daftar kategori menu dengan *dropdown* sub-analisis.
3. **Welcome / Data Library State:** Layar awal saat belum ada data, berisi zona *Drag & Drop / Browse* file dan kartu dataset preset dari `manifest.json`.
4. **Workspace Utama:** Berganti antara **Data View** dan **Analysis View** (*split-pane* bergaya JASP dengan garis pemisah yang dapat digeser).

### 7.2 Spesifikasi Teknis Data View (Performa Tinggi)
- **Nilai Sel *Read-Only*, Metadata *Editable*:** Isi sel tidak dapat diedit seperti Excel demi mencegah *stale results* dan menjaga integritas data. Pengubahan hanya diizinkan pada skala pengukuran (`Scale`/`Ordinal`/`Nominal`) dan opsi visual presisi desimal.
- **Virtual Scrolling + Sticky Row Number:** Hanya merender baris yang tampak di *viewport* (~35–45 baris) dengan kolom nomor baris `#` menempel di kiri (`position: sticky`).
- **Proyeksi Indeks (`viewIndices` — `Int32Array`):** Data asli di `DataStore` tidak pernah diubah urutannya (krusial untuk Time Series & Panel). Seluruh interaksi tampilan bekerja pada larik indeks proyeksi:
  - **Sorting Kolom (3-State):** Klik *header* berputar pada *Ascending ↑* → *Descending ↓* → *Original Order*.
  - **Pencarian Baris Terbatas (*Debounced Scoped Filter*):** *Debounce* 250 ms, pilihan cakupan `Semua Kolom` atau satu kolom spesifik, serta tombol sekali klik **"Hanya Baris Missing"**. Saat filter aktif, tampilkan penanda tegas bahwa filter hanya bersifat visual dan tidak memotong dataset analisis.
- **Summary Strip:** Baris status tipis di atas grid yang langsung membaca *cache* metadata (`Baris × Kolom`, total & persentase *missing*, jumlah variabel bermasalah) dengan beban CPU nol.
- **Sub-Tab *Variable Summary*:** Tampilan daftar vertikal seluruh variabel (1 baris per variabel) berisi Nama, kontrol ubah Skala cepat, Tipe Data, Valid N, Missing N (%), Unique, serta Min/Max.

---

## 8. Kontrak Antarmuka Modul Analisis (`Module Interface Contract`)

Setiap berkas modul di `/js/modules/` wajib mengekspor satu objek default sesuai kontrak berikut:

```javascript
export default {
  meta: {
    id: "descriptive-stats",
    name: "Descriptive Statistics",
    category: "descriptives",
    engine: "js-sync",           // "js-sync" | "js-worker" | "webr"
    version: "1.0.0",
    customPanel: false           // true khusus untuk UI kompleks (misal sintaks SEM)
  },

  // Dirender otomatis oleh ConfigPanel di panel kiri
  slots: [
    {
      id: "variables",
      label: "Variables",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "splitBy",
      label: "Split By (Optional)",
      multiple: false,
      required: false,
      allowedMeasures: ["nominal", "ordinal"]
    }
  ],

  // Akordeon opsi di bawah slots
  options: [
    {
      group: "Statistics",
      collapsed: false,
      items: [
        { id: "mean", type: "checkbox", label: "Mean", default: true },
        { id: "sd", type: "checkbox", label: "Std. Deviation", default: true },
        { id: "skewKurt", type: "checkbox", label: "Skewness & Kurtosis", default: false }
      ]
    }
  ],

  // Validasi sebelum komputasi dijalankan
  validate(dataContext, config) {
    return { valid: true, errors: [], warnings: [] };
  },

  // Fungsi komputasi murni (DILARANG menyentuh DOM/HTML)
  async run(dataContext, config, runtime) {
    // Mengembalikan objek sesuai Output JSON Schema (Bagian 9)
  }
};
```

---

## 9. Skema Output Terstandarisasi (`Output JSON Schema`)

Setiap fungsi `run()` wajib mengembalikan struktur data berikut. Modul dilarang membangun elemen `<table>` HTML sendiri atau menyisipkan teks kesimpulan.

```json
{
  "title": "Linear Regression",
  "subtitle": "Method: Ordinary Least Squares (OLS)",
  "meta": {
    "nUsed": 148,
    "nExcluded": 2,
    "computeTimeMs": 12
  },
  "blocks": [
    {
      "id": "tbl_coefficients",
      "type": "table",
      "title": "Coefficients",
      "columns": [
        { "key": "term", "label": "Variable", "align": "left", "format": "text" },
        { "key": "b", "label": "Unstandardized", "align": "right", "format": "number", "decimals": 3 },
        { "key": "se", "label": "Std. Error", "align": "right", "format": "number", "decimals": 3 },
        { "key": "t", "label": "t", "align": "right", "format": "number", "decimals": 3 },
        { "key": "p", "label": "p", "align": "right", "format": "pvalue", "decimals": 3 }
      ],
      "rows": [
        { "term": "(Intercept)", "b": 1.245, "se": 0.312, "t": 3.990, "p": 0.00008 }
      ],
      "footnotes": [
        "Note. Estimasi OLS dengan listwise deletion (N = 148)."
      ]
    },
    {
      "id": "mtx_corr",
      "type": "matrix",
      "title": "Correlation Matrix",
      "headers": ["Var1", "Var2"],
      "rows": [["Var1", 1.0, 0.542], ["Var2", 0.542, 1.0]],
      "decimals": 3,
      "footnotes": []
    },
    {
      "id": "plt_diag",
      "type": "chart",
      "title": "Residual Plot",
      "renderType": "svg",
      "svg": "<svg viewBox='0 0 600 400'>...</svg>",
      "footnotes": []
    },
    {
      "id": "ntc_info",
      "type": "notice",
      "level": "warning",
      "message": "2 observasi dikecualikan karena mengandung nilai hilang."
    }
  ]
}
```

**Aturan Pemformatan Terpusat (`OutputRenderer`):**
- Tipe blok yang diizinkan hanya empat: `table`, `matrix`, `chart` (SVG), dan `notice` (khusus pesan teknis/validasi).
- Format `pvalue` otomatis menampilkan nilai di bawah `0.001` sebagai `< .001` pada layar dan dokumen ekspor, sambil mempertahankan angka *float* asli di memori JSON.

---

## 10. Kontrak `ResultStore` & Central Export Engine

- **Analysis Instance di `ResultStore`:** Setiap eksekusi **Run** menambahkan satu objek `{ instanceId, moduleId, moduleName, createdAt, configSnapshot, outputJson, isCollapsed }`. Memilih kartu hasil lama akan memulihkan `configSnapshot` ke panel kiri untuk dimodifikasi atau dijalankan ulang.
- **Ekspor Terpusat (`ExportEngine`):**
  1. **Copy Table:** Menyalin format ganda ke clipboard (*Rich HTML APA* siap tempel ke Microsoft Word + *TSV* siap tempel ke Excel).
  2. **Export Word (`.doc`):** Menghasilkan dokumen bergaya tabel APA (garis horizontal atas, bawah header, dan bawah tabel; tanpa garis vertikal) untuk satu hasil atau seluruh isi `ResultStore`.
  3. **Export Excel (`.xlsx`):** Menggunakan `libs/xlsx.mjs` secara *lazy load*, menulis tiap tabel sebagai *sheet* terpisah dengan tipe data numerik asli.
  4. **Export Grafik:** Unduh vektor `.svg` dan raster `.png` beresolusi tinggi (skala 2x–3x).

---

## 11. Protokol Migrasi ST Engine & Pengelolaan Sesi

1. **Pisah Sesi per Rumpun Analisis:** Setiap sesi migrasi baru dimulai dengan mengunggah berkas `SPEC.md` ini beserta kode ST Engine lama yang akan diintegrasikan.
2. **Hapus UI & Narasi Lama:** Seluruh kode HTML form, pembaca CSV lokal, tombol ekspor lama, dan blok teks kesimpulan/penjelasan dibuang total.
3. **Konversi ke Vanilla JS + Shared Math Core:** Kode kalkulasi dipertahankan akurasinya (atau dikonversi dari WebR ke Vanilla JS menggunakan `js/core/math/` dan `js-worker` bila memungkinkan).
4. **Kepatuhan Kontrak:** Input dipetakan ke `slots`/`options`; keluaran angka dipetakan ke `Output JSON Schema`.
5. **Validasi Paritas Numerik:** Setiap modul baru diuji pada Master Preset yang sama melawan ST Engine lama untuk memverifikasi kesamaan nilai desimal sebelum dinyatakan selesai.

---

## 12. Peta Tahapan Pengembangan

- **Tahap 1 — Pondasi & Data Engine:** `.nojekyll`, `SPEC.md`, `index.html`, CSS (`tokens.css`, `layout.css`, `datagrid.css`), `eventBus.js`, `dataStore.js` (CSV + *lazy* SheetJS + pemilih sheet), `registry.js` (kerangka menu Ribbon), `ribbon.js`, `dataView.js` (*Virtual Scroll*, `viewIndices`, *sorting*, pencarian/filter *missing*, *Summary Strip*, *Variable Summary*), `app.js`, serta `manifest.json` + `general_cross_section.csv`.
- **Tahap 2 — Kerangka Analisis, Math Core Dasar, Renderer & Ekspor:** `configPanel.js`, `runner.js`, `computeWorker.js`, `js/core/math/` dasar, `resultStore.js`, `outputRenderer.js` (`output-apa.css`), `exportEngine.js`, dan 1 modul uji coba lengkap (*Descriptive Statistics*).
- **Tahap 3 — Uji Coba & Verifikasi di GitHub Pages:** Deploy repositori, uji *loading*, uji unggah file Excel/CSV besar, dan validasi ekspor Word/Excel.
- **Tahap 4 — Migrasi Bertahap Modul ST Engine:** Integrasi per rumpun analisis (Uji Beda, Regresi/GLM, Panel Data, Time Series, SEM/Path) disertai penambahan Master Preset sesuai kebutuhan.
- **Tahap 5 — Migrasi ke Hosting Mandiri:** Pemindahan seluruh berkas statis ke domain/subdomain produksi beserta konfigurasi `.htaccess`.

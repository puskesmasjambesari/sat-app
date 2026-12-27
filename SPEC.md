# SPEC.md — Statistikian Analytic Tools (SAT) v1.6

Dokumen ini adalah kontrak arsitektur tunggal (*Single Source of Truth*) untuk pengembangan, integrasi 35 modul analitik, pengujian di GitHub Pages, dan migrasi hosting **SAT (Statistikian Analytic Tools)**. Seluruh sesi pengembangan lintas percakapan wajib mematuhi spesifikasi ini.

---

## 1. Identitas & Prinsip Arsitektur

- **Nama Aplikasi:** SAT — Statistikian Analytic Tools (`Design by Anwar Hidayat - CEO: statistikian.com`)
- **Bahasa Antarmuka:** **100% English UI** untuk seluruh menu, Ribbon, panel konfigurasi, label tabel output, pesan validasi, dan notifikasi (kecuali banner layanan khusus pada footer panel output).
- **Konsep Utama:** Aplikasi analitik statistik berbasis web bergaya JASP (*Single Dataset, Multiple Analyses*) yang berjalan 100% di sisi klien (*client-side SPA*) tanpa pemrosesan *backend* server.
- **Stack Teknologi:** Vanilla JavaScript (ES6+ Modules), HTML5, dan CSS3 murni. Tanpa *framework* (React/Vue/Angular) dan tanpa *build tools* (Webpack/Vite/Node.js) agar langsung berjalan di GitHub Pages maupun *shared hosting* standar.
- **Kebijakan Eksekusi:** Kalkulasi dijalankan manual melalui tombol **Run Analysis** (tanpa *real-time auto-preview*) untuk mencegah *UI freeze* dan menjaga kestabilan memori browser.
- **Kebijakan Output:** Murni menyajikan hasil komputasi statistik (tabel berstandar APA, matriks, grafik vektor SVG, dan catatan teknis estimasi). **Dilarang menyertakan** kolom kesimpulan otomatis, narasi interpretasi hasil, atau penjelasan teori.
- **Kebijakan Opsi Default:** Opsi konfigurasi yang tercentang secara *default* hanya mencakup fitur standar yang aktif secara bawaan di SPSS atau JASP.

---

## 2. Struktur Direktori Proyek (Baseline Terverifikasi v1.6)

```text
sat-app/
├── .nojekyll                        # Wajib: menonaktifkan filter Jekyll di GitHub Pages
├── index.html                       # Entry point tunggal (App Shell bergaya JASP + CTA Banner)
├── SPEC.md                          # Dokumen kontrak arsitektur ini (v1.6)
├── css/
│   ├── tokens.css                   # Variabel warna, tipografi, dimensi layout
│   ├── layout.css                   # Top Bar, Ribbon, Dropdown Groups, Welcome, Modal
│   ├── datagrid.css                 # Editable Data Grid, Variable Summary, Value Labels Modal
│   └── output-apa.css               # ConfigPanel (termasuk select ellipsis guard), APA Tables, CTA Banner
├── data/
│   └── presets/
│       ├── manifest.json            # Indeks metadata Master Presets & defaultValueLabels
│       └── general_cross_section.csv# Master Preset 1 (ditambah bertahap per rumpun data)
├── libs/
│   └── xlsx.mjs                     # SheetJS ES Module lokal (dimuat secara Lazy Load)
└── js/
    ├── app.js                       # Bootstrapper & split-pane resizer
    ├── core/
    │   ├── eventBus.js              # Pub/Sub komunikasi antar komponen
    │   ├── dataStore.js             # Single Source of Truth (CRUD, strict typing, Value Labels)
    │   ├── resultStore.js           # Penyimpanan tumpukan Analysis Instances
    │   ├── registry.js              # Pendaftaran 8 kategori Ribbon (35 modul) & Lazy Loader
    │   ├── runner.js                # Execution Adapter seragam (js-sync, js-worker, webr)
    │   ├── webrRuntime.js           # Lazy Singleton WebR (jalan terakhir, PostMessage)
    │   └── math/                    # Shared Math Core untuk seluruh modul Vanilla JS
    │       ├── linalg.js            # Matriks, solveLinear, invertMatrix, Cholesky, QR, OLS-QR, Jacobi Eigen
    │       ├── distributions.js     # logGamma, GammaP, BetaI(x, a, b), Normal/t/Chi2/F PDF/CDF/P/Quantile
    │       └── optimizers.js        # Mulberry32 Seeded RNG, Nelder-Mead, IRLS, runBootstrap
    ├── ui/
    │   ├── ribbon.js                # Top Bar, File Menu, New Blank Dataset, Ribbon, Presets, Sheet Picker
    │   ├── dataView.js              # Virtual Scroll Editable Grid, Variable Summary, Value Labels Editor
    │   ├── configPanel.js           # Generator panel kiri (Slots, Options, Scroll Preserve, CustomPanel Hook)
    │   ├── outputRenderer.js        # Pencetak tunggal Output JSON -> Tabel APA, Matriks, SVG, Notice
    │   └── exportEngine.js          # Format sel, Copy APA+TSV, Word (.doc), Excel (.xlsx), SVG/PNG
    ├── workers/
    │   └── computeWorker.js         # Web Worker ES Module generik (termasuk DataContext + Value Labels)
    └── modules/                     # Seluruh modul analisis (dimuat via Lazy Load)
        ├── descriptives/
        │   ├── descriptiveStats.js  # status: "ready"
        │   ├── normality.js         # status: "ready"
        │   └── validity.js          # status: "ready"
        ├── hypothesis/
        │   ├── independentTMW.js    # status: "ready"
        │   ├── pairedTWilcoxon.js   # status: "ready"
        │   ├── glmCore.js           # Shared GLM Engine (QR-WLS, Type I/II/III, Power, HC0-HC4)
        │   ├── glmDiagnostics.js    # Shared Diagnostics (Studentized Range, SW, Levene, Box's M, BP, White)
        │   ├── glmPlots.js          # Shared SVG Plots (Profile Plot CI, Q-Q Plot, Resid vs Pred)
        │   ├── anovaManova.js       # status: "ready" (ANOVA, MANOVA, ANCOVA, MANCOVA + Contrasts)
        │   ├── rmCore.js            # Shared Repeated Measures Engine (Sphericity, GG/HF/LB, Contrasts, Friedman)
        │   ├── rmPanel.js           # Custom Panel SPSS-style untuk Repeated Measures
        │   ├── rmAnovaManova.js     # status: "ready" (RM-ANOVA, RM-MANOVA, RM-ANCOVA, RM-MANCOVA)
        │   ├── chiSquareCore.js     # Shared Contingency Table Engine (Crosstab, Chi2, Fisher, MC, CMH, SVG Bar)
        │   ├── chiSquare.js         # status: "ready" (Chi-Square & Nominal Crosstabs + Layer/CMH/Kappa/McNemar)
        │   └── spearmanKendall.js   # status: "ready" (Spearman, Kendall tau-a/b/c, Gamma, Somers' d, J-T, Bubble SVG)
        ├── regression/
        │   ├── linearCore.js        # Shared Linear Engine (QR, OLS/WLS, HC0-HC4/HAC, 3-Block Hierarchical, Forecast)
        │   ├── linearDiagnostics.js # Shared Diagnostics (RESET, Lack of Fit, Normality, Hetero/Glejser, BKW, DW/BG, CUSUM/SQ)
        │   ├── linearPlots.js       # Shared SVG Plots (Scatter+CI+PI, CoefPlot, ZPRED/SRESID, Q-Q, Hist, Cook's D, CUSUM/SQ, Forecast)
        │   ├── simpleLinear.js      # status: "ready" (SLR + WLS + HC0-HC4/HAC + Assumptions + Lack of Fit + CUSUM/SQ)
        │   ├── multipleLinear.js    # status: "ready" (MLR + 3-Block Enter/Stepwise/Remove/Backward/Forward + Collinearity + Assumptions + CUSUM/SQ)
        │   ├── curveCore.js         # Shared Curve Engine (11 Model SPSS CURVEFIT, Delta Method SE, SPSS Linearity Test, RESET, Overlay SVG)
        │   └── curveEstimation.js   # status: "ready" (Curve Estimation + Multi-DV/Time Sequence + SPSS Linearity Test + Original-Scale AIC/BIC)
        ├── panel/
        ├── timeseries/
        ├── multivariate/
        ├── sem/
        └── utilities/
```

---

## 3. Kebijakan Komputasi: Vanilla JS First, WebR Last Resort

Saat mengintegrasikan modul ST Engine lama (termasuk yang sebelumnya berbasis WebR), konversi ke Vanilla JS murni adalah **pilihan pertama** agar aplikasi instan, ringan, dan bebas unduhan biner puluhan megabita.

### 3.1 Hirarki Pemilihan Engine
1. **`js-sync` (Prioritas 1):** Vanilla JS langsung di *main thread* untuk komputasi cepat (di bawah ~200 ms).
2. **`js-worker` (Prioritas 2):** Vanilla JS di *background thread* via `js/workers/computeWorker.js`. Pilihan utama pengganti WebR untuk komputasi berat/iteratif (bootstrapping, MLE, matriks instrumen GMM, optimasi ARIMA/ARDL/VECM, simulasi IRF/FEVD, K-Means/Hirarki) agar UI tetap responsif.
3. **`webr` (Jalan Terakhir):** Hanya digunakan jika suatu modul ST Engine sangat bergantung pada algoritma internal paket R yang terlalu kompleks untuk ditulis ulang tanpa mengorbankan akurasi desimal terhadap R/LISREL/AMOS.

### 3.2 Shared Math Core & Reusable Engines
Modul baru dilarang menduplikasi fungsi inversi matriks atau distribusi probabilitas secara terpisah; wajib mengimpor fungsi bersama dari:
- **`js/core/math/linalg.js`:** `zeros`, `identity`, `cloneMatrix`, `transpose`, `dot`, `matMul`, `matVecMul`, `addMat`, `subMat`, `scaleMat`, `trace`, `solveLinear`, `invertMatrix`, `cholesky`, `qrDecomposition`, `olsSolveQR`, `jacobiEigen`.
- **`js/core/math/distributions.js`:** `logGamma`, `regularizedGammaP`, `regularizedIncompleteBeta(x, a, b)` *(perhatikan urutan argumen: `x` di posisi pertama, bukan ketiga)*, `normalPDF`, `normalCDF`, `normalQuantile`, `studentTCDF`, `studentTPValueTwoTailed`, `studentTQuantile`, `chiSquareCDF`, `chiSquarePValue`, `chiSquareQuantile`, `fCDF`, `fPValue`, `fQuantile`.
- **`js/core/math/optimizers.js`:** `createSeededRNG`, `nelderMead`, `runIRLS`, `runBootstrap`.
- **Reusable Hypothesis/GLM Modules (`js/modules/hypothesis/`):**
  - `glmCore.js`: `qrRankRevealing`, `fitMultivariateQR` (OLS/WLS), `computeRobustSE` (HC0–HC4), `noncentralFCDF`, `computeObservedPower`, `computeMultivariateTests`.
  - `glmDiagnostics.js`: `shapiroWilkTest`, `computeModifiedBreuschPagan`, `computeWhiteTest`, `computeBoxMTest`, `computeBartlettSphericity`, `studentizedRangePValue`, `studentizedRangeQuantile`.
  - `chiSquareCore.js`: `buildContingencyTable`, `compactContingencyTable`, `sortCategories`, `isCategoryValueNumeric`, `computeChiSquareTests`, `computeMonteCarloExact`, `computeMantelHaenszel`, `buildClusteredBarSVG`.
- **Reusable Regression Modules (`js/modules/regression/`):**
  - `linearCore.js`: `qrSolveRankRevealing`, `computeCovarianceMatrix` (OLS, HC0–HC4, HAC Newey-West), `fitLinearModel` (OLS/WLS dengan exact SPSS Centered Leverage, Mahalanobis, SE Predicted, Adjusted Predicted, Deleted Residual, VIF/Tolerance/Mean VIF, Part/Partial), `computeModelComparison`, `computeExcludedVariables` (termasuk `minTolerance`), `runHierarchicalBlocks` (multi-block `enter`/`stepwise`/`remove`/`backward`/`forward`), `computeDescriptivesAndCorrelations` (termasuk bobot WLS), serta `computeForecast` *(disimpan siap pakai untuk rumpun Time Series)*.
  - `linearDiagnostics.js`: `computeRamseyReset`, `computeLackOfFitTest`, `computeNormalityDiagnostics` (SW, KS-Lilliefors, JB), `computeHeteroskedasticityTests` (BP Koenker, Modified BP, White, Glejser + koefisien per-prediktor), `computeCollinearityDiagnostics` (Belsley-Kuh-Welsch), `computeAutocorrelationTests` (DW + p-value Beta, BG LM), `computeCusumTests` (CUSUM & CUSUMSQ dengan p-value/batas kritis Pyke/Durbin eksak), dan `computeResidualsSummaryAndCasewise`.
  - `linearPlots.js`: `buildScatterFitSVG` (SLR CI+PI / MLR Obs vs Pred), `buildCoefficientPlotSVG`, `buildZpredSresidSVG`, `buildQQPlotSVG`, `buildResidualHistogramSVG`, `buildOutlierIndexSVG`, `buildCooksDistanceSVG`, `buildCusumSVG`, `buildCusumSqSVG`, serta `buildForecastSVG` *(disimpan siap pakai untuk rumpun Time Series)*.
  - `curveCore.js`: `CURVE_MODEL_DEFS`, `CURVE_MODEL_MAP`, `predictCurveY`, `formatCurveEquation`, `fitCurveModel`, `fitAllCurves` (11 model SPSS `CURVEFIT` dengan Householder QR terpusat untuk polinomial, transformasi balik eksak, Delta Method SE, serta metrik *Original-Scale* + AIC/BIC terkoreksi Jacobian), `computeSpssLinearityTest` (ANOVA *Between Groups Combined/Linearity/Deviation from Linearity* + *Measures of Association* $R, R^2, \eta, \eta^2$), `computeSimpleRamseyReset`, dan `buildCurveOverlaySVG`.

### 3.3 Spesifikasi Teknis WebR (`js/core/webrRuntime.js`)
- Dikunci secara eksplisit ke **`ChannelType.PostMessage`** agar stabil 100% di GitHub Pages dan hosting standar tanpa header `COOP`/`COEP` (`SharedArrayBuffer`) dan tanpa `coi-serviceworker`.
- Berjalan sebagai **Lazy Singleton** (*zero cost* di awal) dengan pembersihan workspace `rm(list = ls())` setiap selesai eksekusi.

---

## 4. Manajemen Aset Lokal, Path Relatif & Deployment

- **SheetJS Lokal (`./libs/xlsx.mjs`):** Dimuat secara *Lazy Loading* via `loadSheetJS()` hanya saat impor `.xlsx`/`.xls` atau ekspor Excel.
- **Aturan Path Relatif:** Dilarang menggunakan path berawalan `/` (misal `/js/...` atau `/data/...`). Selalu gunakan `./` atau `new URL(..., import.meta.url)` agar aman pada sub-direktori GitHub Pages maupun *shared hosting*.
- **GitHub Pages & Hosting Mandiri:** Wajib menyertakan file kosong `.nojekyll`. Saat migrasi ke hosting Apache/LiteSpeed, atur MIME Type `application/wasm .wasm` serta `application/javascript .mjs`, dan kecualikan folder SAT dari *JS Minify/Combine*.

---

## 5. Taksonomi Menu Top Ribbon (8 Kategori — 35 Modul)

Seluruh kategori Ribbon berstatus *disabled* sebelum dataset dimuat, kecuali kategori bertanda `requiresData: false` (**Utilities**). Progress saat ini: **12 / 35 modul `ready`** (kategori **Descriptives** 3/3, **Hypothesis** 6/6, **Regression** 3/10).

| Kategori | Sub-Menu Analisis (ID Modul) | Path Target (`js/modules/...`) | Target Engine | Status |
|---|---|---|---|---|
| **Descriptives** | Descriptive Statistics (`descriptive-stats`) | `descriptives/descriptiveStats.js` | `js-sync` | `ready` |
| | Normality Tests (`normality`) | `descriptives/normality.js` | `js-sync` | `ready` |
| | Validity Tests (`validity`) | `descriptives/validity.js` | `js-sync` | `ready` |
| **Hypothesis** | Independent T-Test & Mann-Whitney (`independent-t-mw`) | `hypothesis/independentTMW.js` | `js-sync` | `ready` |
| | Paired T-Test & Wilcoxon (`paired-t-wilcoxon`) | `hypothesis/pairedTWilcoxon.js` | `js-sync` | `ready` |
| | ANOVA, MANOVA, ANCOVA & MANCOVA (`anova-manova`) | `hypothesis/anovaManova.js` | `js-sync` | `ready` |
| | Repeated Measures ANOVA & MANOVA (`rm-anova-manova`) | `hypothesis/rmAnovaManova.js` | `js-sync` | `ready` |
| | Chi-Square & Crosstabs (`chi-square`) | `hypothesis/chiSquare.js` | `js-sync` | `ready` |
| | Spearman & Kendall's Tau (`spearman-kendall`) | `hypothesis/spearmanKendall.js` | `js-sync` | `ready` |
| **Regression** | *Linear & IV:* Simple Linear Regression (`simple-linear-regression`) | `regression/simpleLinear.js` | `js-sync` | `ready` |
| | *Linear & IV:* Multiple Linear Regression (`multiple-linear-regression`) | `regression/multipleLinear.js` | `js-sync` | `ready` |
| | *Linear & IV:* Curve Estimation (`curve-estimation`) | `regression/curveEstimation.js` | `js-sync` | `ready` |
| | *Linear & IV:* Two-Stage Least Squares / 2SLS (`tsls-2sls`) | `regression/tsls2sls.js` | `js-sync` | `planned` |
| | *Categorical & Limited:* Binary Logistic Regression (`binary-logistic`) | `regression/binaryLogistic.js` | `js-sync` | `planned` |
| | *Categorical & Limited:* Ordinal Regression (`ordinal-regression`) | `regression/ordinalRegression.js` | `js-worker` | `planned` |
| | *Categorical & Limited:* Multinomial Regression (`multinomial-regression`) | `regression/multinomialRegression.js` | `js-worker` | `planned` |
| | *Categorical & Limited:* Probit & Tobit Regression (`probit-tobit`) | `regression/probitTobit.js` | `js-worker` | `planned` |
| | *GLM & Survival:* Generalized Linear Models (`glm`) | `regression/glm.js` | `js-worker` | `planned` |
| | *GLM & Survival:* Survival Analysis (`survival-analysis`) | `regression/survivalAnalysis.js` | `js-worker` | `planned` |
| **Panel Data** | Panel Data Regression — CEM / FEM / REM (`static-panel`) | `panel/staticPanel.js` | `js-worker` | `planned` |
| | Dynamic Panel GMM (`dynamic-gmm`) | `panel/dynamicGmm.js` | `js-worker` | `planned` |
| **Time Series** | Stationarity Tests (`stationarity`) | `timeseries/stationarity.js` | `js-worker` | `planned` |
| | ARIMA Modeling (`arima`) | `timeseries/arima.js` | `js-worker` | `planned` |
| | Error Correction Model / ECM (`ecm`) | `timeseries/ecm.js` | `js-worker` | `planned` |
| | ARDL Modeling (`ardl`) | `timeseries/ardl.js` | `js-worker` | `planned` |
| | Vector Autoregression / VAR (`var`) | `timeseries/varModel.js` | `js-worker` | `planned` |
| | Vector Error Correction Model / VECM (`vecm`) | `timeseries/vecm.js` | `js-worker` | `planned` |
| **Multivariate** | Factor Analysis (`factor-analysis`) | `multivariate/factorAnalysis.js` | `js-sync` | `planned` |
| | Discriminant Analysis (`discriminant-analysis`) | `multivariate/discriminantAnalysis.js` | `js-sync` | `planned` |
| | K-Means Clustering (`kmeans-cluster`) | `multivariate/kmeansCluster.js` | `js-worker` | `planned` |
| | Hierarchical Clustering (`hierarchical-cluster`) | `multivariate/hierarchicalCluster.js` | `js-worker` | `planned` |
| **SEM & Path** | Path Analysis (`path-analysis`) | `sem/pathAnalysis.js` | `js-sync` | `planned` |
| | PLS-SEM (`pls-sem`) | `sem/plsSem.js` | `js-worker` | `planned` |
| | CB-SEM (`cb-sem`) | `sem/cbSem.js` | `js-worker` *(eval `webr`)* | `planned` |
| **Utilities** (`requiresData: false`) | Minimum Sample Size (`sample-size`) | `utilities/sampleSize.js` | `js-sync` | `planned` |

---

## 6. `DataStore` v1.2, Interactive Editing & SPSS-Style Value Labels

### 6.1 Skema `DataStore`
Data disimpan berbasis kolom (*columnar array*) dengan metadata yang selalu tersinkronisasi:

```json
{
  "meta": {
    "id": "ds_1735140000",
    "name": "General Cross-Section Dataset",
    "source": "preset | upload | manual",
    "sheetName": null,
    "rowCount": 60,
    "colCount": 9,
    "totalMissingCells": 4,
    "varsWithMissing": 3,
    "loadedAt": "2026-12-26T00:00:00Z"
  },
  "variables": [
    {
      "id": "v_3",
      "name": "Education_Level",
      "label": "Education_Level",
      "dataType": "number",
      "measure": "ordinal",
      "valueLabels": {
        "1": "High School",
        "2": "Diploma",
        "3": "Bachelor",
        "4": "Postgraduate"
      },
      "validCount": 60,
      "missingCount": 0,
      "missingPct": 0,
      "uniqueCount": 4,
      "min": 1,
      "max": 4
    }
  ],
  "columns": {
    "Education_Level": [3, 2, 4, 3]
  }
}
```

### 6.2 Fitur Edit Data & Validasi Ketat (`DataView` + `DataStore`)
- **Create Blank Dataset:** Menu `File → New Blank Dataset` membuat tabel kosong siap isi.
- **On-Demand Single-Cell Editor:** *Double-click* sel pada Data Grid memunculkan `<input>` inline. Kolom `Numeric` menolak string non-angka; sel kosong atau token missing (`NA`, `-`, dll.) disimpan sebagai `null`.
- **Manajemen Baris & Kolom:** `+ Row`, hapus baris per indeks asli (`×`), `+ Variable`, serta *Edit* (rename, ubah tipe dengan validasi ketat `String → Numeric`, ubah skala) dan *Delete* variabel di **Variable Summary**.
- **SPSS-Style Value Labels:** Dapat diatur per variabel di **Variable Summary** dan di-toggle tampilannya di Data Grid tanpa mengubah kode numerik mentah.
- **Proyeksi Non-Destruktif (`viewIndices`):** Sorting 3-state, pencarian *debounced*, dan filter *Missing Only* bekerja pada `Int32Array` tanpa mengubah urutan baris asli (aman untuk Time Series & Panel).

### 6.3 API `dataContext` (Tersedia Identik di `js-sync` dan `computeWorker.js`)
Setiap fungsi `validate(dataContext, config)` dan `run(dataContext, config, runtime)` menerima objek `dataContext` dengan metode baku:
- `dataContext.meta` & `dataContext.variables`
- `dataContext.getVariableMeta(varName)`
- `dataContext.getValueLabels(varName)` → mengembalikan kamus `{ code: label }`
- **`dataContext.formatValueLabel(varName, value, missingText = "(Missing)")`** → **WAJIB digunakan** oleh seluruh modul analisis saat mencetak label grup/kategori/faktor pada tabel atau grafik output agar label SPSS otomatis tampil menggantikan kode angka.
- `dataContext.getColumn(varName)` → salinan larik nilai kolom
- `dataContext.getMatrix(varNames, { missing: "listwise" })` → mengembalikan `{ varNames, rows, usedIndices, nUsed, nExcluded }`

### 6.4 Strategi Master Preset (`data/presets/manifest.json`)
Ditambahkan bertahap berbasis struktur data (bukan 1 preset per 1 modul):
1. `general_cross_section.csv` *(sudah ada — dengan `defaultValueLabels`)*: melayani Descriptives, Normality, Hypothesis, Regression/GLM, Multivariate, Path.
2. `macro_panel_data.csv` *(ditambah saat sesi Panel Data)*: `Entity_ID`, `Year`, dan variabel makro untuk Static Panel & Dynamic GMM.
3. `macro_time_series.csv` *(ditambah saat sesi Time Series)*: `Period` dan seri waktu untuk Stationarity, ARIMA, ECM, ARDL, VAR, VECM.
4. `survey_latent_sem.csv` *(ditambah saat sesi SEM/Validity/Factor)*: indikator Likert multi-konstruk untuk Validity, Factor Analysis, PLS-SEM, CB-SEM.
5. `survival_data.csv` *(ditambah saat sesi Survival Analysis)*: `Time`, `Event_Status`, grup perlakuan, dan kovariat.

---

## 7. Kontrak Antarmuka Modul Analisis (`Module Interface Contract`)

### 7.1 Modul Standar (`customPanel: false`)
Setiap berkas di `js/modules/<category>/<module>.js` wajib mengekspor satu objek default:

```javascript
export default {
  meta: {
    id: "module-id",                 // Harus persis sama dengan id di registry.js
    name: "Module Display Name",     // Bahasa Inggris
    category: "regression",
    engine: "js-sync",               // "js-sync" | "js-worker" | "webr"
    requiresData: true,              // false khusus utilitas seperti sample-size
    version: "1.0.0",
    customPanel: false               // true jika memakai UI pemetaan khusus (lihat 7.2)
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable",
      multiple: false,               // false = 1 var (string), true = multi var (array)
      required: true,
      minItems: 1,
      allowedMeasures: ["scale"]     // "scale" | "ordinal" | "nominal"
    }
  ],

  options: [
    {
      group: "Statistics",
      collapsed: false,
      items: [
        // type: "checkbox" | "number" | "select" | "radio"
        // mendukung properti opsional dependsOn: "checkboxId"
        // select/radio mendukung properti choices atau options
        { id: "ci", type: "checkbox", label: "Confidence intervals", default: true },
        { id: "ciLevel", type: "number", label: "Interval (%)", default: 95, min: 50, max: 99.9, dependsOn: "ci" }
      ]
    }
  ],

  validate(dataContext, config) {
    return { valid: true, errors: [], warnings: [] };
  },

  async run(dataContext, config, runtime) {
    // runtime.reportProgress("...") tersedia untuk update status loading
    // DILARANG menyentuh DOM/HTML atau menulis narasi kesimpulan
    return {
      title: "Module Display Name",
      subtitle: "Method details",
      meta: { nUsed: 0, nExcluded: 0 },
      blocks: []
    };
  }
};
```

*(Catatan teknis: Pada `config.slots`, slot dengan `multiple: false` disimpan sebagai string nama variabel atau `null`, sedangkan `multiple: true` disimpan sebagai array string.)*

### 7.2 Modul dengan Custom Panel (`customPanel: true`)
Terverifikasi aktif di `js/ui/configPanel.js` (referensi implementasi: `rmAnovaManova.js` + `rmPanel.js`; siap dipakai ulang untuk SEM/Path/PLS-SEM/CB-SEM). Modul menyetel `meta.customPanel: true`, `slots: []`, dan menyediakan *lifecycle hooks* berikut sambil tetap mewarisi *Header*, *Validation Box*, *Options Accordions*, *Edit Mode*, dan *Footer* standar:
- **`getDefaultCustomConfig(variables)`** → mengembalikan objek awal yang disimpan ke `config.custom` (otomatis ikut tersimpan dalam `configSnapshot` untuk fitur *Edit Analysis*).
- **`renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast })`** → merender UI pemetaan khusus di dalam `#cfg-custom-mount`.
- **`onVariableRenamed(config, oldName, newName)`** → menyinkronkan rename kolom dari DataView ke dalam `config.custom`.
- **`onDataMutated(config, variables)`** → membersihkan variabel terhapus / tidak kompatibel saat struktur kolom DataView berubah.

---

## 8. Skema Output Terstandarisasi (`Output JSON Schema`)

Setiap fungsi `run()` wajib mengembalikan larik `blocks` yang hanya terdiri dari 4 tipe blok berikut (seluruh teks label dan catatan kaki dalam **Bahasa Inggris**):

1. **`type: "table"`:** *(juga disarankan untuk matriks korelasi/kovarians berlabel baris eksplisit agar tidak terjadi pergeseran atau kolom kanan kosong)*
   ```json
   {
     "id": "tbl_unique_id",
     "type": "table",
     "title": "APA Table Title",
     "columns": [
       { "key": "term", "label": "Variable", "align": "left", "format": "text" },
       { "key": "b", "label": "B", "align": "right", "format": "number", "decimals": 3 },
       { "key": "df", "label": "df", "align": "right", "format": "integer" },
       { "key": "p", "label": "p", "align": "right", "format": "pvalue", "decimals": 3 }
     ],
     "rows": [{ "term": "Age", "b": 0.412, "df": 58, "p": 0.0001 }],
     "footnotes": ["Note. Technical estimation note only (no automated interpretation)."]
   }
   ```
   *(Format yang didukung `exportEngine.formatCellValue`: `"text"`, `"number"`, `"integer"`, `"pvalue"` [< .001 otomatis], `"percent"`).*

2. **`type: "matrix"`:** `{ id, type: "matrix", title, headers: [...], rows: [[rowLabel, val1, ...]], decimals: 3, footnotes: [] }`
3. **`type: "chart"`:** `{ id, type: "chart", title, renderType: "svg", svg: "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 560 280' ...>...</svg>", footnotes: [] }`
4. **`type: "notice"`:** `{ id, type: "notice", level: "info | warning | error", message: "Technical diagnostic message." }`

---

## 9. UI Layout & Export Pipeline Terpusat

- **Independent Scrolling:** Sidebar kiri (`.cfg-scroll`), panel output utama (`.results-panel`), dan masing-masing kartu output (`.result-card-body`, `max-height: 520px`) memiliki *scrollbar* independen dengan pengaman `flex-shrink: 0` dan pemeliharaan posisi gulir (*scroll preservation*).
- **Dropdown Overflow Guard (`css/output-apa.css`):** Seluruh `<select>` di dalam `.cfg-scroll` terkunci pada `min-width: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis;` agar opsi berteks panjang tidak pernah meluber keluar kartu *ConfigPanel*.
- **Aligned Footer Bar:** Footer kiri (`.cfg-footer`: Reset & Run Analysis) dan banner kanan (`.results-cta-banner`: link `statistikian.com` & CTA WhatsApp `081515699060`) terkunci pada tinggi seragam `55px`.
- **Export Engine Terpusat (`js/ui/exportEngine.js`):** Setiap modul baru otomatis mewarisi **Copy APA (HTML + TSV)**, **Export Word (.doc)**, **Export Excel (.xlsx — lazy SheetJS)**, serta **Download SVG / PNG** tanpa perlu menulis kode ekspor di dalam modul.

---

## 10. Protokol Sesi Migrasi ST Engine (Untuk Sesi Chat Baru)

Setiap kali membuka sesi chat baru untuk migrasi modul ST Engine:
1. **Lampirkan file `SPEC.md` v1.6 ini** bersama kode ST Engine lama (1 modul per giliran agar presisi rumus terjaga).
2. **Konversi ke Vanilla JS First:** Buang seluruh UI lama, pembaca CSV lama, tombol ekspor lama, serta blok teks kesimpulan/keterangan/penjelasan; manfaatkan `js/core/math/` dan pustaka reusable (`glmCore.js`, `glmDiagnostics.js`, `glmPlots.js`, `chiSquareCore.js`, `linearCore.js`, `linearDiagnostics.js`, `linearPlots.js`, `curveCore.js`) atau `js-worker` sebelum mempertimbangkan WebR.
3. **Gunakan `dataContext.formatValueLabel()`** untuk setiap variabel kategori/grup/faktor agar SPSS-style Value Labels otomatis tampil pada output.
4. **Aktifkan di `js/core/registry.js`:** Ubah `status: "planned"` menjadi `status: "ready"` (dan sesuaikan `engine` bila berubah).
5. **Verifikasi Paritas Numerik:** Uji modul di SAT melawan SPSS/JASP/EViews/STATA/ST Engine lama menggunakan dataset yang sama hingga presisi 3–4 digit di belakang koma sebelum berlanjut ke modul berikutnya.
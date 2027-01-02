# SPEC.md — Statistikian Analytic Tools (SAT) v3.2

Dokumen ini adalah kontrak arsitektur tunggal (*Single Source of Truth*) untuk pengembangan, integrasi **53 modul analitik (10 kategori Ribbon)**, pengujian di GitHub Pages, dan migrasi hosting **SAT (Statistikian Analytic Tools)**. Seluruh sesi pengembangan lintas percakapan wajib mematuhi spesifikasi ini.

## 1. Identitas & Prinsip Arsitektur

* **Nama Aplikasi:** SAT — Statistikian Analytic Tools (`Design by Anwar Hidayat - statistikian.com`)
* **Bahasa Antarmuka:** **100% English UI** untuk seluruh menu, Ribbon, panel konfigurasi, label tabel output, pesan validasi, dan notifikasi (termasuk banner `Reference: SPSS, JASP, EViews, STATA, R Studio, Python, SmartPLS, LISREL, AMOS, Minitab` pada footer panel output).
* **Konsep Utama:** Aplikasi analitik statistik berbasis web bergaya JASP (*Single Dataset, Multiple Analyses*) yang berjalan 100% di sisi klien (*client-side SPA*) tanpa pemrosesan *backend* server.
* **Stack Teknologi:** Vanilla JavaScript (ES6+ Modules), HTML5, dan CSS3 murni. Tanpa *framework* (React/Vue/Angular) dan tanpa *build tools* (Webpack/Vite/Node.js) agar langsung berjalan di GitHub Pages maupun *shared hosting* standar.
* **Kebijakan Eksekusi:** Kalkulasi dijalankan manual melalui tombol **Run Analysis** (tanpa *real-time auto-preview*) untuk mencegah *UI freeze* dan menjaga kestabilan memori browser.
* **Kebijakan Output:** Murni menyajikan hasil komputasi statistik (tabel berstandar APA, matriks, grafik vektor SVG, dan catatan teknis estimasi). **Dilarang menyertakan** kolom kesimpulan otomatis, narasi interpretasi hasil, atau penjelasan teori.
* **Kebijakan Opsi Default:** Opsi konfigurasi yang tercentang secara *default* hanya mencakup fitur standar yang aktif secara bawaan di SPSS, JASP, EViews, STATA, R, atau Python.

## 2. Struktur Direktori Proyek (Baseline Terverifikasi v3.2)

```text
sat-app/
├── .nojekyll                        # Wajib: menonaktifkan filter Jekyll di GitHub Pages
├── favicon.svg                      # Ikon vektor aplikasi (tertaut di index.html)
├── index.html                       # Entry point tunggal (App Shell bergaya JASP + Reference Banner)
├── SPEC.md                          # Dokumen kontrak arsitektur ini (v3.2)
├── css/
│   ├── tokens.css                   # Variabel warna, tipografi, dimensi layout (--sidebar-width: 30%)
│   ├── layout.css                   # Top Bar, Ribbon, Dropdown Groups, Welcome, Modal, Split-Pane (30%)
│   ├── datagrid.css                 # Editable Data Grid, Variable Summary, Value Labels Modal
│   └── output-apa.css               # ConfigPanel (select:not([multiple]) guard), APA Tables, Reference Banner
├── data/
│   └── presets/
│       ├── manifest.json            # Indeks metadata Master Presets & defaultValueLabels
│       └── general_cross_section.csv# Master Preset 1 (ditambah bertahap per rumpun data)
├── libs/
│   └── xlsx.mjs                     # SheetJS ES Module lokal (dimuat secara Lazy Load)
└── js/
    ├── app.js                       # Bootstrapper & split-pane resizer (minW: 300px, maxW: 55%)
    ├── core/
    │   ├── eventBus.js              # Pub/Sub komunikasi antar komponen
    │   ├── dataStore.js             # Single Source of Truth (CRUD, strict typing, Value Labels)
    │   ├── resultStore.js           # Penyimpanan tumpukan Analysis Instances
    │   ├── registry.js              # Pendaftaran 10 kategori Ribbon (53 modul) & Lazy Loader (`export const registry`)
    │   ├── runner.js                # Execution Adapter seragam (js-sync, js-worker, webr)
    │   ├── webrRuntime.js           # Lazy Singleton WebR (jalan terakhir, PostMessage)
    │   ├── charts/                  # Shared SVG Chart Core (Terverifikasi v3.2 — Reusable lintas modul)
    │   │   ├── chartCore.js         # Palet (EViews/APA/Okabe-Ito/Seaborn/Minitab), nice ticks, dual Y-axis, multi-panel grid, legenda, anotasi
    │   │   ├── vizMathCore.js       # Zero-DOM stats graphics math (univariate & panel-aware transforms, Hist, KDE, Boxplot, ECDF, QQ/PP, 6 Curve Fits, MA, LOESS, O(T) HP Filter, Ellipse, Corr)
    │   │   └── vizRenderers.js      # 7 High-Level SVG Builders (Time/Trend, Distribution/Raincloud, Scatter/Joint, SPLOM, Bar/Area, Heatmap, Parallel Profile)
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
        │   ├── validity.js          # status: "ready" (Label UI: Reliability & Agreement)
        │   ├── vizTrendPanel.js     # Custom Panel EViews 2-Level + Dual-Box Active Variable Selector
        │   ├── vizTrendPlots.js     # status: "ready" (v1.1 — Trend & Data Visualization)
        │   └── outlierMissing.js    # status: "planned" (Outlier & Missing Data Diagnostics)
        ├── hypothesis/
        │   ├── oneSampleTests.js    # status: "planned" (One-Sample & Proportion Tests)
        │   ├── independentTMW.js    # status: "ready"
        │   ├── pairedTWilcoxon.js   # status: "ready"
        │   ├── glmCore.js           # Shared GLM Engine
        │   ├── glmDiagnostics.js    # Shared Diagnostics
        │   ├── glmPlots.js          # Shared SVG Plots
        │   ├── anovaManova.js       # status: "ready"
        │   ├── rmCore.js            # Shared Repeated Measures Engine
        │   ├── rmPanel.js           # Custom Panel SPSS-style untuk Repeated Measures
        │   ├── rmAnovaManova.js     # status: "ready"
        │   ├── chiSquareCore.js     # Shared Contingency Table Engine
        │   ├── chiSquare.js         # status: "ready"
        │   ├── pearsonPartialCorr.js# status: "planned" (Pearson & Partial Correlation)
        │   └── spearmanKendall.js   # status: "ready"
        ├── regression/
        │   ├── linearCore.js / linearDiagnostics.js / linearPlots.js
        │   ├── simpleLinear.js      # status: "ready"
        │   ├── multipleLinear.js    # status: "ready"
        │   ├── curveCore.js / curveEstimation.js # status: "ready"
        │   ├── ivCore.js / tsls2sls.js           # status: "ready"
        │   ├── mediationModeration.js # status: "planned" (Mediation & Moderation / PROCESS)
        │   ├── quantileRobustReg.js # status: "planned" (Quantile & Robust Regression)
        │   ├── binaryGlmCore.js / binaryGlmDiagnostics.js / binaryLogistic.js # status: "ready"
        │   ├── ordinalCore.js / ordinalDiagnostics.js / ordinalRegression.js  # status: "ready"
        │   ├── multinomialCore.js / multinomialDiagnostics.js / multinomialRegression.js # status: "ready"
        │   ├── tobitCore.js / probitBioassayCore.js / probitTobitDiagnostics.js / probitTobit.js # status: "ready"
        │   ├── glzCore.js / glzDiagnostics.js / glm.js # status: "ready"
        │   └── survivalCore.js / survivalParametricCore.js / survivalDiagnostics.js / survivalAnalysis.js # status: "ready"
        ├── panel/
        │   ├── panelData.js / panelVce.js / panelCoreEstimators.js / panelAdvancedEstimators.js / panelDiagnostics.js / panelPlots.js
        │   ├── staticPanel.js       # status: "ready"
        │   ├── dynamicGmmCore.js / dynamicGmmDiagnostics.js / dynamicGmmPlots.js
        │   └── dynamicGmm.js        # status: "ready"
        ├── timeseries/
        │   ├── tsCore.js            # Shared Time Series Foundation (OLS QR, IC, LRV/HAC, MacKinnon m=1..6, Correlogram, BG/ARCH/JB)
        │   ├── unitRootCore.js      # Shared Univariate Unit Root Engine (ADF, PP, KPSS, DF-GLS, ERS P_T, Ng-Perron, Breakpoint IO/AO, VR, HEGY)
        │   ├── panelUnitRootCore.js # Shared Gen-1 Panel & Group Unit Root Engine (CSD Pre-Test, LLC, Breitung, IPS, Fisher, Hadri)
        │   ├── panelCsdUnitRootCore.js # Shared Gen-2 CSD & PCA Factor Engine (selectPanelFactors, Pesaran CIPS/CADF, Bai-Ng PANIC)
        │   ├── tsPlots.js           # Shared Time Series SVG Plots
        │   ├── stationarityPanel.js # EViews 13 Hierarchical 2-Level Custom Panel
        │   ├── stationarity.js      # status: "ready"
        │   ├── correlogramCore.js   # Shared Univariate & Gap-Aware Panel Correlogram Engine (ACF/PACF, Bartlett/SPSS SE, LB/BP, McLeod-Li, wntestb, CCF, Panel Robust SE)
        │   ├── correlogramPlots.js  # Shared Correlogram SVG Plots (Stacked, EViews Side-by-Side, Multi-Transform Grid, CCF, Periodogram)
        │   ├── correlogram.js       # status: "ready" (v1.0.1 — Time Series & Advance Panel Correlogram)
        │   ├── grangerCausality.js  # status: "planned" (Granger, Toda-Yamamoto & Dumitrescu-Hurlin)
        │   ├── cointegration.js     # status: "planned" (Engle-Granger, Phillips-Ouliaris, Johansen, FMOLS/DOLS, Pedroni/Kao/Westerlund)
        │   ├── decompositionSmoothing.js # status: "planned" (Classical Decomposition, Holt-Winters, MA, HP Filter)
        │   ├── arima.js             # status: "planned"
        │   ├── archGarch.js         # status: "planned" (ARCH, GARCH, GJR-GARCH, EGARCH, GARCH-M)
        │   ├── ecm.js               # status: "planned"
        │   ├── ardl.js              # status: "planned" (ARDL, NARDL & Panel ARDL PMG/MG/DFE)
        │   ├── varModel.js          # status: "planned"
        │   └── vecm.js              # status: "planned"
        ├── multivariate/
        │   ├── factorAnalysis.js / discriminantAnalysis.js / kmeansCluster.js / hierarchicalCluster.js
        ├── sem/
        │   ├── pathAnalysis.js / plsSem.js / cbSem.js
        ├── causal/
        │   ├── deaEfficiency.js     # status: "planned" (DEA CCR/BCC & Malmquist TFP)
        │   ├── didEventStudy.js     # status: "planned" (Difference-in-Differences & Event Study)
        │   └── psmMatching.js       # status: "planned" (Propensity Score Matching)
        ├── quality/
        │   ├── metaAnalysis.js      # status: "planned" (Fixed/Random-Effects, Forest & Funnel Plots)
        │   └── spcQuality.js        # status: "planned" (SPC Control Charts, Cp/Cpk, Pareto)
        └── utilities/
            ├── sampleSize.js        # status: "planned" (requiresData: false)
            ├── dataTransform.js     # status: "planned" (requiresData: true)
            └── distCalculator.js    # status: "planned" (requiresData: false)
```

## 3. Kebijakan Komputasi: Vanilla JS First, WebR Last Resort

Saat mengintegrasikan modul ST Engine lama (termasuk yang sebelumnya berbasis WebR), konversi ke Vanilla JS murni adalah **pilihan pertama** agar aplikasi instan, ringan, dan bebas unduhan biner puluhan megabita.

### 3.1 Hirarki Pemilihan Engine

1. **`js-sync` (Prioritas 1):** Vanilla JS langsung di *main thread* untuk komputasi cepat (di bawah $\sim 200\text{ ms}$).
2. **`js-worker` (Prioritas 2):** Vanilla JS di *background thread* via `js/workers/computeWorker.js`. Pilihan utama pengganti WebR untuk komputasi berat/iteratif (bootstrapping, MLE, matriks instrumen GMM, optimasi ARIMA/GARCH/ARDL/VECM, LP Simplex DEA, simulasi IRF/FEVD, K-Means/Hirarki) agar UI tetap responsif.
3. **`webr` (Jalan Terakhir):** Hanya digunakan jika suatu modul sangat bergantung pada algoritma internal paket R yang terlalu kompleks untuk ditulis ulang tanpa mengorbankan akurasi desimal terhadap R/LISREL/AMOS.

### 3.2 Shared Math Core & Reusable Engines

Modul baru dilarang menduplikasi fungsi inversi matriks atau distribusi probabilitas secara terpisah; wajib mengimpor fungsi bersama dari:

* **`js/core/math/linalg.js`:** `zeros`, `identity`, `cloneMatrix`, `transpose`, `dot`, `matMul`, `matVecMul`, `addMat`, `subMat`, `scaleMat`, `trace`, `solveLinear`, `invertMatrix`, `cholesky`, `qrDecomposition`, `olsSolveQR`, `jacobiEigen`.
* **`js/core/math/distributions.js`:** `logGamma`, `regularizedGammaP`, `regularizedIncompleteBeta(x, a, b)` *(urutan argumen: `x` di posisi pertama)*, `normalPDF`, `normalCDF`, `normalQuantile`, `studentTCDF`, `studentTPValueTwoTailed`, `studentTQuantile`, `chiSquareCDF`, `chiSquarePValue`, `chiSquareQuantile`, `fCDF`, `fPValue`, `fQuantile`.
* **`js/core/math/optimizers.js`:** `createSeededRNG`, `nelderMead`, `runIRLS`, `runBootstrap`.
* **Reusable Visualization & Statistical Graphics Core (`js/core/charts/`)** *(terverifikasi paritas 4–6 digit R Studio, SPSS, EViews 13, JASP, Minitab & Python)*:
  * `chartCore.js`: `CHART_PALETTES`, `getPalette`, `getSeriesColor`, `getSeriesDash`, `getSeriesMarker`, `computeNiceTicks` (Linear & Log10), `createScale`, `createBandScale`, `selectVisibleCategoryTicks`, `computeMultiPanelGrid`, `buildSvgWrapper`, `renderAxesFrame` (Single & Dual Y-Axis), `renderMarker`, `renderPolylinePath`, `renderAreaPath`, `renderBandPath`, `renderReferenceLines`, `renderShadedRegions`, `renderAnnotationBox`, `renderLegend`.
  * `vizMathCore.js` *(Zero-DOM, aman untuk `js-sync` & `js-worker`)*: `computeQuantile` (SPSS Type 6, R Type 7, Tukey Hinges), `computeSummaryStats` (unbiased $G_1$/$G_2$, `SD = NaN` saat $N \le 1$), `applySeriesTransform`, `applyPanelSeriesTransform` (within-entity lag/base transforms), `computeHistogramBins` (FD/Scott/Sturges/Sqrt/Fixed), `computeKDE` (Gaussian Silverman `bw.nrd0` & Epanechnikov), `computeBoxplotStats` (Tukey/SPSS $1.5\times$/$3\times$ IQR & Notched CI), `computeECDF` (95% DKW band), `computeQQPPPoints` (Blom/Rankit/Hazen + 95% pointwise envelope), `fitParametricTrend` (6 kurva parametrik + 95% CI/PI + pelacakan domain $\le 0$), `computeMovingAverage` (Centered $2\times k$, Trailing, EMA), `computeLoessSmooth`, `computeHpFilter` (Cholesky pentadiagonal eksak $O(T)$), `computeConfidenceEllipse`, `computeCorrelationMatrix` (Pearson & Spearman), `computeGroupIntervals`, `computeSeasonalSubseries`.
  * `vizRenderers.js`: `renderTimeTrendSvg` (Line/Area/Area Band/Bar/Spike/Mixed/Seasonal Subseries/Panel Spaghetti/Dual Y/Small Multiples/HP 2-Panel), `renderDistributionSvg` (Histogram/KDE/Boxplot/Violin/Raincloud/Strip/ECDF/QQ-PP/Interval Error), `renderScatterJointSvg` (Scatter/Connected/Bubble/Joint Marginal), `renderMatrixSplomSvg`, `renderCategoricalSvg`, `renderHeatmapSvg`, `renderParallelProfileSvg`.
* **Reusable Hypothesis/GLM, Regression & Panel Engines:** `glmCore.js`, `glmDiagnostics.js`, `glmPlots.js`, `chiSquareCore.js`, `linearCore.js`, `linearDiagnostics.js`, `linearPlots.js`, `curveCore.js`, `ivCore.js`, `binaryGlmCore.js`, `binaryGlmDiagnostics.js`, `ordinalCore.js`, `ordinalDiagnostics.js`, `multinomialCore.js`, `multinomialDiagnostics.js`, `tobitCore.js`, `probitBioassayCore.js`, `probitTobitDiagnostics.js`, `glzCore.js`, `glzDiagnostics.js`, `survivalCore.js`, `survivalParametricCore.js`, `survivalDiagnostics.js`, `panelData.js`, `panelVce.js`, `panelCoreEstimators.js`, `panelAdvancedEstimators.js`, `panelDiagnostics.js`, `panelPlots.js`, `dynamicGmmCore.js`, `dynamicGmmDiagnostics.js`, `dynamicGmmPlots.js`.
* **Reusable Time Series Modules (`js/modules/timeseries/`)** *(terverifikasi paritas 6–16 digit EViews 13, SPSS, STATA, R & Python)*:
  * `tsCore.js`: `buildSortedTimeOrder`, `differenceSeries`, `seasonalDifferenceSeries`, `extractTimeSeries` (`baseForDiff`), `prepareCommonSampleSeries`, `computeSeriesDescriptives`, `computeInfoCriteria`, `computeModifiedInfoCriteria`, `fitTsOls`, `computeSubsetFTest`, `computeSchwertMaxLag`, `evaluateKernelWeight`, `computeLongRunVariance` (Bartlett/Parzen/QS, NW Auto/Fixed, Andrews, Fixed, AR(1) Prewhitening), `computeSpectralArLrv`, `mackinnonCriticalValues` ($m = 1 \dots 6$), `mackinnonPValue` (3-titik Lagrange), `mackinnonZPValue` ($m = 1 \dots 6$), `computeCorrelogram`, `computeTsResidualDiagnostics`.
  * `unitRootCore.js`: `glsDetrendSeries`, `runAdfTest`, `runPpTest`, `runKpssTest`, `runDfGlsTest`, `runErsPointOptimalTest`, `runNgPerronTest`, `runBreakpointUnitRootTest`, `runVarianceRatioTest`, `runHegySeasonalTest`, `runUnivariateIntegrationMatrix`.
  * `panelUnitRootCore.js`: `preparePanelSeries`, `prepareGroupPanelSeries`, `applyCrossSectionalDemean`, `runPanelCsdPreTest`, `runPanelLlcTest`, `runPanelBreitungTest`, `runPanelIpsTest`, `runPanelFisherTest`, `runPanelHadriTest`.
  * `panelCsdUnitRootCore.js`: `selectPanelFactors` (PCA + Bai-Ng $PC_p/IC_p$/Avg + Ahn-Horenstein $ER/GR$), `runPanelCipsTest`, `runPanelPanicTest`.
  * `correlogramCore.js`: `computeDetailedCorrelogram`, `computeSquaredCorrelogram`, `computeBartlettWhiteNoiseTest`, `computeWhiteNoiseSummary`, `computeCrossCorrelogram`, `computeMultiTransformCorrelograms`, `computePanelCorrelogram`, `computePanelSquaredCorrelogram`, `computePanelCrossCorrelogram`.
  * `correlogramPlots.js`: `buildCorrelogramDetailedSvg`, `buildMultiTransformGridSvg`, `buildCcfSvg`, `buildPeriodogramSvg`.
  * `tsPlots.js`: `buildTimeSeriesLineSvg`, `buildCorrelogramSvg`, `buildBreakpointPathSvg`, `buildPanelTStatDistSvg`.

### 3.3 Spesifikasi Teknis WebR (`js/core/webrRuntime.js`)

* Dikunci secara eksplisit ke **`ChannelType.PostMessage`** agar stabil 100% di GitHub Pages dan hosting standar tanpa header `COOP`/`COEP` (`SharedArrayBuffer`) dan tanpa `coi-serviceworker`.
* Berjalan sebagai **Lazy Singleton** (*zero cost* di awal) dengan pembersihan workspace `rm(list = ls())` setiap selesai eksekusi.

## 4. Manajemen Aset Lokal, Path Relatif & Deployment

* **SheetJS Lokal (`./libs/xlsx.mjs`):** Dimuat secara *Lazy Loading* via `loadSheetJS()` hanya saat impor `.xlsx`/`.xls` atau ekspor Excel.
* **Aturan Path Relatif:** Dilarang menggunakan path berawalan `/` (misal `/js/...` atau `/data/...`). Selalu gunakan `./` atau `new URL(..., import.meta.url)` agar aman pada sub-direktori GitHub Pages maupun *shared hosting*.
* **GitHub Pages & Hosting Mandiri:** Wajib menyertakan file kosong `.nojekyll` dan `./favicon.svg`. Saat migrasi ke hosting Apache/LiteSpeed, atur MIME Type `application/wasm .wasm` serta `application/javascript .mjs`, dan kecualikan folder SAT dari *JS Minify/Combine*.

## 5. Taksonomi Menu Top Ribbon (10 Kategori — 53 Modul)

Seluruh kategori Ribbon berstatus *disabled* sebelum dataset dimuat, kecuali kategori bertanda `requiresData: false` (**Utilities** — dengan validasi per modul untuk `data-transform`). Progress saat ini: **24 / 53 modul `ready`**.

| Kategori | Sub-Menu Analisis (ID Modul) | Path Target (`js/modules/...`) | Target Engine | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Descriptives** | Descriptive Statistics (`descriptive-stats`) | `descriptives/descriptiveStats.js` | `js-sync` | `ready` |
|  | Normality Tests (`normality`) | `descriptives/normality.js` | `js-sync` | `ready` |
|  | Reliability & Agreement (`validity`) | `descriptives/validity.js` | `js-sync` | `ready` |
|  | Trend & Data Visualization (`viz-trend-plots`) | `descriptives/vizTrendPlots.js` | `js-sync` | `ready` |
|  | Outlier & Missing Data Diagnostics (`outlier-missing`) | `descriptives/outlierMissing.js` | `js-sync` | `planned` |
| **Hypothesis** | *Mean & Proportion:* One-Sample & Proportion Tests (`one-sample-tests`) | `hypothesis/oneSampleTests.js` | `js-sync` | `planned` |
|  | *Mean & Proportion:* Independent T-Test & Mann-Whitney (`independent-t-mw`) | `hypothesis/independentTMW.js` | `js-sync` | `ready` |
|  | *Mean & Proportion:* Paired T-Test & Wilcoxon (`paired-t-wilcoxon`) | `hypothesis/pairedTWilcoxon.js` | `js-sync` | `ready` |
|  | *Variance Models:* ANOVA, MANOVA, ANCOVA & MANCOVA (`anova-manova`) | `hypothesis/anovaManova.js` | `js-sync` | `ready` |
|  | *Variance Models:* Repeated Measures ANOVA & MANOVA (`rm-anova-manova`) | `hypothesis/rmAnovaManova.js` | `js-sync` | `ready` |
|  | *Association & Correlation:* Chi-Square & Crosstabs (`chi-square`) | `hypothesis/chiSquare.js` | `js-sync` | `ready` |
|  | *Association & Correlation:* Pearson & Partial Correlation (`pearson-partial-corr`) | `hypothesis/pearsonPartialCorr.js` | `js-sync` | `planned` |
|  | *Association & Correlation:* Spearman & Kendall's Tau (`spearman-kendall`) | `hypothesis/spearmanKendall.js` | `js-sync` | `ready` |
| **Regression** | *Linear & IV:* Simple Linear Regression (`simple-linear-regression`) | `regression/simpleLinear.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Multiple Linear Regression (`multiple-linear-regression`) | `regression/multipleLinear.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Curve Estimation (`curve-estimation`) | `regression/curveEstimation.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Two-Stage Least Squares / 2SLS (`tsls-2sls`) | `regression/tsls2sls.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Mediation & Moderation / PROCESS (`mediation-moderation`) | `regression/mediationModeration.js` | `js-worker` | `planned` |
|  | *Linear & IV:* Quantile & Robust Regression (`quantile-robust-reg`) | `regression/quantileRobustReg.js` | `js-worker` | `planned` |
|  | *Categorical & Limited:* Binary Logistic Regression (`binary-logistic`) | `regression/binaryLogistic.js` | `js-sync` | `ready` |
|  | *Categorical & Limited:* Ordinal Regression (`ordinal-regression`) | `regression/ordinalRegression.js` | `js-worker` | `ready` |
|  | *Categorical & Limited:* Multinomial Regression (`multinomial-regression`) | `regression/multinomialRegression.js` | `js-worker` | `ready` |
|  | *Categorical & Limited:* Probit & Tobit Regression (`probit-tobit`) | `regression/probitTobit.js` | `js-worker` | `ready` |
|  | *GLM & Survival:* Generalized Linear Models (`glm`) | `regression/glm.js` | `js-worker` | `ready` |
|  | *GLM & Survival:* Survival Analysis (`survival-analysis`) | `regression/survivalAnalysis.js` | `js-worker` | `ready` |
| **Panel Data** | Panel Data Regression — CEM / FEM / REM (`static-panel`) | `panel/staticPanel.js` | `js-worker` | `ready` |
|  | Dynamic Panel GMM (`dynamic-gmm`) | `panel/dynamicGmm.js` | `js-worker` | `ready` |
| **Time Series** | *Diagnostics & Relationships:* Correlogram — ACF & PACF (`correlogram`) | `timeseries/correlogram.js` | `js-worker` | `ready` |
|  | *Diagnostics & Relationships:* Stationarity Tests (`stationarity`) | `timeseries/stationarity.js` | `js-worker` | `ready` |
|  | *Diagnostics & Relationships:* Granger Causality (`granger-causality`) | `timeseries/grangerCausality.js` | `js-worker` | `planned` |
|  | *Diagnostics & Relationships:* Cointegration Tests (`cointegration`) | `timeseries/cointegration.js` | `js-worker` | `planned` |
|  | *Univariate, Smoothing & Volatility:* Decomposition & Smoothing (`decomposition-smoothing`) | `timeseries/decompositionSmoothing.js` | `js-sync` | `planned` |
|  | *Univariate, Smoothing & Volatility:* ARIMA Modeling (`arima`) | `timeseries/arima.js` | `js-worker` | `planned` |
|  | *Univariate, Smoothing & Volatility:* ARCH / GARCH Volatility (`arch-garch`) | `timeseries/archGarch.js` | `js-worker` | `planned` |
|  | *Dynamic & Multivariate Systems:* Error Correction Model / ECM (`ecm`) | `timeseries/ecm.js` | `js-worker` | `planned` |
|  | *Dynamic & Multivariate Systems:* ARDL Modeling (`ardl`) | `timeseries/ardl.js` | `js-worker` | `planned` |
|  | *Dynamic & Multivariate Systems:* Vector Autoregression / VAR (`var`) | `timeseries/varModel.js` | `js-worker` | `planned` |
|  | *Dynamic & Multivariate Systems:* Vector Error Correction Model / VECM (`vecm`) | `timeseries/vecm.js` | `js-worker` | `planned` |
| **Multivariate** | Factor Analysis (`factor-analysis`) | `multivariate/factorAnalysis.js` | `js-sync` | `planned` |
|  | Discriminant Analysis (`discriminant-analysis`) | `multivariate/discriminantAnalysis.js` | `js-sync` | `planned` |
|  | K-Means Clustering (`kmeans-cluster`) | `multivariate/kmeansCluster.js` | `js-worker` | `planned` |
|  | Hierarchical Clustering (`hierarchical-cluster`) | `multivariate/hierarchicalCluster.js` | `js-worker` | `planned` |
| **SEM & Path** | Path Analysis (`path-analysis`) | `sem/pathAnalysis.js` | `js-sync` | `planned` |
|  | PLS-SEM (`pls-sem`) | `sem/plsSem.js` | `js-worker` | `planned` |
|  | CB-SEM (`cb-sem`) | `sem/cbSem.js` | `js-worker` *(eval `webr`)* | `planned` |
| **Causal & Efficiency** | Data Envelopment Analysis / DEA (`dea-efficiency`) | `causal/deaEfficiency.js` | `js-worker` | `planned` |
|  | Difference-in-Differences / DiD (`did-event-study`) | `causal/didEventStudy.js` | `js-worker` | `planned` |
|  | Propensity Score Matching / PSM (`psm-matching`) | `causal/psmMatching.js` | `js-worker` | `planned` |
| **Quality & Meta** | Meta-Analysis (`meta-analysis`) | `quality/metaAnalysis.js` | `js-sync` | `planned` |
|  | Quality Control / SPC (`spc-quality`) | `quality/spcQuality.js` | `js-sync` | `planned` |
| **Utilities** (`requiresData: false`) | Minimum Sample Size (`sample-size`) | `utilities/sampleSize.js` | `js-sync` | `planned` |
|  | Data Transform & Compute (`data-transform`) | `utilities/dataTransform.js` | `js-sync` | `planned` |
|  | Distribution & Critical Tables (`dist-calculator`) | `utilities/distCalculator.js` | `js-sync` | `planned` |

## 6. `DataStore` v1.2, Interactive Editing & SPSS-Style Value Labels

* **Skema `DataStore`:** Penyimpanan berbasis kolom (`meta`, `variables`, `columns`) dengan validasi ketat `Numeric` vs `String`, sel editor inline, manajemen baris/kolom, *SPSS-Style Value Labels*, dan proyeksi non-destruktif (`viewIndices`).
* **API `dataContext`:** Identik di `js-sync` dan `computeWorker.js` (`meta`, `variables`, `getVariableMeta`, `getValueLabels`, **`formatValueLabel`**, `getColumn`, `getMatrix`).
* **Master Presets (`data/presets/manifest.json`):** `general_cross_section.csv`, `Preset_Survival_Analysis_N200.xlsx`, `Preset_Static_Panel_SAT.xlsx`, `Preset_Dynamic_GMM_SAT.xlsx`, `Preset_TimeSeries_MLR_WLS_N200.xlsx`, serta `survey_latent_sem.csv` *(tahap SEM/Multivariate)*.

## 7. Kontrak Antarmuka Modul Analisis (`Module Interface Contract`)

* **Modul Standar (`customPanel: false`):** Ekspor objek default (`meta`, `slots`, `options`, `validate(dataContext, config)`, `async run(dataContext, config, runtime)`).
* **Modul Custom Panel (`customPanel: true`):** Menyetel `slots: []` dan mengekspor *lifecycle hooks* `getDefaultCustomConfig`, `renderCustomPanel`, `onVariableRenamed`, dan `onDataMutated`.
* **Standar UI `Available Variables` & Color-Coded Scale Badges:** Checkbox-First Selection (`N selected` + `Clear`) dan badge berwarna: **`Scale`** (Biru `#dbeafe`/`#1d4ed8`/`#93c5fd`), **`Ord`** (Ungu `#ede9fe`/`#6d28d9`/`#c4b5fd`), **`Nom`** (Hijau `#dcfce7`/`#15803d`/`#86efac`), **`Mult`** (Amber `#fef3c7`/`#b45309`/`#fcd34d`).

## 8. Skema Output Terstandarisasi (`Output JSON Schema`)

Setiap fungsi `run()` wajib mengembalikan larik `blocks` yang hanya terdiri dari 4 tipe blok: `"table"`, `"matrix"`, `"chart"` (`renderType: "svg"`), dan `"notice"` (`level: "info | warning | error"`). Seluruh label dan catatan kaki dalam **Bahasa Inggris**, murni menyajikan angka/statistik tanpa narasi kesimpulan otomatis.

## 9. UI Layout & Export Pipeline Terpusat

* **Default Sidebar Width (`30%`):** `.config-panel` menggunakan `width: var(--sidebar-width, 30%)`, `min-width: 300px`, `max-width: 55%`, dan `flex-shrink: 0`.
* **Independent Scrolling & Dropdown Overflow Guard:** `.cfg-scroll`, `.results-panel`, dan `.result-card-body` memiliki *scrollbar* independen; `<select:not([multiple])>` terkunci pada `max-width: 100%; overflow: hidden; text-overflow: ellipsis;`.
* **Aligned Footer Bar (`55px`) & Export Engine Terpusat (`js/ui/exportEngine.js`):** Copy APA (HTML + TSV), Export Word (`.doc`), Export Excel (`.xlsx`), dan Download SVG/PNG otomatis tersedia untuk seluruh modul.

## 10. Protokol Sesi Migrasi & Pengembangan Modul Baru

1. **Lampirkan file `SPEC.md` v3.2 ini** bersama kode acuan (bila migrasi ST Engine).
2. **Vanilla JS First:** Manfaatkan `js/core/math/`, `js/core/charts/`, dan seluruh pustaka *reusable* di `js-worker` sebelum mempertimbangkan WebR.
3. **Gunakan `dataContext.formatValueLabel()`** untuk setiap variabel kategori/grup/faktor/entitas/waktu.
4. **Aktifkan di `js/core/registry.js`:** Ubah `status: "planned"` menjadi `status: "ready"` (tetap pertahankan `export const registry = new ModuleRegistry();`).
5. **Verifikasi Paritas Numerik:** Uji modul di SAT melawan EViews/STATA/SPSS/JASP/Minitab/R/Python hingga presisi 3–6 digit sebelum berlanjut ke modul berikutnya.
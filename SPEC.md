# SPEC.md — Statistikian Analytic Tools (SAT) v2.6

Dokumen ini adalah kontrak arsitektur tunggal (*Single Source of Truth*) untuk pengembangan, integrasi 35 modul analitik, pengujian di GitHub Pages, dan migrasi hosting **SAT (Statistikian Analytic Tools)**. Seluruh sesi pengembangan lintas percakapan wajib mematuhi spesifikasi ini.

## 1. Identitas & Prinsip Arsitektur

* **Nama Aplikasi:** SAT — Statistikian Analytic Tools (`Design by Anwar Hidayat - CEO: statistikian.com`)

* **Bahasa Antarmuka:** **100% English UI** untuk seluruh menu, Ribbon, panel konfigurasi, label tabel output, pesan validasi, dan notifikasi (kecuali banner layanan khusus pada footer panel output).

* **Konsep Utama:** Aplikasi analitik statistik berbasis web bergaya JASP (*Single Dataset, Multiple Analyses*) yang berjalan 100% di sisi klien (*client-side SPA*) tanpa pemrosesan *backend* server.

* **Stack Teknologi:** Vanilla JavaScript (ES6+ Modules), HTML5, dan CSS3 murni. Tanpa *framework* (React/Vue/Angular) dan tanpa *build tools* (Webpack/Vite/Node.js) agar langsung berjalan di GitHub Pages maupun *shared hosting* standar.

* **Kebijakan Eksekusi:** Kalkulasi dijalankan manual melalui tombol **Run Analysis** (tanpa *real-time auto-preview*) untuk mencegah *UI freeze* dan menjaga kestabilan memori browser.

* **Kebijakan Output:** Murni menyajikan hasil komputasi statistik (tabel berstandar APA, matriks, grafik vektor SVG, dan catatan teknis estimasi). **Dilarang menyertakan** kolom kesimpulan otomatis, narasi interpretasi hasil, atau penjelasan teori.

* **Kebijakan Opsi Default:** Opsi konfigurasi yang tercentang secara *default* hanya mencakup fitur standar yang aktif secara bawaan di SPSS, JASP, EViews, STATA, R, atau Python.

## 2. Struktur Direktori Proyek (Baseline Terverifikasi v2.6)

```
sat-app/
├── .nojekyll                        # Wajib: menonaktifkan filter Jekyll di GitHub Pages
├── index.html                       # Entry point tunggal (App Shell bergaya JASP + CTA Banner)
├── SPEC.md                          # Dokumen kontrak arsitektur ini (v2.6)
├── css/
│   ├── tokens.css                   # Variabel warna, tipografi, dimensi layout (--sidebar-width: 30%)
│   ├── layout.css                   # Top Bar, Ribbon, Dropdown Groups, Welcome, Modal, Split-Pane (30%)
│   ├── datagrid.css                 # Editable Data Grid, Variable Summary, Value Labels Modal
│   └── output-apa.css               # ConfigPanel (select:not([multiple]) guard), APA Tables, CTA Banner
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
        │   ├── curveEstimation.js   # status: "ready" (Curve Estimation + Multi-DV/Time Sequence + SPSS Linearity Test + Original-Scale AIC/BIC)
        │   ├── ivCore.js            # Shared IV & GMM Engine (Rank-Revealing QR, 2SLS/LIML/Fuller-k/2-Step GMM, HC0-HC3/HAC/Cluster VCE, Diagnostics)
        │   ├── tsls2sls.js          # status: "ready" (2SLS, LIML, Fuller-k, IV-GMM + Small-sample/Asymptotic + Diagnostics + SVG Plots)
        │   ├── binaryGlmCore.js     # Shared Binary GLM Engine (Logit/Probit/Cloglog, 7 SPSS Contrasts, 3-Block/7 Methods, Symmetric VCE, Type III LR, GVIF, AME)
        │   ├── binaryGlmDiagnostics.js # Shared Binary GLM Diagnostics (Tie-Safe HL, Cov-Pattern GoF, DeLong ROC AUC, Weighted Casewise, 4 SVG Plots)
        │   ├── binaryLogistic.js    # status: "ready" (Binary Logistic + 3-Block Hierarchical/Stepwise + Interactions + 7 SPSS Contrasts + VCE/AME/SVG)
        │   ├── ordinalCore.js       # Shared Cumulative Link Engine (5 Links SPSS PLUM, 7 Contrasts, Expected Fisher & Observed Hessian, Score Sandwich VCE, Type III LR, GVIF, AME)
        │   ├── ordinalDiagnostics.js# Shared Categorical Diagnostics (Cov-Pattern GoF, Lipsitz GoF, Parallel Lines LR/Brant/Score, Classification & Weighted Kappa, 2 SVG Plots)
        │   ├── ordinalRegression.js # status: "ready" (Ordinal Regression + Checkbox Custom Panel + 5 Links + VCE/AME/SVG)
        │   ├── multinomialCore.js   # Shared Polytomous Logit Engine (Newton-Raphson+LM, 7 Contrasts, Full-Level Non-Hierarchical Encoding, 1-Block Stepwise, Dispersion, fweight/pweight, VCE, AME/MEM)
        │   ├── multinomialDiagnostics.js # Shared Multinomial Diagnostics (Cov-Pattern GoF & CELLPROB, Fagerland-Hosmer, Hausman/SUEST IIA, Combine Categories, Classification/Kappa/ROC, 3 SVG Plots)
        │   ├── multinomialRegression.js  # status: "ready" (Multinomial Regression + Checkbox Custom Panel + 1-Block Stepwise + VCE/IIA/AME/MEM/SVG)
        │   ├── tobitCore.js         # Shared Tail-Safe Normal/Mills, Censored Tobit (Olsen+Hessian), Truncated Normal, Binary Probit/Logit, Zero-Index Null, VCE, Scale-Invariant Fit, McDonald-Moffitt AME/MEM
        │   ├── probitBioassayCore.js# Shared SPSS PROBIT Bioassay Engine (Events/Trials, Probit/Logit, 3 Transforms, Multi-Start Abbott C, Heterogeneity Factor, Parallelism, RMP, Fieller Fiducial CI)
        │   ├── probitTobitDiagnostics.js # Shared Diagnostics & 6 SVG Plots (Tobit CM LM Normality/Hetero, OLS Benchmark, Probit Linktest & BJL LM, HL/Cov-Pattern/DeLong ROC, 6 SVG Plots)
        │   ├── probitTobit.js       # status: "ready" (3-Mode Adaptive Custom Panel: Binary Probit/Logit, SPSS Bioassay Probit/Logit, Tobit/Truncated Normal)
        │   ├── glzCore.js           # Shared GLMz Engine (7 Distribusi + Tweedie Dunn-Smyth & NB2 MLE, 13 Link, Hybrid/Fisher/Newton, 7 Kontras + No-Intercept Full-Level, Scale/fweight/pweight, VCE Model-Based/OIM/HC0-HC3/CR1, Type I/III Wald/LR/Score + L Matrix, Profile LR CI, Weighted GVIF, Domain-Safe EM Means, AME/MEM)
        │   ├── glzDiagnostics.js    # Shared GLMz Diagnostics & 5 SVG Plots (GoF + QAIC/QAICc, Nested NB2 Deviance R², Pseudo R², Cameron-Trivedi, Dean-Lawless, NB2 Boundary LR chibar2(01), SPSS LM Fixed Scale/Alpha, Pregibon linktest, 8 Residual Types + Seeded Quantile, Leverage & Cook's D, 5 SVG Plots)
        │   ├── glm.js               # status: "ready" (Generalized Linear Models / GLMz + Checkbox Custom Panel + Full 8-Tab SPSS GENLIN Parity + Exp(B) Default)
        │   ├── survivalCore.js      # Shared Non-Parametric (Kaplan-Meier, RMST, Nelson-Aalen, G^rho Tests, Actuarial Life Tables, Lee-Desu) & Cox PH Engine (Breslow/Efron, Strata, Left-Truncation, T_COV_, 7 SPSS Contrasts, 1-Block Stepwise, Lin-Wei/Cluster VCE, Type III, GVIF)
        │   ├── survivalParametricCore.js # Shared Parametric Survival MLE Engine (Weibull, Exponential, Log-Normal, Log-Logistic, Gompertz; T-Scale LL, Left-Truncation, AFT->PH Delta Method, OIM/HC0/HC1/Cluster VCE, Type III, 5-Dist Auto-Compare)
        │   ├── survivalDiagnostics.js # Shared Survival Diagnostics & 8 SVG Plots (Grambsch-Therneau Schoenfeld PH Test R cox.zph v3 Parity, Left-Truncation-Aware Harrell's C-Index + IJ SE, Cox Fit/Pseudo R², Casewise Residuals/DFBETA, 8 SVG Plots)
        │   └── survivalAnalysis.js  # status: "ready" (4-Mode Adaptive Custom Panel: Kaplan-Meier, Life Tables, Cox PH, Parametric AFT/PH + Define Event + Checkbox-First UI)
        ├── panel/
        │   ├── panelData.js         # Shared Panel Foundation (Indexing, Gaps/Lags, xtsum, 7 SPSS Contrasts, 1-Way/2-Way Schur-PCG Within, Between, Gap-Aware FD, Forward Orthogonal, Quasi-Demean, Exact MGS2 QR + lockFirstCol)
        │   ├── panelVce.js          # Shared Panel VCE Engine (Conventional, HC0-HC3, Entity/Time Cluster, Two-Way CGM reghdfe Parity + PSD Clipping, Driscoll-Kraay SCC, Panel HAC, Joint/Contrast Wald)
        │   ├── panelCoreEstimators.js # Core Static Estimators (CEM, 1-Way/2-Way FEM + FE Extraction, REM 4 Variance Estimators + 1D Profile MLE, BE, FD, CRE Mundlak, R² Decomposition, Type III, Side-by-Side Suite)
        │   ├── panelAdvancedEstimators.js # Advanced Static Estimators (FGLS xtgls Hetero/SUR-Parks/AR1/PSAR1/IGLS, Beck-Katz PCSE xtpcse, Fama-MacBeth Two-Step Classical & Newey-West)
        │   ├── panelDiagnostics.js  # Shared Panel Spec & Diagnostics (Chow/Redundant FE, BP-LM/Honda/King-Wu/GHM, Hausman Classic & Mundlak Robust, Pesaran-Yamagata, VIF/GVIF, xttest3, xtserial, BG LM, DW/LBI, 4 CSD Tests, SW/JB, RESET, Outliers)
        │   ├── panelPlots.js        # Shared Panel SVG Plots (Spaghetti Trajectory, FE Caterpillar CI, Single/Multi-Model Forest Plot, Resid vs Fitted, Dual Q-Q & Histogram)
        │   ├── staticPanel.js       # status: "ready" (9 Estimators + Adaptive Custom Panel + Step-by-Step Comparison Modal + Explicit APA Spec Footnotes)
        │   ├── dynamicGmmCore.js    # Shared Dynamic GMM Engine (Diff/Sys GMM, Anderson-Hsiao, FD/FOD, 1-Step/2-Step/IGMM, H(1/2/3), Windmeijer, xtdpd Per-Eq, Collapse, Block Zero-Preserving PCA, Equilibrated Pinv)
        │   ├── dynamicGmmDiagnostics.js # Shared Dynamic GMM Diagnostics (AR(1-4), Sargan/Hansen J, MMSC-AIC/BIC/HQIC, Diff-in-Hansen, AR(p) Stability Roots, Bond 2002, Long-Run & Dynamic Marginal Effects/Turning Points/Elasticities, Multi-Model Suite, Pesaran CD, JB, xtsum)
        │   ├── dynamicGmmPlots.js   # Shared Dynamic GMM SVG Plots (Bond Bound, SR vs LR Forest, Dynamic IRF Path, Resid vs Fitted, Dual Q-Q & Histogram)
        │   └── dynamicGmm.js        # status: "ready" (Custom Panel + xtabond2/xtdpd/plm/pdynmc Parity + Non-Linear Builder + Multi-Model Suite)
        ├── timeseries/
        │   ├── tsCore.js            # Shared Time Series Foundation (Time Sort, ln/Diff/Seasonal Diff + baseForDiff, Equilibrated QR OLS, EViews IC/MAIC/MSIC, LRV/HAC Bartlett/Parzen/QS + NW Auto/Fixed + Andrews + AR(1) Prewhitening, MacKinnon 1994/1996/2010 m=1..6 3-pt Lagrange, Correlogram ACF/PACF/Q, BG-LM/ARCH-LM/JB)
        │   ├── unitRootCore.js      # Shared Univariate Unit Root Engine (ADF Common-Sample, PP Z(t)/Z(rho), KPSS, ERS DF-GLS, ERS P_T Kernel DF(0)/AR-GLS, Ng-Perron, Breakpoint IO/AO Models 0/A/B/C + Signed Selection + Vogelsang CVs, Variance Ratio Lo-MacKinlay/Chow-Denning, HEGY s=4/12, Integration Order Matrix)
        │   ├── panelUnitRootCore.js # Shared Gen-1 Panel & Group Unit Root Engine (Long Panel & Wide Group Builders, Cross-Sectional Demean, CSD Pre-Test, LLC Table 2 Models 1-3 15-Digit EViews Parity, Breitung/Breitung-Das, IPS Table 3, ADF/PP-Fisher Maddala-Wu & Choi, Hadri LM)
        │   ├── panelCsdUnitRootCore.js # Shared Gen-2 CSD & PCA Factor Engine (Reusable selectPanelFactors Bai-Ng PCp/ICp/Avg & Ahn-Horenstein ER/GR + 4 Pre-Transforms, Pesaran 2007 CADF/CIPS/CIPS* Exact Tables IIa-c, Bai-Ng 2004/2010 PANIC Schwert=12, MQc/MQf + Seeded MC + Pe/Pa/Pb/PMSB)
        │   ├── tsPlots.js           # Shared Time Series SVG Plots (Trajectory + Breakpoint Marker, Stacked ACF/PACF Correlogram, Breakpoint Sequential t-Path, Panel Individual t-Stat Lollipop)
        │   ├── stationarityPanel.js # EViews 13 Hierarchical 2-Level Custom Panel (TS: Standard/Breakpoint/Seasonal HEGY; Panel: Cross-Sectionally Independent/Dependent)
        │   └── stationarity.js      # status: "ready" (Stationarity & Unit Root Tests — EViews 13 / STATA / Python Parity, js-worker)
        ├── multivariate/
        ├── sem/
        └── utilities/
```

## 3. Kebijakan Komputasi: Vanilla JS First, WebR Last Resort

Saat mengintegrasikan modul ST Engine lama (termasuk yang sebelumnya berbasis WebR), konversi ke Vanilla JS murni adalah **pilihan pertama** agar aplikasi instan, ringan, dan bebas unduhan biner puluhan megabita.

### 3.1 Hirarki Pemilihan Engine

1. **`js-sync` (Prioritas 1):** Vanilla JS langsung di *main thread* untuk komputasi cepat (di bawah $\sim 200\text{ ms}$).

2. **`js-worker` (Prioritas 2):** Vanilla JS di *background thread* via `js/workers/computeWorker.js`. Pilihan utama pengganti WebR untuk komputasi berat/iteratif (bootstrapping, MLE, matriks instrumen GMM, optimasi ARIMA/ARDL/VECM, simulasi IRF/FEVD, K-Means/Hirarki) agar UI tetap responsif.

3. **`webr` (Jalan Terakhir):** Hanya digunakan jika suatu modul ST Engine sangat bergantung pada algoritma internal paket R yang terlalu kompleks untuk ditulis ulang tanpa mengorbankan akurasi desimal terhadap R/LISREL/AMOS.

### 3.2 Shared Math Core & Reusable Engines

Modul baru dilarang menduplikasi fungsi inversi matriks atau distribusi probabilitas secara terpisah; wajib mengimpor fungsi bersama dari:

* **`js/core/math/linalg.js`:** `zeros`, `identity`, `cloneMatrix`, `transpose`, `dot`, `matMul`, `matVecMul`, `addMat`, `subMat`, `scaleMat`, `trace`, `solveLinear`, `invertMatrix`, `cholesky`, `qrDecomposition`, `olsSolveQR`, `jacobiEigen`.

* **`js/core/math/distributions.js`:** `logGamma`, `regularizedGammaP`, `regularizedIncompleteBeta(x, a, b)` *(perhatikan urutan argumen: `x` di posisi pertama, bukan ketiga)*, `normalPDF`, `normalCDF`, `normalQuantile`, `studentTCDF`, `studentTPValueTwoTailed`, `studentTQuantile`, `chiSquareCDF`, `chiSquarePValue`, `chiSquareQuantile`, `fCDF`, `fPValue`, `fQuantile`.

* **`js/core/math/optimizers.js`:** `createSeededRNG`, `nelderMead`, `runIRLS`, `runBootstrap`.

* **Reusable Hypothesis/GLM Modules (`js/modules/hypothesis/`):**
  * `glmCore.js`, `glmDiagnostics.js`, `glmPlots.js`, `chiSquareCore.js`.

* **Reusable Regression Modules (`js/modules/regression/`):**
  * `linearCore.js`, `linearDiagnostics.js`, `linearPlots.js`, `curveCore.js`, `ivCore.js`, `binaryGlmCore.js`, `binaryGlmDiagnostics.js`, `ordinalCore.js`, `ordinalDiagnostics.js`, `multinomialCore.js`, `multinomialDiagnostics.js`, `tobitCore.js`, `probitBioassayCore.js`, `probitTobitDiagnostics.js`, `glzCore.js`, `glzDiagnostics.js`, `survivalCore.js`, `survivalParametricCore.js`, `survivalDiagnostics.js`.

* **Reusable Panel Data Modules (`js/modules/panel/`):**
  * `panelData.js`, `panelVce.js`, `panelCoreEstimators.js`, `panelAdvancedEstimators.js`, `panelDiagnostics.js`, `panelPlots.js`, `dynamicGmmCore.js`, `dynamicGmmDiagnostics.js`, `dynamicGmmPlots.js`.

* **Reusable Time Series Modules (`js/modules/timeseries/`)** *(terverifikasi paritas 6–15 digit EViews 13 & Python `statsmodels`; siap pakai ulang untuk **Engle-Granger, Phillips-Ouliaris, Johansen, ARIMA, ECM, ARDL, VAR, VECM, Panel Cointegration, dan Factor Analysis**)*:
  * `tsCore.js`: `buildSortedTimeOrder`, `differenceSeries`, `seasonalDifferenceSeries`, `extractTimeSeries` (`baseForDiff`), `prepareCommonSampleSeries`, `computeSeriesDescriptives`, `computeInfoCriteria` (EViews LogL/AIC/SIC/HQIC), `computeModifiedInfoCriteria` (MAIC/MSIC/MHQIC), `fitTsOls` (2-pass MGS QR terekuilibrasi), `computeSubsetFTest`, `computeSchwertMaxLag` (*deterministic small-$T$ cap*), `evaluateKernelWeight`, `computeLongRunVariance` (Bartlett/Parzen/QS, Newey-West Auto & Fixed, Andrews, Fixed, AR(1) Prewhitening), `computeSpectralArLrv`, `mackinnonCriticalValues` ($m = 1 \dots 6$), `mackinnonPValue` (3-titik Lagrange *finite-sample*), `mackinnonZPValue` ($m = 1 \dots 6$), `computeCorrelogram` (ACF, PACF Durbin-Levinson, Ljung-Box $Q$), `computeTsResidualDiagnostics` (BG-LM, ARCH-LM, Jarque-Bera).
  * `unitRootCore.js`: `glsDetrendSeries`, `runAdfTest` (*common-sample lag selection*, mendukung `mVars = 1..6` untuk Engle-Granger), `runPpTest` ($Z_t, Z_\rho$, mendukung `mVars = 1..6` untuk Phillips-Ouliaris), `runKpssTest`, `runDfGlsTest`, `runErsPointOptimalTest` (Kernel DF(0) & AR-GLS), `runNgPerronTest`, `runBreakpointUnitRootTest` (IO & AO, Model 0/A/B/C, *signed* selection, Vogelsang CVs), `runVarianceRatioTest` (Lo-MacKinlay & Chow-Denning), `runHegySeasonalTest` ($s = 4$ & $s = 12$ Traditional HEGY), `runUnivariateIntegrationMatrix`.
  * `panelUnitRootCore.js`: `preparePanelSeries`, `prepareGroupPanelSeries`, `applyCrossSectionalDemean`, `runPanelCsdPreTest` (Pesaran CD, BP LM, Scaled LM, BC-Scaled LM), `runPanelLlcTest` (Table 2 Models 1–3, MLE $\sigma_{ei}$), `runPanelBreitungTest` (Classic & Breitung-Das Robust), `runPanelIpsTest` (Table 3), `runPanelFisherTest` (ADF & PP: $P$, Choi $Z$, $L^*$, $P_m$), `runPanelHadriTest` (Homoskedastic & Heteroscedastic Consistent $Z$).
  * `panelCsdUnitRootCore.js`: `selectPanelFactors` (PCA + Bai-Ng $PC_p/IC_p$/Avg + Ahn-Horenstein $ER/GR$ + 4 pra-transformasi *demean/standardize* — siap pakai untuk *Multivariate Factor Analysis*), `runPanelCipsTest` (CADF, CIPS, Truncated $CIPS^*$ exact Tables IIa–c), `runPanelPanicTest` (Schwert=12, $MQ_c/MQ_f$, simulasi MC *seeded*, $P_e, P_a, P_b, PMSB$).
  * `tsPlots.js`: `buildTimeSeriesLineSvg`, `buildCorrelogramSvg`, `buildBreakpointPathSvg`, `buildPanelTStatDistSvg`.

### 3.3 Spesifikasi Teknis WebR (`js/core/webrRuntime.js`)

* Dikunci secara eksplisit ke **`ChannelType.PostMessage`** agar stabil 100% di GitHub Pages dan hosting standar tanpa header `COOP`/`COEP` (`SharedArrayBuffer`) dan tanpa `coi-serviceworker`.

* Berjalan sebagai **Lazy Singleton** (*zero cost* di awal) dengan pembersihan workspace `rm(list = ls())` setiap selesai eksekusi.

## 4. Manajemen Aset Lokal, Path Relatif & Deployment

* **SheetJS Lokal (`./libs/xlsx.mjs`):** Dimuat secara *Lazy Loading* via `loadSheetJS()` hanya saat impor `.xlsx`/`.xls` atau ekspor Excel.

* **Aturan Path Relatif:** Dilarang menggunakan path berawalan `/` (misal `/js/...` atau `/data/...`). Selalu gunakan `./` atau `new URL(..., import.meta.url)` agar aman pada sub-direktori GitHub Pages maupun *shared hosting*.

* **GitHub Pages & Hosting Mandiri:** Wajib menyertakan file kosong `.nojekyll`. Saat migrasi ke hosting Apache/LiteSpeed, atur MIME Type `application/wasm .wasm` serta `application/javascript .mjs`, dan kecualikan folder SAT dari *JS Minify/Combine*.

## 5. Taksonomi Menu Top Ribbon (8 Kategori — 35 Modul)

Seluruh kategori Ribbon berstatus *disabled* sebelum dataset dimuat, kecuali kategori bertanda `requiresData: false` (**Utilities**). Progress saat ini: **22 / 35 modul `ready`** (kategori **Descriptives** 3/3, **Hypothesis** 6/6, **Regression** 10/10, **Panel Data** 2/2 — selesai; **Time Series** 1/6 — berjalan).

| Kategori | Sub-Menu Analisis (ID Modul) | Path Target (`js/modules/...`) | Target Engine | Status |
| ----- | ----- | ----- | ----- | ----- |
| **Descriptives** | Descriptive Statistics (`descriptive-stats`) | `descriptives/descriptiveStats.js` | `js-sync` | `ready` |
|  | Normality Tests (`normality`) | `descriptives/normality.js` | `js-sync` | `ready` |
|  | Validity Tests (`validity`) | `descriptives/validity.js` | `js-sync` | `ready` |
| **Hypothesis** | Independent T-Test & Mann-Whitney (`independent-t-mw`) | `hypothesis/independentTMW.js` | `js-sync` | `ready` |
|  | Paired T-Test & Wilcoxon (`paired-t-wilcoxon`) | `hypothesis/pairedTWilcoxon.js` | `js-sync` | `ready` |
|  | ANOVA, MANOVA, ANCOVA & MANCOVA (`anova-manova`) | `hypothesis/anovaManova.js` | `js-sync` | `ready` |
|  | Repeated Measures ANOVA & MANOVA (`rm-anova-manova`) | `hypothesis/rmAnovaManova.js` | `js-sync` | `ready` |
|  | Chi-Square & Crosstabs (`chi-square`) | `hypothesis/chiSquare.js` | `js-sync` | `ready` |
|  | Spearman & Kendall's Tau (`spearman-kendall`) | `hypothesis/spearmanKendall.js` | `js-sync` | `ready` |
| **Regression** | *Linear & IV:* Simple Linear Regression (`simple-linear-regression`) | `regression/simpleLinear.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Multiple Linear Regression (`multiple-linear-regression`) | `regression/multipleLinear.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Curve Estimation (`curve-estimation`) | `regression/curveEstimation.js` | `js-sync` | `ready` |
|  | *Linear & IV:* Two-Stage Least Squares / 2SLS (`tsls-2sls`) | `regression/tsls2sls.js` | `js-sync` | `ready` |
|  | *Categorical & Limited:* Binary Logistic Regression (`binary-logistic`) | `regression/binaryLogistic.js` | `js-sync` | `ready` |
|  | *Categorical & Limited:* Ordinal Regression (`ordinal-regression`) | `regression/ordinalRegression.js` | `js-worker` | `ready` |
|  | *Categorical & Limited:* Multinomial Regression (`multinomial-regression`) | `regression/multinomialRegression.js` | `js-worker` | `ready` |
|  | *Categorical & Limited:* Probit & Tobit Regression (`probit-tobit`) | `regression/probitTobit.js` | `js-worker` | `ready` |
|  | *GLM & Survival:* Generalized Linear Models (`glm`) | `regression/glm.js` | `js-worker` | `ready` |
|  | *GLM & Survival:* Survival Analysis (`survival-analysis`) | `regression/survivalAnalysis.js` | `js-worker` | `ready` |
| **Panel Data** | Panel Data Regression — CEM / FEM / REM (`static-panel`) | `panel/staticPanel.js` | `js-worker` | `ready` |
|  | Dynamic Panel GMM (`dynamic-gmm`) | `panel/dynamicGmm.js` | `js-worker` | `ready` |
| **Time Series** | Stationarity Tests (`stationarity`) | `timeseries/stationarity.js` | `js-worker` | `ready` |
|  | ARIMA Modeling (`arima`) | `timeseries/arima.js` | `js-worker` | `planned` |
|  | Error Correction Model / ECM (`ecm`) | `timeseries/ecm.js` | `js-worker` | `planned` |
|  | ARDL Modeling (`ardl`) | `timeseries/ardl.js` | `js-worker` | `planned` |
|  | Vector Autoregression / VAR (`var`) | `timeseries/varModel.js` | `js-worker` | `planned` |
|  | Vector Error Correction Model / VECM (`vecm`) | `timeseries/vecm.js` | `js-worker` | `planned` |
| **Multivariate** | Factor Analysis (`factor-analysis`) | `multivariate/factorAnalysis.js` | `js-sync` | `planned` |
|  | Discriminant Analysis (`discriminant-analysis`) | `multivariate/discriminantAnalysis.js` | `js-sync` | `planned` |
|  | K-Means Clustering (`kmeans-cluster`) | `multivariate/kmeansCluster.js` | `js-worker` | `planned` |
|  | Hierarchical Clustering (`hierarchical-cluster`) | `multivariate/hierarchicalCluster.js` | `js-worker` | `planned` |
| **SEM & Path** | Path Analysis (`path-analysis`) | `sem/pathAnalysis.js` | `js-sync` | `planned` |
|  | PLS-SEM (`pls-sem`) | `sem/plsSem.js` | `js-worker` | `planned` |
|  | CB-SEM (`cb-sem`) | `sem/cbSem.js` | `js-worker` *(eval `webr`)* | `planned` |
| **Utilities** (`requiresData: false`) | Minimum Sample Size (`sample-size`) | `utilities/sampleSize.js` | `js-sync` | `planned` |

## 6. `DataStore` v1.2, Interactive Editing & SPSS-Style Value Labels

### 6.1 Skema `DataStore`

Data disimpan berbasis kolom (*columnar array*) dengan metadata yang selalu tersinkronisasi (`meta`, `variables`, `columns`).

### 6.2 Fitur Edit Data & Validasi Ketat (`DataView` + `DataStore`)

* **Create Blank Dataset:** Menu `File → New Blank Dataset` membuat tabel kosong siap isi.
* **On-Demand Single-Cell Editor:** *Double-click* sel pada Data Grid memunculkan `<input>` inline. Kolom `Numeric` menolak string non-angka; sel kosong atau token missing (`NA`, `-`, dll.) disimpan sebagai `null`.
* **Manajemen Baris & Kolom:** `+ Row`, hapus baris per indeks asli (`×`), `+ Variable`, serta *Edit* dan *Delete* variabel di **Variable Summary**.
* **SPSS-Style Value Labels:** Dapat diatur per variabel di **Variable Summary** dan di-toggle tampilannya di Data Grid tanpa mengubah kode numerik mentah.
* **Proyeksi Non-Destruktif (`viewIndices`):** Sorting 3-state, pencarian *debounced*, dan filter *Missing Only* bekerja pada `Int32Array` tanpa mengubah urutan baris asli (aman untuk Time Series & Panel).

### 6.3 API `dataContext` (Tersedia Identik di `js-sync` dan `computeWorker.js`)

Setiap fungsi `validate(dataContext, config)` dan `run(dataContext, config, runtime)` menerima objek `dataContext` dengan metode baku:
* `dataContext.meta` & `dataContext.variables`
* `dataContext.getVariableMeta(varName)`
* `dataContext.getValueLabels(varName)`
* **`dataContext.formatValueLabel(varName, value, missingText = "(Missing)")`** → **WAJIB digunakan** oleh seluruh modul analisis saat mencetak label grup/kategori/faktor pada tabel atau grafik output.
* `dataContext.getColumn(varName)`
* `dataContext.getMatrix(varNames, { missing: "listwise" })`

### 6.4 Strategi Master Preset (`data/presets/manifest.json`)

1. `general_cross_section.csv` *(sudah ada — dengan `defaultValueLabels`)*: Descriptives, Normality, Hypothesis, Regression/GLM, Multivariate, Path.
2. `survival_data.csv` / `Preset_Survival_Analysis_N200.xlsx` *(terverifikasi)*: Survival Analysis.
3. `macro_panel_data.csv` / `Preset_Static_Panel_SAT.xlsx` *(terverifikasi)*: Static Panel.
4. `Preset_Dynamic_GMM_SAT.xlsx` *(terverifikasi)*: Dynamic Panel GMM & Panel Unit Root (Gen-1 & Gen-2).
5. `Preset_TimeSeries_MLR_WLS_N200.xlsx` / `macro_time_series.csv` *(terverifikasi paritas EViews 13 & Python `statsmodels`)*: Stationarity, Cointegration, ARIMA, ECM, ARDL, VAR, VECM.
6. `survey_latent_sem.csv` *(ditambah saat sesi SEM/Factor)*: Validity, Factor Analysis, PLS-SEM, CB-SEM.

## 7. Kontrak Antarmuka Modul Analisis (`Module Interface Contract`)

### 7.1 Modul Standar (`customPanel: false`)

Setiap berkas di `js/modules/<category>/<module>.js` wajib mengekspor satu objek default (`meta`, `slots`, `options`, `validate(dataContext, config)`, `async run(dataContext, config, runtime)`).

### 7.2 Modul dengan Custom Panel (`customPanel: true`)

Terverifikasi aktif di `js/ui/configPanel.js` (referensi implementasi: `rmAnovaManova.js` + `rmPanel.js`, `binaryLogistic.js`, `ordinalRegression.js`, `multinomialRegression.js`, `probitTobit.js`, `glm.js`, `survivalAnalysis.js`, `staticPanel.js`, `dynamicGmm.js`, serta `stationarity.js` + `stationarityPanel.js`). Modul menyetel `meta.customPanel: true`, `slots: []`, dan menyediakan *lifecycle hooks* `getDefaultCustomConfig`, `renderCustomPanel`, `onVariableRenamed`, dan `onDataMutated`.

#### Standar UI `Available Variables` & Color-Coded Scale Badges (Wajib untuk Custom Panel Baru)
1. **Checkbox-First Selection:** Setiap baris variabel di daftar *Available Variables* menggunakan `<input type="checkbox">` dengan indikator jumlah terpilih (`N selected`) dan tombol `Clear`.
2. **Skema Badge Skala Berwarna & Singkatan:**

| Tipe / Skala Variabel (`DataStore`) | Singkatan | Warna Latar / Teks / Border |
| --- | --- | --- |
| `scale` (Kontinu / Numerik) | **`Scale`** | Biru (`#dbeafe` / `#1d4ed8` / `#93c5fd`) |
| `ordinal` (Berjenjang) | **`Ord`** | Ungu (`#ede9fe` / `#6d28d9` / `#c4b5fd`) |
| `nominal` dikotomi / biner ($\le 2$ kategori unik) | **`Nom`** | Hijau (`#dcfce7` / `#15803d` / `#86efac`) |
| `nominal` multinomial ($> 2$ kategori unik) | **`Mult`** | Amber (`#fef3c7` / `#b45309` / `#fcd34d`) |

## 8. Skema Output Terstandarisasi (`Output JSON Schema`)

Setiap fungsi `run()` wajib mengembalikan larik `blocks` yang hanya terdiri dari 4 tipe blok: `"table"`, `"matrix"`, `"chart"` (`renderType: "svg"`), dan `"notice"` (`level: "info | warning | error"`). Seluruh label dan catatan kaki dalam **Bahasa Inggris**, murni menyajikan angka/statistik tanpa narasi kesimpulan otomatis.

## 9. UI Layout & Export Pipeline Terpusat

* **Default Sidebar Width (`30%`):** `.config-panel` menggunakan `width: var(--sidebar-width, 30%)`, `min-width: 300px`, `max-width: 55%`, dan `flex-shrink: 0`.
* **Independent Scrolling & Dropdown Overflow Guard:** `.cfg-scroll`, `.results-panel`, dan `.result-card-body` memiliki *scrollbar* independen; `<select:not([multiple])>` terkunci pada `max-width: 100%; overflow: hidden; text-overflow: ellipsis;`.
* **Aligned Footer Bar (`55px`) & Export Engine Terpusat (`js/ui/exportEngine.js`):** Copy APA (HTML + TSV), Export Word (`.doc`), Export Excel (`.xlsx`), dan Download SVG/PNG otomatis tersedia untuk seluruh modul.

## 10. Protokol Sesi Migrasi ST Engine (Untuk Sesi Chat Baru)

1. **Lampirkan file `SPEC.md` v2.6 ini** bersama kode ST Engine lama (1 modul per giliran agar presisi rumus terjaga).
2. **Konversi ke Vanilla JS First:** Buang UI lama, pembaca CSV lama, tombol ekspor lama, serta blok teks kesimpulan/interpretasi; manfaatkan `js/core/math/` dan seluruh pustaka *reusable* (khususnya `tsCore.js`, `unitRootCore.js`, `panelUnitRootCore.js`, `panelCsdUnitRootCore.js`, `tsPlots.js` untuk rumpun Time Series & Kointegrasi) di `js-worker`.
3. **Gunakan `dataContext.formatValueLabel()`** untuk setiap variabel kategori/grup/faktor/entitas/waktu.
4. **Aktifkan di `js/core/registry.js`:** Ubah `status: "planned"` menjadi `status: "ready"`.
5. **Verifikasi Paritas Numerik:** Uji modul di SAT melawan EViews/STATA/SPSS/JASP/R/Python menggunakan dataset yang sama hingga presisi 3–6 digit sebelum berlanjut ke modul berikutnya.
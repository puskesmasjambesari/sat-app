# SPEC.md — Statistikian Analytic Tools (SAT) v2.3

Dokumen ini adalah kontrak arsitektur tunggal (*Single Source of Truth*) untuk pengembangan, integrasi 35 modul analitik, pengujian di GitHub Pages, dan migrasi hosting **SAT (Statistikian Analytic Tools)**. Seluruh sesi pengembangan lintas percakapan wajib mematuhi spesifikasi ini.

## 1. Identitas & Prinsip Arsitektur

* **Nama Aplikasi:** SAT — Statistikian Analytic Tools (`Design by Anwar Hidayat - CEO: statistikian.com`)

* **Bahasa Antarmuka:** **100% English UI** untuk seluruh menu, Ribbon, panel konfigurasi, label tabel output, pesan validasi, dan notifikasi (kecuali banner layanan khusus pada footer panel output).

* **Konsep Utama:** Aplikasi analitik statistik berbasis web bergaya JASP (*Single Dataset, Multiple Analyses*) yang berjalan 100% di sisi klien (*client-side SPA*) tanpa pemrosesan *backend* server.

* **Stack Teknologi:** Vanilla JavaScript (ES6+ Modules), HTML5, dan CSS3 murni. Tanpa *framework* (React/Vue/Angular) dan tanpa *build tools* (Webpack/Vite/Node.js) agar langsung berjalan di GitHub Pages maupun *shared hosting* standar.

* **Kebijakan Eksekusi:** Kalkulasi dijalankan manual melalui tombol **Run Analysis** (tanpa *real-time auto-preview*) untuk mencegah *UI freeze* dan menjaga kestabilan memori browser.

* **Kebijakan Output:** Murni menyajikan hasil komputasi statistik (tabel berstandar APA, matriks, grafik vektor SVG, dan catatan teknis estimasi). **Dilarang menyertakan** kolom kesimpulan otomatis, narasi interpretasi hasil, atau penjelasan teori.

* **Kebijakan Opsi Default:** Opsi konfigurasi yang tercentang secara *default* hanya mencakup fitur standar yang aktif secara bawaan di SPSS, JASP, EViews, STATA, R, atau Python.

## 2. Struktur Direktori Proyek (Baseline Terverifikasi v2.3)

```
sat-app/
├── .nojekyll                        # Wajib: menonaktifkan filter Jekyll di GitHub Pages
├── index.html                       # Entry point tunggal (App Shell bergaya JASP + CTA Banner)
├── SPEC.md                          # Dokumen kontrak arsitektur ini (v2.3)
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
        ├── timeseries/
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

  * `glmCore.js`: `qrRankRevealing`, `fitMultivariateQR` (OLS/WLS), `computeRobustSE` (HC0–HC4), `noncentralFCDF`, `computeObservedPower`, `computeMultivariateTests`.

  * `glmDiagnostics.js`: `shapiroWilkTest`, `computeModifiedBreuschPagan`, `computeWhiteTest`, `computeBoxMTest`, `computeBartlettSphericity`, `studentizedRangePValue`, `studentizedRangeQuantile`.

  * `chiSquareCore.js`: `buildContingencyTable`, `compactContingencyTable`, `sortCategories`, `isCategoryValueNumeric`, `computeChiSquareTests`, `computeMonteCarloExact`, `computeMantelHaenszel`, `buildClusteredBarSVG`.

* **Reusable Regression Modules (`js/modules/regression/`):**

  * `linearCore.js`: `qrSolveRankRevealing`, `computeCovarianceMatrix` (OLS, HC0–HC4, HAC Newey-West), `fitLinearModel` (OLS/WLS dengan exact SPSS Centered Leverage, Mahalanobis, SE Predicted, Adjusted Predicted, Deleted Residual, VIF/Tolerance/Mean VIF, Part/Partial), `computeModelComparison`, `computeExcludedVariables` (termasuk `minTolerance`), `runHierarchicalBlocks` (multi-block `enter`/`stepwise`/`remove`/`backward`/`forward`), `computeDescriptivesAndCorrelations` (termasuk bobot WLS), serta `computeForecast` *(disimpan siap pakai untuk rumpun Time Series)*.

  * `linearDiagnostics.js`: `computeRamseyReset`, `computeLackOfFitTest`, `computeNormalityDiagnostics` (SW, KS-Lilliefors, JB), `computeHeteroskedasticityTests` (BP Koenker, Modified BP, White, Glejser + koefisien per-prediktor), `computeCollinearityDiagnostics` (Belsley-Kuh-Welsch), `computeAutocorrelationTests` (DW + p-value Beta, BG LM), `computeCusumTests` (CUSUM & CUSUMSQ dengan p-value/batas kritis Pyke/Durbin eksak), dan `computeResidualsSummaryAndCasewise`.

  * `linearPlots.js`: `buildScatterFitSVG` (SLR CI+PI / MLR Obs vs Pred), `buildCoefficientPlotSVG`, `buildZpredSresidSVG`, `buildQQPlotSVG`, `buildResidualHistogramSVG`, `buildOutlierIndexSVG`, `buildCooksDistanceSVG`, `buildCusumSVG`, `buildCusumSqSVG`, serta `buildForecastSVG` *(disimpan siap pakai untuk rumpun Time Series)*.

  * `curveCore.js`: `CURVE_MODEL_DEFS`, `CURVE_MODEL_MAP`, `predictCurveY`, `formatCurveEquation`, `fitCurveModel`, `fitAllCurves` (11 model SPSS `CURVEFIT` dengan Householder QR terpusat untuk polinomial, transformasi balik eksak, Delta Method SE, serta metrik *Original-Scale* + AIC/BIC terkoreksi Jacobian), `computeSpssLinearityTest` (ANOVA *Between Groups Combined/Linearity/Deviation from Linearity* + *Measures of Association* $R, R^2, \eta, \eta^2$), `computeSimpleRamseyReset`, dan `buildCurveOverlaySVG`.

  * `ivCore.js`: `fitIvModel` (2SLS, LIML, Fuller-k dengan *k-class* $H^{-1}$ VCE *bread*, serta Two-Step Efficient GMM dengan *analytical weights* ternormalisasi ala STATA `aweight`), `computeIvVce` (Conventional, HC0–HC3, HAC Newey-West Bartlett, dan **Cluster-Robust SE** mode *Small-sample* maupun *Asymptotic* — siap dipakai ulang untuk Panel Data & Dynamic GMM), `computeAutoHacLag`, `buildOrthonormalBasis` (Rank-Revealing MGS2 QR), dan `getStockYogoCriticalValues` (Stock & Yogo, 2005).

  * `binaryGlmCore.js`: `LINK_FUNCTIONS` (`logit`, `probit`, `cloglog`), `SPSS_CONTRASTS` (7 kontras lengkap IBM SPSS), `buildVariableSpecs`, `assembleDesignMatrix`, `fitBinaryGlm` (Column-Pivoted Rank-Revealing MGS2 QR IRLS + *step-halving* + deteksi *separation*), `computeGlmVce`, `runHierarchicalBinaryGlm` (3-Block dengan 7 metode SPSS), `computeTypeIIILrTests`, `computeGlmVif`, dan `computeAverageMarginalEffects`.

  * `binaryGlmDiagnostics.js`: `computeHosmerLemeshow`, `computeCovariatePatternGoF`, `computeClassificationMetrics`, `computeRocAndDeLongAuc`, `computeCasewiseDiagnostics`, serta 4 generator SVG (`buildRocCurveSVG`, `buildSigmoidCurveSVG`, `buildClassificationPlotSVG`, `buildInfluenceDiagnosticsSVG`).

  * `ordinalCore.js`: `ORDINAL_LINKS` (5 link SPSS PLUM: `logit`, `probit`, `cloglog`, `nloglog`, `cauchit`), `SPSS_CONTRAST_TYPES`, `buildContrastMatrix`, `detectCollinearColumns`, `prepareOrdinalDataset`, `fitOrdinalModel` (reparameterized Newton-LM + direct polish, mengembalikan **Expected Fisher Info** ala SPSS PLUM & **Observed Hessian** ala STATA/R/Python), `computeScoreSandwichVce` (`expected_fisher`, `conventional`, `hc0`, `hc1`, `cluster`), `predictOrdinalProbabilities`, `computeCategoricalFitMetrics`, `computeOrdinalTypeIIILrTests`, `computeOrdinalVif` (GVIF), dan `computeOrdinalAME` (Delta-Method SE).

  * `ordinalDiagnostics.js`: `computeCovariatePatternGoF`, `computeLipsitzGoF`, `computeParallelLinesLRTest`, `computeBrantTest`, `computeProportionalOddsScoreTest`, `computeClassificationSummary`, serta `buildForestPlotSVG` & `buildPredictedProbPlotSVG`.

  * `multinomialCore.js`: `MULTINOMIAL_CONTRASTS` (7 skema kontras lengkap SPSS), `buildFactorContrastMatrix`, `createTermDescriptor`, `buildFullFactorialTerms`, `prepareMultinomialDataset`, `buildTermColumns` (dengan *Wilkinson-Rogers / SPSS NOMREG Full-Level Encoding* untuk interaksi non-hierarkis), `assembleDesignMatrix`, `fitMultinomialModel` (Newton-Raphson blok-Fisher ter-skala + LM damping + *step-halving* + *separation guard*), `computeNullModel`, `computeMultinomialVce` (`conventional`, *Dispersion Scale* SPSS `Deviance`/`Pearson`/`Fixed`, `hc0`, `hc1`, `cluster` dengan koreksi MLE $\frac{N}{N-1}$ / $\frac{G}{G-1}$ serta perbedaan tepat `fweight` vs `pweight`), `isHierarchicallyContained`, `runStepwiseSelection` (1-Block SPSS `NOMREG`), `computeGlobalTests`, `buildParameterEstimates`, `computeEffectTests` (Type III LRT + Omnibus Wald), `computeMultinomialGvif`, dan `computeMarginalEffects` (AME & MEM + *Predicted Probabilities at Means* dengan Delta-Method SE).

  * `multinomialDiagnostics.js`: `computeCovariatePatternGoF`, `computeFagerlandHosmerGoF` ($C_g$ ala STATA `mlogitgof`), `computeIiaTests` (*Hausman-McFadden* & *SUEST-Based Robust IIA*), `computeCombineCategoriesTest`, `computeClassificationAndCalibration`, serta 3 generator SVG (`buildOddsRatioForestPlotSVG`, `buildPredictedProbPlotSVG`, `buildMultiClassRocSVG`).

  * `tobitCore.js` *(siap pakai ulang untuk **Panel Tobit**)*: fungsi tail-safe Normal & Mills Ratio (`logNormalCDF`, `logNormalSF`, `invMillsStats`, `invMillsRatio`, `upperInvMillsStats`, `upperInvMillsRatio`, `truncatedNormalMoments`), `COVARIATE_TRANSFORMS`, `SPSS_CONTRAST_SCHEMES`, `prepareRegressionDesign`, `fitWeightedOLS`, `fitTobitModel` (Left/Right/Two-Limit, Olsen 1978 + Analytic Hessian Polish), `fitTruncatedModel` (STATA `truncreg`), `fitBinaryModel`, `fitZeroIndexNull`, `computeUnifiedVce`, `computeFitMetrics`, `buildParameterRows`, `computeTypeIIIEffects`, `computeModelGvif`, serta `computeMarginalEffects` (AME & MEM Delta-Method SE + dekomposisi McDonald-Moffitt).

  * `probitBioassayCore.js`: `SPSS_PROBIT_PROBABILITIES`, `prepareBioassayData`, `runBioassayAnalysis` (Probit & Logit, 3 transformasi kovariat + transformasi balik, Multi-Start 1D Profile Scan + LM-damped Fisher Scoring untuk *Abbott Natural Response Rate* $C$, *Heterogeneity Factor* Finney $\alpha=0.15$, *Parallelism Test* Pearson & LR, *Relative Median Potency*, dan *Fieller Fiducial Confidence Limits*).

  * `probitTobitDiagnostics.js`: `computeTobitConditionalMomentTests`, `computeTobitPredictionsAndOutliers`, `buildOlsComparisonRows`, `computePregibonLinktest`, `computeProbitLmTests`, `computeBinaryClassification`, `computeHosmerLemeshowTest`, `computeCovariatePatternGoF`, `computeRocAndDeLongAuc`, `computeBinaryCasewiseOutliers`, serta 6 generator SVG.

  * `glzCore.js` *(siap pakai ulang untuk **Panel Data / GEE**)*: `digamma`, `trigamma`, `tweedieLogDensity` (deret eksak Dunn & Smyth), `clampToDistributionDomain`, `GLZ_MODEL_PRESETS`, `GLZ_DISTRIBUTIONS` (7 distribusi + NB2 MLE), `GLZ_LINKS` (13 fungsi tautan), `GLZ_CONTRAST_SCHEMES` (7 kontras SPSS), `buildFactorContrastMatrix`, `buildModelTerms`, `detectAliasedColumns`, `prepareGlzDataset`, `computeLogLikelihood`, `computeDevianceAndPearson`, `estimateScaleParameter`, `fitGlzModel` (**Hybrid** Fisher $\to$ Newton, Fisher Scoring, Newton-Raphson), `fitNullGlzModel`, `computeHatDiagonals`, `computeGlzVce`, `computeModelEffectTests`, `buildParameterEstimates`, `computeGlzGvif`, `adjustMultiplePValues`, `computeGlzEmMeans`, dan `computeGlzMarginalEffects`.

  * `glzDiagnostics.js`: `computeGoodnessOfFit`, `computeOmnibusTest`, `computeOverdispersionAndLmTests`, `computePregibonLinkTest`, `computeCasewiseDiagnostics`, serta 5 generator SVG.

  * `survivalCore.js` *(siap pakai ulang untuk **Duration Modeling / Panel-Survival**)*: `SURVIVAL_CONTRAST_SCHEMES` (7 kontras SPSS), `TIME_DEP_TRANSFORMS` ($t$, $\ln t$, $t^2$, *step*), `buildEventMatcher` (*Define Event* `single`/`list`/`range`), `prepareSurvivalDataset` (*Left-Truncation*, *Strata*, *Offset*, `fweight`/`pweight`, *Cluster ID*, *Interactions*, `T_COV_`), `computeSingleGroupKM` (Product-Limit, Greenwood/Log-Log/Log/Plain CI, RMST, Nelson-Aalen, Median/Quartiles), `computeWeightedLogRankTest` (Log-Rank, Breslow, Tarone-Ware, Peto-Peto, Fleming-Harrington $G^{\rho,\gamma}$, *Stratified*, *Linear Trend*), `runKaplanMeierAnalysis`, `computeSingleLifeTable`, `computeLeeDesuTest` (SPSS `SURVIVAL` Wilcoxon-Gehan), `runLifeTablesAnalysis`, `evaluateCoxPartialLikelihood` (Breslow & Efron, *exact Score Residuals*), `fitCoxPhModel` (Newton-Raphson + LM + *step-halving*, OIM/Lin-Wei/Cluster VCE, *monotone likelihood guard*), `buildCoxParameterRows`, `computeCoxTypeIIIEffects`, `computeCoxGvif`, dan `runCoxStepwiseSelection` (1-Block Enter/Forward/Backward LR & Wald).

  * `survivalParametricCore.js`: `PARAMETRIC_DISTRIBUTIONS` (5 distribusi: `weibull`, `exponential`, `lognormal`, `loglogistic`, `gompertz`), `fitParametricSurvivalModel` (Analytic Gradient & Observed Hessian MLE pada skala-$T$, *Left-Truncation*, OIM/HC0/HC1/Cluster VCE, konversi Delta-Method Weibull/Exponential AFT $\to$ PH, `BIC`/`AICc` berbasis $N$ fisik untuk `pweight`), `computeParametricCumHazard`, `computeParametricHazard`, `computeParametricTypeIIIEffects`, dan `compareAllParametricDistributions` (ranking AIC/BIC + *Akaike Weights*).

  * `survivalDiagnostics.js`: `computeHarrellCIndex` (*Left-Truncation-aware*, `fweight` vs. `pweight` Infinitesimal Jackknife SE, *Somers' $D_{xy}$*), `computeCoxFitMetrics`, `computeSchoenfeldPhTest` (Grambsch-Therneau *left-continuous* $1-\hat{S}(t^-)$ paritas R `cox.zph` v3 & *weighted rank* / `fweight` Efron), `computeCoxCasewiseDiagnostics` (Cox-Snell, Martingale, Deviance, *Model-Based Standardized DFBETA*), serta 8 generator SVG (`buildKmPlotSvg`, `buildLifeTablePlotSvg`, `buildCoxAdjustedSurvivalSvg`, `buildForestPlotSvg`, `buildSchoenfeldPlotSvg`, `buildCoxSnellGofSvg`, `buildResidualDiagnosticSvg`, `buildParametricOverlaySvg`).

### 3.3 Spesifikasi Teknis WebR (`js/core/webrRuntime.js`)

* Dikunci secara eksplisit ke **`ChannelType.PostMessage`** agar stabil 100% di GitHub Pages dan hosting standar tanpa header `COOP`/`COEP` (`SharedArrayBuffer`) dan tanpa `coi-serviceworker`.

* Berjalan sebagai **Lazy Singleton** (*zero cost* di awal) dengan pembersihan workspace `rm(list = ls())` setiap selesai eksekusi.

## 4. Manajemen Aset Lokal, Path Relatif & Deployment

* **SheetJS Lokal (`./libs/xlsx.mjs`):** Dimuat secara *Lazy Loading* via `loadSheetJS()` hanya saat impor `.xlsx`/`.xls` atau ekspor Excel.

* **Aturan Path Relatif:** Dilarang menggunakan path berawalan `/` (misal `/js/...` atau `/data/...`). Selalu gunakan `./` atau `new URL(..., import.meta.url)` agar aman pada sub-direktori GitHub Pages maupun *shared hosting*.

* **GitHub Pages & Hosting Mandiri:** Wajib menyertakan file kosong `.nojekyll`. Saat migrasi ke hosting Apache/LiteSpeed, atur MIME Type `application/wasm .wasm` serta `application/javascript .mjs`, dan kecualikan folder SAT dari *JS Minify/Combine*.

## 5. Taksonomi Menu Top Ribbon (8 Kategori — 35 Modul)

Seluruh kategori Ribbon berstatus *disabled* sebelum dataset dimuat, kecuali kategori bertanda `requiresData: false` (**Utilities**). Progress saat ini: **19 / 35 modul `ready`** (kategori **Descriptives** 3/3, **Hypothesis** 6/6, **Regression** 10/10 — selesai 100%).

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
| **Panel Data** | Panel Data Regression — CEM / FEM / REM (`static-panel`) | `panel/staticPanel.js` | `js-worker` | `planned` |
|  | Dynamic Panel GMM (`dynamic-gmm`) | `panel/dynamicGmm.js` | `js-worker` | `planned` |
| **Time Series** | Stationarity Tests (`stationarity`) | `timeseries/stationarity.js` | `js-worker` | `planned` |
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

* **Create Blank Dataset:** Menu `File → New Blank Dataset` membuat tabel kosong siap isi.

* **On-Demand Single-Cell Editor:** *Double-click* sel pada Data Grid memunculkan `<input>` inline. Kolom `Numeric` menolak string non-angka; sel kosong atau token missing (`NA`, `-`, dll.) disimpan sebagai `null`.

* **Manajemen Baris & Kolom:** `+ Row`, hapus baris per indeks asli (`×`), `+ Variable`, serta *Edit* (rename, ubah tipe dengan validasi ketat `String → Numeric`, ubah skala) dan *Delete* variabel di **Variable Summary**.

* **SPSS-Style Value Labels:** Dapat diatur per variabel di **Variable Summary** dan di-toggle tampilannya di Data Grid tanpa mengubah kode numerik mentah.

* **Proyeksi Non-Destruktif (`viewIndices`):** Sorting 3-state, pencarian *debounced*, dan filter *Missing Only* bekerja pada `Int32Array` tanpa mengubah urutan baris asli (aman untuk Time Series & Panel).

### 6.3 API `dataContext` (Tersedia Identik di `js-sync` dan `computeWorker.js`)

Setiap fungsi `validate(dataContext, config)` dan `run(dataContext, config, runtime)` menerima objek `dataContext` dengan metode baku:

* `dataContext.meta` & `dataContext.variables`

* `dataContext.getVariableMeta(varName)`

* `dataContext.getValueLabels(varName)` → mengembalikan kamus `{ code: label }`

* **`dataContext.formatValueLabel(varName, value, missingText = "(Missing)")`** → **WAJIB digunakan** oleh seluruh modul analisis saat mencetak label grup/kategori/faktor pada tabel atau grafik output agar label SPSS otomatis tampil menggantikan kode angka.

* `dataContext.getColumn(varName)` → salinan larik nilai kolom

* `dataContext.getMatrix(varNames, { missing: "listwise" })` → mengembalikan `{ varNames, rows, usedIndices, nUsed, nExcluded }`

### 6.4 Strategi Master Preset (`data/presets/manifest.json`)

Ditambahkan bertahap berbasis struktur data (bukan 1 preset per 1 modul):

1. `general_cross_section.csv` *(sudah ada — dengan `defaultValueLabels`)*: melayani Descriptives, Normality, Hypothesis, Regression/GLM, Multivariate, Path.

2. `survival_data.csv` / `Preset_Survival_Analysis_N200.xlsx` *(tersedia & terverifikasi)*: `Time`, `Start_Time`, `Event_Status`, `Event_Code`, grup perlakuan, strata, klaster, offset, bobot, serta sheet khusus *Non-PH Crossing Hazards*.

3. `macro_panel_data.csv` *(ditambah saat sesi Panel Data)*: `Entity_ID`, `Year`, dan variabel makro untuk Static Panel & Dynamic GMM.

4. `macro_time_series.csv` *(ditambah saat sesi Time Series)*: `Period` dan seri waktu untuk Stationarity, ARIMA, ECM, ARDL, VAR, VECM.

5. `survey_latent_sem.csv` *(ditambah saat sesi SEM/Validity/Factor)*: indikator Likert multi-konstruk untuk Validity, Factor Analysis, PLS-SEM, CB-SEM.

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

Terverifikasi aktif di `js/ui/configPanel.js` (referensi implementasi: `rmAnovaManova.js` + `rmPanel.js`, `binaryLogistic.js`, `ordinalRegression.js`, `multinomialRegression.js`, `probitTobit.js`, `glm.js`, serta `survivalAnalysis.js`; siap dipakai ulang untuk Panel/Time Series/SEM). Modul menyetel `meta.customPanel: true`, `slots: []`, dan menyediakan *lifecycle hooks* berikut sambil tetap mewarisi *Header*, *Validation Box*, *Options Accordions*, *Edit Mode*, dan *Footer* standar:

* **`getDefaultCustomConfig(variables)`** → mengembalikan objek awal yang disimpan ke `config.custom` (otomatis ikut tersimpan dalam `configSnapshot` untuk fitur *Edit Analysis*).

* **`renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast })`** → merender UI pemetaan khusus di dalam `#cfg-custom-mount`. *(Catatan penting: Simpan state UI sementara seperti seleksi checkbox & posisi scroll di objek module-level, bukan pada properti DOM `mountEl`, karena `rerender()` membangun ulang `#cfg-custom-mount`.)*

* **`onVariableRenamed(config, oldName, newName)`** → menyinkronkan rename kolom dari DataView ke dalam `config.custom`.

* **`onDataMutated(config, variables)`** → membersihkan variabel terhapus / tidak kompatibel saat struktur kolom DataView berubah.

#### Standar UI `Available Variables` & Color-Coded Scale Badges (Wajib untuk Custom Panel Baru)
Seluruh modul *Custom Panel* baru wajib menyeragamkan perilaku pemetaan variabel seperti pada `binaryLogistic.js`, `ordinalRegression.js`, `multinomialRegression.js`, `probitTobit.js`, `glm.js`, dan `survivalAnalysis.js`:
1. **Checkbox-First Selection:** Setiap baris variabel di daftar *Available Variables* (scrollable listbox) menggunakan `<input type="checkbox">` dengan indikator jumlah terpilih (`N selected`) dan tombol `Clear`. Tombol `+ Add` pada setiap slot otomatis dalam kondisi `disabled` hingga pengguna mencentang minimal 1 variabel (atau tepat 1 variabel untuk slot tunggal seperti *Dependent*, *Time*, *Status*, *Weight*, dan *Cluster*).
2. **Skema Badge Skala Berwarna & Singkatan:** Ditampilkan konsisten pada baris *Available Variables* dan *chip* variabel di dalam slot:

| Tipe / Skala Variabel (`DataStore`) | Singkatan | Warna Latar / Teks / Border |
| --- | --- | --- |
| `scale` (Kontinu / Numerik) | **`Scale`** | Biru (`#dbeafe` / `#1d4ed8` / `#93c5fd`) |
| `ordinal` (Berjenjang) | **`Ord`** | Ungu (`#ede9fe` / `#6d28d9` / `#c4b5fd`) |
| `nominal` dikotomi / biner ($\le 2$ kategori unik) | **`Nom`** | Hijau (`#dcfce7` / `#15803d` / `#86efac`) |
| `nominal` multinomial ($> 2$ kategori unik) | **`Mult`** | Amber (`#fef3c7` / `#b45309` / `#fcd34d`) |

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

## 9. UI Layout & Export Pipeline Terpusat

* **Default Sidebar Width (`30%`):** Panel konfigurasi kiri (`.config-panel`) menggunakan `width: var(--sidebar-width, 30%)`, `min-width: 300px`, `max-width: 55%`, dan `flex-shrink: 0` (dengan split-pane resizer di `js/app.js` pada rentang `300px`–`55%`).

* **Independent Scrolling:** Sidebar kiri (`.cfg-scroll`), panel output utama (`.results-panel`), dan masing-masing kartu output (`.result-card-body`, `max-height: 520px`) memiliki *scrollbar* independen dengan pengaman `flex-shrink: 0` dan pemeliharaan posisi gulir (*scroll preservation*).

* **Dropdown Overflow Guard (`css/output-apa.css`):** Seluruh `<select:not([multiple])>` di dalam `.cfg-scroll` terkunci pada `min-width: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis;` agar opsi berteks panjang tidak pernah meluber keluar kartu *ConfigPanel* tanpa mengganggu *scrollbar* elemen multi-pilih.

* **Aligned Footer Bar:** Footer kiri (`.cfg-footer`: Reset & Run Analysis) dan banner kanan (`.results-cta-banner`: link `statistikian.com` & CTA WhatsApp `081515699060`) terkunci pada tinggi seragam `55px`.

* **Export Engine Terpusat (`js/ui/exportEngine.js`):** Setiap modul baru otomatis mewarisi **Copy APA (HTML + TSV)**, **Export Word (.doc)**, **Export Excel (.xlsx — lazy SheetJS)**, serta **Download SVG / PNG** tanpa perlu menulis kode ekspor di dalam modul.

## 10. Protokol Sesi Migrasi ST Engine (Untuk Sesi Chat Baru)

Setiap kali membuka sesi chat baru untuk migrasi modul ST Engine:

1. **Lampirkan file `SPEC.md` v2.3 ini** bersama kode ST Engine lama (1 modul per giliran agar presisi rumus terjaga).

2. **Konversi ke Vanilla JS First:** Buang seluruh UI lama, pembaca CSV lama, tombol ekspor lama, serta blok teks kesimpulan/keterangan/penjelasan; manfaatkan `js/core/math/` dan pustaka reusable (`glmCore.js`, `glmDiagnostics.js`, `glmPlots.js`, `chiSquareCore.js`, `linearCore.js`, `linearDiagnostics.js`, `linearPlots.js`, `curveCore.js`, `ivCore.js`, `binaryGlmCore.js`, `binaryGlmDiagnostics.js`, `ordinalCore.js`, `ordinalDiagnostics.js`, `multinomialCore.js`, `multinomialDiagnostics.js`, `tobitCore.js`, `probitBioassayCore.js`, `probitTobitDiagnostics.js`, `glzCore.js`, `glzDiagnostics.js`, `survivalCore.js`, `survivalParametricCore.js`, `survivalDiagnostics.js`) atau `js-worker` sebelum mempertimbangkan WebR.

3. **Gunakan `dataContext.formatValueLabel()`** untuk setiap variabel kategori/grup/faktor agar SPSS-style Value Labels otomatis tampil pada output.

4. **Aktifkan di `js/core/registry.js`:** Ubah `status: "planned"` menjadi `status: "ready"` (dan sesuaikan `engine` bila berubah).

5. **Verifikasi Paritas Numerik:** Uji modul di SAT melawan SPSS/JASP/EViews/STATA/R/Python/ST Engine lama menggunakan dataset yang sama hingga presisi 3–4 digit di belakang koma sebelum berlanjut ke modul berikutnya.
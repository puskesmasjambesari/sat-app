/* ============================================================================
 * 7. RESIDUALS STATISTICS SUMMARY & CASEWISE DIAGNOSTICS (EXACT SPSS PARITY)
 * ========================================================================== */

export function computeResidualsSummaryAndCasewise(model, {
  usedIndices = null,
  outlierThreshold = 3.0
} = {}) {
  const n = model.n;
  const p = model.rank;
  const numPreds = Math.max(1, model.dfReg);
  const d = model.diagnostics;
  const y = model.data.y;
  const cutoff = Number.isFinite(outlierThreshold) && outlierThreshold > 0 ? outlierThreshold : 3.0;
  const emptyWlsRow = { min: null, max: null, mean: null, sd: null, n: 0 };

  const summaryRows = [
    { metric: "Predicted Value", ...arrayStats(d.yPred) },
    { metric: "Std. Predicted Value (ZPRED)", ...(model.isWLS ? emptyWlsRow : arrayStats(d.zPred)) },
    { metric: "Standard Error of Predicted Value", ...arrayStats(d.sePred) },
    { metric: "Adjusted Predicted Value", ...arrayStats(d.adjPred) },
    { metric: "Residual", ...arrayStats(d.residuals) },
    { metric: "Std. Residual (ZRESID)", ...(model.isWLS ? emptyWlsRow : arrayStats(d.zResid)) },
    { metric: "Stud. Residual (SRESID)", ...arrayStats(d.sResid) },
    { metric: "Deleted Residual", ...arrayStats(d.deletedResid) },
    { metric: "Stud. Deleted Residual (SDRESID)", ...arrayStats(d.sdResid) },
    { metric: "Mahalanobis Distance", ...arrayStats(d.mahalanobis) },
    { metric: "Cook's Distance", ...arrayStats(d.cooksD) },
    { metric: "Centered Leverage Value", ...arrayStats(d.centeredLeverage) },
    { metric: "DFFITS", ...arrayStats(d.dffits) }
  ];

  const leverageCutoff = (2 * p) / n;
  const cooksCutoff = 4 / n;
  const mahalanobisCutoff = chiSquareQuantile(0.999, numPreds);

  const flaggedCases = [];
  let highLeverageCount = 0;
  let highCooksCount = 0;
  let highMahalanobisCount = 0;
  let maxCooksD = 0;
  let maxLeverage = 0;
  let maxMahalanobis = 0;

  for (let i = 0; i < n; i++) {
    const lev = d.centeredLeverage[i];
    const rawLev = d.leverage[i];
    const cd = d.cooksD[i];
    const md = d.mahalanobis[i];
    if (lev > maxLeverage) maxLeverage = lev;
    if (cd > maxCooksD) maxCooksD = cd;
    if (md > maxMahalanobis) maxMahalanobis = md;
    if (rawLev > leverageCutoff) highLeverageCount++;
    if (cd > cooksCutoff) highCooksCount++;
    if (Number.isFinite(mahalanobisCutoff) && md > mahalanobisCutoff) highMahalanobisCount++;

    const residFlagVal = model.isWLS ? d.sResid[i] : d.zResid[i];
    if (Math.abs(residFlagVal) > cutoff) {
      flaggedCases.push({
        caseNumber: Array.isArray(usedIndices) && usedIndices[i] !== undefined
          ? usedIndices[i] + 1
          : i + 1,
        observed: y[i],
        predicted: d.yPred[i],
        residual: d.residuals[i],
        zResid: model.isWLS ? d.sResid[i] : d.zResid[i],
        sResid: d.sResid[i],
        sdResid: d.sdResid[i],
        mahalanobis: md,
        leverage: lev,
        cooksD: cd,
        dffits: d.dffits[i]
      });
    }
  }

  return {
    summaryRows,
    casewise: {
      threshold: cutoff,
      flaggedCases,
      outlierCount: flaggedCases.length,
      leverageCutoff,
      highLeverageCount,
      maxLeverage,
      cooksCutoff,
      highCooksCount,
      maxCooksD,
      mahalanobisCutoff,
      highMahalanobisCount,
      maxMahalanobis
    }
  };
}

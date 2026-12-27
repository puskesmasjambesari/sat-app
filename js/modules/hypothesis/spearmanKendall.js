/**
 * spearmanKendall.js
 * Ordinal Crosstabulation & Rank Association module for SAT v1.3.
 * Covers Spearman's rho, Kendall's tau-b, tau-c, tau-a, Goodman & Kruskal's Gamma,
 * Somers' d, Pearson's r, Jonckheere-Terpstra Test, and SVG Bubble Density Plot.
 * Compliant with IBM SPSS CROSSTABS / NPAR TESTS & JASP numerical standards.
 */

import {
  buildContingencyTable,
  compactContingencyTable
} from "./chiSquareCore.js";
import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed
} from "../../core/math/distributions.js";

const MAX_CROSSTAB_RENDER_CATS = 30;
const MAX_MATRIX_CELLS = 100000;

/* ==========================================================================
   1. CORE ORDINAL ASSOCIATION ENGINE (IBM SPSS EXACT ALGORITHMS, O(R*C))
   ========================================================================== */

function computeOrdinalSuite(rawCt, ciLevel = 95) {
  const ct = compactContingencyTable(rawCt);
  const { R, C, N, obs, rowTotals, colTotals, rowCats, colCats, isBothNumeric } = ct;

  if (R < 2 || C < 2 || N < 2) {
    return {
      computable: false,
      reason: "At least 2 non-empty row categories, 2 non-empty column categories, and N ≥ 2 are required."
    };
  }

  // 2D Prefix Sum (Summed-Area Table) for O(R*C) computation of C_ij and D_ij
  const stride = C + 1;
  const pref = new Float64Array((R + 1) * stride);
  for (let i = 0; i < R; i++) {
    let rowCum = 0;
    const prevRowOff = i * stride;
    const curRowOff = (i + 1) * stride;
    for (let j = 0; j < C; j++) {
      rowCum += obs[i][j];
      pref[curRowOff + j + 1] = pref[prevRowOff + j + 1] + rowCum;
    }
  }

  const totalN = pref[R * stride + C]; // == N
  const flatC = new Float64Array(R * C);
  const flatD = new Float64Array(R * C);

  let P = 0; // 2 * Concordant pairs
  let Q = 0; // 2 * Discordant pairs
  let Txy = 0;

  for (let i = 0; i < R; i++) {
    const iOff = i * stride;
    const i1Off = (i + 1) * stride;
    for (let j = 0; j < C; j++) {
      const f = obs[i][j];
      const idx = i * C + j;

      const ul = pref[iOff + j];
      const lr = totalN - pref[i1Off + C] - pref[R * stride + j + 1] + pref[i1Off + j + 1];
      const ur = pref[iOff + C] - pref[iOff + j + 1];
      const ll = pref[R * stride + j] - pref[i1Off + j];

      const cij = ul + lr;
      const dij = ur + ll;
      flatC[idx] = cij;
      flatD[idx] = dij;

      if (f > 0) {
        P += f * cij;
        Q += f * dij;
        Txy += (f * (f - 1)) / 2;
      }
    }
  }

  let sumRowSq = 0;
  let sumRowPairs = 0;
  for (let i = 0; i < R; i++) {
    sumRowSq += rowTotals[i] * rowTotals[i];
    sumRowPairs += (rowTotals[i] * (rowTotals[i] - 1)) / 2;
  }

  let sumColSq = 0;
  let sumColPairs = 0;
  for (let j = 0; j < C; j++) {
    sumColSq += colTotals[j] * colTotals[j];
    sumColPairs += (colTotals[j] * (colTotals[j] - 1)) / 2;
  }

  const Dr = N * N - sumRowSq; // 2 * (C + D + Ty) — pairs untied on Row
  const Dc = N * N - sumColSq; // 2 * (C + D + Tx) — pairs untied on Col

  const concordant = P / 2;
  const discordant = Q / 2;
  const tiedX = sumRowPairs - Txy;
  const tiedY = sumColPairs - Txy;
  const totalPairs = (N * (N - 1)) / 2;
  const tiesTotal = tiedX + tiedY + Txy;
  const tiesPct = totalPairs > 0 ? (tiesTotal / totalPairs) * 100 : 0;

  // Common null-hypothesis variance term for concordance measures (SPSS Algorithms)
  let sumFCD2 = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const f = obs[i][j];
      if (f > 0) {
        const diff = flatC[i * C + j] - flatD[i * C + j];
        sumFCD2 += f * diff * diff;
      }
    }
  }
  const diffPQ = P - Q;
  const var0PQ = Math.max(0, sumFCD2 - (diffPQ * diffPQ) / N);
  const sqrtVar0PQ = Math.sqrt(var0PQ);
  const commonT = sqrtVar0PQ > 0 ? diffPQ / (2 * sqrtVar0PQ) : null;
  const commonSig = commonT !== null ? 2 * (1 - normalCDF(Math.abs(commonT))) : null;

  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const waldCI = (val, se) => {
    if (val === null || se === null || !Number.isFinite(se)) return { low: null, high: null };
    return {
      low: Math.max(-1, val - zCrit * se),
      high: Math.min(1, val + zCrit * se)
    };
  };
  const fisherZCI = (rVal) => {
    if (rVal === null || N <= 3 || Math.abs(rVal) >= 1) return { low: null, high: null };
    const zVal = 0.5 * Math.log((1 + rVal) / (1 - rVal));
    const seZ = 1 / Math.sqrt(N - 3);
    return {
      low: Math.tanh(zVal - zCrit * seZ),
      high: Math.tanh(zVal + zCrit * seZ)
    };
  };

  // --- 1. Kendall's tau-b ---
  let tauB = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  if (Dr > 0 && Dc > 0) {
    const denom = Math.sqrt(Dr * Dc);
    const val = diffPQ / denom;
    let sumPhi2 = 0;
    for (let i = 0; i < R; i++) {
      const wMinusR = N - rowTotals[i];
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const cd = flatC[i * C + j] - flatD[i * C + j];
          const phi = 2 * denom * cd - val * (Dc * wMinusR + Dr * (N - colTotals[j]));
          sumPhi2 += f * phi * phi;
        }
      }
    }
    const ase1 = Math.sqrt(Math.max(0, sumPhi2)) / (Dr * Dc);
    const ci = waldCI(val, ase1);
    tauB = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 2. Kendall's tau-c (Stuart's) ---
  let tauC = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  const mMin = Math.min(R, C);
  if (mMin > 1 && N > 0) {
    const scale = mMin / (N * N * (mMin - 1));
    const val = scale * diffPQ;
    const ase1 = 2 * scale * sqrtVar0PQ;
    const ci = waldCI(val, ase1);
    tauC = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 3. Kendall's tau-a ---
  let tauA = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  if (N > 1) {
    const denomA = N * (N - 1);
    const val = diffPQ / denomA;
    let sumG = 0;
    let sumG2 = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const cd = flatC[i * C + j] - flatD[i * C + j];
          const g = (2 * cd - val * (2 * N - 1)) / denomA;
          sumG += f * g;
          sumG2 += f * g * g;
        }
      }
    }
    const ase1 = Math.sqrt(Math.max(0, sumG2 - (sumG * sumG) / N));
    const ci = waldCI(val, ase1);
    tauA = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 4. Goodman & Kruskal's Gamma ---
  let gamma = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  if (P + Q > 0) {
    const sumPQ = P + Q;
    const val = diffPQ / sumPQ;
    let sumTerm2 = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const idx = i * C + j;
          const t = Q * flatC[idx] - P * flatD[idx];
          sumTerm2 += f * t * t;
        }
      }
    }
    const ase1 = (4 / (sumPQ * sumPQ)) * Math.sqrt(Math.max(0, sumTerm2));
    const ci = waldCI(val, ase1);
    gamma = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 5. Somers' d (Symmetric, Row Dependent, Column Dependent) ---
  let somersSym = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  let somersRowDep = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  let somersColDep = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };

  if (Dr + Dc > 0) {
    const denomSym = Dr + Dc;
    const val = (2 * diffPQ) / denomSym;
    let sumSig2 = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const cd = flatC[i * C + j] - flatD[i * C + j];
          const sig = denomSym * cd - diffPQ * (2 * N - rowTotals[i] - colTotals[j]);
          sumSig2 += f * sig * sig;
        }
      }
    }
    const ase1 = (4 / (denomSym * denomSym)) * Math.sqrt(Math.max(0, sumSig2));
    const ci = waldCI(val, ase1);
    somersSym = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // Row Dependent (predict Row from Column): denominator = Dc
  if (Dc > 0) {
    const val = diffPQ / Dc;
    let sumSig2 = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const cd = flatC[i * C + j] - flatD[i * C + j];
          const sig = Dc * cd - diffPQ * (N - colTotals[j]);
          sumSig2 += f * sig * sig;
        }
      }
    }
    const ase1 = (2 / (Dc * Dc)) * Math.sqrt(Math.max(0, sumSig2));
    const ci = waldCI(val, ase1);
    somersRowDep = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // Column Dependent (predict Column from Row): denominator = Dr
  if (Dr > 0) {
    const val = diffPQ / Dr;
    let sumSig2 = 0;
    for (let i = 0; i < R; i++) {
      const wMinusR = N - rowTotals[i];
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const cd = flatC[i * C + j] - flatD[i * C + j];
          const sig = Dr * cd - diffPQ * wMinusR;
          sumSig2 += f * sig * sig;
        }
      }
    }
    const ase1 = (2 / (Dr * Dr)) * Math.sqrt(Math.max(0, sumSig2));
    const ci = waldCI(val, ase1);
    somersColDep = { value: val, ase1, approxT: commonT, approxSig: commonSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 6. Spearman's Rho (Exact SPSS CROSSTABS Midrank & Delta-Method ASE1) ---
  let spearman = { value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  const dxR = new Float64Array(R);
  const dyR = new Float64Array(C);
  const meanRank = (N + 1) / 2;

  let cumR = 0;
  let sumRowCubed = 0;
  for (let i = 0; i < R; i++) {
    dxR[i] = cumR + (rowTotals[i] + 1) / 2 - meanRank;
    cumR += rowTotals[i];
    sumRowCubed += rowTotals[i] * rowTotals[i] * rowTotals[i];
  }

  let cumC = 0;
  let sumColCubed = 0;
  for (let j = 0; j < C; j++) {
    dyR[j] = cumC + (colTotals[j] + 1) / 2 - meanRank;
    cumC += colTotals[j];
    sumColCubed += colTotals[j] * colTotals[j] * colTotals[j];
  }

  const wx = (N * N * N - sumRowCubed) / 12;
  const wy = (N * N * N - sumColCubed) / 12;

  if (wx > 0 && wy > 0) {
    const wSp = Math.sqrt(wx * wy);
    const sYRow = new Float64Array(R);
    const sXCol = new Float64Array(C);
    let vSp = 0;

    for (let i = 0; i < R; i++) {
      let rowAcc = 0;
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          vSp += f * dxR[i] * dyR[j];
          rowAcc += f * dyR[j];
          sXCol[j] += f * dxR[i];
        }
      }
      sYRow[i] = rowAcc;
    }

    const rhoVal = Math.max(-1, Math.min(1, vSp / wSp));

    // O(R) and O(C) prefix/suffix sums for exact midrank sensitivity terms A_i and B_j
    let totalSY = 0;
    for (let i = 0; i < R; i++) totalSY += sYRow[i];
    const A = new Float64Array(R);
    let prefSY = 0;
    for (let i = 0; i < R; i++) {
      const suffSY = totalSY - prefSY - sYRow[i];
      A[i] = 0.5 * (suffSY - prefSY);
      prefSY += sYRow[i];
    }

    let totalSX = 0;
    for (let j = 0; j < C; j++) totalSX += sXCol[j];
    const B = new Float64Array(C);
    let prefSX = 0;
    for (let j = 0; j < C; j++) {
      const suffSX = totalSX - prefSX - sXCol[j];
      B[j] = 0.5 * (suffSX - prefSX);
      prefSX += sXCol[j];
    }

    let sumG = 0;
    let sumG2 = 0;
    for (let i = 0; i < R; i++) {
      const n2MinusR2 = N * N - rowTotals[i] * rowTotals[i];
      for (let j = 0; j < C; j++) {
        const f = obs[i][j];
        if (f > 0) {
          const n2MinusC2 = N * N - colTotals[j] * colTotals[j];
          const dw = (wy * n2MinusR2 + wx * n2MinusC2) / (8 * wSp);
          const g = (dxR[i] * dyR[j] + A[i] + B[j] - rhoVal * dw) / wSp;
          sumG += f * g;
          sumG2 += f * g * g;
        }
      }
    }
    const ase1 = Math.sqrt(Math.max(0, sumG2 - (sumG * sumG) / N));

    let approxT = null;
    let approxSig = null;
    if (N > 2) {
      if (Math.abs(rhoVal) < 1 - 1e-15) {
        approxT = rhoVal * Math.sqrt((N - 2) / (1 - rhoVal * rhoVal));
        approxSig = studentTPValueTwoTailed(approxT, N - 2);
      } else {
        approxSig = 0;
      }
    }
    const ci = fisherZCI(rhoVal);
    spearman = { value: rhoVal, ase1, approxT, approxSig, ciLow: ci.low, ciHigh: ci.high };
  }

  // --- 7. Pearson's r (Interval by Interval — numeric variables only, exact SPSS ASE1) ---
  let pearson = { computable: false, value: null, ase1: null, approxT: null, approxSig: null, ciLow: null, ciHigh: null };
  if (isBothNumeric) {
    let mx = 0;
    let my = 0;
    for (let i = 0; i < R; i++) mx += rowTotals[i] * rowCats[i];
    for (let j = 0; j < C; j++) my += colTotals[j] * colCats[j];
    mx /= N;
    my /= N;

    let sx = 0;
    let sy = 0;
    let sxy = 0;
    for (let i = 0; i < R; i++) {
      const dx = rowCats[i] - mx;
      sx += rowTotals[i] * dx * dx;
    }
    for (let j = 0; j < C; j++) {
      const dy = colCats[j] - my;
      sy += colTotals[j] * dy * dy;
    }
    for (let i = 0; i < R; i++) {
      const dx = rowCats[i] - mx;
      for (let j = 0; j < C; j++) {
        if (obs[i][j] > 0) {
          sxy += obs[i][j] * dx * (colCats[j] - my);
        }
      }
    }

    if (sx > 0 && sy > 0) {
      const S = Math.sqrt(sx * sy);
      const rVal = Math.max(-1, Math.min(1, sxy / S));
      const syOverS = sy / S;
      const sxOverS = sx / S;

      let sumPhi2 = 0;
      for (let i = 0; i < R; i++) {
        const dx = rowCats[i] - mx;
        const dx2 = dx * dx;
        for (let j = 0; j < C; j++) {
          const f = obs[i][j];
          if (f > 0) {
            const dy = colCats[j] - my;
            const phi = dx * dy - (rVal / 2) * (dx2 * syOverS + dy * dy * sxOverS);
            sumPhi2 += f * phi * phi;
          }
        }
      }
      const ase1 = Math.sqrt(Math.max(0, sumPhi2)) / S;

      let approxT = null;
      let approxSig = null;
      if (N > 2) {
        if (Math.abs(rVal) < 1 - 1e-15) {
          approxT = rVal * Math.sqrt((N - 2) / (1 - rVal * rVal));
          approxSig = studentTPValueTwoTailed(approxT, N - 2);
        } else {
          approxSig = 0;
        }
      }
      const ci = fisherZCI(rVal);
      pearson = { computable: true, value: rVal, ase1, approxT, approxSig, ciLow: ci.low, ciHigh: ci.high };
    }
  }

  // --- 8. Jonckheere-Terpstra Test (Exact SPSS Nonparametric Formula) ---
  // J = C + 0.5 * Ty, Mean(J) = Dr / 4, Var(J) with full row & column tie corrections
  const jtObserved = concordant + 0.5 * tiedY;
  const jtMean = Dr / 4;
  let sumR1 = 0, sumR2 = 0, sumR3 = 0;
  for (let i = 0; i < R; i++) {
    const r = rowTotals[i];
    sumR1 += r * (r - 1) * (2 * r + 5);
    sumR2 += r * (r - 1) * (r - 2);
    sumR3 += r * (r - 1);
  }
  let sumC1 = 0, sumC2 = 0, sumC3 = 0;
  for (let j = 0; j < C; j++) {
    const c = colTotals[j];
    sumC1 += c * (c - 1) * (2 * c + 5);
    sumC2 += c * (c - 1) * (c - 2);
    sumC3 += c * (c - 1);
  }

  const u1 = N * (N - 1) * (2 * N + 5) - sumR1 - sumC1;
  const u2 = sumR2 * sumC2;
  const u3 = sumR3 * sumC3;
  const jtVar =
    u1 / 72 +
    (N > 2 ? u2 / (36 * N * (N - 1) * (N - 2)) : 0) +
    (N > 1 ? u3 / (8 * N * (N - 1)) : 0);
  const jtSD = jtVar > 0 ? Math.sqrt(jtVar) : null;
  const jtStd = jtSD && jtSD > 0 ? (jtObserved - jtMean) / jtSD : null;
  const jtSig = jtStd !== null ? 2 * (1 - normalCDF(Math.abs(jtStd))) : null;

  return {
    computable: true,
    R,
    C,
    N,
    ciLevel,
    pairs: {
      concordant,
      discordant,
      tiedX,
      tiedY,
      tiedXY: Txy,
      totalPairs,
      tiesTotal,
      tiesPct
    },
    spearman,
    pearson,
    tauB,
    tauC,
    tauA,
    gamma,
    somersD: {
      symmetric: somersSym,
      rowDep: somersRowDep,
      colDep: somersColDep
    },
    jonckheereTerpstra: {
      levels: R,
      observed: jtObserved,
      mean: jtMean,
      sd: jtSD,
      stdStat: jtStd,
      asympSig: jtSig
    }
  };
}

/* ==========================================================================
   2. NATIVE SVG BUBBLE DENSITY SCATTER-PLOT
   ========================================================================== */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function truncateLabel(str, maxLen = 14) {
  const s = String(str ?? "");
  return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
}

function buildBubblePlotSVG(ct) {
  const { R, C, obs, rowLabels, colLabels, rowVar, colVar } = ct;

  let maxFreq = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      if (obs[i][j] > maxFreq) maxFreq = obs[i][j];
    }
  }
  if (maxFreq <= 0) maxFreq = 1;

  const rotateX = R > 5 || rowLabels.some((l) => String(l).length > 10);
  const width = Math.max(540, Math.min(760, 170 + R * 64));
  const height = Math.max(310, Math.min(520, 120 + C * 46)) + (rotateX ? 20 : 0);

  const padL = 112;
  const padR = 32;
  const padT = 36;
  const padB = rotateX ? 74 : 52;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const stepX = plotW / Math.max(1, R);
  const stepY = plotH / Math.max(1, C);
  const maxRadius = Math.max(10, Math.min(26, Math.min(stepX, stepY) * 0.42));

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;

  // Title
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(rowVar)} × ${escapeXml(colVar)} — Frequency Bubble Plot</text>`;

  // Plot frame & axes
  svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>`;

  // Vertical gridlines & X labels (Row categories)
  for (let i = 0; i < R; i++) {
    const cx = padL + (i + 0.5) * stepX;
    svg += `<line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    const lbl = escapeXml(truncateLabel(rowLabels[i], 13));
    const ly = padT + plotH + 15;
    if (rotateX) {
      svg += `<text x="${cx.toFixed(1)}" y="${ly}" text-anchor="end" font-size="10.5" fill="#1e293b" transform="rotate(-30 ${cx.toFixed(1)},${ly})">${lbl}</text>`;
    } else {
      svg += `<text x="${cx.toFixed(1)}" y="${ly}" text-anchor="middle" font-size="10.5" fill="#1e293b">${lbl}</text>`;
    }
  }

  // Horizontal gridlines & Y labels (Column categories, ascending bottom-to-top)
  for (let j = 0; j < C; j++) {
    const cy = padT + plotH - (j + 0.5) * stepY;
    svg += `<line x1="${padL}" y1="${cy.toFixed(1)}" x2="${padL + plotW}" y2="${cy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    const lbl = escapeXml(truncateLabel(colLabels[j], 13));
    svg += `<text x="${padL - 10}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${lbl}</text>`;
  }

  // Bubbles
  for (let i = 0; i < R; i++) {
    const cx = padL + (i + 0.5) * stepX;
    for (let j = 0; j < C; j++) {
      const freq = obs[i][j];
      if (freq <= 0) continue;
      const cy = padT + plotH - (j + 0.5) * stepY;
      const ratio = freq / maxFreq;
      const radius = Math.max(4, Math.sqrt(ratio) * maxRadius);
      const opacity = (0.45 + 0.45 * ratio).toFixed(2);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radius.toFixed(1)}" fill="#2563eb" fill-opacity="${opacity}" stroke="#1e40af" stroke-width="1.2"/>`;
      if (radius >= 9.5) {
        svg += `<text x="${cx.toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#ffffff">${freq}</text>`;
      }
    }
  }

  // Axes bold lines
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  // Axis Titles
  svg += `<text x="${padL + plotW / 2}" y="${height - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(rowVar)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16,${padT + plotH / 2})">${escapeXml(colVar)}</text>`;

  svg += `</svg>`;
  return svg;
}

/* ==========================================================================
   3. APA TABLE BUILDERS
   ========================================================================== */

function fmtFixed(val, decimals = 1) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "";
  return val.toFixed(decimals);
}

function buildOrdinalCrosstabBlock(id, ct, opt) {
  const {
    rowVar, colVar, R, C, N,
    rowLabels, colLabels, obs, expected, rowTotals, colTotals,
    rowPct, colPct, totalPct, adjResid
  } = ct;

  const activeMetrics = [];
  if (opt.obsCount) activeMetrics.push({ key: "count", label: "Count" });
  if (opt.expCount) activeMetrics.push({ key: "expected", label: "Expected Count" });
  if (opt.rowPct) activeMetrics.push({ key: "rowPct", label: `% within ${rowVar}` });
  if (opt.colPct) activeMetrics.push({ key: "colPct", label: `% within ${colVar}` });
  if (opt.totalPct) activeMetrics.push({ key: "totalPct", label: "% of Total" });
  if (opt.adjResid) activeMetrics.push({ key: "adjResid", label: "Adjusted Residual" });

  if (activeMetrics.length === 0) {
    activeMetrics.push({ key: "count", label: "Count" });
  }

  const singleCountOnly = activeMetrics.length === 1 && activeMetrics[0].key === "count";
  const columns = [{ key: "rowCat", label: rowVar, align: "left", format: "text" }];
  if (!singleCountOnly) {
    columns.push({ key: "metric", label: "Metric", align: "left", format: "text" });
  }
  for (let j = 0; j < C; j++) {
    columns.push({
      key: `c_${j}`,
      label: `${colLabels[j]}`,
      align: "right",
      format: singleCountOnly ? "integer" : "text"
    });
  }
  columns.push({
    key: "total",
    label: "Total",
    align: "right",
    format: singleCountOnly ? "integer" : "text"
  });

  const rows = [];
  for (let i = 0; i < R; i++) {
    for (let m = 0; m < activeMetrics.length; m++) {
      const met = activeMetrics[m];
      const rowObj = { rowCat: m === 0 ? rowLabels[i] : "" };
      if (!singleCountOnly) rowObj.metric = met.label;

      for (let j = 0; j < C; j++) {
        if (singleCountOnly) {
          rowObj[`c_${j}`] = obs[i][j];
        } else {
          switch (met.key) {
            case "count": rowObj[`c_${j}`] = String(obs[i][j]); break;
            case "expected": rowObj[`c_${j}`] = expected[i][j].toFixed(1); break;
            case "rowPct": rowObj[`c_${j}`] = `${rowPct[i][j].toFixed(1)}%`; break;
            case "colPct": rowObj[`c_${j}`] = `${colPct[i][j].toFixed(1)}%`; break;
            case "totalPct": rowObj[`c_${j}`] = `${totalPct[i][j].toFixed(1)}%`; break;
            case "adjResid": rowObj[`c_${j}`] = fmtFixed(adjResid[i][j], 1); break;
          }
        }
      }

      if (singleCountOnly) {
        rowObj.total = rowTotals[i];
      } else {
        switch (met.key) {
          case "count": rowObj.total = String(rowTotals[i]); break;
          case "expected": rowObj.total = rowTotals[i].toFixed(1); break;
          case "rowPct": rowObj.total = rowTotals[i] > 0 ? "100.0%" : "0.0%"; break;
          case "colPct":
          case "totalPct": rowObj.total = N > 0 ? `${((rowTotals[i] / N) * 100).toFixed(1)}%` : "0.0%"; break;
          default: rowObj.total = "";
        }
      }
      rows.push(rowObj);
    }
  }

  // Grand Total rows
  const totalMetrics = activeMetrics.filter((m) => m.key !== "adjResid");
  for (let m = 0; m < totalMetrics.length; m++) {
    const met = totalMetrics[m];
    const rowObj = { rowCat: m === 0 ? "Total" : "" };
    if (!singleCountOnly) rowObj.metric = met.label;

    for (let j = 0; j < C; j++) {
      if (singleCountOnly) {
        rowObj[`c_${j}`] = colTotals[j];
      } else {
        switch (met.key) {
          case "count": rowObj[`c_${j}`] = String(colTotals[j]); break;
          case "expected": rowObj[`c_${j}`] = colTotals[j].toFixed(1); break;
          case "rowPct":
          case "totalPct": rowObj[`c_${j}`] = N > 0 ? `${((colTotals[j] / N) * 100).toFixed(1)}%` : "0.0%"; break;
          case "colPct": rowObj[`c_${j}`] = colTotals[j] > 0 ? "100.0%" : "0.0%"; break;
        }
      }
    }

    if (singleCountOnly) {
      rowObj.total = N;
    } else {
      switch (met.key) {
        case "count": rowObj.total = String(N); break;
        case "expected": rowObj.total = N.toFixed(1); break;
        default: rowObj.total = N > 0 ? "100.0%" : "0.0%";
      }
    }
    rows.push(rowObj);
  }

  return {
    id,
    type: "table",
    title: `Crosstabulation: ${rowVar} × ${colVar}`,
    columns,
    rows,
    footnotes: [`Columns represent ordered categories of ${colVar}.`]
  };
}

function buildSymmetricBlock(id, rowVar, colVar, res, opt) {
  const showCI = Boolean(opt.ci);
  const ciLbl = `${res.ciLevel}% CI`;

  const columns = [
    { key: "scale", label: "Type", align: "left", format: "text" },
    { key: "measure", label: "Measure", align: "left", format: "text" },
    { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
    { key: "ase", label: "Asymp. SE", align: "right", format: "number", decimals: 3 },
    { key: "approxT", label: "Approx. T", align: "right", format: "number", decimals: 3 },
    { key: "approxSig", label: "Approx. Sig.", align: "right", format: "pvalue", decimals: 3 }
  ];
  if (showCI) {
    columns.push(
      { key: "ciLow", label: `${ciLbl} Lower`, align: "right", format: "number", decimals: 3 },
      { key: "ciHigh", label: `${ciLbl} Upper`, align: "right", format: "number", decimals: 3 }
    );
  }

  const rows = [];
  let hasPearson = false;
  let hasSpearman = false;
  let hasRankConcord = false;

  if (opt.pearsonR) {
    hasPearson = true;
    rows.push({
      scale: "Interval by Interval",
      measure: "Pearson's R",
      value: res.pearson.computable ? res.pearson.value : null,
      ase: res.pearson.computable ? res.pearson.ase1 : null,
      approxT: res.pearson.computable ? res.pearson.approxT : null,
      approxSig: res.pearson.computable ? res.pearson.approxSig : null,
      ciLow: res.pearson.computable ? res.pearson.ciLow : null,
      ciHigh: res.pearson.computable ? res.pearson.ciHigh : null
    });
  }

  let ordGroupUsed = false;
  const pushOrdRow = (label, obj) => {
    rows.push({
      scale: ordGroupUsed ? "" : "Ordinal by Ordinal",
      measure: label,
      value: obj.value,
      ase: obj.ase1,
      approxT: obj.approxT,
      approxSig: obj.approxSig,
      ciLow: obj.ciLow,
      ciHigh: obj.ciHigh
    });
    ordGroupUsed = true;
  };

  if (opt.spearman) {
    hasSpearman = true;
    pushOrdRow("Spearman Correlation (ρ)", res.spearman);
  }
  if (opt.kendallTauB) {
    hasRankConcord = true;
    pushOrdRow("Kendall's tau-b", res.tauB);
  }
  if (opt.kendallTauC) {
    hasRankConcord = true;
    pushOrdRow("Kendall's tau-c", res.tauC);
  }
  if (opt.gamma) {
    hasRankConcord = true;
    pushOrdRow("Goodman and Kruskal's Gamma", res.gamma);
  }
  if (opt.kendallTauA) {
    hasRankConcord = true;
    pushOrdRow("Kendall's tau-a", res.tauA);
  }

  if (rows.length === 0) return null;

  rows.push({
    scale: "N of Valid Cases",
    measure: "",
    value: res.N,
    ase: null,
    approxT: null,
    approxSig: null,
    ciLow: null,
    ciHigh: null
  });

  const footnotes = [
    "Asymp. SE does not assume the null hypothesis."
  ];
  if (hasSpearman || hasPearson) {
    footnotes.push(
      `Pearson's R and Spearman Correlation Approx. Sig. use Student's t approximation (df = ${res.N - 2}).`
    );
  }
  if (hasRankConcord) {
    footnotes.push("Kendall's tau-b, tau-c, tau-a, and Gamma Approx. T and Approx. Sig. use the asymptotic standard error assuming the null hypothesis.");
  }
  if (opt.pearsonR && !res.pearson.computable) {
    footnotes.push("Pearson's R is computed only when both variables are numeric with non-zero variance.");
  }
  if (showCI) {
    footnotes.push(`${ciLbl} uses Fisher's z transformation for Pearson's R / Spearman Correlation and asymptotic Wald bounds for concordance measures.`);
  }

  return {
    id,
    type: "table",
    title: `Symmetric Measures (Ordinal): ${rowVar} × ${colVar}`,
    columns,
    rows,
    footnotes
  };
}

function buildSomersDBlock(id, rowVar, colVar, res, showCI) {
  const ciLbl = `${res.ciLevel}% CI`;
  const columns = [
    { key: "measure", label: "Ordinal by Ordinal", align: "left", format: "text" },
    { key: "dep", label: "Dependency", align: "left", format: "text" },
    { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
    { key: "ase", label: "Asymp. SE", align: "right", format: "number", decimals: 3 },
    { key: "approxT", label: "Approx. T", align: "right", format: "number", decimals: 3 },
    { key: "approxSig", label: "Approx. Sig.", align: "right", format: "pvalue", decimals: 3 }
  ];
  if (showCI) {
    columns.push(
      { key: "ciLow", label: `${ciLbl} Lower`, align: "right", format: "number", decimals: 3 },
      { key: "ciHigh", label: `${ciLbl} Upper`, align: "right", format: "number", decimals: 3 }
    );
  }

  const sd = res.somersD;
  return {
    id,
    type: "table",
    title: `Directional Measures (Somers' d): ${rowVar} × ${colVar}`,
    columns,
    rows: [
      {
        measure: "Somers' d",
        dep: "Symmetric",
        value: sd.symmetric.value,
        ase: sd.symmetric.ase1,
        approxT: sd.symmetric.approxT,
        approxSig: sd.symmetric.approxSig,
        ciLow: sd.symmetric.ciLow,
        ciHigh: sd.symmetric.ciHigh
      },
      {
        measure: "",
        dep: `${rowVar} Dependent`,
        value: sd.rowDep.value,
        ase: sd.rowDep.ase1,
        approxT: sd.rowDep.approxT,
        approxSig: sd.rowDep.approxSig,
        ciLow: sd.rowDep.ciLow,
        ciHigh: sd.rowDep.ciHigh
      },
      {
        measure: "",
        dep: `${colVar} Dependent`,
        value: sd.colDep.value,
        ase: sd.colDep.ase1,
        approxT: sd.colDep.approxT,
        approxSig: sd.colDep.approxSig,
        ciLow: sd.colDep.ciLow,
        ciHigh: sd.colDep.ciHigh
      }
    ],
    footnotes: [
      "Asymp. SE does not assume the null hypothesis; Approx. T uses the asymptotic standard error assuming the null hypothesis."
    ]
  };
}

function buildPairsSummaryBlock(id, rowVar, colVar, res) {
  const p = res.pairs;
  const pct = (x) => (p.totalPairs > 0 ? `${((x / p.totalPairs) * 100).toFixed(2)}%` : "0.00%");
  return {
    id,
    type: "table",
    title: `Pairwise Concordance & Ties Breakdown: ${rowVar} × ${colVar}`,
    columns: [
      { key: "type", label: "Pair Classification", align: "left", format: "text" },
      { key: "count", label: "Pairs", align: "right", format: "integer" },
      { key: "pct", label: "% of Total Pairs", align: "right", format: "text" }
    ],
    rows: [
      { type: "Concordant Pairs (C)", count: p.concordant, pct: pct(p.concordant) },
      { type: "Discordant Pairs (D)", count: p.discordant, pct: pct(p.discordant) },
      { type: `Tied on ${rowVar} Only (Tx)`, count: p.tiedX, pct: pct(p.tiedX) },
      { type: `Tied on ${colVar} Only (Ty)`, count: p.tiedY, pct: pct(p.tiedY) },
      { type: "Tied on Both (Txy)", count: p.tiedXY, pct: pct(p.tiedXY) },
      { type: "Total Ties (Tx + Ty + Txy)", count: p.tiesTotal, pct: pct(p.tiesTotal) },
      { type: "Total Pairs N(N − 1) / 2", count: p.totalPairs, pct: "100.00%" }
    ],
    footnotes: []
  };
}

function buildJonckheereBlock(id, rowVar, colVar, res) {
  const jt = res.jonckheereTerpstra;
  return {
    id,
    type: "table",
    title: `Jonckheere-Terpstra Test: ${colVar} across Ordered Levels of ${rowVar}`,
    columns: [
      { key: "stat", label: "Statistic", align: "left", format: "text" },
      { key: "val", label: "Value", align: "right", format: "number", decimals: 3 }
    ],
    rows: [
      { stat: `Number of Levels in ${rowVar}`, val: jt.levels },
      { stat: "N", val: res.N },
      { stat: "Observed J-T Statistic", val: jt.observed },
      { stat: "Mean J-T Statistic", val: jt.mean },
      { stat: "Std. Deviation of J-T Statistic", val: jt.sd },
      { stat: "Std. J-T Statistic", val: jt.stdStat },
      { stat: "Asymp. Sig. (2-tailed)", val: jt.asympSig }
    ],
    footnotes: [
      `Grouping Variable: ${rowVar}; Test Variable: ${colVar}. Variance includes exact row and column tie corrections.`
    ]
  };
}

function buildSummaryMatrixBlock(rowVars, colVars, pairResults, metricKey) {
  const metricLabel =
    metricKey === "tauB" ? "Kendall's tau-b" :
    metricKey === "gamma" ? "Goodman & Kruskal's Gamma" :
    metricKey === "somersSym" ? "Somers' d (Symmetric)" :
    "Spearman's ρ";

  const columns = [{ key: "rowVar", label: "Row Variable", align: "left", format: "text" }];
  for (let j = 0; j < colVars.length; j++) {
    columns.push({ key: `c_${j}`, label: colVars[j], align: "right", format: "text" });
  }

  const rows = [];
  for (let i = 0; i < rowVars.length; i++) {
    const rObj = { rowVar: rowVars[i] };
    for (let j = 0; j < colVars.length; j++) {
      const res = pairResults.get(`${rowVars[i]}|||${colVars[j]}`);
      if (!res || !res.computable) {
        rObj[`c_${j}`] = "—";
        continue;
      }
      const statObj =
        metricKey === "tauB" ? res.tauB :
        metricKey === "gamma" ? res.gamma :
        metricKey === "somersSym" ? res.somersD.symmetric :
        res.spearman;

      if (statObj.value === null || !Number.isFinite(statObj.value)) {
        rObj[`c_${j}`] = "—";
      } else {
        const p = statObj.approxSig;
        const stars = p !== null && p < 0.001 ? "***" : p !== null && p < 0.01 ? "**" : p !== null && p < 0.05 ? "*" : "";
        rObj[`c_${j}`] = `${statObj.value.toFixed(3)}${stars}`;
      }
    }
    rows.push(rObj);
  }

  return {
    id: "tbl_ordinal_summary_matrix",
    type: "table",
    title: `Ordinal Association Matrix (${metricLabel})`,
    columns,
    rows,
    footnotes: ["* p < .05, ** p < .01, *** p < .001 (2-tailed)."]
  };
}

/* ==========================================================================
   4. MODULE CONTRACT EXPORT (SAT v1.3)
   ========================================================================== */

export default {
  meta: {
    id: "spearman-kendall",
    name: "Spearman & Kendall's Tau",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "rows",
      label: "Row Variable(s) (X)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["ordinal", "scale", "nominal"]
    },
    {
      id: "columns",
      label: "Column Variable(s) (Y)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["ordinal", "scale", "nominal"]
    }
  ],

  options: [
    {
      group: "Ordinal Symmetric Measures",
      collapsed: false,
      items: [
        { id: "spearman", type: "checkbox", label: "Spearman's rho (ρ)", default: true },
        { id: "kendallTauB", type: "checkbox", label: "Kendall's tau-b", default: true },
        { id: "kendallTauC", type: "checkbox", label: "Kendall's tau-c (Stuart's)", default: false },
        { id: "gamma", type: "checkbox", label: "Goodman & Kruskal's Gamma (γ)", default: false },
        { id: "kendallTauA", type: "checkbox", label: "Kendall's tau-a", default: false },
        { id: "pearsonR", type: "checkbox", label: "Pearson's r (Interval-by-Interval)", default: false },
        { id: "ci", type: "checkbox", label: "Confidence intervals", default: false },
        { id: "ciLevel", type: "number", label: "Confidence interval (%)", default: 95, min: 50, max: 99.9, step: 1, dependsOn: "ci" }
      ]
    },
    {
      group: "Directional & Trend Tests",
      collapsed: false,
      items: [
        { id: "somersD", type: "checkbox", label: "Somers' d (Symmetric, Row Dep., Column Dep.)", default: false },
        { id: "jonckheereTerpstra", type: "checkbox", label: "Jonckheere-Terpstra trend test", default: false },
        { id: "pairSummary", type: "checkbox", label: "Concordant, Discordant & Ties breakdown", default: false }
      ]
    },
    {
      group: "Crosstabulation Cells",
      collapsed: true,
      items: [
        { id: "crosstab", type: "checkbox", label: "Display crosstabulation table", default: true },
        { id: "obsCount", type: "checkbox", label: "Observed counts", default: true, dependsOn: "crosstab" },
        { id: "expCount", type: "checkbox", label: "Expected counts", default: false, dependsOn: "crosstab" },
        { id: "rowPct", type: "checkbox", label: "Row percentages", default: false, dependsOn: "crosstab" },
        { id: "colPct", type: "checkbox", label: "Column percentages", default: false, dependsOn: "crosstab" },
        { id: "totalPct", type: "checkbox", label: "Total percentages", default: false, dependsOn: "crosstab" },
        { id: "adjResid", type: "checkbox", label: "Adjusted standardized residuals", default: false, dependsOn: "crosstab" }
      ]
    },
    {
      group: "Summary Matrix & Plots",
      collapsed: true,
      items: [
        { id: "caseSummary", type: "checkbox", label: "Case processing summary", default: true },
        { id: "summaryMatrix", type: "checkbox", label: "Summary correlation matrix (Rows × Columns)", default: false },
        {
          id: "matrixMetric",
          type: "select",
          label: "Summary matrix statistic",
          default: "spearman",
          dependsOn: "summaryMatrix",
          choices: [
            { value: "spearman", label: "Spearman's ρ" },
            { value: "tauB", label: "Kendall's tau-b" },
            { value: "gamma", label: "Goodman & Kruskal's Gamma" },
            { value: "somersSym", label: "Somers' d (Symmetric)" }
          ]
        },
        { id: "bubbleChart", type: "checkbox", label: "Bubble density scatter-plot (SVG)", default: false }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const rows = config.slots?.rows || [];
    const cols = config.slots?.columns || [];

    if (rows.length < 1) errors.push("Please assign at least one Row Variable (X).");
    if (cols.length < 1) errors.push("Please assign at least one Column Variable (Y).");

    const allVars = [...new Set([...rows, ...cols])];
    const metas = new Map();

    for (const vName of allVars) {
      const meta = dataContext.getVariableMeta(vName);
      if (!meta) {
        errors.push(`Variable "${vName}" was not found in the active dataset.`);
        continue;
      }
      metas.set(vName, meta);
      if (meta.validCount < 3) {
        errors.push(`Variable "${vName}" has fewer than 3 valid cases.`);
      }
      if (meta.dataType !== "number") {
        warnings.push(
          `Variable "${vName}" is String; ordinal ranking uses alphabetical order. Use numeric codes with Value Labels for custom ordering.`
        );
      }
      if (meta.uniqueCount > MAX_CROSSTAB_RENDER_CATS) {
        warnings.push(
          `Variable "${vName}" has ${meta.uniqueCount} unique values; crosstabulation table and bubble plot are omitted for >${MAX_CROSSTAB_RENDER_CATS} levels, while rank association statistics are still computed.`
        );
      }
    }

    for (const r of rows) {
      for (const c of cols) {
        const mr = metas.get(r);
        const mc = metas.get(c);
        if (mr && mc && mr.uniqueCount * mc.uniqueCount > MAX_MATRIX_CELLS) {
          errors.push(
            `Pair "${r} × ${c}" creates ${mr.uniqueCount}×${mc.uniqueCount} distinct cells, exceeding the ${MAX_MATRIX_CELLS.toLocaleString()}-cell limit for contingency-based ordinal tests.`
          );
        }
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const rowVars = config.slots?.rows || [];
    const colVars = config.slots?.columns || [];
    const opt = config.options || {};
    const ciLevel = Number(opt.ciLevel) || 95;
    const formatValueLabel = (vName, val) => dataContext.formatValueLabel(vName, val);

    const blocks = [];
    const totalDatasetRows = dataContext.meta?.rowCount || 0;
    const caseSummaryRows = [];
    const pairResults = new Map();

    let totalUsedOverall = 0;
    let totalExcludedOverall = 0;
    let pairCounter = 0;

    for (let rIdx = 0; rIdx < rowVars.length; rIdx++) {
      const rowVar = rowVars[rIdx];
      const rowMeta = dataContext.getVariableMeta(rowVar);

      for (let cIdx = 0; cIdx < colVars.length; cIdx++) {
        const colVar = colVars[cIdx];
        const colMeta = dataContext.getVariableMeta(colVar);
        pairCounter++;

        if (runtime?.reportProgress) {
          runtime.reportProgress(`Computing ordinal association: ${rowVar} × ${colVar}...`);
        }

        const mat = dataContext.getMatrix([rowVar, colVar], { missing: "listwise" });
        const nValid = mat.nUsed;
        const nMissing = mat.nExcluded;
        const nTotal = nValid + nMissing;

        if (pairCounter === 1) {
          totalUsedOverall = nValid;
          totalExcludedOverall = nMissing;
        }

        caseSummaryRows.push({
          pair: `${rowVar} × ${colVar}`,
          validN: nValid,
          validPct: nTotal > 0 ? `${((nValid / nTotal) * 100).toFixed(1)}%` : "0.0%",
          missingN: nMissing,
          missingPct: nTotal > 0 ? `${((nMissing / nTotal) * 100).toFixed(1)}%` : "0.0%",
          totalN: nTotal,
          totalPct: "100.0%"
        });

        if (nValid < 2) {
          blocks.push({
            id: `ord_p${pairCounter}_empty`,
            type: "notice",
            level: "error",
            message: `Insufficient valid cases (N = ${nValid}) for ${rowVar} × ${colVar}.`
          });
          continue;
        }

        const rowVals = mat.rows.map((row) => row[0]);
        const colVals = mat.rows.map((row) => row[1]);

        const ct = buildContingencyTable({
          rowValues: rowVals,
          colValues: colVals,
          rowVar,
          colVar,
          rowMeta,
          colMeta,
          formatValueLabel
        });

        const res = computeOrdinalSuite(ct, ciLevel);
        pairResults.set(`${rowVar}|||${colVar}`, res);

        const canRenderGrid = ct.R <= MAX_CROSSTAB_RENDER_CATS && ct.C <= MAX_CROSSTAB_RENDER_CATS;

        if (opt.crosstab) {
          if (canRenderGrid) {
            blocks.push(buildOrdinalCrosstabBlock(`ord_p${pairCounter}_ct`, ct, opt));
          } else {
            blocks.push({
              id: `ord_p${pairCounter}_ct_skip`,
              type: "notice",
              level: "info",
              message: `Crosstabulation table for ${rowVar} × ${colVar} (${ct.R}×${ct.C}) omitted because unique levels exceed ${MAX_CROSSTAB_RENDER_CATS}.`
            });
          }
        }

        if (!res.computable) {
          blocks.push({
            id: `ord_p${pairCounter}_uncomp`,
            type: "notice",
            level: "warning",
            message: `Ordinal Association (${rowVar} × ${colVar}): ${res.reason}`
          });
          continue;
        }

        const symBlock = buildSymmetricBlock(`ord_p${pairCounter}_sym`, rowVar, colVar, res, opt);
        if (symBlock) blocks.push(symBlock);

        if (opt.somersD) {
          blocks.push(buildSomersDBlock(`ord_p${pairCounter}_somers`, rowVar, colVar, res, Boolean(opt.ci)));
        }

        if (opt.jonckheereTerpstra) {
          blocks.push(buildJonckheereBlock(`ord_p${pairCounter}_jt`, rowVar, colVar, res));
        }

        if (opt.pairSummary) {
          blocks.push(buildPairsSummaryBlock(`ord_p${pairCounter}_pairs`, rowVar, colVar, res));
        }

        if (opt.bubbleChart) {
          if (canRenderGrid) {
            blocks.push({
              id: `ord_p${pairCounter}_bubble`,
              type: "chart",
              title: `Bubble Density Plot: ${rowVar} × ${colVar}`,
              renderType: "svg",
              svg: buildBubblePlotSVG(ct),
              footnotes: ["Circle area is proportional to cell frequency count."]
            });
          } else {
            blocks.push({
              id: `ord_p${pairCounter}_bubble_skip`,
              type: "notice",
              level: "info",
              message: `Bubble plot for ${rowVar} × ${colVar} omitted because unique levels exceed ${MAX_CROSSTAB_RENDER_CATS}.`
            });
          }
        }
      }
    }

    // Prepend Summary Matrix (if enabled) and Case Processing Summary
    if (opt.summaryMatrix && pairResults.size > 0) {
      blocks.unshift(
        buildSummaryMatrixBlock(rowVars, colVars, pairResults, opt.matrixMetric || "spearman")
      );
    }

    if (opt.caseSummary && caseSummaryRows.length > 0) {
      blocks.unshift({
        id: "tbl_ord_case_summary",
        type: "table",
        title: "Case Processing Summary",
        columns: [
          { key: "pair", label: "Variable Pair", align: "left", format: "text" },
          { key: "validN", label: "Valid N", align: "right", format: "integer" },
          { key: "validPct", label: "Valid %", align: "right", format: "text" },
          { key: "missingN", label: "Missing N", align: "right", format: "integer" },
          { key: "missingPct", label: "Missing %", align: "right", format: "text" },
          { key: "totalN", label: "Total N", align: "right", format: "integer" },
          { key: "totalPct", label: "Total %", align: "right", format: "text" }
        ],
        rows: caseSummaryRows,
        footnotes: [`Dataset total rows: ${totalDatasetRows}. Missing cases are excluded listwise per pair.`]
      });
    }

    return {
      title: "Spearman & Kendall's Tau",
      subtitle: "Ordinal Crosstabulation & Rank Association",
      meta: {
        nUsed: totalUsedOverall,
        nExcluded: totalExcludedOverall
      },
      blocks
    };
  }
};

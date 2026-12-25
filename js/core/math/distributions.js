/**
 * distributions.js — Shared Math Core (Fungsi Distribusi Probabilitas Eksak).
 * Menyediakan PDF, CDF, P-value, dan Kuantil untuk Normal (Z), Student-t, Chi-Square, dan F
 * menggunakan aproksimasi Lanczos LogGamma, Incomplete Gamma, dan Incomplete Beta (Lentz CF).
 */

const SQRT_2PI = Math.sqrt(2 * Math.PI);
const EPS = 1e-14;
const FPMIN = 1e-300;

/**
 * Aproksimasi Lanczos untuk ln(Gamma(z)) dengan akurasi ~15 digit.
 */
export function logGamma(z) {
  const coef = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];

  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zz = z - 1;
  let x = coef[0];
  for (let i = 1; i < coef.length; i++) {
    x += coef[i] / (zz + i);
  }
  const t = zz + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (zz + 0.5) * Math.log(t) - t + Math.log(x);
}

/**
 * Fungsi Gamma Tak Lengkap Terregularisasi bawah P(a, x).
 */
export function regularizedGammaP(a, x) {
  if (x <= 0) return 0;
  if (a <= 0) return NaN;

  const gln = logGamma(a);
  if (x < a + 1) {
    // Representasi deret
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 1; n <= 300; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * EPS) break;
    }
    return Math.min(1, Math.max(0, sum * Math.exp(-x + a * Math.log(x) - gln)));
  }

  // Representasi pecahan kontinu Lentz untuk Q(a, x), lalu P = 1 - Q
  let b = x + 1 - a;
  let c = 1 / FPMIN;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 300; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - gln) * h;
  return Math.min(1, Math.max(0, 1 - q));
}

/**
 * Pecahan kontinu untuk fungsi Beta Tak Lengkap Terregularisasi I_x(a, b).
 */
function betacf(a, b, x) {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= 300; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

export function regularizedIncompleteBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return Math.min(1, Math.max(0, (bt * betacf(a, b, x)) / a));
  }
  return Math.min(1, Math.max(0, 1 - (bt * betacf(b, a, 1 - x)) / b));
}

/* ================= DISTRIBUSI NORMAL (Z) ================= */

export function normalPDF(x, mean = 0, sd = 1) {
  const z = (x - mean) / sd;
  return Math.exp(-0.5 * z * z) / (sd * SQRT_2PI);
}

export function normalCDF(x, mean = 0, sd = 1) {
  const z = (x - mean) / sd;
  if (z === 0) return 0.5;
  const p = 0.5 * regularizedGammaP(0.5, 0.5 * z * z);
  return z > 0 ? 0.5 + p : 0.5 - p;
}

/**
 * Invers CDF Normal Standar (Aproksimasi rasional Acklam + 1 iterasi Halley).
 */
export function normalQuantile(p, mean = 0, sd = 1) {
  if (p <= 0 || p >= 1) return p === 0 ? -Infinity : p === 1 ? Infinity : NaN;

  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];

  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  let z;

  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= pHigh) {
    const q = p - 0.5;
    const r = q * q;
    z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }

  // 1 langkah perbaikan Halley untuk presisi mesin penuh
  const err = normalCDF(z) - p;
  const u = err / normalPDF(z);
  z -= u / (1 + 0.5 * z * u);

  return mean + sd * z;
}

/* ================= DISTRIBUSI STUDENT-t ================= */

export function studentTCDF(t, df) {
  if (df <= 0) return NaN;
  if (t === 0) return 0.5;
  const x = df / (df + t * t);
  const ib = regularizedIncompleteBeta(x, 0.5 * df, 0.5);
  return t > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

export function studentTPValueTwoTailed(t, df) {
  if (df <= 0 || !Number.isFinite(t)) return NaN;
  const x = df / (df + t * t);
  return regularizedIncompleteBeta(x, 0.5 * df, 0.5);
}

export function studentTQuantile(p, df) {
  if (p <= 0 || p >= 1 || df <= 0) return NaN;
  if (p === 0.5) return 0;
  const sign = p > 0.5 ? 1 : -1;
  const target = p > 0.5 ? p : 1 - p;

  let lo = 0;
  let hi = Math.max(10, Math.abs(normalQuantile(target)) * 2);
  while (studentTCDF(hi, df) < target) hi *= 2;

  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (studentTCDF(mid, df) < target) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return sign * 0.5 * (lo + hi);
}

/* ================= DISTRIBUSI CHI-SQUARE ================= */

export function chiSquareCDF(x, df) {
  if (df <= 0) return NaN;
  if (x <= 0) return 0;
  return regularizedGammaP(0.5 * df, 0.5 * x);
}

export function chiSquarePValue(x, df) {
  if (df <= 0 || !Number.isFinite(x)) return NaN;
  if (x <= 0) return 1;
  return Math.max(0, 1 - chiSquareCDF(x, df));
}

export function chiSquareQuantile(p, df) {
  if (p <= 0 || p >= 1 || df <= 0) return NaN;
  let lo = 0;
  let hi = Math.max(df + 10 * Math.sqrt(2 * df), 20);
  while (chiSquareCDF(hi, df) < p) hi *= 2;

  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (chiSquareCDF(mid, df) < p) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return 0.5 * (lo + hi);
}

/* ================= DISTRIBUSI F ================= */

export function fCDF(x, df1, df2) {
  if (df1 <= 0 || df2 <= 0) return NaN;
  if (x <= 0) return 0;
  const u = (df1 * x) / (df1 * x + df2);
  return regularizedIncompleteBeta(u, 0.5 * df1, 0.5 * df2);
}

export function fPValue(x, df1, df2) {
  if (df1 <= 0 || df2 <= 0 || !Number.isFinite(x)) return NaN;
  if (x <= 0) return 1;
  const u = df2 / (df1 * x + df2);
  return regularizedIncompleteBeta(u, 0.5 * df2, 0.5 * df1);
}

export function fQuantile(p, df1, df2) {
  if (p <= 0 || p >= 1 || df1 <= 0 || df2 <= 0) return NaN;
  let lo = 0;
  let hi = 10;
  while (fCDF(hi, df1, df2) < p) hi *= 2;

  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (fCDF(mid, df1, df2) < p) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return 0.5 * (lo + hi);
}

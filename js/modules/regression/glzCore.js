/**
 * js/modules/regression/glzCore.js
 * Shared Generalized Linear Models (GLMz) Core Engine for SAT
 *
 * Parity targets:
 *  - IBM SPSS GENLIN (7 distributions, 13 link functions, Hybrid/Fisher/Newton,
 *    7 contrasts, Scale/Offset/Trials, Type I/III Wald/LR, Profile CI, EM Means)
 *  - STATA glm / nbreg / margins (Exposure, OIM/EIM, HC0-HC3, CR1 Cluster, t/F, AME/MEM)
 *  - R glm / MASS::glm.nb / car::vif / statmod (Tweedie Dunn-Smyth, Weighted GVIF, Quasi)
 *  - SAS PROC GENMOD (Type I/III Score Tests, Profile Likelihood CI)
 */

import {
  transpose,
  matMul,
  matVecMul,
  solveLinear,
  invertMatrix
} from "../../core/math/linalg.js";
import {
  logGamma,
  normalPDF,
  normalCDF,
  normalQuantile,
  studentTCDF,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  chiSquareQuantile,
  fPValue
} from "../../core/math/distributions.js";

const EPS = 1e-12;
const PI = Math.PI;
const TWO_PI = 2 * Math.PI;

/* ============================================================================
 * 1. SPECIAL MATH HELPERS (DIGAMMA, TRIGAMMA, TWEEDIE SERIES, LOG-SUM-EXP)
 * ========================================================================== */

/**
 * Digamma function psi(x) = d/dx ln(Gamma(x)) for x > 0
 * Recurrence shift + asymptotic Bernoulli expansion (accuracy ~1e-14).
 */
export function digamma(x) {
  if (!Number.isFinite(x) || x <= 0) return NaN;
  let r = 0;
  let z = x;
  while (z < 8) {
    r -= 1 / z;
    z += 1;
  }
  const inv = 1 / z;
  const inv2 = inv * inv;
  r += Math.log(z) - 0.5 * inv - inv2 * (
    1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252 - inv2 * (1 / 240 - inv2 / 132)))
  );
  return r;
}

/**
 * Trigamma function psi'(x) = d^2/dx^2 ln(Gamma(x)) for x > 0
 */
export function trigamma(x) {
  if (!Number.isFinite(x) || x <= 0) return NaN;
  let r = 0;
  let z = x;
  while (z < 8) {
    r += 1 / (z * z);
    z += 1;
  }
  const inv = 1 / z;
  const inv2 = inv * inv;
  r += inv + 0.5 * inv2 + inv2 * inv * (
    1 / 6 - inv2 * (1 / 30 - inv2 * (1 / 42 - inv2 * (1 / 30 - inv2 * (5 / 66))))
  );
  return r;
}

/**
 * Exact Tweedie log-density for 1 < p < 2 using Dunn & Smyth (2005) series.
 * Returns log f(y; mu, phi, p).
 */
export function tweedieLogDensity(y, mu, phi, p) {
  const safeMu = Math.max(mu, 1e-12);
  const safePhi = Math.max(phi, 1e-12);
  const oneMinusP = 1 - p;
  const twoMinusP = 2 - p;
  const pMinusOne = p - 1;

  if (y <= 0) {
    return -Math.pow(safeMu, twoMinusP) / (safePhi * twoMinusP);
  }

  const a = twoMinusP / pMinusOne; // -alpha > 0
  const onePlusA = 1 / pMinusOne;  // 1 - alpha > 0
  const thetaTerm = (y * Math.pow(safeMu, oneMinusP)) / oneMinusP - Math.pow(safeMu, twoMinusP) / twoMinusP;
  const logZ = a * Math.log(y) - onePlusA * Math.log(safePhi) - a * Math.log(pMinusOne) - Math.log(twoMinusP);

  const termLogW = (j) => j * logZ - logGamma(j + 1) - logGamma(j * a);

  // Peak index estimate from Dunn & Smyth (2005)
  let jMax = Math.max(1, Math.round(Math.pow(y, twoMinusP) / (safePhi * twoMinusP)));
  if (!Number.isFinite(jMax) || jMax > 1e7) jMax = 1;

  // Local ascent to ensure true peak
  let maxLogW = termLogW(jMax);
  while (jMax > 1) {
    const lwPrev = termLogW(jMax - 1);
    if (lwPrev > maxLogW) {
      maxLogW = lwPrev;
      jMax -= 1;
    } else {
      break;
    }
  }
  let guard = 0;
  while (guard < 500) {
    const lwNext = termLogW(jMax + 1);
    if (lwNext > maxLogW) {
      maxLogW = lwNext;
      jMax += 1;
      guard += 1;
    } else {
      break;
    }
  }

  let sumExp = 1.0; // j = jMax contributes exp(0) = 1
  const cutoff = -37; // exp(-37) < 1e-16
  const maxSteps = 4000;

  for (let step = 1; step <= maxSteps && jMax - step >= 1; step++) {
    const diff = termLogW(jMax - step) - maxLogW;
    if (diff < cutoff) break;
    sumExp += Math.exp(diff);
  }
  for (let step = 1; step <= maxSteps; step++) {
    const diff = termLogW(jMax + step) - maxLogW;
    if (diff < cutoff) break;
    sumExp += Math.exp(diff);
  }

  const logW = maxLogW + Math.log(sumExp);
  return thetaTerm / safePhi - Math.log(y) + logW;
}

/**
 * Safe determinant for small symmetric positive-definite matrices (for GVIF).
 */
function symmetricDeterminant(M) {
  const n = M.length;
  if (n === 0) return 1;
  if (n === 1) return M[0][0];
  const A = M.map((r) => r.slice());
  let det = 1;
  for (let i = 0; i < n; i++) {
    let pivotRow = i;
    let maxAbs = Math.abs(A[i][i]);
    for (let r = i + 1; r < n; r++) {
      const av = Math.abs(A[r][i]);
      if (av > maxAbs) {
        maxAbs = av;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-14) return 0;
    if (pivotRow !== i) {
      const tmp = A[i];
      A[i] = A[pivotRow];
      A[pivotRow] = tmp;
      det = -det;
    }
    const piv = A[i][i];
    det *= piv;
    for (let r = i + 1; r < n; r++) {
      const fac = A[r][i] / piv;
      for (let c = i + 1; c < n; c++) {
        A[r][c] -= fac * A[i][c];
      }
    }
  }
  return det;
}

/**
 * Robust matrix inversion with SVD-like diagonal Tikhonov fallback if near-singular.
 */
function safeInvert(M) {
  const n = M.length;
  if (n === 0) return [];
  const inv = invertMatrix(M);
  if (inv && inv.every((row) => row.every((v) => Number.isFinite(v)))) {
    return inv;
  }
  // Small ridge fallback
  const reg = M.map((row, i) => row.map((v, j) => (i === j ? v + 1e-10 : v)));
  const invReg = invertMatrix(reg);
  if (invReg && invReg.every((row) => row.every((v) => Number.isFinite(v)))) {
    return invReg;
  }
  return Array.from({ length: n }, () => new Array(n).fill(NaN));
}

/* ============================================================================
 * 2. DISTRIBUTIONS, LINKS, AND SPSS GENLIN PRESETS
 * ========================================================================== */

export const GLZ_MODEL_PRESETS = {
  linear: {
    id: "linear",
    label: "Linear (Normal, Identity)",
    distribution: "normal",
    link: "identity",
    scaleMethod: "mle"
  },
  gamma_log: {
    id: "gamma_log",
    label: "Gamma with Log Link",
    distribution: "gamma",
    link: "log",
    scaleMethod: "mle"
  },
  tweedie_log: {
    id: "tweedie_log",
    label: "Tweedie with Log Link",
    distribution: "tweedie",
    link: "log",
    scaleMethod: "mle"
  },
  poisson_loglinear: {
    id: "poisson_loglinear",
    label: "Poisson Loglinear",
    distribution: "poisson",
    link: "log",
    scaleMethod: "fixed"
  },
  negbin_log: {
    id: "negbin_log",
    label: "Negative Binomial with Log Link",
    distribution: "negbin",
    link: "log",
    scaleMethod: "fixed"
  },
  binary_logistic: {
    id: "binary_logistic",
    label: "Binary Logistic (Binomial, Logit)",
    distribution: "binomial",
    link: "logit",
    scaleMethod: "fixed"
  },
  binary_probit: {
    id: "binary_probit",
    label: "Binary Probit (Binomial, Probit)",
    distribution: "binomial",
    link: "probit",
    scaleMethod: "fixed"
  },
  interval_cloglog: {
    id: "interval_cloglog",
    label: "Interval Censored Survival (Binomial, Cloglog)",
    distribution: "binomial",
    link: "cloglog",
    scaleMethod: "fixed"
  },
  custom: {
    id: "custom",
    label: "Custom",
    distribution: null,
    link: null,
    scaleMethod: null
  }
};

export const GLZ_DISTRIBUTIONS = {
  normal: {
    id: "normal",
    label: "Normal",
    canonicalLink: "identity",
    defaultScaleMethod: "mle",
    hasFreeScale: true,
    domain: "real",
    variance: (mu) => 1.0,
    dVariance: (mu) => 0.0,
    unitDeviance: (y, mu) => {
      const d = y - mu;
      return d * d;
    },
    allowedLinks: ["identity", "log", "inverse", "power"]
  },
  poisson: {
    id: "poisson",
    label: "Poisson",
    canonicalLink: "log",
    defaultScaleMethod: "fixed",
    hasFreeScale: false,
    domain: "nonnegative",
    variance: (mu) => Math.max(mu, 1e-12),
    dVariance: (mu) => 1.0,
    unitDeviance: (y, mu) => {
      const m = Math.max(mu, 1e-12);
      if (y <= 0) return 2 * m;
      return 2 * (y * Math.log(y / m) - (y - m));
    },
    allowedLinks: ["log", "identity", "power"]
  },
  negbin: {
    id: "negbin",
    label: "Negative Binomial",
    canonicalLink: "nbcanonical",
    defaultScaleMethod: "fixed",
    hasFreeScale: false,
    domain: "nonnegative",
    variance: (mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const a = Math.max(aux.nbAlpha ?? 1.0, 0);
      return m + a * m * m;
    },
    dVariance: (mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const a = Math.max(aux.nbAlpha ?? 1.0, 0);
      return 1 + 2 * a * m;
    },
    unitDeviance: (y, mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const a = Math.max(aux.nbAlpha ?? 1.0, 0);
      if (a <= 1e-10) {
        return y <= 0 ? 2 * m : 2 * (y * Math.log(y / m) - (y - m));
      }
      const invA = 1 / a;
      if (y <= 0) return 2 * invA * Math.log(1 + a * m);
      return 2 * (y * Math.log(y / m) - (y + invA) * Math.log((y + invA) / (m + invA)));
    },
    allowedLinks: ["log", "nbcanonical", "identity", "power"]
  },
  binomial: {
    id: "binomial",
    label: "Binomial",
    canonicalLink: "logit",
    defaultScaleMethod: "fixed",
    hasFreeScale: false,
    domain: "unit",
    variance: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return m * (1 - m);
    },
    dVariance: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return 1 - 2 * m;
    },
    unitDeviance: (y, mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      let d = 0;
      if (y > 0) d += y * Math.log(y / m);
      if (y < 1) d += (1 - y) * Math.log((1 - y) / (1 - m));
      return 2 * d;
    },
    allowedLinks: ["logit", "probit", "cloglog", "nloglog", "cauchit", "log", "logc", "identity", "oddspower", "power"]
  },
  gamma: {
    id: "gamma",
    label: "Gamma",
    canonicalLink: "inverse",
    defaultScaleMethod: "mle",
    hasFreeScale: true,
    domain: "positive",
    variance: (mu) => {
      const m = Math.max(mu, 1e-12);
      return m * m;
    },
    dVariance: (mu) => 2 * Math.max(mu, 1e-12),
    unitDeviance: (y, mu) => {
      const m = Math.max(mu, 1e-12);
      const ys = Math.max(y, 1e-12);
      return 2 * (-Math.log(ys / m) + (ys - m) / m);
    },
    allowedLinks: ["log", "inverse", "identity", "power"]
  },
  invgauss: {
    id: "invgauss",
    label: "Inverse Gaussian",
    canonicalLink: "invsquare",
    defaultScaleMethod: "mle",
    hasFreeScale: true,
    domain: "positive",
    variance: (mu) => {
      const m = Math.max(mu, 1e-12);
      return m * m * m;
    },
    dVariance: (mu) => {
      const m = Math.max(mu, 1e-12);
      return 3 * m * m;
    },
    unitDeviance: (y, mu) => {
      const m = Math.max(mu, 1e-12);
      const ys = Math.max(y, 1e-12);
      const diff = ys - m;
      return (diff * diff) / (m * m * ys);
    },
    allowedLinks: ["invsquare", "log", "inverse", "identity", "power"]
  },
  tweedie: {
    id: "tweedie",
    label: "Tweedie",
    canonicalLink: "log",
    defaultScaleMethod: "mle",
    hasFreeScale: true,
    domain: "nonnegative",
    variance: (mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const p = aux.tweediePower ?? 1.5;
      return Math.pow(m, p);
    },
    dVariance: (mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const p = aux.tweediePower ?? 1.5;
      return p * Math.pow(m, p - 1);
    },
    unitDeviance: (y, mu, aux) => {
      const m = Math.max(mu, 1e-12);
      const p = aux.tweediePower ?? 1.5;
      const t1 = y > 0 ? Math.pow(y, 2 - p) / ((1 - p) * (2 - p)) : 0;
      const t2 = (y * Math.pow(m, 1 - p)) / (1 - p);
      const t3 = Math.pow(m, 2 - p) / (2 - p);
      return Math.max(0, 2 * (t1 - t2 + t3));
    },
    allowedLinks: ["log", "identity", "power"]
  }
};

export const GLZ_LINKS = {
  identity: {
    id: "identity",
    label: "Identity",
    g: (mu) => mu,
    inv: (eta) => ({ mu: eta, invalid: !Number.isFinite(eta) }),
    dmu: () => 1.0,
    d2mu: () => 0.0
  },
  log: {
    id: "log",
    label: "Log",
    g: (mu) => Math.log(Math.max(mu, 1e-12)),
    inv: (eta) => {
      const clamped = Math.max(-50, Math.min(50, eta));
      return { mu: Math.exp(clamped), invalid: !Number.isFinite(eta) || eta > 50 || eta < -50 };
    },
    dmu: (eta, mu) => mu,
    d2mu: (eta, mu) => mu
  },
  logit: {
    id: "logit",
    label: "Logit",
    g: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return Math.log(m / (1 - m));
    },
    inv: (eta) => {
      const clamped = Math.max(-35, Math.min(35, eta));
      const mu = clamped >= 0
        ? 1 / (1 + Math.exp(-clamped))
        : Math.exp(clamped) / (1 + Math.exp(clamped));
      return { mu: Math.min(Math.max(mu, 1e-12), 1 - 1e-12), invalid: !Number.isFinite(eta) };
    },
    dmu: (eta, mu) => Math.max(mu * (1 - mu), 1e-15),
    d2mu: (eta, mu) => mu * (1 - mu) * (1 - 2 * mu)
  },
  probit: {
    id: "probit",
    label: "Probit",
    g: (mu) => normalQuantile(Math.min(Math.max(mu, 1e-12), 1 - 1e-12)),
    inv: (eta) => {
      const clamped = Math.max(-8.2, Math.min(8.2, eta));
      const mu = Math.min(Math.max(normalCDF(clamped), 1e-12), 1 - 1e-12);
      return { mu, invalid: !Number.isFinite(eta) };
    },
    dmu: (eta) => {
      const clamped = Math.max(-8.2, Math.min(8.2, eta));
      return Math.max(normalPDF(clamped), 1e-15);
    },
    d2mu: (eta) => {
      const clamped = Math.max(-8.2, Math.min(8.2, eta));
      return -clamped * normalPDF(clamped);
    }
  },
  cloglog: {
    id: "cloglog",
    label: "Complementary Log-Log",
    g: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return Math.log(-Math.log(1 - m));
    },
    inv: (eta) => {
      const clamped = Math.max(-30, Math.min(3.5, eta));
      const mu = Math.min(Math.max(1 - Math.exp(-Math.exp(clamped)), 1e-12), 1 - 1e-12);
      return { mu, invalid: !Number.isFinite(eta) };
    },
    dmu: (eta, mu) => {
      const clamped = Math.max(-30, Math.min(3.5, eta));
      const e = Math.exp(clamped);
      return Math.max((1 - mu) * e, 1e-15);
    },
    d2mu: (eta, mu) => {
      const clamped = Math.max(-30, Math.min(3.5, eta));
      const e = Math.exp(clamped);
      return (1 - mu) * e * (1 - e);
    }
  },
  nloglog: {
    id: "nloglog",
    label: "Negative Log-Log",
    g: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return -Math.log(-Math.log(m));
    },
    inv: (eta) => {
      const clamped = Math.max(-3.5, Math.min(30, eta));
      const mu = Math.min(Math.max(Math.exp(-Math.exp(-clamped)), 1e-12), 1 - 1e-12);
      return { mu, invalid: !Number.isFinite(eta) };
    },
    dmu: (eta, mu) => {
      const clamped = Math.max(-3.5, Math.min(30, eta));
      const em = Math.exp(-clamped);
      return Math.max(mu * em, 1e-15);
    },
    d2mu: (eta, mu) => {
      const clamped = Math.max(-3.5, Math.min(30, eta));
      const em = Math.exp(-clamped);
      return mu * em * (em - 1);
    }
  },
  cauchit: {
    id: "cauchit",
    label: "Cauchit",
    g: (mu) => {
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      return Math.tan(PI * (m - 0.5));
    },
    inv: (eta) => {
      const mu = Math.min(Math.max(0.5 + Math.atan(eta) / PI, 1e-12), 1 - 1e-12);
      return { mu, invalid: !Number.isFinite(eta) };
    },
    dmu: (eta) => Math.max(1 / (PI * (1 + eta * eta)), 1e-15),
    d2mu: (eta) => (-2 * eta) / (PI * (1 + eta * eta) * (1 + eta * eta))
  },
  logc: {
    id: "logc",
    label: "Log Complement",
    g: (mu) => Math.log(Math.max(1 - mu, 1e-12)),
    inv: (eta) => {
      if (!Number.isFinite(eta) || eta >= -1e-12) {
        return { mu: 1e-12, invalid: true };
      }
      const mu = Math.min(Math.max(1 - Math.exp(Math.max(-50, eta)), 1e-12), 1 - 1e-12);
      return { mu, invalid: false };
    },
    dmu: (eta, mu) => -(1 - mu),
    d2mu: (eta, mu) => -(1 - mu)
  },
  inverse: {
    id: "inverse",
    label: "Inverse (1/mu)",
    g: (mu) => 1 / Math.max(mu, 1e-12),
    inv: (eta) => {
      if (!Number.isFinite(eta) || eta <= 1e-12) {
        return { mu: 1e-10, invalid: true };
      }
      return { mu: 1 / eta, invalid: false };
    },
    dmu: (eta, mu) => -(mu * mu),
    d2mu: (eta, mu) => 2 * mu * mu * mu
  },
  invsquare: {
    id: "invsquare",
    label: "Inverse Squared (1/mu^2)",
    g: (mu) => {
      const m = Math.max(mu, 1e-12);
      return 1 / (m * m);
    },
    inv: (eta) => {
      if (!Number.isFinite(eta) || eta <= 1e-12) {
        return { mu: 1e-10, invalid: true };
      }
      return { mu: 1 / Math.sqrt(eta), invalid: false };
    },
    dmu: (eta, mu) => -0.5 * mu * mu * mu,
    d2mu: (eta, mu) => 0.75 * Math.pow(mu, 5)
  },
  power: {
    id: "power",
    label: "Power",
    g: (mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      const m = Math.max(mu, 1e-12);
      if (Math.abs(q) < 1e-10) return Math.log(m);
      return Math.pow(m, q);
    },
    inv: (eta, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) {
        const clamped = Math.max(-50, Math.min(50, eta));
        return { mu: Math.exp(clamped), invalid: !Number.isFinite(eta) };
      }
      if (!Number.isFinite(eta) || eta <= 1e-12) {
        return { mu: 1e-10, invalid: true };
      }
      const mu = Math.pow(eta, 1 / q);
      return { mu, invalid: !Number.isFinite(mu) || mu <= 0 };
    },
    dmu: (eta, mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) return mu;
      const safeEta = Math.max(eta, 1e-12);
      return mu / (q * safeEta);
    },
    d2mu: (eta, mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) return mu;
      const safeEta = Math.max(eta, 1e-12);
      return ((1 - q) / (q * q)) * (mu / (safeEta * safeEta));
    }
  },
  oddspower: {
    id: "oddspower",
    label: "Odds Power",
    g: (mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      const m = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
      const odds = m / (1 - m);
      if (Math.abs(q) < 1e-10) return Math.log(odds);
      return (Math.pow(odds, q) - 1) / q;
    },
    inv: (eta, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) {
        return GLZ_LINKS.logit.inv(eta);
      }
      const u = 1 + q * eta;
      if (!Number.isFinite(u) || u <= 1e-12) {
        return { mu: 1e-12, invalid: true };
      }
      const odds = Math.pow(u, 1 / q);
      if (!Number.isFinite(odds)) {
        return { mu: 1 - 1e-12, invalid: false };
      }
      const mu = Math.min(Math.max(odds / (1 + odds), 1e-12), 1 - 1e-12);
      return { mu, invalid: false };
    },
    dmu: (eta, mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) return Math.max(mu * (1 - mu), 1e-15);
      const u = Math.max(1 + q * eta, 1e-12);
      return Math.max((mu * (1 - mu)) / u, 1e-15);
    },
    d2mu: (eta, mu, aux) => {
      const q = aux.linkPower ?? 1.0;
      if (Math.abs(q) < 1e-10) return mu * (1 - mu) * (1 - 2 * mu);
      const u = Math.max(1 + q * eta, 1e-12);
      const d1 = (mu * (1 - mu)) / u;
      return (d1 * (1 - 2 * mu - q)) / u;
    }
  },
  nbcanonical: {
    id: "nbcanonical",
    label: "Negative Binomial (Canonical)",
    g: (mu, aux) => {
      const a = Math.max(aux.nbAlpha ?? 1.0, 1e-6);
      const m = Math.max(mu, 1e-12);
      return Math.log((a * m) / (1 + a * m));
    },
    inv: (eta, aux) => {
      const a = Math.max(aux.nbAlpha ?? 1.0, 1e-6);
      if (!Number.isFinite(eta) || eta >= -1e-12) {
        return { mu: 1e6, invalid: true };
      }
      const e = Math.exp(Math.max(-50, eta));
      const mu = e / (a * Math.max(1 - e, 1e-12));
      return { mu: Math.max(mu, 1e-12), invalid: !Number.isFinite(mu) };
    },
    dmu: (eta, mu, aux) => {
      const a = Math.max(aux.nbAlpha ?? 1.0, 1e-6);
      return mu * (1 + a * mu);
    },
    d2mu: (eta, mu, aux) => {
      const a = Math.max(aux.nbAlpha ?? 1.0, 1e-6);
      return mu * (1 + a * mu) * (1 + 2 * a * mu);
    }
  }
};

/* ============================================================================
 * 3. CONTRAST SCHEMES (7 IBM SPSS SCHEMES) & DESIGN MATRIX BUILDER
 * ========================================================================== */

export const GLZ_CONTRAST_SCHEMES = [
  { value: "indicator", label: "Indicator (Dummy)" },
  { value: "simple", label: "Simple" },
  { value: "deviation", label: "Deviation (Effect)" },
  { value: "difference", label: "Difference (Reverse Helmert)" },
  { value: "helmert", label: "Helmert" },
  { value: "repeated", label: "Repeated" },
  { value: "polynomial", label: "Polynomial (Orthogonal)" }
];

/**
 * Builds k x (k-1) coding matrix C and contrast labels for a factor with k levels.
 * Row l corresponds to level index l (0..k-1).
 */
export function buildFactorContrastMatrix(levels, scheme = "indicator", reference = "last") {
  const k = levels.length;
  if (k <= 1) return { C: [[0]], labels: [] };
  const refIdx = reference === "first" ? 0 : k - 1;
  const nonRef = [];
  for (let i = 0; i < k; i++) {
    if (i !== refIdx) nonRef.push(i);
  }
  const C = Array.from({ length: k }, () => new Array(k - 1).fill(0));
  const labels = [];

  if (scheme === "indicator") {
    nonRef.forEach((lvlIdx, col) => {
      C[lvlIdx][col] = 1;
      labels.push(`${levels[lvlIdx]} vs. ${levels[refIdx]}`);
    });
    return { C, labels };
  }

  if (scheme === "simple") {
    nonRef.forEach((lvlIdx, col) => {
      for (let r = 0; r < k; r++) {
        C[r][col] = r === lvlIdx ? 1 - 1 / k : -1 / k;
      }
      labels.push(`${levels[lvlIdx]} vs. ${levels[refIdx]}`);
    });
    return { C, labels };
  }

  if (scheme === "deviation") {
    nonRef.forEach((lvlIdx, col) => {
      C[lvlIdx][col] = 1;
      C[refIdx][col] = -1;
      labels.push(`${levels[lvlIdx]} vs. Mean`);
    });
    return { C, labels };
  }

  if (scheme === "difference") {
    // Compare level j+1 (1..k-1) to mean of previous levels (0..j)
    // Coding matrix is inverse of L' where L is contrast matrix
    const L = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let j = 0; j < k; j++) L[0][j] = 1 / k;
    for (let col = 1; col < k; col++) {
      for (let j = 0; j < col; j++) L[col][j] = -1 / col;
      L[col][col] = 1;
      labels.push(`${levels[col]} vs. Prev`);
    }
    const Linv = safeInvert(L);
    for (let r = 0; r < k; r++) {
      for (let col = 0; col < k - 1; col++) C[r][col] = Linv[r][col + 1];
    }
    return { C, labels };
  }

  if (scheme === "helmert") {
    // Compare level j (0..k-2) to mean of subsequent levels (j+1..k-1)
    const L = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let j = 0; j < k; j++) L[0][j] = 1 / k;
    for (let col = 0; col < k - 1; col++) {
      L[col + 1][col] = 1;
      const rem = k - col - 1;
      for (let j = col + 1; j < k; j++) L[col + 1][j] = -1 / rem;
      labels.push(`${levels[col]} vs. Later`);
    }
    const Linv = safeInvert(L);
    for (let r = 0; r < k; r++) {
      for (let col = 0; col < k - 1; col++) C[r][col] = Linv[r][col + 1];
    }
    return { C, labels };
  }

  if (scheme === "repeated") {
    // Compare level j to level j+1
    const L = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let j = 0; j < k; j++) L[0][j] = 1 / k;
    for (let col = 0; col < k - 1; col++) {
      L[col + 1][col] = 1;
      L[col + 1][col + 1] = -1;
      labels.push(`${levels[col]} vs. ${levels[col + 1]}`);
    }
    const Linv = safeInvert(L);
    for (let r = 0; r < k; r++) {
      for (let col = 0; col < k - 1; col++) C[r][col] = Linv[r][col + 1];
    }
    return { C, labels };
  }

  // Polynomial (Orthogonal via Gram-Schmidt on 0..k-1)
  const degNames = ["Linear", "Quadratic", "Cubic", "4th", "5th"];
  const basis = [new Array(k).fill(1 / Math.sqrt(k))];
  for (let d = 1; d < k; d++) {
    const v = Array.from({ length: k }, (_, i) => Math.pow(i, d));
    for (let b = 0; b < basis.length; b++) {
      let dotProd = 0;
      for (let i = 0; i < k; i++) dotProd += v[i] * basis[b][i];
      for (let i = 0; i < k; i++) v[i] -= dotProd * basis[b][i];
    }
    let norm = 0;
    for (let i = 0; i < k; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < k; i++) v[i] /= norm;
    basis.push(v);
    for (let r = 0; r < k; r++) C[r][d - 1] = v[r];
    labels.push(degNames[d - 1] || `Order ${d}`);
  }
  return { C, labels };
}

/**
 * Sort factor levels according to SPSS category order: ascending | descending | data.
 */
function orderFactorLevels(rawValues, order = "ascending") {
  const seen = [];
  const seenSet = new Set();
  for (let i = 0; i < rawValues.length; i++) {
    const key = String(rawValues[i]);
    if (!seenSet.has(key)) {
      seenSet.add(key);
      seen.push(rawValues[i]);
    }
  }
  if (order === "data") return seen;

  const allNum = seen.every((v) => typeof v === "number" && Number.isFinite(v));
  const sorted = seen.slice().sort((a, b) => {
    if (allNum) return a - b;
    return String(a).localeCompare(String(b), undefined, { numeric: true });
  });
  return order === "descending" ? sorted.reverse() : sorted;
}

/**
 * Canonical key for a model term (sorted variable names joined by "*").
 */
export function termKey(vars) {
  return vars.slice().sort().join("*");
}

/**
 * Generate default Main Effects or Factorial terms.
 */
export function buildModelTerms(factors, covariates, mode = "main") {
  const all = [...factors, ...covariates];
  const terms = [];
  for (let i = 0; i < all.length; i++) {
    terms.push({ vars: [all[i]], key: all[i], label: all[i] });
  }
  if (mode === "main") return terms;

  if (mode === "two_way" || mode === "three_way" || mode === "full_factorial") {
    for (let i = 0; i < all.length; i++) {
      for (let j = i + 1; j < all.length; j++) {
        const vs = [all[i], all[j]];
        terms.push({ vars: vs, key: termKey(vs), label: vs.join(" * ") });
      }
    }
  }
  if (mode === "three_way" || mode === "full_factorial") {
    for (let i = 0; i < all.length; i++) {
      for (let j = i + 1; j < all.length; j++) {
        for (let k = j + 1; k < all.length; k++) {
          const vs = [all[i], all[j], all[k]];
          terms.push({ vars: vs, key: termKey(vs), label: vs.join(" * ") });
        }
      }
    }
  }
  return terms;
}

/**
 * Column-Pivoted Modified Gram-Schmidt QR (Rank-Revealing)
 * Returns { keptIndices, aliasedIndices, rank } for a weighted design matrix X.
 */
export function detectAliasedColumns(X, weights = null, tol = 1e-10) {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  if (p === 0) return { keptIndices: [], aliasedIndices: [], rank: 0 };

  const sqrtW = weights
    ? weights.map((w) => Math.sqrt(Math.max(w, 0)))
    : new Array(n).fill(1);

  // Build weighted columns and compute initial norms
  const cols = Array.from({ length: p }, (_, j) => {
    const c = new Float64Array(n);
    for (let i = 0; i < n; i++) c[i] = X[i][j] * sqrtW[i];
    return c;
  });

  const initNorms = cols.map((c) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += c[i] * c[i];
    return Math.sqrt(s);
  });

  const keptIndices = [];
  const aliasedIndices = [];
  const Q = [];

  // Process in natural column order (SPSS/STATA convention: later redundant columns are aliased, keeping intercept & earlier terms intact)
  for (let j = 0; j < p; j++) {
    if (initNorms[j] < tol) {
      aliasedIndices.push(j);
      continue;
    }
    const v = cols[j].slice();
    // Double Gram-Schmidt (MGS2) for numerical orthogonality
    for (let pass = 0; pass < 2; pass++) {
      for (let q = 0; q < Q.length; q++) {
        const qVec = Q[q];
        let r = 0;
        for (let i = 0; i < n; i++) r += qVec[i] * v[i];
        for (let i = 0; i < n; i++) v[i] -= r * qVec[i];
      }
    }
    let norm = 0;
    for (let i = 0; i < n; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm);

    if (norm <= tol * Math.max(1, initNorms[j])) {
      aliasedIndices.push(j);
    } else {
      for (let i = 0; i < n; i++) v[i] /= norm;
      Q.push(v);
      keptIndices.push(j);
    }
  }

  return { keptIndices, aliasedIndices, rank: keptIndices.length };
}

/**
 * Prepares complete dataset, factor codings, offset, weights, cluster IDs, and full design matrix.
 */
export function prepareGlzDataset(dataContext, spec) {
  const {
    dependent,
    trialsVar = null,
    fixedTrials = null,
    factors = [],
    covariates = [],
    offsetVar = null,
    fixedOffset = null,
    offsetMode = "offset", // "offset" | "exposure"
    weightVar = null,
    weightType = "scale",  // "scale" | "fweight" | "pweight"
    clusterVar = null,
    distribution = "poisson",
    binaryReference = "first", // "first" (events = second/higher, SPSS default models 1 when ref=first or last? Let's make explicit!)
    categoryOrder = "ascending",
    factorContrasts = {},   // { varName: { scheme, reference } }
    terms = null,
    includeIntercept = true
  } = spec;

  const allNeeded = [dependent];
  if (distribution === "binomial" && trialsVar) allNeeded.push(trialsVar);
  factors.forEach((v) => { if (!allNeeded.includes(v)) allNeeded.push(v); });
  covariates.forEach((v) => { if (!allNeeded.includes(v)) allNeeded.push(v); });
  if (offsetVar && !allNeeded.includes(offsetVar)) allNeeded.push(offsetVar);
  if (weightVar && !allNeeded.includes(weightVar)) allNeeded.push(weightVar);
  if (clusterVar && !allNeeded.includes(clusterVar)) allNeeded.push(clusterVar);

  const nTotal = dataContext.meta.rowCount;
  const colsMap = {};
  for (const v of allNeeded) {
    colsMap[v] = dataContext.getColumn(v);
  }

  const usedIndices = [];
  let nExcludedMissing = 0;
  let nExcludedDomain = 0;

  // Determine binary levels if Binomial without trials
  const isEventsTrials = distribution === "binomial" && (Boolean(trialsVar) || (Number.isFinite(fixedTrials) && fixedTrials > 0));
  let binaryLevels = null;
  let binaryEventValue = null;
  let binaryRefValue = null;

  if (distribution === "binomial" && !isEventsTrials) {
    const rawYValid = colsMap[dependent].filter((v) => v !== null && v !== undefined && v !== "" && !(typeof v === "number" && Number.isNaN(v)));
    const ordered = orderFactorLevels(rawYValid, categoryOrder);
    if (ordered.length !== 2) {
      throw new Error(`Binomial binary response "${dependent}" must have exactly 2 unique valid values (found ${ordered.length}).`);
    }
    binaryLevels = ordered;
    // SPSS GENLIN default Reference Category = Last -> Event is First; Reference = First -> Event is Last (standard 0=ref, 1=event)
    if (binaryReference === "last") {
      binaryRefValue = ordered[1];
      binaryEventValue = ordered[0];
    } else {
      binaryRefValue = ordered[0];
      binaryEventValue = ordered[1];
    }
  }

  for (let i = 0; i < nTotal; i++) {
    let hasMissing = false;
    for (const v of allNeeded) {
      const val = colsMap[v][i];
      if (val === null || val === undefined || val === "" || (typeof val === "number" && Number.isNaN(val))) {
        hasMissing = true;
        break;
      }
    }
    if (hasMissing) {
      nExcludedMissing += 1;
      continue;
    }

    // Domain validation per row
    let domainBad = false;
    if (weightVar) {
      const wv = Number(colsMap[weightVar][i]);
      if (!Number.isFinite(wv) || wv <= 0) domainBad = true;
    }
    if (offsetVar) {
      const ov = Number(colsMap[offsetVar][i]);
      if (!Number.isFinite(ov) || (offsetMode === "exposure" && ov <= 0)) domainBad = true;
    }
    if (isEventsTrials) {
      const ev = Number(colsMap[dependent][i]);
      const tr = trialsVar ? Number(colsMap[trialsVar][i]) : Number(fixedTrials);
      if (!Number.isFinite(ev) || !Number.isFinite(tr) || tr <= 0 || ev < 0 || ev > tr) {
        domainBad = true;
      }
    } else if (distribution !== "binomial") {
      const yv = Number(colsMap[dependent][i]);
      if (!Number.isFinite(yv)) domainBad = true;
      else if ((distribution === "gamma" || distribution === "invgauss") && yv <= 0) domainBad = true;
      else if ((distribution === "poisson" || distribution === "negbin" || distribution === "tweedie") && yv < 0) domainBad = true;
    }
    for (const cv of covariates) {
      if (!Number.isFinite(Number(colsMap[cv][i]))) domainBad = true;
    }

    if (domainBad) {
      nExcludedDomain += 1;
      continue;
    }
    usedIndices.push(i);
  }

  const n = usedIndices.length;
  if (n < 3) {
    throw new Error(`Insufficient valid observations (${n} rows after exclusions) to estimate the GLM.`);
  }

  // Extract cleaned vectors
  const y = new Array(n);
  const events = new Array(n);
  const trials = new Array(n).fill(1);
  const offset = new Array(n).fill(0);
  const obsWeights = new Array(n).fill(1);
  const clusterIds = clusterVar ? new Array(n) : null;

  for (let r = 0; r < n; r++) {
    const idx = usedIndices[r];
    if (isEventsTrials) {
      const ev = Number(colsMap[dependent][idx]);
      const tr = trialsVar ? Number(colsMap[trialsVar][idx]) : Number(fixedTrials);
      events[r] = ev;
      trials[r] = tr;
      y[r] = ev / tr;
    } else if (distribution === "binomial") {
      const raw = colsMap[dependent][idx];
      const isEv = String(raw) === String(binaryEventValue) ? 1 : 0;
      events[r] = isEv;
      trials[r] = 1;
      y[r] = isEv;
    } else {
      const yv = Number(colsMap[dependent][idx]);
      y[r] = yv;
      events[r] = yv;
    }

    if (offsetVar) {
      const ov = Number(colsMap[offsetVar][idx]);
      offset[r] = offsetMode === "exposure" ? Math.log(ov) : ov;
    } else if (Number.isFinite(fixedOffset) && fixedOffset !== 0) {
      offset[r] = offsetMode === "exposure" && fixedOffset > 0 ? Math.log(fixedOffset) : fixedOffset;
    }

    if (weightVar) {
      obsWeights[r] = Number(colsMap[weightVar][idx]);
    }
    if (clusterVar) {
      clusterIds[r] = String(colsMap[clusterVar][idx]);
    }
  }

  // Effective sample size N_eff
  let sumWeights = 0;
  let sumTrials = 0;
  for (let r = 0; r < n; r++) {
    sumWeights += obsWeights[r];
    sumTrials += obsWeights[r] * trials[r];
  }
  const nEff = weightVar && weightType === "fweight" ? sumWeights : n;

  // Build factor metadata & contrast matrices
  const factorSet = new Set(factors);
  const factorInfo = {};
  for (const fn of factors) {
    const rawCol = usedIndices.map((idx) => colsMap[fn][idx]);
    const levels = orderFactorLevels(rawCol, categoryOrder);
    if (levels.length < 2) {
      throw new Error(`Factor "${fn}" has fewer than 2 unique levels in valid observations.`);
    }
    const displayLabels = levels.map((lv) => dataContext.formatValueLabel(fn, lv));
    const cfg = factorContrasts[fn] || {};
    const scheme = cfg.scheme || "indicator";
    const reference = cfg.reference || "last";
    const { C, labels: contrastLabels } = buildFactorContrastMatrix(displayLabels, scheme, reference);
    const levelToIdx = new Map();
    levels.forEach((lv, idx) => levelToIdx.set(String(lv), idx));
    const idxCol = rawCol.map((v) => levelToIdx.get(String(v)));
    // Level counts (weighted if fweight)
    const counts = new Array(levels.length).fill(0);
    for (let r = 0; r < n; r++) {
      counts[idxCol[r]] += (weightVar && weightType === "fweight" ? obsWeights[r] : 1);
    }
    factorInfo[fn] = {
      name: fn,
      levels,
      displayLabels,
      counts,
      scheme,
      reference,
      C,
      contrastLabels,
      levelToIdx,
      idxCol
    };
  }

  const covCols = {};
  for (const cv of covariates) {
    covCols[cv] = usedIndices.map((idx) => Number(colsMap[cv][idx]));
  }

  // Model terms (default main effects if not provided)
  const activeTerms = (Array.isArray(terms) && terms.length > 0)
    ? terms
    : buildModelTerms(factors, covariates, "main");

  // Detect which single factors appear as main effects (for non-hierarchical full-level encoding)
  const mainFactorPresent = new Set();
  for (const t of activeTerms) {
    if (t.vars.length === 1 && factorSet.has(t.vars[0])) {
      mainFactorPresent.add(t.vars[0]);
    }
  }

  // Helper to generate column values for a single factor (reduced contrast or full-level indicator)
  const getFactorCols = (fn, fullLevel = false) => {
    const info = factorInfo[fn];
    const k = info.levels.length;
    if (fullLevel) {
      return Array.from({ length: k }, (_, lvl) => ({
        subLabel: `${fn}=${info.displayLabels[lvl]}`,
        values: info.idxCol.map((idx) => (idx === lvl ? 1 : 0)),
        factorLevelMap: { [fn]: lvl }
      }));
    }
    return Array.from({ length: k - 1 }, (_, cIdx) => ({
      subLabel: `[${fn}=${info.contrastLabels[cIdx]}]`,
      values: info.idxCol.map((idx) => info.C[idx][cIdx]),
      contrastCol: cIdx
    }));
  };

  // Assemble full design matrix X, column metadata, and term mapping
  const colVectors = [];
  const colMeta = [];
  const termSpecs = [];

  if (includeIntercept) {
    colVectors.push(new Array(n).fill(1));
    colMeta.push({
      index: 0,
      termKey: "(Intercept)",
      termLabel: "(Intercept)",
      paramLabel: "(Intercept)",
      isIntercept: true,
      vars: []
    });
    termSpecs.push({
      key: "(Intercept)",
      label: "(Intercept)",
      vars: [],
      isIntercept: true,
      colIndices: [0]
    });
  }

  for (const t of activeTerms) {
    const tVars = t.vars;
    const tKey = t.key || termKey(tVars);
    const tLabel = t.label || tVars.join(" * ");
    const startIdx = colVectors.length;

    // Build factor/covariate component lists for Kronecker product
    const parts = tVars.map((v) => {
      if (factorSet.has(v)) {
        // Non-hierarchical encoding: if interaction term and factor has no main effect, use full-level
        const useFull = tVars.length > 1 && !mainFactorPresent.has(v);
        return getFactorCols(v, useFull);
      }
      return [{
        subLabel: v,
        values: covCols[v]
      }];
    });

    // Cartesian product of component columns
    let combined = parts[0].map((p) => ({
      labelParts: [p.subLabel],
      values: p.values.slice()
    }));
    for (let m = 1; m < parts.length; m++) {
      const nextCombined = [];
      for (const left of combined) {
        for (const right of parts[m]) {
          const vals = new Array(n);
          for (let r = 0; r < n; r++) vals[r] = left.values[r] * right.values[r];
          nextCombined.push({
            labelParts: [...left.labelParts, right.subLabel],
            values: vals
          });
        }
      }
      combined = nextCombined;
    }

    const colIndices = [];
    for (const item of combined) {
      const cIdx = colVectors.length;
      colVectors.push(item.values);
      colIndices.push(cIdx);
      colMeta.push({
        index: cIdx,
        termKey: tKey,
        termLabel: tLabel,
        paramLabel: item.labelParts.join(" * "),
        isIntercept: false,
        vars: tVars.slice()
      });
    }

    termSpecs.push({
      key: tKey,
      label: tLabel,
      vars: tVars.slice(),
      isIntercept: false,
      colIndices
    });
  }

  // Row-major X matrix (n x pFull)
  const pFull = colVectors.length;
  const X = Array.from({ length: n }, (_, r) => {
    const row = new Array(pFull);
    for (let j = 0; j < pFull; j++) row[j] = colVectors[j][r];
    return row;
  });

  // Helper to evaluate a design row for arbitrary factor levels & covariate values (used by EM Means & AME/MEM)
  const evaluateDesignRow = (factorLevelIdxMap, covValueMap) => {
    const row = new Array(pFull);
    let colCursor = 0;
    if (includeIntercept) {
      row[0] = 1;
      colCursor = 1;
    }
    for (const t of activeTerms) {
      const tVars = t.vars;
      const parts = tVars.map((v) => {
        if (factorSet.has(v)) {
          const info = factorInfo[v];
          const useFull = tVars.length > 1 && !mainFactorPresent.has(v);
          const lvlVal = factorLevelIdxMap[v]; // number (level index) OR array of weights (balanced marginal)
          if (Array.isArray(lvlVal)) {
            // Balanced/weighted average across levels of factor v
            if (useFull) {
              return lvlVal.slice();
            }
            const k = info.levels.length;
            const out = new Array(k - 1).fill(0);
            for (let l = 0; l < k; l++) {
              for (let c = 0; c < k - 1; c++) out[c] += lvlVal[l] * info.C[l][c];
            }
            return out;
          }
          if (useFull) {
            return Array.from({ length: info.levels.length }, (_, l) => (l === lvlVal ? 1 : 0));
          }
          return info.C[lvlVal].slice();
        }
        return [covValueMap[v]];
      });

      let vals = parts[0].slice();
      for (let m = 1; m < parts.length; m++) {
        const next = [];
        for (const a of vals) {
          for (const b of parts[m]) next.push(a * b);
        }
        vals = next;
      }
      for (let q = 0; q < vals.length; q++) {
        row[colCursor++] = vals[q];
      }
    }
    return row;
  };

  return {
    n,
    nTotal,
    nEff,
    nExcludedMissing,
    nExcludedDomain,
    sumWeights,
    sumTrials,
    usedIndices,
    y,
    events,
    trials,
    isEventsTrials,
    binaryLevels,
    binaryEventValue,
    binaryRefValue,
    offset,
    hasOffset: Boolean(offsetVar) || (Number.isFinite(fixedOffset) && fixedOffset !== 0),
    offsetMode,
    obsWeights,
    hasWeight: Boolean(weightVar),
    weightType,
    clusterIds,
    hasCluster: Boolean(clusterVar),
    X,
    pFull,
    colMeta,
    termSpecs,
    factorInfo,
    factors,
    covariates,
    covCols,
    includeIntercept,
    evaluateDesignRow
  };
}

/* ============================================================================
 * 4. LOG-LIKELIHOOD, SCALE PARAMETER, & NEGATIVE BINOMIAL ALPHA ESTIMATION
 * ========================================================================== */

/**
 * Computes exact Full or Kernel Log-Likelihood for a given (mu, phi, nbAlpha).
 */
export function computeLogLikelihood(dataset, mu, distId, phi, aux = {}, llType = "full") {
  const { n, y, events, trials, obsWeights, weightType } = dataset;
  const safePhi = Math.max(phi, 1e-12);
  let ll = 0;

  for (let i = 0; i < n; i++) {
    const wi = obsWeights[i];
    const yi = y[i];
    const mi = Math.max(mu[i], 1e-12);
    let li = 0;

    if (distId === "normal") {
      const effPhi = weightType === "scale" ? safePhi / wi : safePhi;
      const mult = weightType === "scale" ? 1 : wi;
      const resid = yi - mu[i];
      if (llType === "kernel") {
        li = mult * (-0.5 * Math.log(effPhi) - (resid * resid) / (2 * effPhi));
      } else {
        li = mult * (-0.5 * Math.log(TWO_PI * effPhi) - (resid * resid) / (2 * effPhi));
      }
    } else if (distId === "poisson") {
      const wScale = wi / safePhi;
      if (llType === "kernel") {
        li = wScale * ((yi > 0 ? yi * Math.log(mi) : 0) - mi);
      } else {
        li = wScale * ((yi > 0 ? yi * Math.log(mi) : 0) - mi - logGamma(yi + 1));
      }
    } else if (distId === "negbin") {
      const a = Math.max(aux.nbAlpha ?? 1.0, 0);
      const wScale = wi / safePhi;
      if (a <= 1e-10) {
        li = wScale * ((yi > 0 ? yi * Math.log(mi) : 0) - mi - (llType === "full" ? logGamma(yi + 1) : 0));
      } else {
        const invA = 1 / a;
        const kernel = (yi > 0 ? yi * Math.log(a * mi) : 0) - (yi + invA) * Math.log(1 + a * mi);
        if (llType === "kernel") {
          li = wScale * kernel;
        } else {
          const constTerm = logGamma(yi + invA) - logGamma(yi + 1) - logGamma(invA);
          li = wScale * (constTerm + kernel);
        }
      }
    } else if (distId === "binomial") {
      const mBin = Math.min(Math.max(mu[i], 1e-12), 1 - 1e-12);
      const ev = events[i];
      const tr = trials[i];
      const wScale = wi / safePhi;
      const kernel = (ev > 0 ? ev * Math.log(mBin) : 0) + (tr - ev > 0 ? (tr - ev) * Math.log(1 - mBin) : 0);
      if (llType === "kernel") {
        li = wScale * kernel;
      } else {
        const comb = tr > 1 ? (logGamma(tr + 1) - logGamma(ev + 1) - logGamma(tr - ev + 1)) : 0;
        li = wScale * (comb + kernel);
      }
    } else if (distId === "gamma") {
      const effPhi = weightType === "scale" ? safePhi / wi : safePhi;
      const mult = weightType === "scale" ? 1 : wi;
      const nu = 1 / effPhi;
      const ys = Math.max(yi, 1e-12);
      if (llType === "kernel") {
        li = mult * (nu * Math.log(nu) - logGamma(nu) + nu * (Math.log(ys / mi) - ys / mi));
      } else {
        li = mult * (nu * Math.log(nu) - logGamma(nu) + nu * (Math.log(ys / mi) - ys / mi) - Math.log(ys));
      }
    } else if (distId === "invgauss") {
      const effPhi = weightType === "scale" ? safePhi / wi : safePhi;
      const mult = weightType === "scale" ? 1 : wi;
      const ys = Math.max(yi, 1e-12);
      const diff = ys - mi;
      const quad = (diff * diff) / (2 * effPhi * mi * mi * ys);
      if (llType === "kernel") {
        li = mult * (-0.5 * Math.log(effPhi) - quad);
      } else {
        li = mult * (-0.5 * Math.log(TWO_PI * effPhi * ys * ys * ys) - quad);
      }
    } else if (distId === "tweedie") {
      const effPhi = weightType === "scale" ? safePhi / wi : safePhi;
      const mult = weightType === "scale" ? 1 : wi;
      const pTw = aux.tweediePower ?? 1.5;
      li = mult * tweedieLogDensity(yi, mi, effPhi, pTw);
    }

    ll += li;
  }

  return ll;
}

/**
 * Computes Deviance and Pearson Chi-Square (unscaled).
 */
export function computeDevianceAndPearson(dataset, mu, distId, aux = {}) {
  const dist = GLZ_DISTRIBUTIONS[distId];
  const { n, y, trials, obsWeights } = dataset;
  let deviance = 0;
  let pearson = 0;
  for (let i = 0; i < n; i++) {
    const a = obsWeights[i] * trials[i];
    const yi = y[i];
    const mi = mu[i];
    const vi = Math.max(dist.variance(mi, aux), 1e-15);
    deviance += a * dist.unitDeviance(yi, mi, aux);
    const diff = yi - mi;
    pearson += a * (diff * diff) / vi;
  }
  return { deviance, pearson };
}

/**
 * Estimates Scale Parameter phi and its asymptotic SE (for MLE).
 */
export function estimateScaleParameter(dataset, mu, distId, rank, scaleMethod, fixedScale, aux = {}) {
  const { n, nEff, y, obsWeights, weightType } = dataset;
  const dfResid = Math.max(nEff - rank, 1);
  const { deviance, pearson } = computeDevianceAndPearson(dataset, mu, distId, aux);

  if (scaleMethod === "fixed") {
    return { phi: Math.max(fixedScale ?? 1.0, 1e-12), se: null, estimatedByMle: false, deviance, pearson };
  }
  if (scaleMethod === "deviance") {
    return { phi: Math.max(deviance / dfResid, 1e-12), se: null, estimatedByMle: false, deviance, pearson };
  }
  if (scaleMethod === "pearson") {
    return { phi: Math.max(pearson / dfResid, 1e-12), se: null, estimatedByMle: false, deviance, pearson };
  }

  // MLE scale parameter
  if (distId === "normal" || distId === "invgauss") {
    const phi = Math.max(deviance / Math.max(nEff, 1), 1e-12);
    const se = phi * Math.sqrt(2 / Math.max(nEff, 1));
    return { phi, se, estimatedByMle: true, deviance, pearson };
  }

  if (distId === "gamma") {
    // Solve sum_i mult_i [ln(nu_i) - psi(nu_i) - d_i/2] = 0 where nu_i = wi/phi (scale) or 1/phi (fweight/unweighted)
    let phiInit = Math.max(deviance / Math.max(nEff, 1), 1e-6);
    let logPhi = Math.log(phiInit);

    const gammaLogLikAndDerivs = (lp) => {
      const ph = Math.exp(lp);
      let g = 0;
      let h = 0;
      for (let i = 0; i < n; i++) {
        const wi = obsWeights[i];
        const effPhi = weightType === "scale" ? ph / wi : ph;
        const mult = weightType === "scale" ? 1 : wi;
        const nu = 1 / effPhi;
        const ys = Math.max(y[i], 1e-12);
        const mi = Math.max(mu[i], 1e-12);
        const dTerm = Math.log(ys / mi) - ys / mi;
        // d ell / d nu = ln(nu) + 1 - psi(nu) + dTerm; d nu / d lp = -nu
        const d1Nu = Math.log(nu) + 1 - digamma(nu) + dTerm;
        const d2Nu = 1 / nu - trigamma(nu);
        g += mult * (-nu * d1Nu);
        h += mult * (nu * d1Nu + nu * nu * d2Nu);
      }
      return { g, h };
    };

    for (let iter = 0; iter < 40; iter++) {
      const { g, h } = gammaLogLikAndDerivs(logPhi);
      if (!Number.isFinite(g) || !Number.isFinite(h) || Math.abs(h) < 1e-14) break;
      let step = -g / h;
      if (Math.abs(step) > 2) step = Math.sign(step) * 2;
      logPhi += step;
      if (Math.abs(step) < 1e-10) break;
    }

    const phi = Math.max(Math.exp(logPhi), 1e-12);
    // Observed Fisher Info for phi: I(phi) = sum mult_i * (nu_i^2 / phi^2) * (psi'(nu_i) - 1/nu_i)
    let infoPhi = 0;
    for (let i = 0; i < n; i++) {
      const wi = obsWeights[i];
      const effPhi = weightType === "scale" ? phi / wi : phi;
      const mult = weightType === "scale" ? 1 : wi;
      const nu = 1 / effPhi;
      infoPhi += mult * (nu * nu / (phi * phi)) * (trigamma(nu) - 1 / nu);
    }
    const se = infoPhi > 1e-12 ? 1 / Math.sqrt(infoPhi) : null;
    return { phi, se, estimatedByMle: true, deviance, pearson };
  }

  if (distId === "tweedie") {
    // 1D Brent / Golden-section maximization of tweedie log-likelihood over log(phi)
    const pStart = Math.max(pearson / dfResid, 1e-4);
    const f = (lp) => computeLogLikelihood(dataset, mu, "tweedie", Math.exp(lp), aux, "full");
    let a = Math.log(pStart) - 4;
    let b = Math.log(pStart) + 4;
    // Coarse grid search first to bracket peak reliably
    let bestLp = Math.log(pStart);
    let bestVal = f(bestLp);
    const gridN = 24;
    for (let k = 0; k <= gridN; k++) {
      const cand = a + ((b - a) * k) / gridN;
      const val = f(cand);
      if (Number.isFinite(val) && val > bestVal) {
        bestVal = val;
        bestLp = cand;
      }
    }
    const stepInit = (b - a) / gridN;
    let lo = bestLp - 2 * stepInit;
    let hi = bestLp + 2 * stepInit;
    const gr = (Math.sqrt(5) - 1) / 2;
    let x1 = hi - gr * (hi - lo);
    let x2 = lo + gr * (hi - lo);
    let f1 = f(x1);
    let f2 = f(x2);
    for (let iter = 0; iter < 45; iter++) {
      if (f1 > f2) {
        hi = x2;
        x2 = x1;
        f2 = f1;
        x1 = hi - gr * (hi - lo);
        f1 = f(x1);
      } else {
        lo = x1;
        x1 = x2;
        f1 = f2;
        x2 = lo + gr * (hi - lo);
        f2 = f(x2);
      }
      if (Math.abs(hi - lo) < 1e-7) break;
    }
    const optLp = 0.5 * (lo + hi);
    const phi = Math.max(Math.exp(optLp), 1e-12);
    // Numerical second derivative for SE(phi)
    const hStep = 1e-4;
    const f0 = f(optLp);
    const fp = f(optLp + hStep);
    const fm = f(optLp - hStep);
    const d2Lp = (fp - 2 * f0 + fm) / (hStep * hStep);
    const seLogPhi = d2Lp < -1e-10 ? 1 / Math.sqrt(-d2Lp) : null;
    const se = seLogPhi !== null ? phi * seLogPhi : null;
    return { phi, se, estimatedByMle: true, deviance, pearson };
  }

  // Poisson / NB / Binomial do not have free MLE scale parameter -> fallback to fixed 1
  return { phi: 1.0, se: null, estimatedByMle: false, deviance, pearson };
}

/**
 * Optimizes NB2 dispersion parameter alpha (Var = mu + alpha*mu^2) for fixed mu via Newton + Brent.
 */
function optimizeNbAlphaGivenMu(dataset, mu, phi = 1.0, initAlpha = 0.5) {
  const { n, y, obsWeights } = dataset;
  const safePhi = Math.max(phi, 1e-12);

  // Derivatives wrt log(alpha) = t, alpha = exp(t), r = 1/alpha = exp(-t)
  const evalLogAlpha = (t) => {
    const a = Math.exp(t);
    const r = 1 / a;
    let ll = 0;
    let d1r = 0;
    let d2r = 0;
    for (let i = 0; i < n; i++) {
      const w = obsWeights[i] / safePhi;
      const yi = y[i];
      const mi = Math.max(mu[i], 1e-12);
      const yr = yi + r;
      const mr = mi + r;
      ll += w * (
        logGamma(yr) - logGamma(yi + 1) - logGamma(r)
        + r * Math.log(r / mr)
        + (yi > 0 ? yi * Math.log(mi / mr) : 0)
      );
      d1r += w * (digamma(yr) - digamma(r) + Math.log(r / mr) + 1 - yr / mr);
      d2r += w * (trigamma(yr) - trigamma(r) + 1 / r - 2 / mr + yr / (mr * mr));
    }
    // dr/dt = -r, d2r/dt2 = r
    const g = -r * d1r;
    const h = r * d1r + r * r * d2r;
    return { ll, g, h, d2r };
  };

  let t = Math.log(Math.max(Math.min(initAlpha, 100), 1e-5));
  let cur = evalLogAlpha(t);

  for (let iter = 0; iter < 30; iter++) {
    if (!Number.isFinite(cur.g) || !Number.isFinite(cur.h)) break;
    if (Math.abs(cur.g) < 1e-8) break;
    let step = cur.h < -1e-12 ? -cur.g / cur.h : Math.sign(cur.g) * 0.5;
    if (Math.abs(step) > 2.0) step = Math.sign(step) * 2.0;
    let accepted = false;
    for (let sh = 0; sh < 12; sh++) {
      const tCand = Math.max(-16, Math.min(8, t + step));
      const cand = evalLogAlpha(tCand);
      if (Number.isFinite(cand.ll) && cand.ll >= cur.ll - 1e-10) {
        t = tCand;
        cur = cand;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted || Math.abs(step) < 1e-9) break;
  }

  // Check boundary alpha -> 0 (Poisson limit)
  const llPois = computeLogLikelihood(dataset, mu, "poisson", safePhi, {}, "full");
  if (llPois > cur.ll + 1e-9) {
    return { alpha: 1e-7, se: null, atBoundary: true };
  }

  const alpha = Math.exp(t);
  // I(alpha) = -d2ell/dalpha^2 = -r^4 * d2r (at optimum d1r = 0)
  const r = 1 / alpha;
  const infoAlpha = -(r * r * r * r) * cur.d2r;
  const se = infoAlpha > 1e-12 ? 1 / Math.sqrt(infoAlpha) : null;
  return { alpha, se, atBoundary: alpha <= 1e-6 };
}

/* ============================================================================
 * 5. CORE IRLS / FISHER SCORING / NEWTON-RAPHSON / HYBRID SOLVER
 * ========================================================================== */

/**
 * Computes starting beta0 on the link scale for safe initialization.
 */
function initializeBeta(dataset, keptIndices, distId, linkId, aux) {
  const { n, y, obsWeights, offset, colMeta, includeIntercept } = dataset;
  const p = keptIndices.length;
  const beta = new Array(p).fill(0);

  let wSum = 0;
  let wySum = 0;
  let wOffSum = 0;
  for (let i = 0; i < n; i++) {
    wSum += obsWeights[i];
    wySum += obsWeights[i] * y[i];
    wOffSum += obsWeights[i] * offset[i];
  }
  let meanY = wSum > 0 ? wySum / wSum : 0.5;
  const meanOff = wSum > 0 ? wOffSum / wSum : 0;

  if (distId === "binomial") {
    meanY = Math.min(Math.max(meanY, 0.01), 0.99);
  } else if (distId === "poisson" || distId === "negbin" || distId === "tweedie" || distId === "gamma" || distId === "invgauss") {
    meanY = Math.max(meanY, 0.05);
  }

  const link = GLZ_LINKS[linkId];
  let eta0 = link.g(meanY, aux);
  if (!Number.isFinite(eta0)) eta0 = 0;

  if (includeIntercept && keptIndices.length > 0 && colMeta[keptIndices[0]].isIntercept) {
    beta[0] = eta0 - meanOff;
  } else if (p > 0) {
    // No intercept: initialize via weighted least squares on eta0 - offset
    const XtX = Array.from({ length: p }, () => new Array(p).fill(0));
    const Xtz = new Array(p).fill(0);
    for (let i = 0; i < n; i++) {
      const wi = obsWeights[i];
      const zi = eta0 - offset[i];
      const xi = dataset.X[i];
      for (let j = 0; j < p; j++) {
        const xij = xi[keptIndices[j]];
        Xtz[j] += wi * xij * zi;
        for (let k = j; k < p; k++) {
          XtX[j][k] += wi * xij * xi[keptIndices[k]];
        }
      }
    }
    for (let j = 0; j < p; j++) {
      for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
    }
    const sol = solveLinear(XtX, Xtz);
    if (sol && sol.every((v) => Number.isFinite(v))) {
      for (let j = 0; j < p; j++) beta[j] = sol[j];
    }
  }

  return beta;
}

/**
 * Evaluates eta, mu, dmu, d2mu, deviance, and validity for a candidate beta (reduced rank).
 */
function evaluateCandidate(dataset, keptIndices, beta, distId, linkId, aux) {
  const { n, X, y, trials, offset, obsWeights } = dataset;
  const dist = GLZ_DISTRIBUTIONS[distId];
  const link = GLZ_LINKS[linkId];
  const p = keptIndices.length;

  const eta = new Array(n);
  const mu = new Array(n);
  let deviance = 0;
  let invalid = false;

  for (let i = 0; i < n; i++) {
    let ei = offset[i];
    const xi = X[i];
    for (let j = 0; j < p; j++) ei += xi[keptIndices[j]] * beta[j];
    eta[i] = ei;

    const invRes = link.inv(ei, aux);
    let mi = invRes.mu;
    if (invRes.invalid || !Number.isFinite(mi)) invalid = true;

    if (dist.domain === "unit" && (mi <= 1e-12 || mi >= 1 - 1e-12)) {
      mi = Math.min(Math.max(mi, 1e-12), 1 - 1e-12);
    } else if ((dist.domain === "positive" || dist.domain === "nonnegative") && mi <= 1e-12) {
      mi = 1e-12;
      invalid = true;
    }

    mu[i] = mi;
    const a = obsWeights[i] * trials[i];
    const d = a * dist.unitDeviance(y[i], mi, aux);
    if (!Number.isFinite(d)) invalid = true;
    deviance += d;
  }

  return { eta, mu, deviance, invalid };
}

/**
 * Fits GLM for fixed design column subset `keptIndices` and fixed `nbAlpha`.
 * Supports method: "hybrid" (SPSS default) | "fisher" | "newton".
 * Uses O(n p^2) accumulation without ever allocating an n x n diagonal matrix.
 */
function fitGlzCoreFixedAlpha(dataset, keptIndices, options) {
  const {
    distribution = "poisson",
    link = "log",
    method = "hybrid",
    hybridFisherSteps = 1,
    maxIter = 100,
    maxStepHalving = 10,
    paramTol = 1e-6,
    llTol = 1e-8,
    aux = {},
    betaInit = null
  } = options;

  const { n, X, y, trials, obsWeights } = dataset;
  const dist = GLZ_DISTRIBUTIONS[distribution];
  const linkObj = GLZ_LINKS[link];
  const p = keptIndices.length;

  if (p === 0) {
    const eval0 = evaluateCandidate(dataset, [], [], distribution, link, aux);
    return {
      beta: [],
      eta: eval0.eta,
      mu: eval0.mu,
      deviance: eval0.deviance,
      fisherInfo: [],
      observedInfo: [],
      workingWeights: new Array(n).fill(1),
      scoreResiduals: new Array(n).fill(0),
      converged: true,
      iterations: 0,
      maxStepChange: 0,
      quasiSeparation: false,
      history: []
    };
  }

  let beta = betaInit && betaInit.length === p
    ? betaInit.slice()
    : initializeBeta(dataset, keptIndices, distribution, link, aux);

  let cur = evaluateCandidate(dataset, keptIndices, beta, distribution, link, aux);
  let converged = false;
  let iterations = 0;
  let maxStepChange = Infinity;
  const history = [];

  // Reusable info matrices
  let fisherInfo = Array.from({ length: p }, () => new Array(p).fill(0));
  let observedInfo = Array.from({ length: p }, () => new Array(p).fill(0));
  let workingWeights = new Array(n).fill(0);
  let scoreResiduals = new Array(n).fill(0);

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const useNewton = method === "newton" || (method === "hybrid" && iter > hybridFisherSteps);

    const score = new Array(p).fill(0);
    fisherInfo = Array.from({ length: p }, () => new Array(p).fill(0));
    observedInfo = Array.from({ length: p }, () => new Array(p).fill(0));

    for (let i = 0; i < n; i++) {
      const a = obsWeights[i] * trials[i];
      const mi = cur.mu[i];
      const ei = cur.eta[i];
      const resid = y[i] - mi;
      const vi = Math.max(dist.variance(mi, aux), 1e-15);
      const dvi = dist.dVariance(mi, aux);
      const d1 = linkObj.dmu(ei, mi, aux);
      const d2 = linkObj.d2mu(ei, mi, aux);

      const uScalar = a * (resid / vi) * d1;
      const wE = a * (d1 * d1) / vi;
      const wOCorr = a * resid * ((d2 * vi - d1 * d1 * dvi) / (vi * vi));
      const wO = wE - wOCorr;

      workingWeights[i] = wE;
      scoreResiduals[i] = uScalar;

      const xi = X[i];
      for (let j = 0; j < p; j++) {
        const xij = xi[keptIndices[j]];
        score[j] += uScalar * xij;
        for (let k = j; k < p; k++) {
          const xprod = xij * xi[keptIndices[k]];
          fisherInfo[j][k] += wE * xprod;
          observedInfo[j][k] += wO * xprod;
        }
      }
    }

    for (let j = 0; j < p; j++) {
      for (let k = 0; k < j; k++) {
        fisherInfo[j][k] = fisherInfo[k][j];
        observedInfo[j][k] = observedInfo[k][j];
      }
    }

    // Compute step direction: Newton (if selected & valid ascent) else Fisher Scoring
    let delta = null;
    let stepMethod = "Fisher";
    if (useNewton) {
      const candDelta = solveLinear(observedInfo, score);
      if (candDelta && candDelta.every((v) => Number.isFinite(v))) {
        let dirDeriv = 0;
        for (let j = 0; j < p; j++) dirDeriv += score[j] * candDelta[j];
        if (dirDeriv > 0) {
          delta = candDelta;
          stepMethod = "Newton";
        }
      }
    }
    if (!delta) {
      delta = solveLinear(fisherInfo, score);
      stepMethod = "Fisher";
    }
    if (!delta || delta.some((v) => !Number.isFinite(v))) {
      // Levenberg-Marquardt damping on Fisher info
      const damped = fisherInfo.map((row, j) =>
        row.map((v, k) => (j === k ? v + 1e-6 * Math.max(1, Math.abs(v)) : v))
      );
      delta = solveLinear(damped, score);
      stepMethod = "Fisher-LM";
    }
    if (!delta || delta.some((v) => !Number.isFinite(v))) {
      break;
    }

    // Clamp extreme single step to avoid NaN explosions
    let maxDeltaRaw = 0;
    for (let j = 0; j < p; j++) maxDeltaRaw = Math.max(maxDeltaRaw, Math.abs(delta[j]));
    if (maxDeltaRaw > 20) {
      const sc = 20 / maxDeltaRaw;
      for (let j = 0; j < p; j++) delta[j] *= sc;
    }

    // Step-halving line search guaranteeing non-increasing deviance & valid domain
    let accepted = false;
    let nextBeta = beta;
    let nextEval = cur;
    let halvings = 0;

    for (let sh = 0; sh <= maxStepHalving; sh++) {
      halvings = sh;
      const factor = Math.pow(0.5, sh);
      const bCand = beta.map((b, j) => b + factor * delta[j]);
      const evCand = evaluateCandidate(dataset, keptIndices, bCand, distribution, link, aux);

      if (!evCand.invalid && Number.isFinite(evCand.deviance) && evCand.deviance <= cur.deviance + 1e-7 * (1 + Math.abs(cur.deviance))) {
        nextBeta = bCand;
        nextEval = evCand;
        accepted = true;
        break;
      }
    }

    // If Newton failed to decrease deviance, retry step with pure Fisher direction
    if (!accepted && stepMethod === "Newton") {
      const fDelta = solveLinear(fisherInfo, score);
      if (fDelta && fDelta.every((v) => Number.isFinite(v))) {
        for (let sh = 0; sh <= maxStepHalving; sh++) {
          halvings = sh;
          const factor = Math.pow(0.5, sh);
          const bCand = beta.map((b, j) => b + factor * fDelta[j]);
          const evCand = evaluateCandidate(dataset, keptIndices, bCand, distribution, link, aux);
          if (!evCand.invalid && Number.isFinite(evCand.deviance) && evCand.deviance <= cur.deviance + 1e-7 * (1 + Math.abs(cur.deviance))) {
            nextBeta = bCand;
            nextEval = evCand;
            accepted = true;
            stepMethod = "Fisher-Fallback";
            break;
          }
        }
      }
    }

    if (!accepted) {
      history.push({ iter, method: stepMethod, deviance: cur.deviance, maxChange: 0, halvings });
      break;
    }

    maxStepChange = 0;
    for (let j = 0; j < p; j++) {
      const diff = Math.abs(nextBeta[j] - beta[j]) / Math.max(1, Math.abs(beta[j]));
      if (diff > maxStepChange) maxStepChange = diff;
    }
    const devChange = Math.abs(cur.deviance - nextEval.deviance) / (1 + Math.abs(cur.deviance));

    beta = nextBeta;
    cur = nextEval;
    history.push({ iter, method: stepMethod, deviance: cur.deviance, maxChange: maxStepChange, halvings });

    if (maxStepChange < paramTol && devChange < llTol) {
      converged = true;
      break;
    }
  }

  // Final evaluation of exact Fisher Info, Observed Info, working weights, and score residuals at converged beta
  fisherInfo = Array.from({ length: p }, () => new Array(p).fill(0));
  observedInfo = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < n; i++) {
    const a = obsWeights[i] * trials[i];
    const mi = cur.mu[i];
    const ei = cur.eta[i];
    const resid = y[i] - mi;
    const vi = Math.max(dist.variance(mi, aux), 1e-15);
    const dvi = dist.dVariance(mi, aux);
    const d1 = linkObj.dmu(ei, mi, aux);
    const d2 = linkObj.d2mu(ei, mi, aux);

    const uScalar = a * (resid / vi) * d1;
    const wE = a * (d1 * d1) / vi;
    const wO = wE - a * resid * ((d2 * vi - d1 * d1 * dvi) / (vi * vi));

    workingWeights[i] = wE;
    scoreResiduals[i] = uScalar;

    const xi = X[i];
    for (let j = 0; j < p; j++) {
      const xij = xi[keptIndices[j]];
      for (let k = j; k < p; k++) {
        const xprod = xij * xi[keptIndices[k]];
        fisherInfo[j][k] += wE * xprod;
        observedInfo[j][k] += wO * xprod;
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) {
      fisherInfo[j][k] = fisherInfo[k][j];
      observedInfo[j][k] = observedInfo[k][j];
    }
  }

  // Quasi-complete separation check (Binomial)
  let quasiSeparation = false;
  if (distribution === "binomial") {
    for (let j = 0; j < p; j++) {
      if (Math.abs(beta[j]) > 18) quasiSeparation = true;
    }
  }

  return {
    beta,
    eta: cur.eta,
    mu: cur.mu,
    deviance: cur.deviance,
    fisherInfo,
    observedInfo,
    workingWeights,
    scoreResiduals,
    converged,
    iterations,
    maxStepChange,
    quasiSeparation,
    history
  };
}

/**
 * Master GLM Fitting Function (handles Rank-Revealing QR aliasing, NB2 MLE alpha alternation,
 * Scale Parameter estimation, Null Model fit, and Log-Likelihood).
 */
export function fitGlzModel(dataset, options = {}, subsetIndices = null) {
  const {
    distribution = "poisson",
    link = "log",
    linkPower = 1.0,
    tweediePower = 1.5,
    nbMethod = "mle",        // "mle" | "fixed"
    nbFixedAlpha = 1.0,
    scaleMethod = null,      // "mle" | "deviance" | "pearson" | "fixed"
    fixedScale = 1.0,
    method = "hybrid",       // "hybrid" | "fisher" | "newton"
    hybridFisherSteps = 1,
    maxIter = 100,
    maxStepHalving = 10,
    paramTol = 1e-6,
    llTol = 1e-8,
    singularityTol = 1e-10,
    llType = "full"
  } = options;

  const distObj = GLZ_DISTRIBUTIONS[distribution];
  const resolvedScaleMethod = scaleMethod || distObj.defaultScaleMethod;

  // Determine candidate column indices and detect collinear/aliased columns
  const allCols = subsetIndices
    ? subsetIndices.slice()
    : Array.from({ length: dataset.pFull }, (_, j) => j);

  const subX = dataset.X.map((row) => allCols.map((idx) => row[idx]));
  const qrCheck = detectAliasedColumns(subX, dataset.obsWeights, singularityTol);
  const keptIndices = qrCheck.keptIndices.map((pos) => allCols[pos]);
  const aliasedIndices = qrCheck.aliasedIndices.map((pos) => allCols[pos]);
  const rank = keptIndices.length;

  let aux = {
    linkPower,
    tweediePower,
    nbAlpha: distribution === "negbin" ? (nbMethod === "fixed" ? Math.max(nbFixedAlpha, 1e-7) : 0.5) : 0
  };

  let coreFit = null;
  let nbAlphaSe = null;
  let nbAtBoundary = false;
  let nbOuterIterations = 0;

  if (distribution === "negbin" && nbMethod === "mle") {
    // Step 1: Poisson warm start (safe for log/identity/power; for nbcanonical start with alpha=0.5 directly)
    let betaWarm = null;
    if (link !== "nbcanonical") {
      const poisFit = fitGlzCoreFixedAlpha(dataset, keptIndices, {
        distribution: "poisson",
        link,
        method,
        hybridFisherSteps,
        maxIter: 40,
        maxStepHalving,
        paramTol: 1e-5,
        llTol: 1e-6,
        aux: { linkPower, tweediePower, nbAlpha: 0 }
      });
      betaWarm = poisFit.beta;
      // Method-of-moments initial alpha
      let momNum = 0;
      let momDen = 0;
      for (let i = 0; i < dataset.n; i++) {
        const m = Math.max(poisFit.mu[i], 1e-6);
        const r = dataset.y[i] - m;
        momNum += dataset.obsWeights[i] * ((r * r - dataset.y[i]) / (m * m));
        momDen += dataset.obsWeights[i];
      }
      aux.nbAlpha = Math.max(1e-3, Math.min(20, momNum / Math.max(momDen - rank, 1)));
    }

    // Step 2: Alternating MLE optimization between alpha and beta
    let prevLL = -Infinity;
    for (let outer = 1; outer <= 25; outer++) {
      nbOuterIterations = outer;
      coreFit = fitGlzCoreFixedAlpha(dataset, keptIndices, {
        distribution: "negbin",
        link,
        method,
        hybridFisherSteps,
        maxIter,
        maxStepHalving,
        paramTol,
        llTol,
        aux,
        betaInit: betaWarm
      });
      betaWarm = coreFit.beta;

      const optA = optimizeNbAlphaGivenMu(dataset, coreFit.mu, 1.0, aux.nbAlpha);
      const alphaDiff = Math.abs(optA.alpha - aux.nbAlpha) / Math.max(1, aux.nbAlpha);
      aux.nbAlpha = optA.alpha;
      nbAlphaSe = optA.se;
      nbAtBoundary = optA.atBoundary;

      const curLL = computeLogLikelihood(dataset, coreFit.mu, "negbin", 1.0, aux, "full");
      const llDiff = Math.abs(curLL - prevLL) / (1 + Math.abs(curLL));
      prevLL = curLL;
      if (alphaDiff < 1e-6 && llDiff < 1e-8) break;
    }
    // Final polish of beta at converged alpha
    coreFit = fitGlzCoreFixedAlpha(dataset, keptIndices, {
      distribution: "negbin",
      link,
      method,
      hybridFisherSteps,
      maxIter,
      maxStepHalving,
      paramTol,
      llTol,
      aux,
      betaInit: betaWarm
    });
  } else {
    coreFit = fitGlzCoreFixedAlpha(dataset, keptIndices, {
      distribution,
      link,
      method,
      hybridFisherSteps,
      maxIter,
      maxStepHalving,
      paramTol,
      llTol,
      aux
    });
  }

  // Scale parameter estimation
  const scaleRes = estimateScaleParameter(
    dataset,
    coreFit.mu,
    distribution,
    rank,
    resolvedScaleMethod,
    fixedScale,
    aux
  );

  // Compute Full & Kernel Log-Likelihoods
  const llFull = computeLogLikelihood(dataset, coreFit.mu, distribution, scaleRes.phi, aux, "full");
  const llSelected = llType === "kernel"
    ? computeLogLikelihood(dataset, coreFit.mu, distribution, scaleRes.phi, aux, "kernel")
    : llFull;

  // Map reduced beta back to full pFull vector (aliased = 0)
  const betaFull = new Array(dataset.pFull).fill(0);
  const isAliasedFull = new Array(dataset.pFull).fill(true);
  keptIndices.forEach((colIdx, pos) => {
    betaFull[colIdx] = coreFit.beta[pos];
    isAliasedFull[colIdx] = false;
  });

  // Effective parameter count k for AIC / BIC (includes free MLE scale or NB alpha)
  let kParams = rank;
  if (scaleRes.estimatedByMle) kParams += 1;
  if (distribution === "negbin" && nbMethod === "mle") kParams += 1;

  return {
    distribution,
    link,
    aux: { ...aux },
    method,
    scaleMethod: resolvedScaleMethod,
    phi: scaleRes.phi,
    phiSe: scaleRes.se,
    phiEstimatedByMle: scaleRes.estimatedByMle,
    nbMethod,
    nbAlpha: distribution === "negbin" ? aux.nbAlpha : null,
    nbAlphaSe,
    nbAtBoundary,
    nbOuterIterations,
    keptIndices,
    aliasedIndices,
    rank,
    kParams,
    dfResid: Math.max(dataset.nEff - rank, 1),
    beta: coreFit.beta,
    betaFull,
    isAliasedFull,
    eta: coreFit.eta,
    mu: coreFit.mu,
    deviance: scaleRes.deviance,
    pearson: scaleRes.pearson,
    scaledDeviance: scaleRes.deviance / scaleRes.phi,
    scaledPearson: scaleRes.pearson / scaleRes.phi,
    llFull,
    llSelected,
    llType,
    fisherInfo: coreFit.fisherInfo,
    observedInfo: coreFit.observedInfo,
    workingWeights: coreFit.workingWeights,
    scoreResiduals: coreFit.scoreResiduals,
    converged: coreFit.converged,
    iterations: coreFit.iterations,
    maxStepChange: coreFit.maxStepChange,
    quasiSeparation: coreFit.quasiSeparation,
    history: coreFit.history
  };
}

/**
 * Fits the nested Intercept-Only (or Zero-Index if noconstant) Null Model
 * for Omnibus LRT and Pseudo R-squared.
 */
export function fitNullGlzModel(dataset, fullFit, options = {}) {
  const nullSubset = dataset.includeIntercept ? [0] : [];
  // For NB2, hold alpha fixed at full model's alpha or re-estimate?
  // SPSS GENLIN holds NB alpha at full model / fixed value for nested Omnibus LRT consistency;
  // STATA nbreg re-estimates null NB alpha. Let's hold alpha at fullFit.nbAlpha when fixed,
  // and allow full MLE when nbMethod === 'mle' while guarding LRT >= 0.
  const nullOpts = {
    ...options,
    scaleMethod: fullFit.scaleMethod === "mle" ? "mle" : "fixed",
    fixedScale: fullFit.phi,
    nbMethod: options.nbMethod === "mle" ? "mle" : "fixed",
    nbFixedAlpha: fullFit.nbAlpha ?? (options.nbFixedAlpha ?? 1.0)
  };
  const nullFit = fitGlzModel(dataset, nullOpts, nullSubset);

  // Also compute LL of null model using full model's phi (SPSS GENLIN standard for scaled LRT)
  const llNullAtFullPhi = computeLogLikelihood(
    dataset,
    nullFit.mu,
    fullFit.distribution,
    fullFit.phi,
    fullFit.aux,
    fullFit.llType
  );
  return {
    ...nullFit,
    llNullAtFullPhi
  };
}

/* ============================================================================
 * 6. VARIANCE-COVARIANCE ESTIMATORS (MODEL-BASED, OIM, HC0-HC3, CLUSTER CR1)
 * ========================================================================== */

/**
 * Computes Leverage h_ii = W_i * x_i^T (X^T W X)^{-1} x_i for HC2/HC3 and diagnostics.
 */
export function computeHatDiagonals(dataset, fit) {
  const { n, X } = dataset;
  const { keptIndices, fisherInfo, workingWeights } = fit;
  const p = keptIndices.length;
  const invI = safeInvert(fisherInfo);
  const hat = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    let q = 0;
    for (let j = 0; j < p; j++) {
      const xij = xi[keptIndices[j]];
      let rowSum = 0;
      for (let k = 0; k < p; k++) rowSum += invI[j][k] * xi[keptIndices[k]];
      q += xij * rowSum;
    }
    hat[i] = Math.min(Math.max(workingWeights[i] * q, 0), 0.999999);
  }
  return hat;
}

/**
 * Computes parameter covariance matrix VCE on reduced keptIndices (p x p).
 * Supported vceType:
 *  - "model_based" (Expected Fisher * phi — SPSS GENLIN default)
 *  - "oim"         (Observed Hessian^{-1} * phi — STATA default)
 *  - "hc0"         (Huber-White Sandwich without df correction — SPSS Robust default)
 *  - "hc1"         (Huber-White Sandwich with N/(N-p) correction — STATA robust)
 *  - "hc2"         (Leverage-adjusted 1/(1-h_ii))
 *  - "hc3"         (Jackknife-like 1/(1-h_ii)^2)
 *  - "cluster"     (Cluster-Robust CR1 with G/(G-1) * (N-1)/(N-p) adjustment)
 */
export function computeGlzVce(dataset, fit, vceType = "model_based") {
  const { n, nEff, X, obsWeights, weightType, clusterIds, hasCluster } = dataset;
  const { keptIndices, fisherInfo, observedInfo, phi, scoreResiduals, rank } = fit;
  const p = keptIndices.length;

  if (p === 0) {
    return { cov: [], bread: [], vceType, nClusters: null, hat: new Array(n).fill(0) };
  }

  // Automatic enforcement: pweight requires sandwich; cluster slot requires cluster VCE
  let effectiveVce = vceType;
  if (hasCluster && effectiveVce === "cluster") {
    effectiveVce = "cluster";
  } else if (dataset.hasWeight && weightType === "pweight" && (effectiveVce === "model_based" || effectiveVce === "oim")) {
    effectiveVce = "hc1";
  }

  const invFisher = safeInvert(fisherInfo);
  const invObs = safeInvert(observedInfo);
  // Check if OIM is positive definite (positive diagonals); else fallback to Fisher
  const oimValid = invObs.every((row, j) => Number.isFinite(row[j]) && row[j] > 0);
  const hat = computeHatDiagonals(dataset, fit);

  if (effectiveVce === "model_based") {
    const cov = invFisher.map((row) => row.map((v) => v * phi));
    return { cov, bread: invFisher, vceType: "model_based", nClusters: null, hat };
  }

  if (effectiveVce === "oim") {
    const base = oimValid ? invObs : invFisher;
    const cov = base.map((row) => row.map((v) => v * phi));
    return { cov, bread: base, vceType: oimValid ? "oim" : "model_based", nClusters: null, hat };
  }

  // Sandwich estimators: B * M * B, where bread B = I^{-1} (unscaled by phi since phi cancels in B * M * B!)
  // Use OIM bread if Newton/Hybrid and valid, else Fisher bread (note: SPSS GENLIN uses Fisher/Hessian matching estimation method)
  const bread = (fit.method !== "fisher" && oimValid) ? invObs : invFisher;
  const meat = Array.from({ length: p }, () => new Array(p).fill(0));
  let nClusters = null;

  if (effectiveVce === "cluster" && hasCluster && clusterIds) {
    const clusterScores = new Map();
    for (let i = 0; i < n; i++) {
      const cid = clusterIds[i];
      let vec = clusterScores.get(cid);
      if (!vec) {
        vec = new Array(p).fill(0);
        clusterScores.set(cid, vec);
      }
      const ui = scoreResiduals[i];
      const xi = X[i];
      for (let j = 0; j < p; j++) vec[j] += ui * xi[keptIndices[j]];
    }
    nClusters = clusterScores.size;
    for (const vec of clusterScores.values()) {
      for (let j = 0; j < p; j++) {
        for (let k = j; k < p; k++) meat[j][k] += vec[j] * vec[k];
      }
    }
    for (let j = 0; j < p; j++) {
      for (let k = 0; k < j; k++) meat[j][k] = meat[k][j];
    }
    const gScale = nClusters > 1 ? nClusters / (nClusters - 1) : 1;
    const dfScale = n > rank ? (n - 1) / (n - rank) : 1;
    const mult = gScale * dfScale;
    for (let j = 0; j < p; j++) {
      for (let k = 0; k < p; k++) meat[j][k] *= mult;
    }
  } else {
    // Observation-level HC0 / HC1 / HC2 / HC3
    for (let i = 0; i < n; i++) {
      const ui = scoreResiduals[i]; // already includes obsWeights[i] * trials[i]
      // Note for fweight: each row represents w_i independent unit observations -> u_unit = u_i / w_i, sum of squares = w_i * (u_i/w_i)^2 = u_i^2 / w_i
      let wSq = (dataset.hasWeight && weightType === "fweight")
        ? (ui * ui) / Math.max(obsWeights[i], 1e-12)
        : (ui * ui);

      if (effectiveVce === "hc2") {
        wSq /= Math.max(1 - hat[i], 1e-4);
      } else if (effectiveVce === "hc3") {
        const denom = Math.max(1 - hat[i], 1e-4);
        wSq /= (denom * denom);
      }

      const xi = X[i];
      for (let j = 0; j < p; j++) {
        const xij = xi[keptIndices[j]];
        for (let k = j; k < p; k++) {
          meat[j][k] += wSq * xij * xi[keptIndices[k]];
        }
      }
    }
    for (let j = 0; j < p; j++) {
      for (let k = 0; k < j; k++) meat[j][k] = meat[k][j];
    }

    if (effectiveVce === "hc1") {
      const mult = nEff > rank ? nEff / (nEff - rank) : 1;
      for (let j = 0; j < p; j++) {
        for (let k = 0; k < p; k++) meat[j][k] *= mult;
      }
    }
  }

  const bm = matMul(bread, meat);
  const cov = matMul(bm, bread);
  return { cov, bread, vceType: effectiveVce, nClusters, hat };
}

/* ============================================================================
 * 7. TESTS OF MODEL EFFECTS (TYPE I & TYPE III: WALD, LR, SCORE) & L MATRIX
 * ========================================================================== */

/**
 * Helper: Wald test for a linear contrast L * beta = 0 (q x p matrix L).
 */
function waldContrastTest(beta, cov, L, smallSample = false, dfResid = 100) {
  const q = L.length;
  if (q === 0) return { stat: NaN, df: 0, p: NaN, testLabel: smallSample ? "F" : "Wald Chi-Square" };
  const Lb = matVecMul(L, beta);
  const LV = matMul(L, cov);
  const LVLt = matMul(LV, transpose(L));
  const invLVLt = safeInvert(LVLt);
  const tmp = matVecMul(invLVLt, Lb);
  let wald = 0;
  for (let i = 0; i < q; i++) wald += Lb[i] * tmp[i];
  wald = Math.max(wald, 0);

  if (smallSample) {
    const fStat = wald / q;
    return { stat: fStat, waldChi2: wald, df: q, df2: dfResid, p: fPValue(fStat, q, dfResid), testLabel: "F" };
  }
  return { stat: wald, waldChi2: wald, df: q, df2: null, p: chiSquarePValue(wald, q), testLabel: "Wald Chi-Square" };
}

/**
 * Helper: SAS PROC GENMOD Score Test for nested model H0 (subsetIndices) inside larger model (fullIndices).
 */
function computeNestedScoreTest(dataset, largerIndices, nestedIndices, nestedFit, options, phiFull) {
  const { n, X, y, trials, obsWeights } = dataset;
  const dist = GLZ_DISTRIBUTIONS[nestedFit.distribution];
  const linkObj = GLZ_LINKS[nestedFit.link];
  const aux = nestedFit.aux;

  const pFull = largerIndices.length;
  const df = pFull - nestedIndices.length;
  if (df <= 0) return { stat: 0, df: 0, p: 1 };

  const U = new Array(pFull).fill(0);
  const I = Array.from({ length: pFull }, () => new Array(pFull).fill(0));

  for (let i = 0; i < n; i++) {
    const a = obsWeights[i] * trials[i];
    const mi = nestedFit.mu[i];
    const ei = nestedFit.eta[i];
    const resid = y[i] - mi;
    const vi = Math.max(dist.variance(mi, aux), 1e-15);
    const d1 = linkObj.dmu(ei, mi, aux);

    const uScalar = a * (resid / vi) * d1;
    const wE = a * (d1 * d1) / vi;
    const xi = X[i];
    for (let j = 0; j < pFull; j++) {
      const xij = xi[largerIndices[j]];
      U[j] += uScalar * xij;
      for (let k = j; k < pFull; k++) {
        I[j][k] += wE * xij * xi[largerIndices[k]];
      }
    }
  }
  for (let j = 0; j < pFull; j++) {
    for (let k = 0; k < j; k++) I[j][k] = I[k][j];
  }
  const invI = safeInvert(I);
  const tmp = matVecMul(invI, U);
  let scoreStat = 0;
  for (let j = 0; j < pFull; j++) scoreStat += U[j] * tmp[j];
  scoreStat = Math.max(scoreStat / Math.max(phiFull, 1e-12), 0);

  return { stat: scoreStat, df, p: chiSquarePValue(scoreStat, df) };
}

/**
 * Computes Type I and/or Type III Tests of Model Effects (Wald, Likelihood Ratio, or Score)
 * plus Contrast Coefficient (L) Matrices for each effect.
 */
export function computeModelEffectTests(dataset, fullFit, vceResult, options = {}) {
  const {
    effectType = "type3",     // "type1" | "type3" | "both"
    effectTest = "wald",      // "wald" | "lr" | "score"
    smallSample = false
  } = options;

  const { keptIndices, beta, phi, dfResid } = fullFit;
  const { cov } = vceResult;
  const p = keptIndices.length;

  // Map full column index -> position in keptIndices
  const colToPos = new Map();
  keptIndices.forEach((cIdx, pos) => colToPos.set(cIdx, pos));

  const type3Rows = [];
  const type1Rows = [];
  const lMatrices = [];

  // ---- TYPE III EFFECTS ----
  if (effectType === "type3" || effectType === "both") {
    for (const term of dataset.termSpecs) {
      const activePositions = term.colIndices
        .map((cIdx) => colToPos.get(cIdx))
        .filter((pos) => pos !== undefined);

      const df = activePositions.length;
      if (df === 0) {
        type3Rows.push({
          source: term.label,
          stat: NaN,
          df: 0,
          df2: smallSample ? dfResid : null,
          p: NaN,
          testType: effectTest
        });
        continue;
      }

      // Build L contrast matrix (df x p)
      const L = activePositions.map((pos) => {
        const row = new Array(p).fill(0);
        row[pos] = 1;
        return row;
      });
      lMatrices.push({
        source: term.label,
        paramNames: keptIndices.map((cIdx) => dataset.colMeta[cIdx].paramLabel),
        L
      });

      if (effectTest === "wald") {
        const w = waldContrastTest(beta, cov, L, smallSample, dfResid);
        type3Rows.push({
          source: term.label,
          stat: w.stat,
          df: w.df,
          df2: w.df2,
          p: w.p,
          testType: "wald"
        });
      } else {
        // Reduced model omitting this term's active columns
        const dropSet = new Set(term.colIndices);
        const reducedCols = keptIndices.filter((cIdx) => !dropSet.has(cIdx));
        const redOpts = {
          ...options,
          scaleMethod: "fixed",
          fixedScale: phi,
          nbMethod: "fixed",
          nbFixedAlpha: fullFit.nbAlpha ?? (options.nbFixedAlpha ?? 1.0)
        };
        const redFit = fitGlzModel(dataset, redOpts, reducedCols);

        if (effectTest === "lr") {
          // Scaled LR chi-square = (D_red - D_full) / phi (exact for canonical/fixed scale & quasi-likelihood)
          const lrChi = Math.max((redFit.deviance - fullFit.deviance) / Math.max(phi, 1e-12), 0);
          if (smallSample) {
            const fVal = lrChi / df;
            type3Rows.push({ source: term.label, stat: fVal, df, df2: dfResid, p: fPValue(fVal, df, dfResid), testType: "lr" });
          } else {
            type3Rows.push({ source: term.label, stat: lrChi, df, df2: null, p: chiSquarePValue(lrChi, df), testType: "lr" });
          }
        } else {
          // Score test (SAS PROC GENMOD)
          const sc = computeNestedScoreTest(dataset, keptIndices, redFit.keptIndices, redFit, options, phi);
          if (smallSample) {
            const fVal = sc.stat / Math.max(sc.df, 1);
            type3Rows.push({ source: term.label, stat: fVal, df: sc.df, df2: dfResid, p: fPValue(fVal, sc.df, dfResid), testType: "score" });
          } else {
            type3Rows.push({ source: term.label, stat: sc.stat, df: sc.df, df2: null, p: sc.p, testType: "score" });
          }
        }
      }
    }
  }

  // ---- TYPE I (SEQUENTIAL) EFFECTS ----
  if (effectType === "type1" || effectType === "both") {
    const seqOpts = {
      ...options,
      scaleMethod: "fixed",
      fixedScale: phi,
      nbMethod: "fixed",
      nbFixedAlpha: fullFit.nbAlpha ?? (options.nbFixedAlpha ?? 1.0)
    };

    let prevCols = [];
    let prevFit = fitGlzModel(dataset, seqOpts, []);

    for (const term of dataset.termSpecs) {
      const termKept = term.colIndices.filter((cIdx) => colToPos.has(cIdx));
      const df = termKept.length;
      if (df === 0) {
        type1Rows.push({ source: term.label, stat: NaN, df: 0, df2: smallSample ? dfResid : null, p: NaN, testType: effectTest });
        continue;
      }

      const nextCols = [...prevCols, ...termKept];
      const nextFit = fitGlzModel(dataset, seqOpts, nextCols);

      if (effectTest === "wald") {
        // Sequential Wald on the newly entered block within nextFit
        const nextVce = computeGlzVce(dataset, nextFit, vceResult.vceType);
        const pNext = nextFit.keptIndices.length;
        const addedStart = pNext - df;
        const Lseq = [];
        for (let r = 0; r < df; r++) {
          const row = new Array(pNext).fill(0);
          row[addedStart + r] = 1;
          Lseq.push(row);
        }
        const w = waldContrastTest(nextFit.beta, nextVce.cov, Lseq, smallSample, dfResid);
        type1Rows.push({ source: term.label, stat: w.stat, df: w.df, df2: w.df2, p: w.p, testType: "wald" });
      } else if (effectTest === "lr") {
        const lrChi = Math.max((prevFit.deviance - nextFit.deviance) / Math.max(phi, 1e-12), 0);
        if (smallSample) {
          const fVal = lrChi / df;
          type1Rows.push({ source: term.label, stat: fVal, df, df2: dfResid, p: fPValue(fVal, df, dfResid), testType: "lr" });
        } else {
          type1Rows.push({ source: term.label, stat: lrChi, df, df2: null, p: chiSquarePValue(lrChi, df), testType: "lr" });
        }
      } else {
        const sc = computeNestedScoreTest(dataset, nextFit.keptIndices, prevFit.keptIndices, prevFit, options, phi);
        if (smallSample) {
          const fVal = sc.stat / Math.max(sc.df, 1);
          type1Rows.push({ source: term.label, stat: fVal, df: sc.df, df2: dfResid, p: fPValue(fVal, sc.df, dfResid), testType: "score" });
        } else {
          type1Rows.push({ source: term.label, stat: sc.stat, df: sc.df, df2: null, p: sc.p, testType: "score" });
        }
      }

      prevCols = nextCols;
      prevFit = nextFit;
    }
  }

  return { type3Rows, type1Rows, lMatrices };
}

/* ============================================================================
 * 8. PROFILE LIKELIHOOD CONFIDENCE INTERVALS (LRCI) & PARAMETER TABLE
 * ========================================================================== */

/**
 * Computes Profile Likelihood CI for parameter at reduced position `pos`
 * by fixing beta[pos] = val (via offset shift) and optimizing remaining parameters.
 */
function computeProfileCiForParam(dataset, fullFit, pos, se, ciLevel, options) {
  const { keptIndices, beta, deviance, phi } = fullFit;
  const p = keptIndices.length;
  const colIdx = keptIndices[pos];
  const alpha = 1 - ciLevel / 100;
  const targetDelta = chiSquareQuantile(1 - alpha, 1) * Math.max(phi, 1e-12);
  const targetDev = deviance + targetDelta;

  const otherIndices = keptIndices.filter((_, idx) => idx !== pos);
  const bHat = beta[pos];

  const profileDev = (val) => {
    // Shift offset by X[:, colIdx] * val and refit on otherIndices
    const shiftedOffset = dataset.offset.map((o, i) => o + dataset.X[i][colIdx] * val);
    const modDs = { ...dataset, offset: shiftedOffset };
    const betaInitOther = beta.filter((_, idx) => idx !== pos);
    const fitRes = fitGlzCoreFixedAlpha(modDs, otherIndices, {
      distribution: fullFit.distribution,
      link: fullFit.link,
      method: "fisher",
      maxIter: 35,
      maxStepHalving: 8,
      paramTol: 1e-5,
      llTol: 1e-6,
      aux: fullFit.aux,
      betaInit: betaInitOther
    });
    return fitRes.deviance;
  };

  const zCrit = normalQuantile(1 - alpha / 2);
  const stepBase = Math.max(se || 0.1, 1e-4);

  const solveSide = (dir) => {
    let lo = bHat;
    let hi = bHat + dir * zCrit * stepBase * 1.15;
    let dHi = profileDev(hi);

    // Expand bracket if needed
    let expand = 0;
    while (dHi < targetDev && expand < 8) {
      lo = hi;
      hi = bHat + dir * zCrit * stepBase * (1.5 + expand * 1.5);
      dHi = profileDev(hi);
      expand += 1;
    }
    if (!Number.isFinite(dHi) || dHi < targetDev) {
      return bHat + dir * zCrit * stepBase;
    }
    // Bisection (18 iterations -> ~1e-5 relative accuracy)
    let a = lo;
    let b = hi;
    for (let it = 0; it < 18; it++) {
      const mid = 0.5 * (a + b);
      const dMid = profileDev(mid);
      if (!Number.isFinite(dMid) || dMid > targetDev) {
        b = mid;
      } else {
        a = mid;
      }
      if (Math.abs(b - a) < 1e-5 * Math.max(1, Math.abs(bHat))) break;
    }
    return 0.5 * (a + b);
  };

  return {
    lower: solveSide(-1),
    upper: solveSide(1)
  };
}

/**
 * Builds complete APA Parameter Estimates rows (including aliased/redundant parameters,
 * Exp(B) + CI, Wald or Profile Likelihood CI, z/Wald or t inference, plus Scale & NB Alpha rows).
 */
export function buildParameterEstimates(dataset, fullFit, vceResult, options = {}) {
  const {
    ciLevel = 95,
    ciType = "wald",      // "wald" | "profile"
    smallSample = false
  } = options;

  const { keptIndices, betaFull, isAliasedFull, dfResid, phi, phiSe, nbAlpha, nbAlphaSe } = fullFit;
  const { cov } = vceResult;
  const alpha = 1 - ciLevel / 100;
  const crit = smallSample ? studentTQuantile(1 - alpha / 2, dfResid) : normalQuantile(1 - alpha / 2);

  const colToPos = new Map();
  keptIndices.forEach((cIdx, pos) => colToPos.set(cIdx, pos));

  const rows = [];
  for (let cIdx = 0; cIdx < dataset.pFull; cIdx++) {
    const meta = dataset.colMeta[cIdx];
    const aliased = isAliasedFull[cIdx];

    if (aliased) {
      rows.push({
        parameter: meta.paramLabel,
        term: meta.termLabel,
        b: 0,
        se: null,
        ciLower: null,
        ciUpper: null,
        stat: null,
        df: 0,
        p: null,
        expB: 1,
        expLower: null,
        expUpper: null,
        aliased: true
      });
      continue;
    }

    const pos = colToPos.get(cIdx);
    const b = betaFull[cIdx];
    const vDiag = cov[pos] ? cov[pos][pos] : NaN;
    const se = Number.isFinite(vDiag) && vDiag >= 0 ? Math.sqrt(vDiag) : NaN;

    let ciLower = b - crit * se;
    let ciUpper = b + crit * se;
    if (ciType === "profile" && Number.isFinite(se) && se > 0) {
      const prof = computeProfileCiForParam(dataset, fullFit, pos, se, ciLevel, options);
      ciLower = prof.lower;
      ciUpper = prof.upper;
    }

    const ratio = se > 0 ? b / se : NaN;
    const stat = smallSample ? ratio : (ratio * ratio);
    const p = smallSample
      ? studentTPValueTwoTailed(ratio, dfResid)
      : chiSquarePValue(ratio * ratio, 1);

    const safeExp = (x) => (Number.isFinite(x) ? Math.exp(Math.max(-50, Math.min(50, x))) : null);

    rows.push({
      parameter: meta.paramLabel,
      term: meta.termLabel,
      b,
      se,
      ciLower,
      ciUpper,
      stat,
      df: 1,
      p,
      expB: safeExp(b),
      expLower: safeExp(ciLower),
      expUpper: safeExp(ciUpper),
      aliased: false
    });
  }

  // Scale parameter row (SPSS GENLIN convention)
  const scaleCiLow = phiSe !== null ? Math.max(0, phi - normalQuantile(1 - alpha / 2) * phiSe) : null;
  const scaleCiHigh = phiSe !== null ? phi + normalQuantile(1 - alpha / 2) * phiSe : null;
  rows.push({
    parameter: `(Scale) [${fullFit.scaleMethod.toUpperCase()}]`,
    term: "(Scale)",
    b: phi,
    se: phiSe,
    ciLower: scaleCiLow,
    ciUpper: scaleCiHigh,
    stat: null,
    df: null,
    p: null,
    expB: null,
    expLower: null,
    expUpper: null,
    isAuxRow: true
  });

  // Negative Binomial dispersion row (if NB2)
  if (fullFit.distribution === "negbin") {
    const aCiLow = nbAlphaSe !== null ? Math.max(0, nbAlpha - normalQuantile(1 - alpha / 2) * nbAlphaSe) : null;
    const aCiHigh = nbAlphaSe !== null ? nbAlpha + normalQuantile(1 - alpha / 2) * nbAlphaSe : null;
    rows.push({
      parameter: `(Negative binomial) [${fullFit.nbMethod.toUpperCase()}]`,
      term: "(Negative binomial)",
      b: nbAlpha,
      se: nbAlphaSe,
      ciLower: aCiLow,
      ciUpper: aCiHigh,
      stat: null,
      df: null,
      p: null,
      expB: null,
      expLower: null,
      expUpper: null,
      isAuxRow: true
    });
  }

  return rows;
}

/* ============================================================================
 * 9. WEIGHTED COLLINEARITY DIAGNOSTICS (VIF / GVIF / TOLERANCE)
 * ========================================================================== */

/**
 * Computes car::vif generalized VIF (GVIF) using weighted covariance matrix of predictors (X^T W X).
 */
export function computeGlzGvif(dataset, fullFit) {
  const { keptIndices, fisherInfo } = fullFit;
  const colToPos = new Map();
  keptIndices.forEach((cIdx, pos) => colToPos.set(cIdx, pos));

  const nonInterceptTerms = dataset.termSpecs.filter((t) => !t.isIntercept);
  const nonInterceptPos = [];
  for (const pos of keptIndices.keys()) {
    const cIdx = keptIndices[pos];
    if (!dataset.colMeta[cIdx].isIntercept) nonInterceptPos.push(pos);
  }
  const m = nonInterceptPos.length;
  if (m < 2) return [];

  // Obtain covariance of non-intercept betas from inverse Fisher Info
  const invI = safeInvert(fisherInfo);
  const V = Array.from({ length: m }, (_, a) =>
    Array.from({ length: m }, (_, b) => invI[nonInterceptPos[a]][nonInterceptPos[b]])
  );

  // Convert V to correlation matrix R
  const sd = V.map((row, i) => Math.sqrt(Math.max(row[i], 1e-15)));
  const R = Array.from({ length: m }, (_, a) =>
    Array.from({ length: m }, (_, b) => V[a][b] / (sd[a] * sd[b]))
  );
  const detR = symmetricDeterminant(R);
  if (detR <= 1e-14) return [];

  const posToSub = new Map();
  nonInterceptPos.forEach((pos, idx) => posToSub.set(pos, idx));

  const results = [];
  for (const term of nonInterceptTerms) {
    const subIdx = term.colIndices
      .map((cIdx) => colToPos.get(cIdx))
      .filter((pos) => pos !== undefined && posToSub.has(pos))
      .map((pos) => posToSub.get(pos));

    const df = subIdx.length;
    if (df === 0) continue;

    const compIdx = [];
    const subSet = new Set(subIdx);
    for (let i = 0; i < m; i++) {
      if (!subSet.has(i)) compIdx.push(i);
    }

    const R11 = subIdx.map((a) => subIdx.map((b) => R[a][b]));
    const R22 = compIdx.map((a) => compIdx.map((b) => R[a][b]));
    const det11 = symmetricDeterminant(R11);
    const det22 = compIdx.length > 0 ? symmetricDeterminant(R22) : 1;
    const gvif = Math.max(1, (det11 * det22) / detR);
    const gvifAdj = Math.pow(gvif, 1 / (2 * df));
    const tolerance = 1 / (gvifAdj * gvifAdj);

    results.push({
      term: term.label,
      df,
      gvif,
      gvifAdj,
      vifEquiv: gvifAdj * gvifAdj,
      tolerance
    });
  }
  return results;
}

/* ============================================================================
 * 10. ESTIMATED MARGINAL MEANS (EM MEANS) & PAIRWISE / CONTRAST COMPARISONS
 * ========================================================================== */

/**
 * Adjusts an array of raw p-values using SPSS GENLIN multiple comparison procedures:
 * "lsd" | "bonferroni" | "holm" (Sequential Bonferroni) | "sidak" | "sequential_sidak"
 */
export function adjustMultiplePValues(rawPs, method = "lsd") {
  const m = rawPs.length;
  if (m === 0 || method === "lsd") return rawPs.slice();

  if (method === "bonferroni") {
    return rawPs.map((p) => Math.min(1, p * m));
  }
  if (method === "sidak") {
    return rawPs.map((p) => Math.min(1, 1 - Math.pow(1 - Math.min(Math.max(p, 0), 1), m)));
  }

  // Step-down sequential adjustments (Holm / Sequential Sidak)
  const indexed = rawPs.map((p, idx) => ({ p: Math.min(Math.max(p, 0), 1), idx }));
  indexed.sort((a, b) => a.p - b.p);
  const out = new Array(m);
  let runningMax = 0;

  for (let k = 0; k < m; k++) {
    const rem = m - k;
    let adj = method === "holm"
      ? indexed[k].p * rem
      : 1 - Math.pow(1 - indexed[k].p, rem);
    adj = Math.min(1, Math.max(runningMax, adj));
    runningMax = adj;
    out[indexed[k].idx] = adj;
  }
  return out;
}

/**
 * Builds contrast pairs/vectors among k EM Means cells for contrast types:
 * "pairwise" | "simple" | "deviation" | "difference" | "helmert" | "repeated" | "polynomial"
 */
function buildEmMeansContrasts(cells, contrastType = "pairwise") {
  const k = cells.length;
  const contrasts = [];
  if (k < 2 || contrastType === "none") return contrasts;

  if (contrastType === "pairwise") {
    for (let i = 0; i < k; i++) {
      for (let j = i + 1; j < k; j++) {
        const w = new Array(k).fill(0);
        w[i] = 1;
        w[j] = -1;
        contrasts.push({ labelI: cells[i].cellLabel, labelJ: cells[j].cellLabel, weights: w });
      }
    }
    return contrasts;
  }

  if (contrastType === "simple") {
    const ref = k - 1;
    for (let i = 0; i < k - 1; i++) {
      const w = new Array(k).fill(0);
      w[i] = 1;
      w[ref] = -1;
      contrasts.push({ labelI: cells[i].cellLabel, labelJ: cells[ref].cellLabel, weights: w });
    }
    return contrasts;
  }

  if (contrastType === "deviation") {
    for (let i = 0; i < k - 1; i++) {
      const w = new Array(k).fill(-1 / k);
      w[i] = 1 - 1 / k;
      contrasts.push({ labelI: cells[i].cellLabel, labelJ: "Grand Mean", weights: w });
    }
    return contrasts;
  }

  if (contrastType === "difference") {
    for (let i = 1; i < k; i++) {
      const w = new Array(k).fill(0);
      for (let j = 0; j < i; j++) w[j] = -1 / i;
      w[i] = 1;
      contrasts.push({ labelI: cells[i].cellLabel, labelJ: "Previous Levels", weights: w });
    }
    return contrasts;
  }

  if (contrastType === "helmert") {
    for (let i = 0; i < k - 1; i++) {
      const w = new Array(k).fill(0);
      w[i] = 1;
      const rem = k - i - 1;
      for (let j = i + 1; j < k; j++) w[j] = -1 / rem;
      contrasts.push({ labelI: cells[i].cellLabel, labelJ: "Later Levels", weights: w });
    }
    return contrasts;
  }

  if (contrastType === "repeated") {
    for (let i = 0; i < k - 1; i++) {
      const w = new Array(k).fill(0);
      w[i] = 1;
      w[i + 1] = -1;
      contrasts.push({ labelI: cells[i].cellLabel, labelJ: cells[i + 1].cellLabel, weights: w });
    }
    return contrasts;
  }

  if (contrastType === "polynomial") {
    const { C, labels } = buildFactorContrastMatrix(cells.map((c) => c.cellLabel), "polynomial");
    for (let col = 0; col < k - 1; col++) {
      const w = Array.from({ length: k }, (_, r) => C[r][col]);
      contrasts.push({ labelI: labels[col], labelJ: "0", weights: w });
    }
    return contrasts;
  }

  return contrasts;
}

/**
 * Computes Balanced Estimated Marginal Means for all main factors and any 2-way factor interactions
 * present in the model (SPSS GENLIN EMMEANS parity).
 */
export function computeGlzEmMeans(dataset, fullFit, vceResult, options = {}) {
  const {
    scale = "response",          // "response" | "linear"
    contrastType = "pairwise",   // "none" | "pairwise" | "simple" | "deviation" | "difference" | "helmert" | "repeated" | "polynomial"
    adjustment = "bonferroni",   // "lsd" | "bonferroni" | "holm" | "sidak" | "sequential_sidak"
    ciLevel = 95,
    smallSample = false
  } = options;

  const { factors, factorInfo, covariates, covCols, offset, obsWeights, evaluateDesignRow } = dataset;
  const { keptIndices, beta, dfResid, link, aux } = fullFit;
  const { cov } = vceResult;
  const linkObj = GLZ_LINKS[link];

  if (factors.length === 0 || keptIndices.length === 0) return [];

  // Weighted sample means of covariates & offset
  let wSum = 0;
  for (let i = 0; i < dataset.n; i++) wSum += obsWeights[i];
  const covMeans = {};
  for (const cv of covariates) {
    let s = 0;
    for (let i = 0; i < dataset.n; i++) s += obsWeights[i] * covCols[cv][i];
    covMeans[cv] = s / wSum;
  }
  let meanOffset = 0;
  for (let i = 0; i < dataset.n; i++) meanOffset += obsWeights[i] * offset[i];
  meanOffset /= wSum;

  const alpha = 1 - ciLevel / 100;
  const crit = smallSample ? studentTQuantile(1 - alpha / 2, dfResid) : normalQuantile(1 - alpha / 2);

  // Target factor specs: every single factor + every 2-way factor interaction in termSpecs
  const targetGroups = factors.map((f) => [f]);
  const factorSet = new Set(factors);
  for (const t of dataset.termSpecs) {
    if (t.vars.length === 2 && factorSet.has(t.vars[0]) && factorSet.has(t.vars[1])) {
      targetGroups.push(t.vars.slice());
    }
  }

  const allResults = [];

  for (const groupVars of targetGroups) {
    const groupLabel = groupVars.join(" * ");
    const groupSet = new Set(groupVars);

    // Balanced equal weights for all factors NOT in groupVars
    const baseFactorMap = {};
    for (const fn of factors) {
      if (!groupSet.has(fn)) {
        const k = factorInfo[fn].levels.length;
        baseFactorMap[fn] = new Array(k).fill(1 / k);
      }
    }

    // Build cell combinations for groupVars
    let cellCombos = [{}];
    for (const gv of groupVars) {
      const k = factorInfo[gv].levels.length;
      const next = [];
      for (const combo of cellCombos) {
        for (let l = 0; l < k; l++) {
          next.push({ ...combo, [gv]: l });
        }
      }
      cellCombos = next;
    }

    const cells = cellCombos.map((combo) => {
      const fMap = { ...baseFactorMap, ...combo };
      const xFull = evaluateDesignRow(fMap, covMeans);
      const xRed = keptIndices.map((cIdx) => xFull[cIdx]);

      let eta = meanOffset;
      for (let j = 0; j < xRed.length; j++) eta += xRed[j] * beta[j];
      const Vx = matVecMul(cov, xRed);
      let varEta = 0;
      for (let j = 0; j < xRed.length; j++) varEta += xRed[j] * Vx[j];
      const seEta = Math.sqrt(Math.max(varEta, 0));

      const muRes = linkObj.inv(eta, aux);
      const mu = muRes.mu;
      const dmu = linkObj.dmu(eta, mu, aux);
      const seMu = Math.abs(dmu) * seEta;

      let estimate = eta;
      let se = seEta;
      let ciLower = eta - crit * seEta;
      let ciUpper = eta + crit * seEta;

      if (scale === "response") {
        estimate = mu;
        se = seMu;
        // Transform Wald CI endpoints from linear predictor scale (SPSS GENLIN standard — guarantees valid bounds)
        const loInv = linkObj.inv(eta - crit * seEta, aux);
        const hiInv = linkObj.inv(eta + crit * seEta, aux);
        if (!loInv.invalid && !hiInv.invalid && Number.isFinite(loInv.mu) && Number.isFinite(hiInv.mu)) {
          ciLower = Math.min(loInv.mu, hiInv.mu);
          ciUpper = Math.max(loInv.mu, hiInv.mu);
        } else {
          ciLower = mu - crit * seMu;
          ciUpper = mu + crit * seMu;
        }
      }

      const cellLabel = groupVars.map((gv) => factorInfo[gv].displayLabels[combo[gv]]).join(" | ");
      return {
        groupLabel,
        cellLabel,
        combo,
        xRed,
        eta,
        seEta,
        mu,
        dmu,
        seMu,
        estimate,
        se,
        ciLower,
        ciUpper
      };
    });

    // Contrasts / Pairwise comparisons
    const contrastDefs = buildEmMeansContrasts(cells, contrastType);
    const rawComparisons = contrastDefs.map((cd) => {
      const pLen = keptIndices.length;
      let diff = 0;
      const grad = new Array(pLen).fill(0);

      for (let c = 0; c < cells.length; c++) {
        const wc = cd.weights[c];
        if (wc === 0) continue;
        if (scale === "response") {
          diff += wc * cells[c].mu;
          const mult = wc * cells[c].dmu;
          for (let j = 0; j < pLen; j++) grad[j] += mult * cells[c].xRed[j];
        } else {
          diff += wc * cells[c].eta;
          for (let j = 0; j < pLen; j++) grad[j] += wc * cells[c].xRed[j];
        }
      }

      const Vg = matVecMul(cov, grad);
      let varDiff = 0;
      for (let j = 0; j < pLen; j++) varDiff += grad[j] * Vg[j];
      const seDiff = Math.sqrt(Math.max(varDiff, 0));

      const ratio = seDiff > 1e-15 ? diff / seDiff : NaN;
      const rawP = smallSample
        ? studentTPValueTwoTailed(ratio, dfResid)
        : chiSquarePValue(ratio * ratio, 1);

      return {
        groupLabel,
        labelI: cd.labelI,
        labelJ: cd.labelJ,
        diff,
        se: seDiff,
        rawP,
        stat: smallSample ? ratio : (ratio * ratio)
      };
    });

    // Apply multiple-comparison adjustment & adjusted CI critical value
    const adjPs = adjustMultiplePValues(rawComparisons.map((c) => c.rawP), adjustment);
    const mComp = Math.max(rawComparisons.length, 1);
    let adjAlpha = alpha;
    if (adjustment === "bonferroni" || adjustment === "holm") {
      adjAlpha = alpha / mComp;
    } else if (adjustment === "sidak" || adjustment === "sequential_sidak") {
      adjAlpha = 1 - Math.pow(1 - alpha, 1 / mComp);
    }
    const critAdj = smallSample
      ? studentTQuantile(1 - adjAlpha / 2, dfResid)
      : normalQuantile(1 - adjAlpha / 2);

    const comparisons = rawComparisons.map((c, idx) => ({
      ...c,
      p: adjPs[idx],
      ciLower: c.diff - critAdj * c.se,
      ciUpper: c.diff + critAdj * c.se
    }));

    allResults.push({
      groupLabel,
      groupVars,
      scale,
      contrastType,
      adjustment,
      cells,
      comparisons
    });
  }

  return allResults;
}

/* ============================================================================
 * 11. MARGINAL EFFECTS: AME & MEM WITH DELTA-METHOD SE (STATA MARGINS)
 * ========================================================================== */

/**
 * Computes Average Marginal Effects (AME) or Marginal Effects at Means (MEM)
 * on the response scale E[Y|X] with Delta-Method Standard Errors.
 */
export function computeGlzMarginalEffects(dataset, fullFit, vceResult, options = {}) {
  const {
    type = "ame",       // "ame" | "mem"
    ciLevel = 95,
    smallSample = false
  } = options;

  const { n, factors, factorInfo, covariates, covCols, offset, obsWeights, evaluateDesignRow } = dataset;
  const { keptIndices, beta, dfResid, link, aux } = fullFit;
  const { cov } = vceResult;
  const linkObj = GLZ_LINKS[link];
  const p = keptIndices.length;

  if (p === 0) return [];

  let wSum = 0;
  for (let i = 0; i < n; i++) wSum += obsWeights[i];

  // Prepare evaluation rows: either all n observations (AME) or 1 representative mean observation (MEM)
  let evalRows = [];
  if (type === "mem") {
    const covMeans = {};
    for (const cv of covariates) {
      let s = 0;
      for (let i = 0; i < n; i++) s += obsWeights[i] * covCols[cv][i];
      covMeans[cv] = s / wSum;
    }
    const factorMeans = {};
    for (const fn of factors) {
      const k = factorInfo[fn].levels.length;
      const props = new Array(k).fill(0);
      for (let i = 0; i < n; i++) props[factorInfo[fn].idxCol[i]] += obsWeights[i] / wSum;
      factorMeans[fn] = props;
    }
    let offMean = 0;
    for (let i = 0; i < n; i++) offMean += obsWeights[i] * offset[i];
    offMean /= wSum;
    evalRows = [{ covVals: covMeans, facVals: factorMeans, off: offMean, weight: 1.0 }];
  } else {
    evalRows = Array.from({ length: n }, (_, i) => {
      const covVals = {};
      for (const cv of covariates) covVals[cv] = covCols[cv][i];
      const facVals = {};
      for (const fn of factors) facVals[fn] = factorInfo[fn].idxCol[i];
      return { covVals, facVals, off: offset[i], weight: obsWeights[i] / wSum };
    });
  }

  const alpha = 1 - ciLevel / 100;
  const crit = smallSample ? studentTQuantile(1 - alpha / 2, dfResid) : normalQuantile(1 - alpha / 2);

  // Predict E[Y] for a given beta vector and design row
  const predictMu = (betaVec, xFull, offVal) => {
    let eta = offVal;
    for (let j = 0; j < p; j++) eta += xFull[keptIndices[j]] * betaVec[j];
    return linkObj.inv(eta, aux).mu;
  };

  // Compute numerical Delta-Method SE for any scalar functional g(beta)
  const deltaMethodSe = (fnOfBeta) => {
    const grad = new Array(p);
    for (let j = 0; j < p; j++) {
      const h = 1e-6 * Math.max(1, Math.abs(beta[j]));
      const bPlus = beta.slice();
      const bMinus = beta.slice();
      bPlus[j] += h;
      bMinus[j] -= h;
      grad[j] = (fnOfBeta(bPlus) - fnOfBeta(bMinus)) / (2 * h);
    }
    const Vg = matVecMul(cov, grad);
    let v = 0;
    for (let j = 0; j < p; j++) v += grad[j] * Vg[j];
    return Math.sqrt(Math.max(v, 0));
  };

  const results = [];

  // 1. Covariates: continuous derivative dE[Y]/dx via central difference
  for (const cv of covariates) {
    let meanX = 0;
    for (let i = 0; i < n; i++) meanX += obsWeights[i] * covCols[cv][i];
    meanX /= wSum;
    let varX = 0;
    for (let i = 0; i < n; i++) {
      const d = covCols[cv][i] - meanX;
      varX += obsWeights[i] * d * d;
    }
    const dx = Math.max(1e-5 * Math.sqrt(varX / wSum), 1e-6);

    // Precompute X(x + dx) and X(x - dx) for all evalRows
    const xPlusList = evalRows.map((row) =>
      evaluateDesignRow(row.facVals, { ...row.covVals, [cv]: row.covVals[cv] + dx })
    );
    const xMinusList = evalRows.map((row) =>
      evaluateDesignRow(row.facVals, { ...row.covVals, [cv]: row.covVals[cv] - dx })
    );

    const evalMe = (bVec) => {
      let acc = 0;
      for (let i = 0; i < evalRows.length; i++) {
        const muP = predictMu(bVec, xPlusList[i], evalRows[i].off);
        const muM = predictMu(bVec, xMinusList[i], evalRows[i].off);
        acc += evalRows[i].weight * ((muP - muM) / (2 * dx));
      }
      return acc;
    };

    const me = evalMe(beta);
    const se = deltaMethodSe(evalMe);
    const stat = se > 1e-15 ? me / se : NaN;
    const pVal = smallSample ? studentTPValueTwoTailed(stat, dfResid) : chiSquarePValue(stat * stat, 1);

    results.push({
      variable: cv,
      contrast: "dy/dx",
      estimate: me,
      se,
      stat,
      p: pVal,
      ciLower: me - crit * se,
      ciUpper: me + crit * se
    });
  }

  // 2. Factors: discrete change E[Y|level l] - E[Y|ref]
  for (const fn of factors) {
    const info = factorInfo[fn];
    const k = info.levels.length;
    const refIdx = info.reference === "first" ? 0 : k - 1;

    const xRefList = evalRows.map((row) =>
      evaluateDesignRow({ ...row.facVals, [fn]: refIdx }, row.covVals)
    );

    for (let l = 0; l < k; l++) {
      if (l === refIdx) continue;
      const xLvlList = evalRows.map((row) =>
        evaluateDesignRow({ ...row.facVals, [fn]: l }, row.covVals)
      );

      const evalDiff = (bVec) => {
        let acc = 0;
        for (let i = 0; i < evalRows.length; i++) {
          const muL = predictMu(bVec, xLvlList[i], evalRows[i].off);
          const muR = predictMu(bVec, xRefList[i], evalRows[i].off);
          acc += evalRows[i].weight * (muL - muR);
        }
        return acc;
      };

      const me = evalDiff(beta);
      const se = deltaMethodSe(evalDiff);
      const stat = se > 1e-15 ? me / se : NaN;
      const pVal = smallSample ? studentTPValueTwoTailed(stat, dfResid) : chiSquarePValue(stat * stat, 1);

      results.push({
        variable: fn,
        contrast: `${info.displayLabels[l]} vs. ${info.displayLabels[refIdx]}`,
        estimate: me,
        se,
        stat,
        p: pVal,
        ciLower: me - crit * se,
        ciUpper: me + crit * se
      });
    }
  }

  return results;
}

/**
 * js/modules/regression/multinomialRegression.js
 * =============================================================================
 * SAT Module: Multinomial Logistic Regression
 * Engine: js-worker (Vanilla JS Analytical MLE via multinomialCore.js)
 * UI: Custom Panel (Checkbox-First + Color-Coded Scale Badges + 1-Block Stepwise)
 * =============================================================================
 */

import {
  MULTINOMIAL_CONTRASTS,
  createTermDescriptor,
  buildFullFactorialTerms,
  prepareMultinomialDataset,
  assembleDesignMatrix,
  fitMultinomialModel,
  computeNullModel,
  computeMultinomialVce,
  runStepwiseSelection,
  computeGlobalTests,
  buildParameterEstimates,
  computeEffectTests,
  computeMultinomialGvif,
  computeMarginalEffects
} from './multinomialCore.js';

import {
  computeCovariatePatternGoF,
  computeFagerlandHosmerGoF,
  computeIiaTests,
  computeCombineCategoriesTest,
  computeClassificationAndCalibration,
  buildOddsRatioForestPlotSVG,
  buildPredictedProbPlotSVG,
  buildMultiClassRocSVG
} from './multinomialDiagnostics.js';

// =============================================================================
// 1. UI HELPERS (SCALE BADGES & TERM MANIPULATION — WORKER-SAFE)
// =============================================================================

function getScaleBadgeMeta(vMeta) {
  const measure = (vMeta && vMeta.measure) ? String(vMeta.measure).toLowerCase() : 'scale';
  if (measure === 'scale') {
    return { text: 'Scale', bg: '#dbeafe', fg: '#1d4ed8', border: '#93c5fd' };
  }
  if (measure === 'ordinal') {
    return { text: 'Ord', bg: '#ede9fe', fg: '#6d28d9', border: '#c4b5fd' };
  }
  const uniq = Number(vMeta && vMeta.uniqueCount) || 0;
  if (uniq > 2) {
    return { text: 'Mult', bg: '#fef3c7', fg: '#b45309', border: '#fcd34d' };
  }
  return { text: 'Nom', bg: '#dcfce7', fg: '#15803d', border: '#86efac' };
}

function createBadgeEl(doc, vMeta) {
  const b = getScaleBadgeMeta(vMeta);
  const span = doc.createElement('span');
  span.textContent = b.text;
  span.style.cssText = [
    `display:inline-block`,
    `font-size:10px`,
    `font-weight:700`,
    `padding:1px 5px`,
    `border-radius:4px`,
    `background:${b.bg}`,
    `color:${b.fg}`,
    `border:1px solid ${b.border}`,
    `flex-shrink:0`,
    `line-height:1.3`
  ].join(';');
  return span;
}

function canonicalTermKey(termStr) {
  return String(termStr || '')
    .split('*')
    .map((s) => s.trim())
    .filter(Boolean)
    .sort()
    .join('*');
}

function formatTermDisplay(termStr) {
  return String(termStr || '')
    .split('*')
    .map((s) => s.trim())
    .filter(Boolean)
    .join(' * ');
}

function ensureCustomState(config) {
  if (!config.custom || typeof config.custom !== 'object') {
    config.custom = {
      dependent: null,
      categoryOrder: 'ascending',
      refMode: 'last',
      customRef: '',
      factors: [],
      covariates: [],
      modelMode: 'main_effects', // 'main_effects' | 'full_factorial' | 'custom'
      forcedTerms: [],
      stepwiseTerms: [],
      stepwiseMethod: 'forward_entry',
      weightVar: null,
      weightType: 'fweight',
      clusterVar: null
    };
  }
  const c = config.custom;
  if (!Array.isArray(c.factors)) c.factors = [];
  if (!Array.isArray(c.covariates)) c.covariates = [];
  if (!Array.isArray(c.forcedTerms)) c.forcedTerms = [];
  if (!Array.isArray(c.stepwiseTerms)) c.stepwiseTerms = [];
  if (!c.categoryOrder) c.categoryOrder = 'ascending';
  if (!c.refMode) c.refMode = 'last';
  if (c.customRef === undefined || c.customRef === null) c.customRef = '';
  if (!c.modelMode) c.modelMode = 'main_effects';
  if (!c.stepwiseMethod) c.stepwiseMethod = 'forward_entry';
  if (!c.weightType) c.weightType = 'fweight';
  return c;
}

function resolveModelTermLists(custom) {
  const factors = custom.factors || [];
  const covariates = custom.covariates || [];
  const factorSet = new Set(factors);
  const covSet = new Set(covariates);

  if (custom.modelMode === 'full_factorial') {
    return {
      forcedTerms: buildFullFactorialTerms(factors, covariates, 3),
      stepwiseTerms: []
    };
  }

  if (custom.modelMode === 'custom') {
    const forced = [];
    const seenForced = new Set();
    for (let i = 0; i < custom.forcedTerms.length; i++) {
      const d = createTermDescriptor(custom.forcedTerms[i], factorSet, covSet);
      if (d && !seenForced.has(d.id)) {
        seenForced.add(d.id);
        forced.push(d);
      }
    }
    const stepwise = [];
    const seenStep = new Set();
    for (let i = 0; i < custom.stepwiseTerms.length; i++) {
      const d = createTermDescriptor(custom.stepwiseTerms[i], factorSet, covSet);
      if (d && !seenForced.has(d.id) && !seenStep.has(d.id)) {
        seenStep.add(d.id);
        stepwise.push(d);
      }
    }
    return { forcedTerms: forced, stepwiseTerms: stepwise };
  }

  // Default: Main Effects (all factors + all covariates as forced main effects)
  const mainTerms = [];
  for (let i = 0; i < factors.length; i++) {
    const d = createTermDescriptor([factors[i]], factorSet, covSet);
    if (d) mainTerms.push(d);
  }
  for (let i = 0; i < covariates.length; i++) {
    const d = createTermDescriptor([covariates[i]], factorSet, covSet);
    if (d) mainTerms.push(d);
  }
  return { forcedTerms: mainTerms, stepwiseTerms: [] };
}

// =============================================================================
// 2. MODULE EXPORT (SAT CONTRACT v1.9)
// =============================================================================

export default {
  meta: {
    id: 'multinomial-regression',
    name: 'Multinomial Logistic Regression',
    category: 'regression',
    engine: 'js-worker',
    requiresData: true,
    version: '1.0.0',
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: 'Estimation & Variance',
      collapsed: false,
      items: [
        { id: 'includeIntercept', type: 'checkbox', label: 'Include intercept in model', default: true },
        {
          id: 'contrastType',
          type: 'select',
          label: 'Factor contrast coding',
          default: 'indicator_last',
          choices: MULTINOMIAL_CONTRASTS.map((c) => ({ value: c.id, label: c.label }))
        },
        {
          id: 'vceType',
          type: 'select',
          label: 'Variance / SE estimator',
          default: 'conventional',
          choices: [
            { value: 'conventional', label: 'Conventional (Fisher Info — SPSS/JASP)' },
            { value: 'hc0', label: 'Robust HC0 (Huber-White Asymptotic)' },
            { value: 'hc1', label: 'Robust HC1 (STATA vce(robust))' },
            { value: 'cluster', label: 'Cluster-Robust SE (STATA vce(cluster))' }
          ]
        },
        {
          id: 'dispersionScale',
          type: 'select',
          label: 'Dispersion scaling (SPSS NOMREG)',
          default: 'none',
          choices: [
            { value: 'none', label: 'None (Scale = 1)' },
            { value: 'deviance', label: 'Deviance (D / df)' },
            { value: 'pearson', label: 'Pearson Chi-Square (X² / df)' },
            { value: 'fixed', label: 'Fixed value' }
          ]
        },
        {
          id: 'fixedScaleValue',
          type: 'number',
          label: 'Fixed dispersion value',
          default: 1.0,
          min: 0.001,
          max: 1000,
          step: 0.1
        },
        {
          id: 'maxIter',
          type: 'number',
          label: 'Maximum MLE iterations',
          default: 100,
          min: 10,
          max: 500,
          step: 10
        }
      ]
    },
    {
      group: 'Stepwise Criteria (SPSS NOMREG)',
      collapsed: true,
      items: [
        {
          id: 'stepEntryTest',
          type: 'select',
          label: 'Entry test statistic',
          default: 'lr',
          choices: [
            { value: 'lr', label: 'Likelihood Ratio (LR — SPSS Default)' },
            { value: 'score', label: 'Score Test (Rao Score)' }
          ]
        },
        {
          id: 'stepRemovalTest',
          type: 'select',
          label: 'Removal test statistic',
          default: 'lr',
          choices: [
            { value: 'lr', label: 'Likelihood Ratio (LR — SPSS Default)' },
            { value: 'wald', label: 'Wald Test' }
          ]
        },
        { id: 'stepPin', type: 'number', label: 'Entry probability (PIN)', default: 0.05, min: 0.0001, max: 0.99, step: 0.01 },
        { id: 'stepPout', type: 'number', label: 'Removal probability (POUT)', default: 0.10, min: 0.0001, max: 0.99, step: 0.01 },
        { id: 'stepHierarchyEnable', type: 'checkbox', label: 'Hierarchically constrain entry & removal', default: true },
        {
          id: 'stepHierarchyMode',
          type: 'select',
          label: 'Hierarchy rule',
          default: 'include_covariates',
          dependsOn: 'stepHierarchyEnable',
          choices: [
            { value: 'include_covariates', label: 'Include covariates (SPSS SINGLE)' },
            { value: 'exclude_covariates', label: 'Exclude covariates (SPSS SFACTOR)' },
            { value: 'containment', label: 'Containment (SPSS CONTAINMENT)' }
          ]
        },
        { id: 'stepMinEffects', type: 'number', label: 'Minimum stepped effects', default: 0, min: 0, max: 100, step: 1 },
        { id: 'stepMaxEffects', type: 'number', label: 'Maximum stepped effects (0 = unlimited)', default: 0, min: 0, max: 100, step: 1 }
      ]
    },
    {
      group: 'Model Fit & Classification',
      collapsed: false,
      items: [
        { id: 'showCaseSummary', type: 'checkbox', label: 'Case Processing Summary', default: true },
        { id: 'showModelFit', type: 'checkbox', label: 'Model Fitting Information (-2LL, LR, AIC, BIC)', default: true },
        { id: 'showPseudoR2', type: 'checkbox', label: 'Pseudo R-Square (Cox & Snell, Nagelkerke, McFadden)', default: true },
        { id: 'showGlobalScoreWald', type: 'checkbox', label: 'Global Score & Wald Tests (SAS / STATA)', default: false },
        { id: 'showCovPatternGoF', type: 'checkbox', label: 'Goodness-of-Fit (Pearson & Deviance)', default: false },
        { id: 'showFagerlandHosmer', type: 'checkbox', label: 'Fagerland-Hosmer Multinomial GoF (mlogitgof)', default: false },
        { id: 'fhGroups', type: 'number', label: 'Fagerland-Hosmer groups (g)', default: 10, min: 3, max: 20, step: 1, dependsOn: 'showFagerlandHosmer' },
        { id: 'showClassification', type: 'checkbox', label: 'Classification Table, Unweighted Kappa & F1', default: false },
        { id: 'showCalibrationMetrics', type: 'checkbox', label: 'Brier Score, Log-Loss, Adj. Count R² & ROC AUC', default: false },
        { id: 'showSubpopTable', type: 'checkbox', label: 'Cell Probabilities by Subpopulation (CELLPROB)', default: false }
      ]
    },
    {
      group: 'Parameters & Marginal Effects',
      collapsed: false,
      items: [
        { id: 'showLrt', type: 'checkbox', label: 'Likelihood Ratio Tests (Type III)', default: true },
        { id: 'showOmnibusWald', type: 'checkbox', label: 'Omnibus Wald Tests per Effect (STATA)', default: false },
        { id: 'showParams', type: 'checkbox', label: 'Parameter Estimates (B, SE, Wald, Sig., Exp(B))', default: true },
        { id: 'showExpBCi', type: 'checkbox', label: 'Confidence Interval for Exp(B)', default: true, dependsOn: 'showParams' },
        { id: 'ciLevel', type: 'number', label: 'Confidence interval (%)', default: 95, min: 50, max: 99.9, step: 0.5, dependsOn: 'showParams' },
        { id: 'showZAndBCi', type: 'checkbox', label: 'Include z-statistic & CI for B (log-odds)', default: false, dependsOn: 'showParams' },
        { id: 'showGvif', type: 'checkbox', label: 'Multicollinearity Diagnostics (GVIF & Tolerance)', default: false },
        { id: 'showAme', type: 'checkbox', label: 'Average Marginal Effects (AME + Delta-Method SE)', default: false },
        { id: 'showMem', type: 'checkbox', label: 'Marginal Effects & Predicted Probs at Means (MEM)', default: false }
      ]
    },
    {
      group: 'Assumptions & Diagnostics',
      collapsed: true,
      items: [
        { id: 'showIiaTests', type: 'checkbox', label: 'IIA Tests (Hausman-McFadden & SUEST Robust)', default: false },
        { id: 'showCombineCategories', type: 'checkbox', label: 'Wald Test for Combining Outcome Categories', default: false },
        { id: 'showCovMatrix', type: 'checkbox', label: 'Asymptotic Covariance Matrix', default: false },
        { id: 'showCorrMatrix', type: 'checkbox', label: 'Asymptotic Correlation Matrix', default: false },
        { id: 'showIterHistory', type: 'checkbox', label: 'Iteration History', default: false }
      ]
    },
    {
      group: 'Plots (SVG)',
      collapsed: true,
      items: [
        { id: 'plotForest', type: 'checkbox', label: 'Exp(B) / Relative Risk Ratio Forest Plot', default: false },
        { id: 'plotPredProb', type: 'checkbox', label: 'Predicted Probability Profile Plot', default: false },
        { id: 'plotRoc', type: 'checkbox', label: 'Multi-Class OvR ROC Curves', default: false }
      ]
    }
  ],

  // ---------------------------------------------------------------------------
  // CUSTOM PANEL LIFECYCLE HOOKS (SPEC.md v1.9 Section 7.2)
  // ---------------------------------------------------------------------------

  getDefaultCustomConfig() {
    return {
      dependent: null,
      categoryOrder: 'ascending',
      refMode: 'last',
      customRef: '',
      factors: [],
      covariates: [],
      modelMode: 'main_effects',
      forcedTerms: [],
      stepwiseTerms: [],
      stepwiseMethod: 'forward_entry',
      weightVar: null,
      weightType: 'fweight',
      clusterVar: null
    };
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustomState(config);
    if (c.dependent === oldName) c.dependent = newName;
    if (c.weightVar === oldName) c.weightVar = newName;
    if (c.clusterVar === oldName) c.clusterVar = newName;
    c.factors = c.factors.map((v) => (v === oldName ? newName : v));
    c.covariates = c.covariates.map((v) => (v === oldName ? newName : v));

    const renameTerm = (tStr) =>
      String(tStr)
        .split('*')
        .map((p) => (p.trim() === oldName ? newName : p.trim()))
        .join('*');

    c.forcedTerms = c.forcedTerms.map(renameTerm);
    c.stepwiseTerms = c.stepwiseTerms.map(renameTerm);
  },

  onDataMutated(config, variables) {
    const c = ensureCustomState(config);
    const validMap = new Map((variables || []).map((v) => [v.name, v]));

    if (c.dependent && !validMap.has(c.dependent)) c.dependent = null;
    if (c.weightVar && (!validMap.has(c.weightVar) || validMap.get(c.weightVar).dataType !== 'number')) {
      c.weightVar = null;
    }
    if (c.clusterVar && !validMap.has(c.clusterVar)) c.clusterVar = null;

    c.factors = c.factors.filter((v) => validMap.has(v));
    c.covariates = c.covariates.filter((v) => validMap.has(v) && validMap.get(v).dataType === 'number');

    const predSet = new Set([...c.factors, ...c.covariates]);
    const keepTerm = (tStr) => {
      const parts = String(tStr).split('*').map((s) => s.trim()).filter(Boolean);
      return parts.length > 0 && parts.every((p) => predSet.has(p));
    };
    c.forcedTerms = c.forcedTerms.filter(keepTerm);
    c.stepwiseTerms = c.stepwiseTerms.filter(keepTerm);
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    const doc = mountEl.ownerDocument;
    const c = ensureCustomState(config);
    const varList = variables || [];
    const varMap = new Map(varList.map((v) => [v.name, v]));

    mountEl.innerHTML = '';

    // Persistent checkbox selection state on mountEl
    if (!(mountEl._satMultiChecked instanceof Set)) {
      mountEl._satMultiChecked = new Set();
    }
    const checkedSet = mountEl._satMultiChecked;

    // Assigned set for Available Variables exclusion
    const assignedSet = new Set();
    if (c.dependent) assignedSet.add(c.dependent);
    c.factors.forEach((v) => assignedSet.add(v));
    c.covariates.forEach((v) => assignedSet.add(v));
    if (c.weightVar) assignedSet.add(c.weightVar);
    if (c.clusterVar) assignedSet.add(c.clusterVar);

    const availableVars = varList.filter((v) => !assignedSet.has(v.name));
    const availNameSet = new Set(availableVars.map((v) => v.name));
    for (const k of Array.from(checkedSet)) {
      if (!availNameSet.has(k)) checkedSet.delete(k);
    }

    const wrap = doc.createElement('div');
    wrap.style.cssText = 'display:flex; flex-direction:column; gap:10px; font-size:12px;';

    // Helper: clean up terms when predictors change
    const pruneTerms = () => {
      const predSet = new Set([...c.factors, ...c.covariates]);
      const validTerm = (t) => t.split('*').every((p) => predSet.has(p.trim()));
      c.forcedTerms = c.forcedTerms.filter(validTerm);
      c.stepwiseTerms = c.stepwiseTerms.filter(validTerm);
    };

    const notifyChange = () => {
      if (typeof clearErrors === 'function') clearErrors();
      rerender();
    };

    // -------------------------------------------------------------------------
    // A. AVAILABLE VARIABLES (Checkbox-First + Color-Coded Badges)
    // -------------------------------------------------------------------------
    const availBox = doc.createElement('div');
    availBox.style.cssText = 'border:1px solid #cbd5e1; border-radius:6px; background:#f8fafc; padding:8px;';

    const availHdr = doc.createElement('div');
    availHdr.style.cssText = 'display:flex; align-items:center; justify-content:space-between; margin-bottom:6px; gap:6px;';
    const availTitle = doc.createElement('span');
    availTitle.textContent = 'Available Variables';
    availTitle.style.cssText = 'font-weight:700; color:#1e293b; font-size:11.5px;';

    const availMeta = doc.createElement('div');
    availMeta.style.cssText = 'display:flex; align-items:center; gap:6px;';

    const selCountBadge = doc.createElement('span');
    selCountBadge.style.cssText = 'font-size:10.5px; color:#1d4ed8; font-weight:600;';

    const clearBtn = doc.createElement('button');
    clearBtn.type = 'button';
    clearBtn.textContent = 'Clear';
    clearBtn.style.cssText = 'font-size:10.5px; padding:2px 6px; border:1px solid #cbd5e1; border-radius:4px; background:#fff; color:#475569; cursor:pointer;';

    availMeta.appendChild(selCountBadge);
    availMeta.appendChild(clearBtn);
    availHdr.appendChild(availTitle);
    availHdr.appendChild(availMeta);
    availBox.appendChild(availHdr);

    const listBox = doc.createElement('div');
    listBox.style.cssText = 'max-height:155px; overflow-y:auto; background:#fff; border:1px solid #e2e8f0; border-radius:4px; padding:3px;';

    const addButtons = [];
    const syncActionButtons = () => {
      const nSel = checkedSet.size;
      selCountBadge.textContent = `${nSel} selected`;
      clearBtn.disabled = nSel === 0;
      clearBtn.style.opacity = nSel === 0 ? '0.5' : '1';
      for (let i = 0; i < addButtons.length; i++) {
        const { btn, single } = addButtons[i];
        const ok = single ? (nSel === 1) : (nSel >= 1);
        btn.disabled = !ok;
        btn.style.opacity = ok ? '1' : '0.45';
        btn.style.cursor = ok ? 'pointer' : 'not-allowed';
      }
    };

    clearBtn.addEventListener('click', () => {
      checkedSet.clear();
      rerender();
    });

    if (availableVars.length === 0) {
      const emptyMsg = doc.createElement('div');
      emptyMsg.textContent = 'All variables assigned';
      emptyMsg.style.cssText = 'padding:10px; text-align:center; color:#94a3b8; font-style:italic; font-size:11px;';
      listBox.appendChild(emptyMsg);
    } else {
      for (let i = 0; i < availableVars.length; i++) {
        const v = availableVars[i];
        const row = doc.createElement('label');
        row.style.cssText = [
          'display:flex',
          'align-items:center',
          'gap:6px',
          'padding:4px 6px',
          'border-radius:4px',
          'cursor:pointer',
          'user-select:none',
          checkedSet.has(v.name) ? 'background:#eff6ff' : 'background:transparent'
        ].join(';');

        const chk = doc.createElement('input');
        chk.type = 'checkbox';
        chk.checked = checkedSet.has(v.name);
        chk.style.cssText = 'margin:0; cursor:pointer; accent-color:#2563eb; flex-shrink:0;';

        chk.addEventListener('change', () => {
          if (chk.checked) checkedSet.add(v.name);
          else checkedSet.delete(v.name);
          row.style.background = chk.checked ? '#eff6ff' : 'transparent';
          syncActionButtons();
        });

        const badge = createBadgeEl(doc, v);
        const nameSpan = doc.createElement('span');
        nameSpan.textContent = v.name;
        nameSpan.title = v.name;
        nameSpan.style.cssText = 'flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#0f172a; font-size:11.5px;';

        row.appendChild(chk);
        row.appendChild(badge);
        row.appendChild(nameSpan);
        listBox.appendChild(row);
      }
    }

    availBox.appendChild(listBox);
    wrap.appendChild(availBox);

    // Helper: build a styled slot card
    const buildSlotCard = ({ title, subtitle, single, items, accentColor, onAdd, onRemove, extraContent }) => {
      const card = doc.createElement('div');
      card.style.cssText = `border:1px solid #cbd5e1; border-left:3px solid ${accentColor}; border-radius:6px; background:#fff; padding:7px 8px;`;

      const hdr = doc.createElement('div');
      hdr.style.cssText = 'display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:5px;';

      const titleWrap = doc.createElement('div');
      titleWrap.style.cssText = 'min-width:0;';
      const tEl = doc.createElement('div');
      tEl.textContent = title;
      tEl.style.cssText = 'font-weight:700; font-size:11.5px; color:#1e293b;';
      titleWrap.appendChild(tEl);
      if (subtitle) {
        const sEl = doc.createElement('div');
        sEl.textContent = subtitle;
        sEl.style.cssText = 'font-size:10px; color:#64748b;';
        titleWrap.appendChild(sEl);
      }

      const addBtn = doc.createElement('button');
      addBtn.type = 'button';
      addBtn.textContent = '+ Add';
      addBtn.style.cssText = 'font-size:10.5px; font-weight:600; padding:3px 8px; border:1px solid #93c5fd; border-radius:4px; background:#eff6ff; color:#1d4ed8; flex-shrink:0;';
      addBtn.addEventListener('click', () => {
        const picked = Array.from(checkedSet);
        if (picked.length === 0) return;
        if (single && picked.length !== 1) return;
        onAdd(picked);
      });
      addButtons.push({ btn: addBtn, single });

      hdr.appendChild(titleWrap);
      hdr.appendChild(addBtn);
      card.appendChild(hdr);

      const chipWrap = doc.createElement('div');
      chipWrap.style.cssText = 'display:flex; flex-wrap:wrap; gap:5px; min-height:24px; align-items:center;';

      if (items.length === 0) {
        const ph = doc.createElement('span');
        ph.textContent = single ? 'Check 1 variable and click + Add' : 'Check variable(s) and click + Add';
        ph.style.cssText = 'font-size:10.5px; color:#94a3b8; font-style:italic;';
        chipWrap.appendChild(ph);
      } else {
        for (let i = 0; i < items.length; i++) {
          const vn = items[i];
          const vMeta = varMap.get(vn);
          const chip = doc.createElement('span');
          chip.style.cssText = 'display:inline-flex; align-items:center; gap:4px; padding:2px 6px; border-radius:4px; background:#f1f5f9; border:1px solid #cbd5e1; max-width:100%;';
          if (vMeta) chip.appendChild(createBadgeEl(doc, vMeta));

          const txt = doc.createElement('span');
          txt.textContent = vn;
          txt.style.cssText = 'font-size:11px; color:#0f172a; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;';

          const rm = doc.createElement('button');
          rm.type = 'button';
          rm.textContent = '×';
          rm.title = `Remove ${vn}`;
          rm.style.cssText = 'border:none; background:transparent; color:#64748b; font-weight:700; cursor:pointer; padding:0 2px; font-size:13px; line-height:1;';
          rm.addEventListener('click', () => onRemove(vn));

          chip.appendChild(txt);
          chip.appendChild(rm);
          chipWrap.appendChild(chip);
        }
      }

      card.appendChild(chipWrap);
      if (extraContent) card.appendChild(extraContent);
      return card;
    };

    // -------------------------------------------------------------------------
    // B. DEPENDENT VARIABLE + CATEGORY ORDER & REFERENCE PICKER
    // -------------------------------------------------------------------------
    const depExtra = doc.createElement('div');
    depExtra.style.cssText = 'margin-top:7px; padding-top:7px; border-top:1px dashed #e2e8f0; display:grid; grid-template-columns:1fr 1fr; gap:6px;';

    const orderWrap = doc.createElement('div');
    const orderLbl = doc.createElement('label');
    orderLbl.textContent = 'Category Order';
    orderLbl.style.cssText = 'display:block; font-size:10px; font-weight:600; color:#475569; margin-bottom:2px;';
    const orderSel = doc.createElement('select');
    orderSel.style.cssText = 'width:100%; font-size:11px; padding:3px 5px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
    [
      { v: 'ascending', l: 'Ascending' },
      { v: 'descending', l: 'Descending' }
    ].forEach((o) => {
      const opt = doc.createElement('option');
      opt.value = o.v;
      opt.textContent = o.l;
      if (c.categoryOrder === o.v) opt.selected = true;
      orderSel.appendChild(opt);
    });
    orderSel.addEventListener('change', () => {
      c.categoryOrder = orderSel.value;
      notifyChange();
    });
    orderWrap.appendChild(orderLbl);
    orderWrap.appendChild(orderSel);

    const refWrap = doc.createElement('div');
    const refLbl = doc.createElement('label');
    refLbl.textContent = 'Reference Category';
    refLbl.style.cssText = 'display:block; font-size:10px; font-weight:600; color:#475569; margin-bottom:2px;';
    const refSel = doc.createElement('select');
    refSel.style.cssText = 'width:100%; font-size:11px; padding:3px 5px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
    [
      { v: 'last', l: 'Last (SPSS Default)' },
      { v: 'first', l: 'First (R Default)' },
      { v: 'most_frequent', l: 'Most Frequent (STATA)' },
      { v: 'custom', l: 'Custom Value...' }
    ].forEach((o) => {
      const opt = doc.createElement('option');
      opt.value = o.v;
      opt.textContent = o.l;
      if (c.refMode === o.v) opt.selected = true;
      refSel.appendChild(opt);
    });
    refSel.addEventListener('change', () => {
      c.refMode = refSel.value;
      notifyChange();
    });
    refWrap.appendChild(refLbl);
    refWrap.appendChild(refSel);

    depExtra.appendChild(orderWrap);
    depExtra.appendChild(refWrap);

    if (c.refMode === 'custom') {
      const customWrap = doc.createElement('div');
      customWrap.style.cssText = 'grid-column:1 / -1;';
      const depMeta = c.dependent ? varMap.get(c.dependent) : null;
      const valLabels = (depMeta && depMeta.valueLabels) ? depMeta.valueLabels : {};
      const labelKeys = Object.keys(valLabels);

      const customLbl = doc.createElement('label');
      customLbl.textContent = 'Custom Reference Value (raw code or category text)';
      customLbl.style.cssText = 'display:block; font-size:10px; font-weight:600; color:#475569; margin-bottom:2px;';
      customWrap.appendChild(customLbl);

      if (labelKeys.length > 0) {
        const custSel = doc.createElement('select');
        custSel.style.cssText = 'width:100%; font-size:11px; padding:3px 5px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
        const blankOpt = doc.createElement('option');
        blankOpt.value = '';
        blankOpt.textContent = '-- Select value label code --';
        custSel.appendChild(blankOpt);
        labelKeys.forEach((k) => {
          const opt = doc.createElement('option');
          opt.value = k;
          opt.textContent = `${k} (${valLabels[k]})`;
          if (String(c.customRef) === String(k)) opt.selected = true;
          custSel.appendChild(opt);
        });
        custSel.addEventListener('change', () => {
          c.customRef = custSel.value;
          notifyChange();
        });
        customWrap.appendChild(custSel);
      } else {
        const custInp = doc.createElement('input');
        custInp.type = 'text';
        custInp.value = c.customRef;
        custInp.placeholder = 'e.g., 1 or Control';
        custInp.style.cssText = 'width:100%; box-sizing:border-box; font-size:11px; padding:4px 6px; border:1px solid #cbd5e1; border-radius:4px;';
        custInp.addEventListener('input', () => {
          c.customRef = custInp.value;
          if (typeof clearErrors === 'function') clearErrors();
        });
        customWrap.appendChild(custInp);
      }
      depExtra.appendChild(customWrap);
    }

    wrap.appendChild(buildSlotCard({
      title: 'Dependent Variable (Nominal / Multinomial)',
      subtitle: 'Required: 1 categorical variable (≥ 2 categories)',
      single: true,
      items: c.dependent ? [c.dependent] : [],
      accentColor: '#dc2626',
      extraContent: depExtra,
      onAdd: ([vName]) => {
        c.dependent = vName;
        checkedSet.delete(vName);
        notifyChange();
      },
      onRemove: () => {
        c.dependent = null;
        notifyChange();
      }
    }));

    // -------------------------------------------------------------------------
    // C. FACTORS & COVARIATES SLOTS
    // -------------------------------------------------------------------------
    wrap.appendChild(buildSlotCard({
      title: 'Factors (Categorical Predictors)',
      subtitle: 'Coded using selected SPSS Factor Contrast scheme',
      single: false,
      items: c.factors,
      accentColor: '#7c3aed',
      onAdd: (picked) => {
        picked.forEach((vn) => {
          if (!c.factors.includes(vn)) c.factors.push(vn);
          checkedSet.delete(vn);
        });
        notifyChange();
      },
      onRemove: (vn) => {
        c.factors = c.factors.filter((x) => x !== vn);
        pruneTerms();
        notifyChange();
      }
    }));

    wrap.appendChild(buildSlotCard({
      title: 'Covariates (Scale Predictors)',
      subtitle: 'Numeric continuous predictors',
      single: false,
      items: c.covariates,
      accentColor: '#2563eb',
      onAdd: (picked) => {
        const nonNum = picked.filter((vn) => {
          const vm = varMap.get(vn);
          return !vm || vm.dataType !== 'number';
        });
        if (nonNum.length > 0 && typeof toast === 'function') {
          toast(`Skipped non-numeric variable(s) for Covariates: ${nonNum.join(', ')}`, 'warning');
        }
        picked.forEach((vn) => {
          const vm = varMap.get(vn);
          if (vm && vm.dataType === 'number' && !c.covariates.includes(vn)) {
            c.covariates.push(vn);
            checkedSet.delete(vn);
          }
        });
        notifyChange();
      },
      onRemove: (vn) => {
        c.covariates = c.covariates.filter((x) => x !== vn);
        pruneTerms();
        notifyChange();
      }
    }));

    // -------------------------------------------------------------------------
    // D. MODEL SPECIFICATION & 1-BLOCK STEPWISE BUILDER (SPSS NOMREG)
    // -------------------------------------------------------------------------
    const modelCard = doc.createElement('div');
    modelCard.style.cssText = 'border:1px solid #cbd5e1; border-left:3px solid #0f766e; border-radius:6px; background:#fff; padding:8px;';

    const mTitle = doc.createElement('div');
    mTitle.textContent = 'Model Terms & 1-Block Stepwise (SPSS NOMREG)';
    mTitle.style.cssText = 'font-weight:700; font-size:11.5px; color:#1e293b; margin-bottom:6px;';
    modelCard.appendChild(mTitle);

    const modeSel = doc.createElement('select');
    modeSel.style.cssText = 'width:100%; font-size:11px; padding:4px 6px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
    [
      { v: 'main_effects', l: 'Main Effects (SPSS Default)' },
      { v: 'full_factorial', l: 'Full Factorial (Main Effects + Factor Interactions)' },
      { v: 'custom', l: 'Custom / Stepwise (Forced Entry + Stepwise Terms)' }
    ].forEach((o) => {
      const opt = doc.createElement('option');
      opt.value = o.v;
      opt.textContent = o.l;
      if (c.modelMode === o.v) opt.selected = true;
      modeSel.appendChild(opt);
    });
    modeSel.addEventListener('change', () => {
      c.modelMode = modeSel.value;
      // Pre-populate forcedTerms with current main effects on first switch to custom if both empty
      if (c.modelMode === 'custom' && c.forcedTerms.length === 0 && c.stepwiseTerms.length === 0) {
        c.forcedTerms = [...c.factors, ...c.covariates];
      }
      notifyChange();
    });
    modelCard.appendChild(modeSel);

    if (c.modelMode === 'custom') {
      const allPreds = [...c.factors, ...c.covariates];
      const customBox = doc.createElement('div');
      customBox.style.cssText = 'margin-top:8px; display:flex; flex-direction:column; gap:7px;';

      if (allPreds.length === 0) {
        const hint = doc.createElement('div');
        hint.textContent = 'Add Factors or Covariates above to build Forced/Stepwise terms and interactions.';
        hint.style.cssText = 'font-size:10.5px; color:#94a3b8; font-style:italic;';
        customBox.appendChild(hint);
      } else {
        // Term builder row (main effect or a*b interaction)
        const builderRow = doc.createElement('div');
        builderRow.style.cssText = 'background:#f8fafc; border:1px solid #e2e8f0; border-radius:5px; padding:6px; display:flex; flex-direction:column; gap:5px;';

        const bLbl = doc.createElement('div');
        bLbl.textContent = 'Build Term (Main Effect or Interaction a * b)';
        bLbl.style.cssText = 'font-size:10.5px; font-weight:600; color:#334155;';
        builderRow.appendChild(bLbl);

        const selGrid = doc.createElement('div');
        selGrid.style.cssText = 'display:grid; grid-template-columns:1fr 1fr; gap:5px;';

        const selA = doc.createElement('select');
        selA.style.cssText = 'width:100%; font-size:11px; padding:3px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
        allPreds.forEach((p) => {
          const opt = doc.createElement('option');
          opt.value = p;
          opt.textContent = p;
          selA.appendChild(opt);
        });

        const selB = doc.createElement('select');
        selB.style.cssText = 'width:100%; font-size:11px; padding:3px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
        const noneOpt = doc.createElement('option');
        noneOpt.value = '';
        noneOpt.textContent = '(Main effect only)';
        selB.appendChild(noneOpt);
        allPreds.forEach((p) => {
          const opt = doc.createElement('option');
          opt.value = p;
          opt.textContent = `* ${p}`;
          selB.appendChild(opt);
        });

        selGrid.appendChild(selA);
        selGrid.appendChild(selB);
        builderRow.appendChild(selGrid);

        const addTermTo = (targetArrName) => {
          const a = selA.value;
          const b = selB.value;
          if (!a) return;
          if (b && b === a) {
            if (typeof toast === 'function') toast('Select two different variables for an interaction term.', 'warning');
            return;
          }
          const rawTerm = b ? `${a}*${b}` : a;
          const key = canonicalTermKey(rawTerm);
          const inForced = c.forcedTerms.some((t) => canonicalTermKey(t) === key);
          const inStep = c.stepwiseTerms.some((t) => canonicalTermKey(t) === key);
          if (inForced || inStep) {
            if (typeof toast === 'function') toast(`Term "${formatTermDisplay(rawTerm)}" is already listed.`, 'info');
            return;
          }
          c[targetArrName].push(rawTerm);
          notifyChange();
        };

        const btnRow = doc.createElement('div');
        btnRow.style.cssText = 'display:flex; gap:5px; flex-wrap:wrap;';

        const mkMiniBtn = (label, bg, fg, border, handler) => {
          const b = doc.createElement('button');
          b.type = 'button';
          b.textContent = label;
          b.style.cssText = `flex:1; font-size:10.5px; font-weight:600; padding:3px 6px; border:1px solid ${border}; border-radius:4px; background:${bg}; color:${fg}; cursor:pointer;`;
          b.addEventListener('click', handler);
          return b;
        };

        btnRow.appendChild(mkMiniBtn('+ Forced Term', '#ecfdf5', '#047857', '#6ee7b7', () => addTermTo('forcedTerms')));
        btnRow.appendChild(mkMiniBtn('+ Stepwise Term', '#fffbeb', '#b45309', '#fcd34d', () => addTermTo('stepwiseTerms')));
        builderRow.appendChild(btnRow);

        const quickRow = doc.createElement('div');
        quickRow.style.cssText = 'display:flex; gap:5px;';
        quickRow.appendChild(mkMiniBtn('All Mains → Forced', '#f1f5f9', '#334155', '#cbd5e1', () => {
          c.forcedTerms = allPreds.slice();
          c.stepwiseTerms = c.stepwiseTerms.filter((t) => !c.forcedTerms.some((f) => canonicalTermKey(f) === canonicalTermKey(t)));
          notifyChange();
        }));
        quickRow.appendChild(mkMiniBtn('All Mains → Stepwise', '#f1f5f9', '#334155', '#cbd5e1', () => {
          c.forcedTerms = [];
          c.stepwiseTerms = allPreds.slice();
          notifyChange();
        }));
        builderRow.appendChild(quickRow);
        customBox.appendChild(builderRow);

        // Render Forced Terms & Stepwise Terms chips
        const renderTermList = (label, arrKey, pillBg, pillBorder, pillFg) => {
          const box = doc.createElement('div');
          box.style.cssText = 'border:1px solid #e2e8f0; border-radius:5px; padding:6px; background:#fff;';
          const lbl = doc.createElement('div');
          lbl.textContent = `${label} (${c[arrKey].length})`;
          lbl.style.cssText = 'font-size:10.5px; font-weight:700; color:#334155; margin-bottom:4px;';
          box.appendChild(lbl);

          const chips = doc.createElement('div');
          chips.style.cssText = 'display:flex; flex-wrap:wrap; gap:4px; min-height:20px;';
          if (c[arrKey].length === 0) {
            const em = doc.createElement('span');
            em.textContent = 'None';
            em.style.cssText = 'font-size:10px; color:#94a3b8; font-style:italic;';
            chips.appendChild(em);
          } else {
            c[arrKey].forEach((tStr, idx) => {
              const sp = doc.createElement('span');
              sp.style.cssText = `display:inline-flex; align-items:center; gap:4px; padding:2px 6px; border-radius:4px; background:${pillBg}; border:1px solid ${pillBorder}; color:${pillFg}; font-size:10.5px; font-weight:600;`;
              const tx = doc.createElement('span');
              tx.textContent = formatTermDisplay(tStr);
              const rm = doc.createElement('button');
              rm.type = 'button';
              rm.textContent = '×';
              rm.style.cssText = `border:none; background:transparent; color:${pillFg}; cursor:pointer; font-weight:700; padding:0 1px;`;
              rm.addEventListener('click', () => {
                c[arrKey].splice(idx, 1);
                notifyChange();
              });
              sp.appendChild(tx);
              sp.appendChild(rm);
              chips.appendChild(sp);
            });
          }
          box.appendChild(chips);
          return box;
        };

        customBox.appendChild(renderTermList('Forced Entry Terms', 'forcedTerms', '#ecfdf5', '#a7f3d0', '#065f46'));
        customBox.appendChild(renderTermList('Stepwise Candidate Terms', 'stepwiseTerms', '#fffbeb', '#fde68a', '#92400e'));

        // Stepwise Method selector
        const methWrap = doc.createElement('div');
        const methLbl = doc.createElement('label');
        methLbl.textContent = 'Stepwise Method';
        methLbl.style.cssText = 'display:block; font-size:10.5px; font-weight:600; color:#475569; margin-bottom:2px;';
        const methSel = doc.createElement('select');
        methSel.style.cssText = 'width:100%; font-size:11px; padding:4px 6px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
        [
          { v: 'forward_entry', l: 'Forward Entry' },
          { v: 'backward_elimination', l: 'Backward Elimination' },
          { v: 'forward_stepwise', l: 'Forward Stepwise' },
          { v: 'backward_stepwise', l: 'Backward Stepwise' }
        ].forEach((o) => {
          const opt = doc.createElement('option');
          opt.value = o.v;
          opt.textContent = o.l;
          if (c.stepwiseMethod === o.v) opt.selected = true;
          methSel.appendChild(opt);
        });
        methSel.addEventListener('change', () => {
          c.stepwiseMethod = methSel.value;
          notifyChange();
        });
        methWrap.appendChild(methLbl);
        methWrap.appendChild(methSel);
        customBox.appendChild(methWrap);
      }

      modelCard.appendChild(customBox);
    }

    wrap.appendChild(modelCard);

    // -------------------------------------------------------------------------
    // E. OPTIONAL WEIGHT & CLUSTER VARIABLE SLOTS
    // -------------------------------------------------------------------------
    const weightExtra = doc.createElement('div');
    if (c.weightVar) {
      weightExtra.style.cssText = 'margin-top:6px; padding-top:6px; border-top:1px dashed #e2e8f0;';
      const wLbl = doc.createElement('label');
      wLbl.textContent = 'Weight Type';
      wLbl.style.cssText = 'display:block; font-size:10px; font-weight:600; color:#475569; margin-bottom:2px;';
      const wSel = doc.createElement('select');
      wSel.style.cssText = 'width:100%; font-size:11px; padding:3px 5px; border:1px solid #cbd5e1; border-radius:4px; background:#fff;';
      [
        { v: 'fweight', l: 'Frequency / Case Weight (SPSS WEIGHT BY)' },
        { v: 'pweight', l: 'Sampling Weight (STATA pweight — Sandwich SE)' }
      ].forEach((o) => {
        const opt = doc.createElement('option');
        opt.value = o.v;
        opt.textContent = o.l;
        if (c.weightType === o.v) opt.selected = true;
        wSel.appendChild(opt);
      });
      wSel.addEventListener('change', () => {
        c.weightType = wSel.value;
        notifyChange();
      });
      weightExtra.appendChild(wLbl);
      weightExtra.appendChild(wSel);
    }

    wrap.appendChild(buildSlotCard({
      title: 'Weight Variable (Optional)',
      subtitle: 'Positive numeric weights (cases with weight ≤ 0 excluded)',
      single: true,
      items: c.weightVar ? [c.weightVar] : [],
      accentColor: '#64748b',
      extraContent: c.weightVar ? weightExtra : null,
      onAdd: ([vName]) => {
        const vm = varMap.get(vName);
        if (!vm || vm.dataType !== 'number') {
          if (typeof toast === 'function') toast('Weight variable must be numeric.', 'warning');
          return;
        }
        c.weightVar = vName;
        checkedSet.delete(vName);
        notifyChange();
      },
      onRemove: () => {
        c.weightVar = null;
        notifyChange();
      }
    }));

    wrap.appendChild(buildSlotCard({
      title: 'Cluster Variable (Optional)',
      subtitle: 'Required when Variance / SE Estimator is set to Cluster-Robust',
      single: true,
      items: c.clusterVar ? [c.clusterVar] : [],
      accentColor: '#475569',
      onAdd: ([vName]) => {
        c.clusterVar = vName;
        checkedSet.delete(vName);
        notifyChange();
      },
      onRemove: () => {
        c.clusterVar = null;
        notifyChange();
      }
    }));

    mountEl.appendChild(wrap);
    syncActionButtons();
  },

  // ---------------------------------------------------------------------------
  // VALIDATION
  // ---------------------------------------------------------------------------

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = ensureCustomState(config);
    const opt = config.options || {};

    if (!c.dependent) {
      errors.push('Select a Dependent Variable (nominal/multinomial outcome).');
      return { valid: false, errors, warnings };
    }

    const depMeta = dataContext.getVariableMeta(c.dependent);
    if (!depMeta) {
      errors.push(`Dependent variable "${c.dependent}" not found in dataset.`);
      return { valid: false, errors, warnings };
    }

    if (c.factors.length === 0 && c.covariates.length === 0) {
      errors.push('Add at least one predictor to Factors or Covariates.');
    }

    // Check overlap
    const used = new Set([c.dependent]);
    const checkDup = (v, role) => {
      if (used.has(v)) errors.push(`Variable "${v}" cannot be assigned to multiple roles (${role}).`);
      used.add(v);
    };
    c.factors.forEach((v) => checkDup(v, 'Factors'));
    c.covariates.forEach((v) => checkDup(v, 'Covariates'));
    if (c.weightVar) checkDup(c.weightVar, 'Weight');
    if (c.clusterVar) checkDup(c.clusterVar, 'Cluster');

    // Dependent unique count check
    const yCol = dataContext.getColumn(c.dependent) || [];
    const uniqY = new Set(yCol.filter((v) => v !== null && v !== undefined && v !== ''));
    if (uniqY.size < 2) {
      errors.push(`Dependent variable "${c.dependent}" must have at least 2 distinct categories.`);
    } else if (uniqY.size === 2) {
      warnings.push(`Dependent variable "${c.dependent}" has only 2 categories; estimates are mathematically equivalent to Binary Logistic Regression.`);
    } else if (uniqY.size > 15) {
      warnings.push(`Dependent variable "${c.dependent}" has ${uniqY.size} categories; estimation and diagnostics may take longer.`);
    }

    // Custom / Stepwise validation
    const { forcedTerms, stepwiseTerms } = resolveModelTermLists(c);
    if (forcedTerms.length === 0 && stepwiseTerms.length === 0) {
      errors.push('Model contains no valid terms. Add Forced Entry Terms or Stepwise Candidate Terms.');
    }

    if (stepwiseTerms.length > 0) {
      const pin = Number(opt.stepPin ?? 0.05);
      const pout = Number(opt.stepPout ?? 0.10);
      if (!(pin > 0 && pin < 1) || !(pout > 0 && pout < 1)) {
        errors.push('Stepwise Entry (PIN) and Removal (POUT) probabilities must lie strictly between 0 and 1.');
      }
      if ((c.stepwiseMethod === 'forward_stepwise' || c.stepwiseMethod === 'backward_stepwise') && pin >= pout) {
        errors.push('For Forward Stepwise and Backward Stepwise methods, Entry probability (PIN) must be strictly less than Removal probability (POUT).');
      }
    }

    // Cluster VCE check
    if (opt.vceType === 'cluster') {
      if (!c.clusterVar) {
        errors.push('Cluster-Robust SE requires assigning a Cluster Variable.');
      } else {
        const clCol = dataContext.getColumn(c.clusterVar) || [];
        const uniqCl = new Set(clCol.filter((v) => v !== null && v !== undefined && v !== ''));
        if (uniqCl.size < 2) {
          errors.push(`Cluster variable "${c.clusterVar}" must contain at least 2 distinct clusters.`);
        }
      }
    }

    // Dispersion fixed value check
    if (opt.dispersionScale === 'fixed') {
      const fVal = Number(opt.fixedScaleValue);
      if (!Number.isFinite(fVal) || fVal <= 0) {
        errors.push('Fixed dispersion scale value must be strictly positive.');
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  // ---------------------------------------------------------------------------
  // EXECUTION ENGINE (RUNS INSIDE computeWorker.js)
  // ---------------------------------------------------------------------------

  async run(dataContext, config, runtime) {
    const report = (msg) => {
      if (runtime && typeof runtime.reportProgress === 'function') runtime.reportProgress(msg);
    };

    const c = ensureCustomState(config);
    const opt = config.options || {};

    const includeIntercept = opt.includeIntercept !== false;
    const contrastType = opt.contrastType || 'indicator_last';
    const vceType = opt.vceType || 'conventional';
    const dispersionScale = opt.dispersionScale || 'none';
    const fixedScaleValue = Number(opt.fixedScaleValue ?? 1.0);
    const maxIter = Math.max(10, Math.min(500, Math.floor(Number(opt.maxIter ?? 100))));
    const ciLevel = Math.max(50, Math.min(99.9, Number(opt.ciLevel ?? 95)));

    report('Preparing dataset and factor contrasts...');

    const dataset = prepareMultinomialDataset(dataContext, {
      dependent: c.dependent,
      factors: c.factors,
      covariates: c.covariates,
      weightVar: c.weightVar,
      weightType: c.weightType,
      clusterVar: c.clusterVar,
      categoryOrder: c.categoryOrder,
      refMode: c.refMode,
      customRef: c.customRef,
      contrastType
    });

    const { forcedTerms, stepwiseTerms } = resolveModelTermLists(c);
    const nullModel = computeNullModel(dataset, includeIntercept);

    let finalDesign;
    let finalFit;
    let stepwiseSteps = [];
    let stepwiseActive = false;

    if (stepwiseTerms.length > 0) {
      report(`Running 1-Block Stepwise selection (${c.stepwiseMethod})...`);
      const hierarchyMode = opt.stepHierarchyEnable === false
        ? 'none'
        : (opt.stepHierarchyMode || 'include_covariates');

      const swRes = runStepwiseSelection(dataset, forcedTerms, stepwiseTerms, {
        includeIntercept,
        method: c.stepwiseMethod,
        entryTest: opt.stepEntryTest || 'lr',
        removalTest: opt.stepRemovalTest || 'lr',
        pin: Number(opt.stepPin ?? 0.05),
        pout: Number(opt.stepPout ?? 0.10),
        hierarchyMode,
        minSteppedEffects: Number(opt.stepMinEffects ?? 0),
        maxSteppedEffects: Number(opt.stepMaxEffects ?? 0) > 0 ? Number(opt.stepMaxEffects) : null,
        vceOptions: { vceType }
      });
      finalDesign = swRes.finalDesign;
      finalFit = swRes.finalFit;
      stepwiseSteps = swRes.steps;
      stepwiseActive = swRes.stepwiseActive;
    } else {
      report('Estimating Multinomial Logit MLE (Newton-Raphson)...');
      finalDesign = assembleDesignMatrix(dataset, forcedTerms, includeIntercept);
      finalFit = fitMultinomialModel(dataset, finalDesign, {
        maxIter,
        recordHistory: Boolean(opt.showIterHistory)
      });
    }

    // Compute Covariate-Pattern GoF early if needed for Dispersion Scaling or requested tables
    let covGoF = null;
    const needCovGoF = Boolean(
      opt.showCovPatternGoF ||
      opt.showSubpopTable ||
      dispersionScale === 'deviance' ||
      dispersionScale === 'pearson'
    );
    if (needCovGoF) {
      report('Computing covariate-pattern Goodness-of-Fit...');
      covGoF = computeCovariatePatternGoF(dataset, finalDesign, finalFit, {
        includeSubpopTable: Boolean(opt.showSubpopTable),
        maxSubpopPatterns: 150
      });
    }

    report('Computing variance-covariance matrix & global statistics...');
    const vceObj = computeMultinomialVce(dataset, finalDesign, finalFit, {
      vceType,
      dispersionScale,
      fixedScaleValue,
      gofDevianceRatio: covGoF ? covGoF.devianceRatio : null,
      gofPearsonRatio: covGoF ? covGoF.pearsonRatio : null
    });

    const globalTests = computeGlobalTests(dataset, finalDesign, finalFit, nullModel, vceObj);
    const paramResult = buildParameterEstimates(dataset, finalDesign, finalFit, vceObj, ciLevel);

    const blocks = [];

    // -------------------------------------------------------------------------
    // TECHNICAL NOTICES (Convergence, Separation, Aliasing, VCE/Weight Rules)
    // -------------------------------------------------------------------------
    if (!finalFit.converged) {
      blocks.push({
        id: 'notice_convergence',
        type: 'notice',
        level: 'warning',
        message: `Maximum Likelihood estimation did not strictly converge within ${finalFit.iterations} iterations. Parameter estimates and standard errors should be inspected carefully.`
      });
    }
    if (finalFit.separationDetected) {
      blocks.push({
        id: 'notice_separation',
        type: 'notice',
        level: 'warning',
        message: 'Complete or quasi-complete separation detected in at least one outcome category. Affected log-odds coefficients and standard errors may diverge.'
      });
    }
    if (finalFit.singularHessian) {
      blocks.push({
        id: 'notice_hessian',
        type: 'notice',
        level: 'warning',
        message: 'Fisher Information matrix was near-singular; regularized inverse was applied for covariance estimation.'
      });
    }
    if (finalDesign.aliasedIndices.length > 0) {
      const aliasedNames = finalDesign.aliasedIndices.map((idx) => finalDesign.allColSpecs[idx].label);
      blocks.push({
        id: 'notice_aliased',
        type: 'notice',
        level: 'info',
        message: `Redundant / collinear design column(s) set to 0 (aliased): ${aliasedNames.join(', ')}.`
      });
    }
    if (dataset.nExcludedWeight > 0) {
      blocks.push({
        id: 'notice_weight_excl',
        type: 'notice',
        level: 'info',
        message: `${dataset.nExcludedWeight} case(s) with non-positive weight (≤ 0) were excluded prior to estimation.`
      });
    }
    vceObj.notices.forEach((msg, idx) => {
      blocks.push({
        id: `notice_vce_${idx}`,
        type: 'notice',
        level: 'info',
        message: msg
      });
    });

    // -------------------------------------------------------------------------
    // 1. CASE PROCESSING SUMMARY (SPSS NOMREG DEFAULT)
    // -------------------------------------------------------------------------
    if (opt.showCaseSummary !== false) {
      const caseRows = [];
      dataset.allCategoriesOrdered.forEach((cat) => {
        caseRows.push({
          section: dataset.dependent,
          category: cat.isReference ? `${cat.label} (Reference)` : cat.label,
          n: cat.weightedCount,
          pct: cat.pct
        });
      });

      dataset.factors.forEach((fn) => {
        const fSpec = dataset.factorSpecs[fn];
        for (let lv = 0; lv < fSpec.levels.length; lv++) {
          caseRows.push({
            section: fn,
            category: fSpec.levelLabels[lv],
            n: fSpec.weightedCounts[lv],
            pct: (fSpec.weightedCounts[lv] / dataset.sumWeights) * 100
          });
        }
      });

      caseRows.push({
        section: 'Valid',
        category: dataset.hasWeights ? `Weighted sum (Raw n = ${dataset.nObs})` : 'Listwise valid cases',
        n: dataset.sumWeights,
        pct: 100.0
      });
      caseRows.push({
        section: 'Missing / Excluded',
        category: 'Unweighted rows excluded',
        n: dataset.nExcluded,
        pct: null
      });
      caseRows.push({
        section: 'Total',
        category: 'Total dataset rows',
        n: dataset.nTotal,
        pct: null
      });
      if (covGoF) {
        caseRows.push({
          section: 'Subpopulations',
          category: 'Distinct covariate patterns',
          n: covGoF.subpopCount,
          pct: null
        });
      }

      const nFormat = (dataset.hasWeights && Math.abs(dataset.sumWeights - Math.round(dataset.sumWeights)) > 1e-6)
        ? 'number'
        : 'integer';

      blocks.push({
        id: 'tbl_case_processing',
        type: 'table',
        title: 'Case Processing Summary',
        columns: [
          { key: 'section', label: 'Variable / Group', align: 'left', format: 'text' },
          { key: 'category', label: 'Category', align: 'left', format: 'text' },
          { key: 'n', label: 'N', align: 'right', format: nFormat, decimals: 2 },
          { key: 'pct', label: 'Marginal %', align: 'right', format: 'number', decimals: 1 }
        ],
        rows: caseRows,
        footnotes: [
          `Reference category: ${dataset.refCategory.label} (Category order: ${c.categoryOrder}).` +
          (dataset.hasWeights ? ` Weight variable: ${dataset.weightVar} (${dataset.weightType}).` : '') +
          (vceObj.effectiveVce === 'cluster' ? ` Clusters: ${vceObj.clusterCount} (${dataset.clusterVar}).` : '')
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 2. STEP SUMMARY (AUTOMATIC WHEN STEPWISE IS ACTIVE)
    // -------------------------------------------------------------------------
    if (stepwiseActive && stepwiseSteps.length > 0) {
      const hierarchyLbl = opt.stepHierarchyEnable === false
        ? 'None'
        : (opt.stepHierarchyMode || 'include_covariates');
      blocks.push({
        id: 'tbl_step_summary',
        type: 'table',
        title: 'Stepwise Model Building Summary',
        columns: [
          { key: 'step', label: 'Step', align: 'right', format: 'integer' },
          { key: 'action', label: 'Action', align: 'left', format: 'text' },
          { key: 'effect', label: 'Effect(s)', align: 'left', format: 'text' },
          { key: 'neg2LL', label: '-2 Log Likelihood', align: 'right', format: 'number', decimals: 3 },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 },
          { key: 'testUsed', label: 'Test', align: 'left', format: 'text' }
        ],
        rows: stepwiseSteps,
        footnotes: [
          `Method: ${c.stepwiseMethod.replace(/_/g, ' ')}. Entry test: ${(opt.stepEntryTest || 'lr').toUpperCase()} (PIN = ${opt.stepPin ?? 0.05}); Removal test: ${(opt.stepRemovalTest || 'lr').toUpperCase()} (POUT = ${opt.stepPout ?? 0.10}); Hierarchy: ${hierarchyLbl}.`
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 3. MODEL FITTING INFORMATION (SPSS NOMREG DEFAULT)
    // -------------------------------------------------------------------------
    if (opt.showModelFit !== false) {
      const nullLabel = includeIntercept ? 'Intercept Only' : 'Null (Equal Probability)';
      const fitRows = [
        {
          model: nullLabel,
          neg2LL: globalTests.nullNeg2LL,
          aic: globalTests.nullNeg2LL + 2 * nullModel.df,
          bic: globalTests.nullNeg2LL + nullModel.df * Math.log(Math.max(1, dataset.nEffective)),
          chiSq: null,
          df: null,
          pValue: null
        },
        {
          model: 'Final',
          neg2LL: globalTests.finalNeg2LL,
          aic: globalTests.ic.aic,
          bic: globalTests.ic.bic,
          chiSq: globalTests.lrChiSq,
          df: globalTests.dfModel,
          pValue: globalTests.lrPValue
        }
      ];

      const fitNotes = [
        `Active parameters: ${globalTests.ic.nParams}.` +
        (globalTests.ic.aicc !== null ? ` AICc = ${globalTests.ic.aicc.toFixed(3)}.` : '') +
        ` Log-Likelihood (Null) = ${globalTests.nullLogLik.toFixed(3)}; Log-Likelihood (Final) = ${globalTests.finalLogLik.toFixed(3)}.`
      ];
      if (vceObj.isSandwich) {
        fitNotes.push('Note. Under Robust/Cluster VCE or sampling weights (pweight), likelihood values represent pseudo-log-likelihoods; refer to Global Wald Test for sandwich-based omnibus inference.');
      }

      blocks.push({
        id: 'tbl_model_fitting',
        type: 'table',
        title: 'Model Fitting Information',
        columns: [
          { key: 'model', label: 'Model', align: 'left', format: 'text' },
          { key: 'neg2LL', label: '-2 Log Likelihood', align: 'right', format: 'number', decimals: 3 },
          { key: 'aic', label: 'AIC', align: 'right', format: 'number', decimals: 3 },
          { key: 'bic', label: 'BIC', align: 'right', format: 'number', decimals: 3 },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: fitRows,
        footnotes: fitNotes
      });
    }

    // -------------------------------------------------------------------------
    // 4. GLOBAL SCORE & WALD TESTS (SAS / STATA OPTIONAL)
    // -------------------------------------------------------------------------
    if (opt.showGlobalScoreWald) {
      blocks.push({
        id: 'tbl_global_tests',
        type: 'table',
        title: 'Testing Global Null Hypothesis: BETA = 0',
        columns: [
          { key: 'test', label: 'Test', align: 'left', format: 'text' },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: [
          { test: 'Likelihood Ratio', chiSq: globalTests.lrChiSq, df: globalTests.dfModel, pValue: globalTests.lrPValue },
          { test: 'Score (Rao)', chiSq: globalTests.scoreChiSq, df: globalTests.dfModel, pValue: globalTests.scorePValue },
          { test: `Wald (${vceObj.effectiveVce.toUpperCase()})`, chiSq: globalTests.waldChiSq, df: globalTests.waldDf, pValue: globalTests.waldPValue }
        ],
        footnotes: [
          'Global Wald test evaluates all non-intercept slope parameters simultaneously using the active variance-covariance estimator.'
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 5. PSEUDO R-SQUARE (SPSS NOMREG DEFAULT)
    // -------------------------------------------------------------------------
    if (opt.showPseudoR2 !== false) {
      blocks.push({
        id: 'tbl_pseudo_r2',
        type: 'table',
        title: 'Pseudo R-Square',
        columns: [
          { key: 'metric', label: 'Measure', align: 'left', format: 'text' },
          { key: 'value', label: 'Value', align: 'right', format: 'number', decimals: 4 }
        ],
        rows: [
          { metric: 'Cox and Snell', value: globalTests.pseudoR2.coxSnell },
          { metric: 'Nagelkerke', value: globalTests.pseudoR2.nagelkerke },
          { metric: 'McFadden', value: globalTests.pseudoR2.mcFadden },
          { metric: 'McFadden Adjusted', value: globalTests.pseudoR2.mcFaddenAdj }
        ],
        footnotes: []
      });
    }

    // -------------------------------------------------------------------------
    // 6. GOODNESS-OF-FIT (COVARIATE-PATTERN PEARSON/DEVIANCE & FAGERLAND-HOSMER)
    // -------------------------------------------------------------------------
    if (opt.showCovPatternGoF && covGoF) {
      const gofNotes = [
        `Subpopulations (covariate patterns): ${covGoF.subpopCount}. Zero-frequency cells: ${covGoF.zeroCells} of ${covGoF.totalCells} (${covGoF.zeroCellsPct.toFixed(1)}%).`
      ];
      if (vceObj.dispersionApplied) {
        gofNotes.push(`Active dispersion scaling parameter (phi) = ${vceObj.phi.toFixed(4)} (${dispersionScale}).`);
      }
      blocks.push({
        id: 'tbl_gof_covpattern',
        type: 'table',
        title: 'Goodness-of-Fit (Covariate Pattern)',
        columns: [
          { key: 'test', label: 'Statistic', align: 'left', format: 'text' },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'ratio', label: 'Value / df', align: 'right', format: 'number', decimals: 4 },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: [
          { test: 'Pearson', chiSq: covGoF.pearsonChiSq, df: covGoF.df, ratio: covGoF.pearsonRatio, pValue: covGoF.pearsonPValue },
          { test: 'Deviance', chiSq: covGoF.devianceChiSq, df: covGoF.df, ratio: covGoF.devianceRatio, pValue: covGoF.deviancePValue }
        ],
        footnotes: gofNotes
      });
    }

    if (opt.showFagerlandHosmer) {
      report('Computing Fagerland-Hosmer Multinomial GoF test...');
      const fh = computeFagerlandHosmerGoF(dataset, finalFit, opt.fhGroups ?? 10);
      if (!fh.applicable) {
        blocks.push({
          id: 'notice_fh_na',
          type: 'notice',
          level: 'info',
          message: fh.reason
        });
      } else {
        blocks.push({
          id: 'tbl_gof_fagerland_hosmer',
          type: 'table',
          title: 'Fagerland-Hosmer Multinomial Goodness-of-Fit Test',
          columns: [
            { key: 'groups', label: 'Groups (g)', align: 'right', format: 'integer' },
            { key: 'chiSq', label: 'Chi-Square (C_g)', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: [
            { groups: fh.groupsUsed, chiSq: fh.chiSq, df: fh.df, pValue: fh.pValue }
          ],
          footnotes: [
            `Sorted by 1 - P(Y = ${dataset.refCategory.label}). df = (g - 2)(J - 1). Cells with expected frequency < 5: ${fh.lowExpectedCells} of ${fh.totalCells}.`
          ]
        });
      }
    }

    // -------------------------------------------------------------------------
    // 7. EFFECT TESTS: TYPE III LIKELIHOOD RATIO & OMNIBUS WALD
    // -------------------------------------------------------------------------
    const wantLrt = opt.showLrt !== false;
    const wantWald = Boolean(opt.showOmnibusWald);

    if (wantLrt || wantWald) {
      report('Computing Type III Likelihood Ratio / Omnibus Wald tests...');
      const effTests = computeEffectTests(dataset, finalDesign, finalFit, vceObj, {
        computeLRT: wantLrt,
        computeOmnibusWald: wantWald
      });

      if (wantLrt && effTests.lrtRows.length > 0) {
        const lrtNotes = [
          'The chi-square statistic is the difference in -2 log-likelihoods between the final model and a reduced model formed by omitting an effect.'
        ];
        if (effTests.lrtRows.some((r) => r.isEquivalent)) {
          lrtNotes.push('Effects with df = 0 denote reduced models mathematically equivalent to the final model because omitting the effect does not reduce column rank (SPSS NOMREG convention).');
        }
        if (vceObj.isSandwich) {
          lrtNotes.push('Note. Under Robust/Cluster VCE or sampling weights, enable Omnibus Wald Tests per Effect for sandwich-consistent effect tests.');
        }

        blocks.push({
          id: 'tbl_lrt',
          type: 'table',
          title: 'Likelihood Ratio Tests',
          columns: [
            { key: 'effect', label: 'Effect', align: 'left', format: 'text' },
            { key: 'reducedNeg2LL', label: '-2 Log Likelihood of Reduced Model', align: 'right', format: 'number', decimals: 3 },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: effTests.lrtRows,
          footnotes: lrtNotes
        });
      }

      if (wantWald && effTests.waldRows.length > 0) {
        blocks.push({
          id: 'tbl_omnibus_wald',
          type: 'table',
          title: 'Omnibus Wald Tests for Independent Variables',
          columns: [
            { key: 'effect', label: 'Effect', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Wald Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: effTests.waldRows,
          footnotes: [
            `Tests H0: all coefficients associated with the effect across all non-reference categories equal zero. VCE: ${vceObj.effectiveVce.toUpperCase()}.`
          ]
        });
      }
    }

    // -------------------------------------------------------------------------
    // 8. PARAMETER ESTIMATES (SPSS NOMREG & JASP DEFAULT)
    // -------------------------------------------------------------------------
    if (opt.showParams !== false) {
      const showExpBCi = opt.showExpBCi !== false;
      const showZAndBCi = Boolean(opt.showZAndBCi);

      const paramCols = [
        { key: 'categoryDisplay', label: `${dataset.dependent}`, align: 'left', format: 'text' },
        { key: 'parameter', label: 'Parameter', align: 'left', format: 'text' },
        { key: 'b', label: 'B', align: 'right', format: 'number', decimals: 3 },
        { key: 'se', label: 'Std. Error', align: 'right', format: 'number', decimals: 3 }
      ];

      if (showZAndBCi) {
        paramCols.push({ key: 'z', label: 'z', align: 'right', format: 'number', decimals: 3 });
      }

      paramCols.push(
        { key: 'wald', label: 'Wald', align: 'right', format: 'number', decimals: 3 },
        { key: 'df', label: 'df', align: 'right', format: 'integer' },
        { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
      );

      if (showZAndBCi) {
        paramCols.push(
          { key: 'ciLowerB', label: `${ciLevel}% CI Lower (B)`, align: 'right', format: 'number', decimals: 3 },
          { key: 'ciUpperB', label: `${ciLevel}% CI Upper (B)`, align: 'right', format: 'number', decimals: 3 }
        );
      }

      paramCols.push({ key: 'expB', label: 'Exp(B)', align: 'right', format: 'number', decimals: 3 });

      if (showExpBCi) {
        paramCols.push(
          { key: 'ciLowerExpB', label: `${ciLevel}% CI Lower Exp(B)`, align: 'right', format: 'number', decimals: 3 },
          { key: 'ciUpperExpB', label: `${ciLevel}% CI Upper Exp(B)`, align: 'right', format: 'number', decimals: 3 }
        );
      }

      let prevCat = '';
      const formattedParamRows = paramResult.rows.map((r) => {
        const catDisp = r.categoryLabel !== prevCat ? r.categoryLabel : '';
        prevCat = r.categoryLabel;
        return {
          ...r,
          categoryDisplay: catDisp,
          parameter: r.isAliased ? `${r.parameter} [Aliased]` : r.parameter
        };
      });

      const paramNotes = [
        `The reference category is: ${dataset.refCategory.label}.`,
        `Standard errors: ${vceObj.effectiveVce.toUpperCase()}` +
        (vceObj.dispersionApplied ? ` (scaled by dispersion phi = ${vceObj.phi.toFixed(4)})` : '') +
        (vceObj.effectiveVce === 'cluster' ? ` (${vceObj.clusterCount} clusters, finite-sample factor G/(G-1) = ${vceObj.dofFactor.toFixed(4)})` : '') +
        (vceObj.effectiveVce === 'hc1' ? ` (finite-sample factor N/(N-1) = ${vceObj.dofFactor.toFixed(4)})` : '') +
        '.'
      ];
      if (paramResult.rows.some((r) => r.isAliased)) {
        paramNotes.push('Parameters marked [Aliased] are set to zero because they are linearly redundant.');
      }

      blocks.push({
        id: 'tbl_parameter_estimates',
        type: 'table',
        title: 'Parameter Estimates',
        columns: paramCols,
        rows: formattedParamRows,
        footnotes: paramNotes
      });
    }

    // -------------------------------------------------------------------------
    // 9. MULTICOLLINEARITY DIAGNOSTICS (GVIF & TOLERANCE)
    // -------------------------------------------------------------------------
    if (opt.showGvif && finalDesign.terms.length > 0) {
      const gvifRows = computeMultinomialGvif(dataset, finalDesign);
      blocks.push({
        id: 'tbl_gvif',
        type: 'table',
        title: 'Multicollinearity Diagnostics (GVIF)',
        columns: [
          { key: 'term', label: 'Effect / Term', align: 'left', format: 'text' },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'gvif', label: 'GVIF', align: 'right', format: 'number', decimals: 3 },
          { key: 'gvifScaled', label: 'GVIF^(1/(2·df))', align: 'right', format: 'number', decimals: 3 },
          { key: 'tolerance', label: 'Adj. Tolerance', align: 'right', format: 'number', decimals: 3 }
        ],
        rows: gvifRows,
        footnotes: [
          'Fox & Monette (1992) Generalized Variance Inflation Factor computed on the weighted predictor design matrix. For df = 1, GVIF equals standard VIF.'
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 10. MARGINAL EFFECTS (AME & MEM + PREDICTED PROBS AT MEANS)
    // -------------------------------------------------------------------------
    if (opt.showAme && finalDesign.terms.length > 0) {
      report('Computing Average Marginal Effects (Delta-Method SE)...');
      const ameRes = computeMarginalEffects(dataset, finalDesign, finalFit, vceObj, 'ame', ciLevel);
      blocks.push({
        id: 'tbl_ame',
        type: 'table',
        title: 'Average Marginal Effects (AME)',
        columns: [
          { key: 'variable', label: 'Predictor', align: 'left', format: 'text' },
          { key: 'contrastLabel', label: 'Contrast / Type', align: 'left', format: 'text' },
          { key: 'categoryDisplay', label: `${dataset.dependent}`, align: 'left', format: 'text' },
          { key: 'dyDx', label: 'dy/dx', align: 'right', format: 'number', decimals: 4 },
          { key: 'se', label: 'Delta SE', align: 'right', format: 'number', decimals: 4 },
          { key: 'z', label: 'z', align: 'right', format: 'number', decimals: 3 },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 },
          { key: 'ciLower', label: `${ciLevel}% CI Lower`, align: 'right', format: 'number', decimals: 4 },
          { key: 'ciUpper', label: `${ciLevel}% CI Upper`, align: 'right', format: 'number', decimals: 4 }
        ],
        rows: ameRes.rows.map((r) => ({
          ...r,
          categoryDisplay: r.isReference ? `${r.categoryLabel} (Ref)` : r.categoryLabel
        })),
        footnotes: [
          'Average Marginal Effects (STATA margins, dydx(*) parity). Across all J outcome categories for a given predictor contrast, dy/dx sums exactly to 0. Standard errors computed via analytical Delta Method.'
        ]
      });
    }

    if (opt.showMem && finalDesign.terms.length > 0) {
      report('Computing Marginal Effects at Means (MEM)...');
      const memRes = computeMarginalEffects(dataset, finalDesign, finalFit, vceObj, 'mem', ciLevel);
      if (memRes.predictedAtMeans) {
        blocks.push({
          id: 'tbl_pred_at_means',
          type: 'table',
          title: 'Predicted Probabilities at Sample Means',
          columns: [
            { key: 'categoryDisplay', label: `${dataset.dependent}`, align: 'left', format: 'text' },
            { key: 'prob', label: 'Predicted Prob.', align: 'right', format: 'number', decimals: 4 },
            { key: 'se', label: 'Delta SE', align: 'right', format: 'number', decimals: 4 },
            { key: 'ciLower', label: `${ciLevel}% CI Lower`, align: 'right', format: 'number', decimals: 4 },
            { key: 'ciUpper', label: `${ciLevel}% CI Upper`, align: 'right', format: 'number', decimals: 4 }
          ],
          rows: memRes.predictedAtMeans.map((r) => ({
            ...r,
            categoryDisplay: r.isReference ? `${r.categoryLabel} (Ref)` : r.categoryLabel
          })),
          footnotes: [
            'Evaluated at weighted sample means of all covariates and weighted mean contrast coding vectors of all factors.'
          ]
        });
      }

      blocks.push({
        id: 'tbl_mem',
        type: 'table',
        title: 'Marginal Effects at Means (MEM)',
        columns: [
          { key: 'variable', label: 'Predictor', align: 'left', format: 'text' },
          { key: 'contrastLabel', label: 'Contrast / Type', align: 'left', format: 'text' },
          { key: 'categoryDisplay', label: `${dataset.dependent}`, align: 'left', format: 'text' },
          { key: 'dyDx', label: 'dy/dx', align: 'right', format: 'number', decimals: 4 },
          { key: 'se', label: 'Delta SE', align: 'right', format: 'number', decimals: 4 },
          { key: 'z', label: 'z', align: 'right', format: 'number', decimals: 3 },
          { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 },
          { key: 'ciLower', label: `${ciLevel}% CI Lower`, align: 'right', format: 'number', decimals: 4 },
          { key: 'ciUpper', label: `${ciLevel}% CI Upper`, align: 'right', format: 'number', decimals: 4 }
        ],
        rows: memRes.rows.map((r) => ({
          ...r,
          categoryDisplay: r.isReference ? `${r.categoryLabel} (Ref)` : r.categoryLabel
        })),
        footnotes: [
          'Marginal Effects evaluated at weighted sample means (STATA margins, dydx(*) atmeans parity) with analytical Delta-Method standard errors.'
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 11. CLASSIFICATION, CALIBRATION & MULTI-CLASS ROC AUC
    // -------------------------------------------------------------------------
    const needClassif = Boolean(opt.showClassification || opt.showCalibrationMetrics || opt.plotRoc);
    const needRoc = Boolean(opt.showCalibrationMetrics || opt.plotRoc);
    let classifRes = null;

    if (needClassif) {
      report('Computing classification, calibration & multi-class ROC metrics...');
      classifRes = computeClassificationAndCalibration(dataset, finalFit, { computeRoc: needRoc });
    }

    if (opt.showClassification && classifRes) {
      const nFmt = (dataset.hasWeights && Math.abs(dataset.sumWeights - Math.round(dataset.sumWeights)) > 1e-6)
        ? 'number'
        : 'integer';

      const confCols = [
        { key: 'observed', label: 'Observed', align: 'left', format: 'text' }
      ];
      classifRes.categories.forEach((catLbl, idx) => {
        confCols.push({ key: `pred_${idx}`, label: `Pred: ${catLbl}`, align: 'right', format: nFmt, decimals: 1 });
      });
      confCols.push({ key: 'pctCorrect', label: 'Correct (%)', align: 'right', format: 'number', decimals: 1 });

      const confRows = classifRes.categories.map((catLbl, r) => {
        const rowObj = { observed: catLbl };
        for (let col = 0; col < classifRes.categories.length; col++) {
          rowObj[`pred_${col}`] = classifRes.matrix[r][col];
        }
        rowObj.pctCorrect = classifRes.classMetrics[r].percentCorrect;
        return rowObj;
      });

      const overallRow = { observed: 'Overall Percentage (%)' };
      for (let col = 0; col < classifRes.categories.length; col++) {
        overallRow[`pred_${col}`] = (classifRes.colTotals[col] / dataset.sumWeights) * 100;
      }
      overallRow.pctCorrect = classifRes.overallPctCorrect;
      confRows.push(overallRow);

      blocks.push({
        id: 'tbl_classification',
        type: 'table',
        title: 'Classification Table',
        columns: confCols,
        rows: confRows,
        footnotes: [
          `Overall Accuracy = ${classifRes.overallPctCorrect.toFixed(2)}%. Unweighted Cohen's Kappa = ${classifRes.kappa.toFixed(4)}` +
          (classifRes.kappaSE !== null ? ` (SE = ${classifRes.kappaSE.toFixed(4)}).` : '.') +
          ` Macro-Precision = ${classifRes.macroPrecision.toFixed(3)}; Macro-Recall = ${classifRes.macroRecall.toFixed(3)}; Macro-F1 = ${classifRes.macroF1.toFixed(3)}.`
        ]
      });

      blocks.push({
        id: 'tbl_class_metrics',
        type: 'table',
        title: 'Per-Category Classification Performance',
        columns: [
          { key: 'category', label: `${dataset.dependent}`, align: 'left', format: 'text' },
          { key: 'observedN', label: 'Observed N', align: 'right', format: nFmt, decimals: 1 },
          { key: 'predictedN', label: 'Predicted N', align: 'right', format: nFmt, decimals: 1 },
          { key: 'precision', label: 'Precision', align: 'right', format: 'number', decimals: 3 },
          { key: 'recall', label: 'Recall', align: 'right', format: 'number', decimals: 3 },
          { key: 'f1', label: 'F1-Score', align: 'right', format: 'number', decimals: 3 }
        ],
        rows: classifRes.classMetrics,
        footnotes: [
          'Unweighted Cohen\'s Kappa and per-class Precision/Recall/F1 are reported for nominal (unordered) outcome categories.'
        ]
      });
    }

    if (opt.showCalibrationMetrics && classifRes) {
      const calRows = [
        { metric: 'Count R² (Overall Accuracy)', value: classifRes.countR2 },
        { metric: 'Adjusted Count R² (Long & Freese)', value: classifRes.adjCountR2 },
        { metric: 'Multi-Class Brier Score', value: classifRes.brierScore },
        { metric: 'Log-Loss (Cross-Entropy)', value: classifRes.logLoss }
      ];
      if (classifRes.roc) {
        calRows.push(
          { metric: 'Macro-Average OvR ROC AUC', value: classifRes.roc.macroAuc },
          { metric: 'Weighted-Average OvR ROC AUC', value: classifRes.roc.weightedAuc },
          { metric: 'Hand-Till Multi-Class M-Statistic', value: classifRes.roc.handTillM }
        );
      }

      blocks.push({
        id: 'tbl_calibration',
        type: 'table',
        title: 'Predictive Calibration & Multi-Class Discrimination',
        columns: [
          { key: 'metric', label: 'Metric', align: 'left', format: 'text' },
          { key: 'value', label: 'Value', align: 'right', format: 'number', decimals: 4 }
        ],
        rows: calRows,
        footnotes: [
          'Lower Brier Score and Log-Loss indicate better probability calibration. Hand-Till M averages pairwise binary ROC AUCs across all J(J-1)/2 category pairs.'
        ]
      });

      if (classifRes.roc && classifRes.roc.ovr.length > 0) {
        blocks.push({
          id: 'tbl_ovr_auc',
          type: 'table',
          title: 'One-vs-Rest (OvR) ROC AUC by Category',
          columns: [
            { key: 'category', label: `${dataset.dependent}`, align: 'left', format: 'text' },
            { key: 'prevalencePct', label: 'Prevalence (%)', align: 'right', format: 'number', decimals: 1 },
            { key: 'auc', label: 'OvR AUC', align: 'right', format: 'number', decimals: 4 }
          ],
          rows: classifRes.roc.ovr.map((item) => ({
            category: item.category,
            prevalencePct: item.prevalence * 100,
            auc: item.auc
          })),
          footnotes: []
        });
      }
    }

    // -------------------------------------------------------------------------
    // 12. SUBPOPULATION OBSERVED & PREDICTED FREQUENCIES (SPSS CELLPROB)
    // -------------------------------------------------------------------------
    if (opt.showSubpopTable && covGoF) {
      const subNotes = covGoF.truncatedSubpop
        ? [`Showing first ${covGoF.shownPatterns} of ${covGoF.subpopCount} distinct subpopulations to maintain browser responsiveness.`]
        : [`Total subpopulations displayed: ${covGoF.subpopCount}.`];

      blocks.push({
        id: 'tbl_cellprob',
        type: 'table',
        title: 'Observed and Predicted Frequencies by Subpopulation',
        columns: [
          { key: 'subpopId', label: '#', align: 'right', format: 'integer' },
          { key: 'pattern', label: 'Subpopulation', align: 'left', format: 'text' },
          { key: 'category', label: `${dataset.dependent}`, align: 'left', format: 'text' },
          { key: 'observed', label: 'Observed', align: 'right', format: 'number', decimals: 2 },
          { key: 'expected', label: 'Predicted', align: 'right', format: 'number', decimals: 2 },
          { key: 'observedPct', label: 'Obs. %', align: 'right', format: 'number', decimals: 1 },
          { key: 'predictedPct', label: 'Pred. %', align: 'right', format: 'number', decimals: 1 },
          { key: 'pearsonResidual', label: 'Pearson Resid.', align: 'right', format: 'number', decimals: 3 }
        ],
        rows: covGoF.subpopRows,
        footnotes: subNotes
      });
    }

    // -------------------------------------------------------------------------
    // 13. ASSUMPTION TESTS: IIA (HAUSMAN-MCFADDEN & SUEST) + COMBINE CATEGORIES
    // -------------------------------------------------------------------------
    if (opt.showIiaTests) {
      report('Running Hausman-McFadden & SUEST IIA assumption tests...');
      const iia = computeIiaTests(dataset, finalDesign, finalFit, vceObj);
      if (!iia.applicable) {
        blocks.push({
          id: 'notice_iia_na',
          type: 'notice',
          level: 'info',
          message: iia.reason
        });
      } else {
        blocks.push({
          id: 'tbl_iia_hausman',
          type: 'table',
          title: 'Hausman-McFadden Tests of IIA Assumption',
          columns: [
            { key: 'omitted', label: 'Omitted Category', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 },
            { key: 'note', label: 'Status / Note', align: 'left', format: 'text' }
          ],
          rows: iia.hausmanRows,
          footnotes: [
            'H0: Odds (Outcome-J vs Outcome-K) are independent of other alternatives. Per Hausman & McFadden (1984), a negative chi-square indicates V_R - V_U is not positive definite (commonly treated as non-violation of IIA; consult SUEST table below).'
          ]
        });

        blocks.push({
          id: 'tbl_iia_suest',
          type: 'table',
          title: 'SUEST-Based Robust Tests of IIA Assumption (Weesie)',
          columns: [
            { key: 'omitted', label: 'Omitted Category', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 },
            { key: 'note', label: 'Status / Note', align: 'left', format: 'text' }
          ],
          rows: iia.suestRows,
          footnotes: [
            'Seemingly Unrelated Estimation (SUEST) sandwich covariance guarantees a positive semi-definite test statistic (STATA mlogtest, suest parity).' +
            (vceObj.effectiveVce === 'cluster' ? ` Clustered across ${vceObj.clusterCount} clusters.` : '')
          ]
        });
      }
    }

    if (opt.showCombineCategories) {
      report('Computing Wald tests for combining outcome categories...');
      const comb = computeCombineCategoriesTest(dataset, finalDesign, finalFit, vceObj);
      if (!comb.applicable) {
        blocks.push({
          id: 'notice_combine_na',
          type: 'notice',
          level: 'info',
          message: comb.reason
        });
      } else {
        blocks.push({
          id: 'tbl_combine_categories',
          type: 'table',
          title: 'Wald Tests for Combining Outcome Categories',
          columns: [
            { key: 'pair', label: 'Categories Tested', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Wald Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'pValue', label: 'p', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: comb.rows,
          footnotes: [
            `H0: All slope coefficients (excluding intercepts) associated with the pair of outcome categories are equal (STATA mlogtest, combine parity). VCE: ${vceObj.effectiveVce.toUpperCase()}.`
          ]
        });
      }
    }

    // -------------------------------------------------------------------------
    // 14. ASYMPTOTIC COVARIANCE / CORRELATION MATRICES & ITERATION HISTORY
    // -------------------------------------------------------------------------
    const P = finalFit.P;
    if ((opt.showCovMatrix || opt.showCorrMatrix) && P > 0) {
      const pNames = paramResult.paramNames;
      const maxMatDim = 40;
      const dim = Math.min(P, maxMatDim);
      const matTruncNote = P > maxMatDim ? [`Matrix truncated to first ${maxMatDim} of ${P} active parameters.`] : [];

      if (opt.showCovMatrix) {
        const covCols = [{ key: 'rowLabel', label: 'Parameter', align: 'left', format: 'text' }];
        for (let j = 0; j < dim; j++) {
          covCols.push({ key: `c_${j}`, label: pNames[j], align: 'right', format: 'number', decimals: 4 });
        }
        const covRows = [];
        for (let r = 0; r < dim; r++) {
          const obj = { rowLabel: pNames[r] };
          for (let col = 0; col < dim; col++) obj[`c_${col}`] = vceObj.vce[r][col];
          covRows.push(obj);
        }
        blocks.push({
          id: 'tbl_asymp_cov',
          type: 'table',
          title: 'Asymptotic Covariance Matrix',
          columns: covCols,
          rows: covRows,
          footnotes: [`VCE estimator: ${vceObj.effectiveVce.toUpperCase()}.`, ...matTruncNote]
        });
      }

      if (opt.showCorrMatrix) {
        const corrCols = [{ key: 'rowLabel', label: 'Parameter', align: 'left', format: 'text' }];
        for (let j = 0; j < dim; j++) {
          corrCols.push({ key: `c_${j}`, label: pNames[j], align: 'right', format: 'number', decimals: 3 });
        }
        const corrRows = [];
        for (let r = 0; r < dim; r++) {
          const obj = { rowLabel: pNames[r] };
          const sr = Math.sqrt(Math.max(0, vceObj.vce[r][r]));
          for (let col = 0; col < dim; col++) {
            const sc = Math.sqrt(Math.max(0, vceObj.vce[col][col]));
            obj[`c_${col}`] = (sr > 0 && sc > 0) ? vceObj.vce[r][col] / (sr * sc) : null;
          }
          corrRows.push(obj);
        }
        blocks.push({
          id: 'tbl_asymp_corr',
          type: 'table',
          title: 'Asymptotic Correlation Matrix',
          columns: corrCols,
          rows: corrRows,
          footnotes: [`VCE estimator: ${vceObj.effectiveVce.toUpperCase()}.`, ...matTruncNote]
        });
      }
    }

    if (opt.showIterHistory && finalFit.history && finalFit.history.length > 0) {
      blocks.push({
        id: 'tbl_iter_history',
        type: 'table',
        title: 'Iteration History',
        columns: [
          { key: 'iteration', label: 'Iteration', align: 'right', format: 'integer' },
          { key: 'logLik', label: 'Log-Likelihood', align: 'right', format: 'number', decimals: 6 },
          { key: 'neg2LL', label: '-2 Log Likelihood', align: 'right', format: 'number', decimals: 6 },
          { key: 'maxStep', label: 'Max Param Change', align: 'right', format: 'number', decimals: 6 },
          { key: 'stepScale', label: 'Step Scale', align: 'right', format: 'number', decimals: 3 }
        ],
        rows: finalFit.history,
        footnotes: [
          `Solver: Column-scaled analytical Newton-Raphson with Levenberg-Marquardt damping & backtracking line search. Converged: ${finalFit.converged ? 'Yes' : 'No'}.`
        ]
      });
    }

    // -------------------------------------------------------------------------
    // 15. VECTOR SVG PLOTS
    // -------------------------------------------------------------------------
    if (opt.plotForest) {
      const svgForest = buildOddsRatioForestPlotSVG(paramResult, dataset);
      if (svgForest) {
        blocks.push({
          id: 'chart_forest_or',
          type: 'chart',
          title: `Relative Risk Ratio — Exp(B) Forest Plot (${ciLevel}% CI)`,
          renderType: 'svg',
          svg: svgForest,
          footnotes: [`Reference category: ${dataset.refCategory.label}. Dashed vertical line indicates Exp(B) = 1.0.`]
        });
      }
    }

    if (opt.plotPredProb) {
      const svgProb = buildPredictedProbPlotSVG(dataset, finalDesign, finalFit);
      if (svgProb) {
        blocks.push({
          id: 'chart_pred_prob',
          type: 'chart',
          title: 'Predicted Probability Profile Plot',
          renderType: 'svg',
          svg: svgProb,
          footnotes: ['Predicted probabilities plotted across the first active predictor while holding all other predictors at weighted sample means.']
        });
      }
    }

    if (opt.plotRoc && classifRes && classifRes.roc) {
      const svgRoc = buildMultiClassRocSVG(classifRes.roc, dataset);
      if (svgRoc) {
        blocks.push({
          id: 'chart_roc_ovr',
          type: 'chart',
          title: 'Multi-Class ROC Curves (One-vs-Rest)',
          renderType: 'svg',
          svg: svgRoc,
          footnotes: [
            `Macro OvR AUC = ${classifRes.roc.macroAuc !== null ? classifRes.roc.macroAuc.toFixed(4) : 'N/A'}; Hand-Till Multi-Class M = ${classifRes.roc.handTillM !== null ? classifRes.roc.handTillM.toFixed(4) : 'N/A'}.`
          ]
        });
      }
    }

    const subtitleParts = [
      `Dependent: ${dataset.dependent} (Ref: ${dataset.refCategory.label})`,
      `VCE: ${vceObj.effectiveVce.toUpperCase()}`
    ];
    if (stepwiseActive) subtitleParts.push(`Stepwise: ${c.stepwiseMethod.replace(/_/g, ' ')}`);
    if (dataset.hasWeights) subtitleParts.push(`Weight: ${dataset.weightVar} (${dataset.weightType})`);

    return {
      title: 'Multinomial Logistic Regression',
      subtitle: subtitleParts.join(' | '),
      meta: {
        nUsed: dataset.nObs,
        nExcluded: dataset.nExcluded
      },
      blocks
    };
  }
};

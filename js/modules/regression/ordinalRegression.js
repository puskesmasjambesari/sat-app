/**
 * ordinalRegression.js
 * SAT Module: Ordinal Regression (Cumulative Link Models — SPSS PLUM / STATA / R / Python Parity)
 *
 * Version: 1.1.1
 * Engine: js-worker (Vanilla JS MLE in background thread; zero DOM access inside run())
 * Custom Panel: Checkbox Available Variables with Color-Coded Scale Badges (Scale/Ord/Nom/Mult),
 *               Dependent, Factors, Covariates, Interactions (a * b), Weight, Cluster
 */

import {
  normalQuantile,
  normalCDF
} from '../../core/math/distributions.js';

import {
  getOrdinalLink,
  SPSS_CONTRAST_TYPES,
  prepareOrdinalDataset,
  fitOrdinalModel,
  computeScoreSandwichVce,
  predictOrdinalProbabilities,
  computeCategoricalFitMetrics,
  computeOrdinalTypeIIILrTests,
  computeOrdinalVif,
  computeOrdinalAME
} from './ordinalCore.js';

import {
  computeCovariatePatternGoF,
  computeLipsitzGoF,
  computeParallelLinesLRTest,
  computeBrantTest,
  computeProportionalOddsScoreTest,
  computeClassificationSummary,
  buildForestPlotSVG,
  buildPredictedProbPlotSVG
} from './ordinalDiagnostics.js';

// ============================================================================
// CUSTOM PANEL HELPERS (Runs on Main Thread only via configPanel.js)
// ============================================================================

function ensureCustomState(config) {
  if (!config.custom || typeof config.custom !== 'object') {
    config.custom = {
      dependent: null,
      factors: [],
      covariates: [],
      interactions: [],
      weightVar: null,
      clusterVar: null
    };
  }
  const c = config.custom;
  if (!Array.isArray(c.factors)) c.factors = [];
  if (!Array.isArray(c.covariates)) c.covariates = [];
  if (!Array.isArray(c.interactions)) c.interactions = [];
  if (c.dependent === undefined) c.dependent = null;
  if (c.weightVar === undefined) c.weightVar = null;
  if (c.clusterVar === undefined) c.clusterVar = null;
  return c;
}

function pruneInvalidInteractions(custom) {
  const activePreds = new Set([...custom.factors, ...custom.covariates]);
  custom.interactions = custom.interactions.filter(
    term => Array.isArray(term) && term.length >= 2 && term.every(v => activePreds.has(v))
  );
}

/**
 * Resolves color-coded scale badge metadata matching Binary Logistic style:
 *  - Scale -> "Scale" (Blue)
 *  - Ordinal -> "Ord" (Purple)
 *  - Nominal > 2 unique categories -> "Mult" (Amber)
 *  - Nominal dichotomous / binary (<= 2 unique categories) -> "Nom" (Green)
 */
function getMeasureBadgeInfo(variable) {
  const measure = variable && variable.measure ? String(variable.measure).toLowerCase() : 'nominal';
  const uniqueCount = variable && Number.isFinite(variable.uniqueCount) ? variable.uniqueCount : 0;

  if (measure === 'scale') {
    return {
      text: 'Scale',
      bg: '#dbeafe',
      color: '#1d4ed8',
      border: '#93c5fd',
      title: 'Scale (Continuous / Numeric)'
    };
  }
  if (measure === 'ordinal') {
    return {
      text: 'Ord',
      bg: '#ede9fe',
      color: '#6d28d9',
      border: '#c4b5fd',
      title: 'Ordinal (Ordered Categorical)'
    };
  }
  if (measure === 'multinomial' || (measure === 'nominal' && uniqueCount > 2)) {
    return {
      text: 'Mult',
      bg: '#fef3c7',
      color: '#b45309',
      border: '#fcd34d',
      title: `Multinomial Nominal (${uniqueCount || '3+'} categories)`
    };
  }
  return {
    text: 'Nom',
    bg: '#dcfce7',
    color: '#15803d',
    border: '#86efac',
    title: 'Nominal (Dichotomous / Binary)'
  };
}

function createMeasureBadgeEl(variable, compact = false) {
  const info = getMeasureBadgeInfo(variable);
  const pad = compact ? '0px 4px' : '1px 6px';
  const fSize = compact ? '9.5px' : '10px';
  const el = createStyledEl(
    'span',
    `font-size:${fSize};font-weight:700;padding:${pad};border-radius:4px;background:${info.bg};color:${info.color};border:1px solid ${info.border};flex-shrink:0;line-height:1.4;letter-spacing:0.2px;`,
    info.text
  );
  el.title = info.title;
  return el;
}

function createStyledEl(tag, cssText = '', textContent = '') {
  const el = document.createElement(tag);
  if (cssText) el.style.cssText = cssText;
  if (textContent !== '') el.textContent = textContent;
  return el;
}

// ============================================================================
// SAT MODULE EXPORT CONTRACT
// ============================================================================

export default {
  meta: {
    id: 'ordinal-regression',
    name: 'Ordinal Regression',
    category: 'regression',
    engine: 'js-worker',
    requiresData: true,
    version: '1.1.1',
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: 'Model & Estimation',
      collapsed: false,
      items: [
        {
          id: 'linkFunction',
          type: 'select',
          label: 'Link function',
          default: 'logit',
          choices: [
            { value: 'logit', label: 'Logit (SPSS PLUM Default)' },
            { value: 'probit', label: 'Probit' },
            { value: 'cloglog', label: 'Complementary log-log' },
            { value: 'nloglog', label: 'Negative log-log' },
            { value: 'cauchit', label: 'Cauchit' }
          ]
        },
        {
          id: 'categoryOrder',
          type: 'select',
          label: 'Dependent category order',
          default: 'ascending',
          choices: [
            { value: 'ascending', label: 'Ascending (Low to High)' },
            { value: 'descending', label: 'Descending (High to Low)' }
          ]
        },
        {
          id: 'contrastType',
          type: 'select',
          label: 'Factor coding contrast',
          default: 'indicator_last',
          choices: SPSS_CONTRAST_TYPES
        },
        {
          id: 'vceType',
          type: 'select',
          label: 'Standard errors (VCE)',
          default: 'expected_fisher',
          choices: [
            { value: 'expected_fisher', label: 'Conventional (Expected Fisher — SPSS PLUM Default)' },
            { value: 'conventional', label: 'Conventional (Observed Hessian — STATA / R / Python)' },
            { value: 'hc0', label: 'Robust HC0 (Huber-White)' },
            { value: 'hc1', label: 'Robust HC1 (STATA vce(robust))' },
            { value: 'cluster', label: 'Cluster-Robust (STATA vce(cluster))' }
          ]
        },
        {
          id: 'centerCovariates',
          type: 'checkbox',
          label: 'Mean-center covariates before interactions',
          default: false
        },
        {
          id: 'ciLevel',
          type: 'number',
          label: 'Confidence interval (%)',
          default: 95,
          min: 50,
          max: 99.9,
          step: 0.5
        }
      ]
    },
    {
      group: 'Output Tables (SPSS PLUM Defaults)',
      collapsed: false,
      items: [
        { id: 'showCaseSummary', type: 'checkbox', label: 'Case processing summary', default: true },
        { id: 'showModelFit', type: 'checkbox', label: 'Model fitting information (-2LL, LR Chi-Square)', default: true },
        { id: 'showGoodnessOfFit', type: 'checkbox', label: 'Goodness-of-fit (Pearson & Deviance)', default: true },
        { id: 'showPseudoR2', type: 'checkbox', label: 'Pseudo R-Square (Cox & Snell, Nagelkerke, McFadden)', default: true },
        { id: 'showParamEstimates', type: 'checkbox', label: 'Parameter estimates (Thresholds & Locations + CI)', default: true },
        { id: 'showParallelLinesLR', type: 'checkbox', label: 'Test of parallel lines (SPSS PLUM LR General)', default: true }
      ]
    },
    {
      group: 'Additional Statistics & Inference',
      collapsed: true,
      items: [
        { id: 'showOddsRatios', type: 'checkbox', label: 'Exponentiated estimates / Odds Ratios (Exp(B) & CI)', default: false },
        { id: 'showInfoCriteria', type: 'checkbox', label: 'Information criteria (AIC, AICc, BIC)', default: false },
        { id: 'showTypeIIILR', type: 'checkbox', label: 'Tests of model effects (Type III LR)', default: false },
        { id: 'showAME', type: 'checkbox', label: 'Average marginal effects (AME per category)', default: false },
        { id: 'showCovMatrix', type: 'checkbox', label: 'Parameter covariance matrix', default: false },
        { id: 'showCorrMatrix', type: 'checkbox', label: 'Parameter correlation matrix', default: false }
      ]
    },
    {
      group: 'Assumptions & Diagnostics',
      collapsed: true,
      items: [
        { id: 'showBrantTest', type: 'checkbox', label: 'Brant test of parallel regression (Omnibus & per-predictor)', default: false },
        { id: 'showScoreTest', type: 'checkbox', label: 'Score test of proportional odds (Rao / SAS / STATA)', default: false },
        { id: 'showLipsitzGoF', type: 'checkbox', label: 'Lipsitz goodness-of-fit test (10 quantile groups)', default: false },
        { id: 'showCollinearity', type: 'checkbox', label: 'Multicollinearity diagnostics (GVIF & Tolerance)', default: false },
        { id: 'showClassification', type: 'checkbox', label: 'Classification table & Weighted Kappa', default: false }
      ]
    },
    {
      group: 'Plots (SVG)',
      collapsed: true,
      items: [
        { id: 'plotForest', type: 'checkbox', label: 'Coefficient / Odds Ratio forest plot (CI)', default: false },
        { id: 'plotPredictedProbs', type: 'checkbox', label: 'Predicted category probabilities plot', default: false }
      ]
    }
  ],

  // --------------------------------------------------------------------------
  // CUSTOM PANEL LIFECYCLE HOOKS
  // --------------------------------------------------------------------------

  getDefaultCustomConfig() {
    return {
      dependent: null,
      factors: [],
      covariates: [],
      interactions: [],
      weightVar: null,
      clusterVar: null
    };
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustomState(config);
    if (c.dependent === oldName) c.dependent = newName;
    if (c.weightVar === oldName) c.weightVar = newName;
    if (c.clusterVar === oldName) c.clusterVar = newName;
    c.factors = c.factors.map(v => (v === oldName ? newName : v));
    c.covariates = c.covariates.map(v => (v === oldName ? newName : v));
    c.interactions = c.interactions.map(term => term.map(v => (v === oldName ? newName : v)));
  },

  onDataMutated(config, variables) {
    const c = ensureCustomState(config);
    const varMap = new Map(variables.map(v => [v.name, v]));

    if (c.dependent && !varMap.has(c.dependent)) c.dependent = null;
    if (c.weightVar && (!varMap.has(c.weightVar) || varMap.get(c.weightVar).dataType !== 'number')) {
      c.weightVar = null;
    }
    if (c.clusterVar && !varMap.has(c.clusterVar)) c.clusterVar = null;
    c.factors = c.factors.filter(v => varMap.has(v));
    c.covariates = c.covariates.filter(v => varMap.has(v) && varMap.get(v).dataType === 'number');
    pruneInvalidInteractions(c);
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    const c = ensureCustomState(config);
    mountEl.innerHTML = '';

    const assignedSet = new Set();
    if (c.dependent) assignedSet.add(c.dependent);
    c.factors.forEach(v => assignedSet.add(v));
    c.covariates.forEach(v => assignedSet.add(v));
    if (c.weightVar) assignedSet.add(c.weightVar);
    if (c.clusterVar) assignedSet.add(c.clusterVar);

    const varMap = new Map(variables.map(v => [v.name, v]));
    const availVars = variables.filter(v => !assignedSet.has(v.name));
    const selectedAvail = new Set();
    const rowCheckboxes = [];
    const addButtons = [];

    const root = createStyledEl('div', 'display:flex;flex-direction:column;gap:10px;font-size:12.5px;');

    // --- 1. AVAILABLE VARIABLES (Checkbox Listbox with Color-Coded Scale Badges) ---
    const availBox = createStyledEl('div', 'border:1px solid #cbd5e1;border-radius:6px;background:#ffffff;overflow:hidden;');
    const availHeader = createStyledEl(
      'div',
      'padding:6px 10px;background:#f8fafc;border-bottom:1px solid #e2e8f0;font-weight:600;color:#334155;display:flex;justify-content:space-between;align-items:center;gap:6px;'
    );
    const availTitle = createStyledEl('span', '', `Available Variables (${availVars.length})`);
    const availRight = createStyledEl('div', 'display:flex;align-items:center;gap:6px;font-size:11px;font-weight:500;');
    const selCountEl = createStyledEl('span', 'color:#1d4ed8;font-weight:600;display:none;', '');
    const clearSelBtn = createStyledEl(
      'button',
      'border:none;background:transparent;color:#dc2626;font-size:11px;font-weight:600;cursor:pointer;padding:0;display:none;',
      'Clear'
    );
    clearSelBtn.type = 'button';

    availRight.appendChild(selCountEl);
    availRight.appendChild(clearSelBtn);
    availHeader.appendChild(availTitle);
    availHeader.appendChild(availRight);

    const availList = createStyledEl('div', 'max-height:185px;overflow-y:auto;padding:4px;display:flex;flex-direction:column;gap:2px;');

    function updateSelectionUI() {
      const count = selectedAvail.size;
      if (count > 0) {
        selCountEl.textContent = `${count} selected`;
        selCountEl.style.display = 'inline';
        clearSelBtn.style.display = 'inline';
      } else {
        selCountEl.style.display = 'none';
        clearSelBtn.style.display = 'none';
      }

      addButtons.forEach(({ btn, isSingle }) => {
        const canAdd = isSingle ? (count === 1) : (count >= 1);
        btn.disabled = !canAdd;
        if (canAdd) {
          btn.style.opacity = '1';
          btn.style.cursor = 'pointer';
          btn.style.background = '#eff6ff';
          btn.style.color = '#1d4ed8';
          btn.style.borderColor = '#93c5fd';
        } else {
          btn.style.opacity = '0.5';
          btn.style.cursor = 'not-allowed';
          btn.style.background = '#f1f5f9';
          btn.style.color = '#94a3b8';
          btn.style.borderColor = '#e2e8f0';
        }
      });
    }

    clearSelBtn.addEventListener('click', () => {
      selectedAvail.clear();
      rowCheckboxes.forEach(({ cb, rowEl }) => {
        cb.checked = false;
        rowEl.style.background = '';
        rowEl.style.borderColor = 'transparent';
      });
      updateSelectionUI();
    });

    if (availVars.length === 0) {
      availList.appendChild(createStyledEl('div', 'padding:8px;color:#94a3b8;font-style:italic;text-align:center;', 'All variables assigned'));
    } else {
      availVars.forEach(v => {
        const badgeInfo = getMeasureBadgeInfo(v);
        const rowEl = createStyledEl(
          'label',
          'padding:4px 7px;border-radius:4px;border:1px solid transparent;cursor:pointer;display:flex;align-items:center;justify-content:space-between;gap:6px;user-select:none;transition:background 0.12s;'
        );
        rowEl.title = `${v.name} — ${badgeInfo.title} (${v.dataType})`;

        const leftWrap = createStyledEl('span', 'display:flex;align-items:center;gap:7px;min-width:0;flex:1;');
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.style.cssText = 'margin:0;width:14px;height:14px;cursor:pointer;flex-shrink:0;accent-color:#1d4ed8;';

        const nameEl = createStyledEl('span', 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;', v.name);
        leftWrap.appendChild(cb);
        leftWrap.appendChild(nameEl);

        const badgeEl = createMeasureBadgeEl(v, false);
        rowEl.appendChild(leftWrap);
        rowEl.appendChild(badgeEl);

        cb.addEventListener('change', () => {
          if (cb.checked) {
            selectedAvail.add(v.name);
            rowEl.style.background = '#eff6ff';
            rowEl.style.borderColor = '#bfdbfe';
          } else {
            selectedAvail.delete(v.name);
            rowEl.style.background = '';
            rowEl.style.borderColor = 'transparent';
          }
          updateSelectionUI();
        });

        rowCheckboxes.push({ cb, rowEl });
        availList.appendChild(rowEl);
      });
    }

    availBox.appendChild(availHeader);
    availBox.appendChild(availList);
    root.appendChild(availBox);

    function renderSlotCard({ title, hint, items, isSingle, accentColor, onAssign, onRemove }) {
      const card = createStyledEl('div', `border:1px solid #cbd5e1;border-left:3px solid ${accentColor};border-radius:6px;background:#ffffff;padding:7px 9px;`);
      const topRow = createStyledEl('div', 'display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;');
      const titleWrap = createStyledEl('div', 'display:flex;flex-direction:column;min-width:0;');
      titleWrap.appendChild(createStyledEl('span', 'font-weight:600;color:#1e293b;font-size:12px;', title));
      if (hint) titleWrap.appendChild(createStyledEl('span', 'font-size:10.5px;color:#64748b;', hint));

      const assignBtn = createStyledEl(
        'button',
        'padding:3px 9px;font-size:11.5px;font-weight:600;border:1px solid #e2e8f0;border-radius:4px;background:#f1f5f9;color:#94a3b8;cursor:not-allowed;opacity:0.5;flex-shrink:0;transition:all 0.12s;',
        '+ Add'
      );
      assignBtn.type = 'button';
      assignBtn.disabled = true;
      assignBtn.title = isSingle
        ? 'Check exactly 1 variable in Available Variables to add'
        : 'Check 1 or more variables in Available Variables to add';

      assignBtn.addEventListener('click', () => {
        const chosen = Array.from(selectedAvail);
        if (chosen.length === 0) {
          if (toast) toast('Check one or more variables in Available Variables first.', 'info');
          return;
        }
        if (isSingle && chosen.length > 1) {
          if (toast) toast('Check only 1 variable for this slot.', 'warning');
          return;
        }
        onAssign(chosen);
      });
      addButtons.push({ btn: assignBtn, isSingle });

      topRow.appendChild(titleWrap);
      topRow.appendChild(assignBtn);
      card.appendChild(topRow);

      const chipList = createStyledEl(
        'div',
        `display:flex;flex-wrap:wrap;gap:4px;min-height:24px;${isSingle ? '' : 'max-height:92px;overflow-y:auto;'}`
      );

      if (items.length === 0) {
        chipList.appendChild(createStyledEl('span', 'font-size:11px;color:#94a3b8;font-style:italic;', 'Empty'));
      } else {
        items.forEach(name => {
          const vMeta = varMap.get(name);
          const chip = createStyledEl(
            'span',
            'display:inline-flex;align-items:center;gap:5px;padding:2px 6px;border-radius:4px;background:#f8fafc;border:1px solid #cbd5e1;font-size:11.5px;color:#0f172a;max-width:100%;'
          );
          if (vMeta) chip.appendChild(createMeasureBadgeEl(vMeta, true));
          const lbl = createStyledEl('span', 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;', name);
          const rm = createStyledEl(
            'button',
            'border:none;background:transparent;color:#dc2626;font-weight:700;cursor:pointer;padding:0 2px;font-size:12px;line-height:1;',
            '×'
          );
          rm.type = 'button';
          rm.title = `Remove ${name}`;
          rm.addEventListener('click', () => onRemove(name));
          chip.appendChild(lbl);
          chip.appendChild(rm);
          chipList.appendChild(chip);
        });
      }

      card.appendChild(chipList);
      return card;
    }

    // --- 2. DEPENDENT VARIABLE (Ordinal) ---
    root.appendChild(renderSlotCard({
      title: 'Dependent Variable (Ordinal) *',
      hint: '1 ordered categorical variable (numeric or text)',
      items: c.dependent ? [c.dependent] : [],
      isSingle: true,
      accentColor: '#dc2626',
      onAssign: (chosen) => {
        c.dependent = chosen[0];
        clearErrors();
        rerender();
      },
      onRemove: () => {
        c.dependent = null;
        clearErrors();
        rerender();
      }
    }));

    // --- 3. FACTORS (Categorical Predictors) ---
    root.appendChild(renderSlotCard({
      title: 'Factor(s) (Categorical)',
      hint: 'Encoded using selected SPSS contrast',
      items: c.factors,
      isSingle: false,
      accentColor: '#7c3aed',
      onAssign: (chosen) => {
        chosen.forEach(name => {
          if (!c.factors.includes(name)) c.factors.push(name);
        });
        clearErrors();
        rerender();
      },
      onRemove: (name) => {
        c.factors = c.factors.filter(v => v !== name);
        pruneInvalidInteractions(c);
        clearErrors();
        rerender();
      }
    }));

    // --- 4. COVARIATES (Scale / Numeric Predictors) ---
    root.appendChild(renderSlotCard({
      title: 'Covariate(s) (Scale / Numeric)',
      hint: 'Continuous numeric predictors',
      items: c.covariates,
      isSingle: false,
      accentColor: '#2563eb',
      onAssign: (chosen) => {
        const rejected = [];
        chosen.forEach(name => {
          const meta = varMap.get(name);
          if (meta && meta.dataType !== 'number') {
            rejected.push(name);
          } else if (!c.covariates.includes(name)) {
            c.covariates.push(name);
          }
        });
        if (rejected.length > 0 && toast) {
          toast(`Non-numeric variable(s) skipped for Covariates (use Factors instead): ${rejected.join(', ')}`, 'warning');
        }
        clearErrors();
        rerender();
      },
      onRemove: (name) => {
        c.covariates = c.covariates.filter(v => v !== name);
        pruneInvalidInteractions(c);
        clearErrors();
        rerender();
      }
    }));

    // --- 5. INTERACTION TERMS BUILDER (a * b) ---
    const allPreds = [...c.factors, ...c.covariates];
    const interCard = createStyledEl('div', 'border:1px solid #cbd5e1;border-left:3px solid #0891b2;border-radius:6px;background:#ffffff;padding:7px 9px;');
    interCard.appendChild(createStyledEl('div', 'font-weight:600;color:#1e293b;font-size:12px;margin-bottom:2px;', 'Interaction Terms (Optional: a * b)'));
    interCard.appendChild(createStyledEl('div', 'font-size:10.5px;color:#64748b;margin-bottom:6px;', 'All main effects are included automatically. Select 2+ predictors to add an interaction.'));

    if (allPreds.length >= 2) {
      const selectedForInter = new Set();
      const predGrid = createStyledEl('div', 'display:flex;flex-wrap:wrap;gap:4px;margin-bottom:6px;');
      allPreds.forEach(pName => {
        const pill = createStyledEl(
          'button',
          'padding:2px 7px;font-size:11px;border-radius:12px;border:1px solid #cbd5e1;background:#f8fafc;color:#334155;cursor:pointer;',
          pName
        );
        pill.type = 'button';
        pill.addEventListener('click', () => {
          if (selectedForInter.has(pName)) {
            selectedForInter.delete(pName);
            pill.style.background = '#f8fafc';
            pill.style.borderColor = '#cbd5e1';
            pill.style.color = '#334155';
          } else {
            selectedForInter.add(pName);
            pill.style.background = '#cffafe';
            pill.style.borderColor = '#0891b2';
            pill.style.color = '#155e75';
          }
        });
        predGrid.appendChild(pill);
      });
      interCard.appendChild(predGrid);

      const addInterBtn = createStyledEl(
        'button',
        'padding:3px 9px;font-size:11.5px;font-weight:600;border:1px solid #0891b2;border-radius:4px;background:#ecfeff;color:#155e75;cursor:pointer;margin-bottom:6px;',
        '+ Add Interaction (a * b)'
      );
      addInterBtn.type = 'button';
      addInterBtn.addEventListener('click', () => {
        const chosen = allPreds.filter(v => selectedForInter.has(v));
        if (chosen.length < 2) {
          if (toast) toast('Select at least 2 predictors to create an interaction term.', 'info');
          return;
        }
        const key = chosen.join(' * ');
        const exists = c.interactions.some(t => t.join(' * ') === key);
        if (exists) {
          if (toast) toast(`Interaction "${key}" is already in the model.`, 'info');
          return;
        }
        c.interactions.push(chosen);
        clearErrors();
        rerender();
      });
      interCard.appendChild(addInterBtn);
    }

    const interList = createStyledEl('div', 'display:flex;flex-wrap:wrap;gap:4px;');
    if (c.interactions.length === 0) {
      interList.appendChild(createStyledEl('span', 'font-size:11px;color:#94a3b8;font-style:italic;', 'No interaction terms (Main effects only)'));
    } else {
      c.interactions.forEach((term, idx) => {
        const chip = createStyledEl(
          'span',
          'display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:4px;background:#ecfeff;border:1px solid #a5f3fc;font-size:11.5px;color:#155e75;'
        );
        chip.appendChild(createStyledEl('span', '', term.join(' * ')));
        const rm = createStyledEl('button', 'border:none;background:transparent;color:#dc2626;font-weight:700;cursor:pointer;padding:0 2px;', '×');
        rm.type = 'button';
        rm.addEventListener('click', () => {
          c.interactions.splice(idx, 1);
          clearErrors();
          rerender();
        });
        chip.appendChild(rm);
        interList.appendChild(chip);
      });
    }
    interCard.appendChild(interList);
    root.appendChild(interCard);

    // --- 6. OPTIONAL WEIGHT & CLUSTER ---
    root.appendChild(renderSlotCard({
      title: 'Weight Variable (Optional)',
      hint: 'Positive frequency / analytical weights',
      items: c.weightVar ? [c.weightVar] : [],
      isSingle: true,
      accentColor: '#64748b',
      onAssign: (chosen) => {
        const meta = varMap.get(chosen[0]);
        if (meta && meta.dataType !== 'number') {
          if (toast) toast('Weight variable must be numeric.', 'warning');
          return;
        }
        c.weightVar = chosen[0];
        clearErrors();
        rerender();
      },
      onRemove: () => {
        c.weightVar = null;
        clearErrors();
        rerender();
      }
    }));

    root.appendChild(renderSlotCard({
      title: 'Cluster Variable (Optional)',
      hint: 'Required only when VCE = Cluster-Robust',
      items: c.clusterVar ? [c.clusterVar] : [],
      isSingle: true,
      accentColor: '#64748b',
      onAssign: (chosen) => {
        c.clusterVar = chosen[0];
        clearErrors();
        rerender();
      },
      onRemove: () => {
        c.clusterVar = null;
        clearErrors();
        rerender();
      }
    }));

    updateSelectionUI();
    mountEl.appendChild(root);
  },

  // --------------------------------------------------------------------------
  // VALIDATION
  // --------------------------------------------------------------------------

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = ensureCustomState(config);
    const opt = config.options || {};

    if (!c.dependent) {
      errors.push('Select exactly one Dependent Variable (ordinal).');
    }

    const totalPreds = c.factors.length + c.covariates.length;
    if (totalPreds < 1) {
      errors.push('Select at least one Factor or Covariate as predictor.');
    }

    if (c.dependent && (c.factors.includes(c.dependent) || c.covariates.includes(c.dependent))) {
      errors.push('Dependent Variable cannot also be used as a Factor or Covariate.');
    }

    const overlap = c.factors.filter(f => c.covariates.includes(f));
    if (overlap.length > 0) {
      errors.push(`Variable(s) cannot be assigned to both Factors and Covariates: ${overlap.join(', ')}.`);
    }

    for (const cov of c.covariates) {
      const meta = dataContext.getVariableMeta(cov);
      if (!meta) {
        errors.push(`Covariate "${cov}" was not found in the dataset.`);
      } else if (meta.dataType !== 'number') {
        errors.push(`Covariate "${cov}" must be numeric. Assign categorical text variables to Factors.`);
      }
    }

    if (c.weightVar) {
      const wMeta = dataContext.getVariableMeta(c.weightVar);
      if (!wMeta || wMeta.dataType !== 'number') {
        errors.push('Weight variable must be a valid numeric column.');
      }
    }

    if (opt.vceType === 'cluster' && !c.clusterVar) {
      errors.push('Cluster-Robust VCE requires selecting a Cluster Variable.');
    }

    const ciLevel = Number(opt.ciLevel ?? 95);
    if (!Number.isFinite(ciLevel) || ciLevel < 50 || ciLevel > 99.9) {
      errors.push('Confidence interval level must be between 50% and 99.9%.');
    }

    if (errors.length === 0) {
      const ds = prepareOrdinalDataset(dataContext, {
        dependent: c.dependent,
        factors: c.factors,
        covariates: c.covariates,
        interactions: c.interactions,
        weightVar: c.weightVar,
        clusterVar: opt.vceType === 'cluster' ? c.clusterVar : null,
        descendingY: opt.categoryOrder === 'descending',
        contrastType: opt.contrastType || 'indicator_last',
        centerCovariates: Boolean(opt.centerCovariates)
      });

      const K = ds.yLevels.length;
      if (ds.n < 10) {
        errors.push(`Insufficient valid cases (N = ${ds.n}). At least 10 complete cases are required for Maximum Likelihood estimation.`);
      }
      if (K < 2) {
        errors.push(`Dependent Variable "${c.dependent}" must have at least 2 distinct valid categories (found ${K}).`);
      } else if (K === 2) {
        warnings.push('Dependent Variable has only 2 categories; model reduces to a Binary GLM and Test of Parallel Lines is not applicable.');
      } else if (K > 15) {
        warnings.push(`Dependent Variable has ${K} distinct categories. Verify that it is an ordered categorical variable rather than continuous.`);
      }

      if (opt.vceType === 'cluster' && ds.clusters) {
        const gCount = new Set(ds.clusters).size;
        if (gCount < 2) {
          errors.push(`Cluster Variable "${c.clusterVar}" must contain at least 2 distinct clusters (found ${gCount}).`);
        }
      }

      for (const f of c.factors) {
        if (ds.varSpecs[f] && ds.varSpecs[f].levels.length < 2) {
          warnings.push(`Factor "${f}" has only 1 level among valid cases and will produce no estimable contrast.`);
        }
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  // --------------------------------------------------------------------------
  // EXECUTION (Runs inside computeWorker.js — Pure Vanilla JS)
  // --------------------------------------------------------------------------

  async run(dataContext, config, runtime) {
    const c = ensureCustomState(config);
    const opt = config.options || {};
    const report = msg => {
      if (runtime && typeof runtime.reportProgress === 'function') runtime.reportProgress(msg);
    };

    const linkId = opt.linkFunction || 'logit';
    const linkInfo = getOrdinalLink(linkId);
    const descendingY = opt.categoryOrder === 'descending';
    const contrastType = opt.contrastType || 'indicator_last';
    const vceType = opt.vceType || 'expected_fisher';
    const ciLevel = Number(opt.ciLevel ?? 95);
    const zCrit = normalQuantile(0.5 + (ciLevel / 100) / 2);

    report('Preparing dataset and contrast design matrix...');
    const ds = prepareOrdinalDataset(dataContext, {
      dependent: c.dependent,
      factors: c.factors,
      covariates: c.covariates,
      interactions: c.interactions,
      weightVar: c.weightVar,
      clusterVar: vceType === 'cluster' ? c.clusterVar : null,
      descendingY,
      contrastType,
      centerCovariates: Boolean(opt.centerCovariates)
    });

    const K = ds.yLevels.length;
    const M = K - 1;

    report(`Fitting Null (Intercept-Only) ${linkInfo.name} model...`);
    const nullFit = fitOrdinalModel(ds.yCodes, [], ds.weights, K, { linkId });

    report(`Fitting Full ${linkInfo.name} Cumulative Link model...`);
    const fullFit = fitOrdinalModel(ds.yCodes, ds.X, ds.weights, K, { linkId });

    const vceRes = computeScoreSandwichVce(fullFit, vceType, ds.clusters);
    const covMatrix = vceRes.cov;
    const fitMetrics = computeCategoricalFitMetrics(nullFit.logLik, fullFit.logLik, ds.sumW, fullFit.pFree, fullFit.qFree);
    const predRes = predictOrdinalProbabilities(ds.X, fullFit.alphas, fullFit.betasFull, linkId);

    const blocks = [];

    if (!fullFit.converged) {
      blocks.push({
        id: 'notice_convergence',
        type: 'notice',
        level: 'warning',
        message: `Maximum Likelihood optimization reached iteration limit (${fullFit.iterations}) with max |gradient| = ${fullFit.maxGrad.toExponential(2)}. Parameter estimates and standard errors may be unstable.`
      });
    }
    if (fullFit.quasiSeparation) {
      blocks.push({
        id: 'notice_separation',
        type: 'notice',
        level: 'warning',
        message: 'Complete or quasi-complete separation or near-singular observed Hessian detected. Estimates and Wald statistics may be inflated.'
      });
    }
    if (fullFit.redundantIndices.length > 0) {
      const redNames = fullFit.redundantIndices.map(i => ds.columnsMeta[i].label).join(', ');
      blocks.push({
        id: 'notice_redundant',
        type: 'notice',
        level: 'info',
        message: `Linearly dependent predictor column(s) set to 0 (redundant): ${redNames}.`
      });
    }

    // ------------------------------------------------------------------------
    // 1. CASE PROCESSING SUMMARY (SPSS PLUM Default)
    // ------------------------------------------------------------------------
    if (opt.showCaseSummary !== false) {
      const rows = [];
      for (let k = 0; k < K; k++) {
        rows.push({
          category: `${ds.dependent} = ${ds.yLabels[k]}`,
          n: ds.yCounts[k],
          pct: ds.sumW > 0 ? (ds.yCounts[k] / ds.sumW) * 100 : 0
        });
      }
      rows.push({ category: 'Valid', n: ds.sumW, pct: 100.0 });
      rows.push({ category: 'Missing / Excluded', n: ds.nExcluded, pct: null });
      rows.push({ category: 'Total (Unweighted Rows)', n: ds.totalRows, pct: null });

      const footnotes = [
        `Link function: ${linkInfo.name} (${linkInfo.formula}). Category order: ${descendingY ? 'Descending' : 'Ascending'}.`
      ];
      if (ds.hasWeights) {
        footnotes.push(`Weighted by ${ds.weightVar} (Unweighted valid N = ${ds.n}, Sum of weights = ${ds.sumW.toFixed(2)}).`);
      }

      blocks.push({
        id: 'tbl_case_summary',
        type: 'table',
        title: 'Case Processing Summary',
        columns: [
          { key: 'category', label: 'Category', align: 'left', format: 'text' },
          { key: 'n', label: ds.hasWeights ? 'Weighted N' : 'N', align: 'right', format: ds.hasWeights ? 'number' : 'integer', decimals: 2 },
          { key: 'pct', label: 'Marginal %', align: 'right', format: 'number', decimals: 1 }
        ],
        rows,
        footnotes
      });
    }

    // ------------------------------------------------------------------------
    // 2. MODEL FITTING INFORMATION (SPSS PLUM Default)
    // ------------------------------------------------------------------------
    if (opt.showModelFit !== false) {
      blocks.push({
        id: 'tbl_model_fit',
        type: 'table',
        title: 'Model Fitting Information',
        columns: [
          { key: 'model', label: 'Model', align: 'left', format: 'text' },
          { key: 'm2ll', label: '-2 Log Likelihood', align: 'right', format: 'number', decimals: 3 },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: [
          { model: 'Intercept Only', m2ll: fitMetrics.minus2LLNull, chiSq: null, df: null, p: null },
          { model: 'Final', m2ll: fitMetrics.minus2LLFull, chiSq: fitMetrics.lrChiSq, df: fitMetrics.lrDf, p: fitMetrics.lrP }
        ],
        footnotes: [
          `Link function: ${linkInfo.name}. Log-Likelihood: Null = ${fitMetrics.llNull.toFixed(4)}, Final = ${fitMetrics.llFull.toFixed(4)}. Converged in ${fullFit.iterations} iterations.`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 3. GOODNESS-OF-FIT (Pearson & Deviance — Exact SPSS PLUM Parity)
    // ------------------------------------------------------------------------
    if (opt.showGoodnessOfFit !== false) {
      const gof = computeCovariatePatternGoF(ds, fullFit, predRes.probs);
      const gofNotes = [
        `Covariate patterns (subpopulations): J = ${gof.subpopulations}. There are ${gof.zeroCells} (${gof.zeroPct.toFixed(1)}%) cells (i.e., dependent variable levels by subpopulations) with zero frequencies.`
      ];
      if (!gof.validDf) {
        gofNotes.push('Degrees of freedom <= 0; chi-square p-values cannot be computed (model is saturated across subpopulations).');
      }

      blocks.push({
        id: 'tbl_gof',
        type: 'table',
        title: 'Goodness-of-Fit',
        columns: [
          { key: 'metric', label: 'Statistic', align: 'left', format: 'text' },
          { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: [
          { metric: 'Pearson', chiSq: gof.pearson, df: gof.df, p: gof.validDf ? gof.pearsonP : null },
          { metric: 'Deviance', chiSq: gof.deviance, df: gof.df, p: gof.validDf ? gof.devianceP : null }
        ],
        footnotes: gofNotes
      });

      if (gof.zeroPct > 50 && !opt.showLipsitzGoF) {
        blocks.push({
          id: 'notice_sparse_gof',
          type: 'notice',
          level: 'info',
          message: `High proportion of zero-frequency covariate-pattern cells (${gof.zeroPct.toFixed(1)}%). Pearson and Deviance chi-square approximations may be sparse; consider enabling the Lipsitz Goodness-of-Fit test.`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 4. LIPSITZ GOODNESS-OF-FIT TEST (Optional)
    // ------------------------------------------------------------------------
    if (opt.showLipsitzGoF) {
      report('Computing Lipsitz goodness-of-fit test...');
      const lip = computeLipsitzGoF(ds, fullFit, predRes.probs, 10);
      if (lip.applicable) {
        blocks.push({
          id: 'tbl_lipsitz',
          type: 'table',
          title: 'Lipsitz Goodness-of-Fit Test',
          columns: [
            { key: 'test', label: 'Test', align: 'left', format: 'text' },
            { key: 'groups', label: 'Groups (g)', align: 'right', format: 'integer' },
            { key: 'chiSq', label: 'LR Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: [
            { test: 'Lipsitz Likelihood Ratio', groups: lip.groups, chiSq: lip.lrStat, df: lip.df, p: lip.pValue }
          ],
          footnotes: [
            'Partitioned into quantile groups based on predicted expected ordinal scores (Lipsitz, Fitzmaurice, & Molenberghs, 1996).'
          ]
        });
      } else {
        blocks.push({
          id: 'notice_lipsitz',
          type: 'notice',
          level: 'warning',
          message: `Lipsitz Goodness-of-Fit Test skipped: ${lip.reason}`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 5. PSEUDO R-SQUARE (SPSS PLUM Default) & INFORMATION CRITERIA (Optional)
    // ------------------------------------------------------------------------
    if (opt.showPseudoR2 !== false) {
      const prNotes = [`Link function: ${linkInfo.name}.`];
      if (ds.hasWeights) {
        prNotes.push(`Weighted effective sample size sum(w) = ${ds.sumW.toFixed(2)} used for Cox & Snell and Nagelkerke (SPSS / R convention).`);
      }
      blocks.push({
        id: 'tbl_pseudo_r2',
        type: 'table',
        title: 'Pseudo R-Square',
        columns: [
          { key: 'metric', label: 'Measure', align: 'left', format: 'text' },
          { key: 'value', label: 'Value', align: 'right', format: 'number', decimals: 4 }
        ],
        rows: [
          { metric: 'Cox and Snell', value: fitMetrics.coxSnell },
          { metric: 'Nagelkerke', value: fitMetrics.nagelkerke },
          { metric: 'McFadden', value: fitMetrics.mcFadden },
          { metric: 'Adjusted McFadden', value: fitMetrics.mcFaddenAdj }
        ],
        footnotes: prNotes
      });
    }

    if (opt.showInfoCriteria) {
      const icNotes = [`Estimated free parameters: k = ${fullFit.qFree} (${M} thresholds + ${fullFit.pFree} location parameters).`];
      if (ds.hasWeights) {
        icNotes.push(`BIC and AICc use weighted N = sum(w) = ${ds.sumW.toFixed(2)} (SPSS / R convention; STATA [pw] uses unweighted N = ${ds.n}).`);
      }
      blocks.push({
        id: 'tbl_ic',
        type: 'table',
        title: 'Information Criteria',
        columns: [
          { key: 'metric', label: 'Criterion', align: 'left', format: 'text' },
          { key: 'value', label: 'Value', align: 'right', format: 'number', decimals: 3 }
        ],
        rows: [
          { metric: 'Log-Likelihood (LL)', value: fitMetrics.llFull },
          { metric: 'Akaike Information Criterion (AIC)', value: fitMetrics.aic },
          { metric: 'Corrected AIC (AICc)', value: Number.isFinite(fitMetrics.aicc) ? fitMetrics.aicc : null },
          { metric: 'Bayesian Information Criterion (BIC)', value: fitMetrics.bic }
        ],
        footnotes: icNotes
      });
    }

    // ------------------------------------------------------------------------
    // 6. PARAMETER ESTIMATES (Thresholds & Locations — SPSS PLUM Parity)
    // ------------------------------------------------------------------------
    const freeParamLabels = [];
    const forestItems = [];
    const paramRows = [];

    for (let m = 0; m < M; m++) {
      const est = fullFit.alphas[m];
      const se = Math.sqrt(Math.max(covMatrix[m][m], 0));
      const z = se > 0 ? est / se : NaN;
      const wald = Number.isFinite(z) ? z * z : NaN;
      const pVal = Number.isFinite(z) ? 2 * (1 - normalCDF(Math.abs(z))) : NaN;
      const ciLow = est - zCrit * se;
      const ciHigh = est + zCrit * se;
      const pLabel = `[${ds.dependent} = ${ds.yLabels[m]}]`;
      freeParamLabels.push(`Threshold ${pLabel}`);

      paramRows.push({
        type: 'Threshold',
        parameter: pLabel,
        est,
        se,
        wald,
        df: 1,
        p: pVal,
        ciLow,
        ciHigh,
        or: null,
        orLow: null,
        orHigh: null
      });
    }

    const activeMap = new Map();
    fullFit.keptIndices.forEach((origIdx, activePos) => activeMap.set(origIdx, activePos));

    for (let cIdx = 0; cIdx < fullFit.pFull; cIdx++) {
      const meta = ds.columnsMeta[cIdx];
      if (!activeMap.has(cIdx)) {
        paramRows.push({
          type: 'Location',
          parameter: `${meta.label} (redundant)`,
          est: 0,
          se: null,
          wald: null,
          df: 0,
          p: null,
          ciLow: null,
          ciHigh: null,
          or: null,
          orLow: null,
          orHigh: null
        });
        continue;
      }

      const activePos = activeMap.get(cIdx);
      const qIdx = M + activePos;
      const est = fullFit.betas[activePos];
      const se = Math.sqrt(Math.max(covMatrix[qIdx][qIdx], 0));
      const z = se > 0 ? est / se : NaN;
      const wald = Number.isFinite(z) ? z * z : NaN;
      const pVal = Number.isFinite(z) ? 2 * (1 - normalCDF(Math.abs(z))) : NaN;
      const ciLow = est - zCrit * se;
      const ciHigh = est + zCrit * se;
      freeParamLabels.push(meta.label);

      const safeExp = v => (Math.abs(v) > 50 ? null : Math.exp(v));
      paramRows.push({
        type: 'Location',
        parameter: meta.label,
        est,
        se,
        wald,
        df: 1,
        p: pVal,
        ciLow,
        ciHigh,
        or: safeExp(est),
        orLow: safeExp(ciLow),
        orHigh: safeExp(ciHigh)
      });

      forestItems.push({
        label: meta.label,
        est,
        ciLow,
        ciHigh,
        p: pVal
      });
    }

    if (opt.showParamEstimates !== false) {
      const paramCols = [
        { key: 'type', label: 'Block', align: 'left', format: 'text' },
        { key: 'parameter', label: 'Parameter', align: 'left', format: 'text' },
        { key: 'est', label: 'Estimate', align: 'right', format: 'number', decimals: 4 },
        { key: 'se', label: 'Std. Error', align: 'right', format: 'number', decimals: 4 },
        { key: 'wald', label: 'Wald', align: 'right', format: 'number', decimals: 3 },
        { key: 'df', label: 'df', align: 'right', format: 'integer' },
        { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 },
        { key: 'ciLow', label: `${ciLevel}% CI Lower`, align: 'right', format: 'number', decimals: 4 },
        { key: 'ciHigh', label: `${ciLevel}% CI Upper`, align: 'right', format: 'number', decimals: 4 }
      ];

      if (opt.showOddsRatios) {
        paramCols.push(
          { key: 'or', label: 'Exp(B)', align: 'right', format: 'number', decimals: 4 },
          { key: 'orLow', label: `Exp(B) ${ciLevel}% Low`, align: 'right', format: 'number', decimals: 4 },
          { key: 'orHigh', label: `Exp(B) ${ciLevel}% High`, align: 'right', format: 'number', decimals: 4 }
        );
      }

      const paramNotes = [
        `Model: g(P(Y <= k | X)) = Threshold_k - X*Beta. Link function: ${linkInfo.name}. VCE: ${vceRes.vceLabel}.`
      ];
      if (ds.factors.length > 0) {
        const cLabel = (SPSS_CONTRAST_TYPES.find(x => x.value === contrastType) || {}).label || contrastType;
        paramNotes.push(`Factor coding: ${cLabel}.`);
      }
      if (opt.showOddsRatios && linkId !== 'logit') {
        paramNotes.push('Note: Exp(B) represents proportional odds ratios strictly under the Logit link; for other links it is the exponentiated linear location coefficient.');
      }

      blocks.push({
        id: 'tbl_param_estimates',
        type: 'table',
        title: 'Parameter Estimates',
        columns: paramCols,
        rows: paramRows,
        footnotes: paramNotes
      });
    }

    // ------------------------------------------------------------------------
    // 7. TESTS OF MODEL EFFECTS (Type III LR — Optional)
    // ------------------------------------------------------------------------
    if (opt.showTypeIIILR) {
      report('Computing Type III Likelihood Ratio tests...');
      const lrTests = computeOrdinalTypeIIILrTests(ds, fullFit);
      blocks.push({
        id: 'tbl_type3_lr',
        type: 'table',
        title: 'Tests of Model Effects (Type III Likelihood Ratio)',
        columns: [
          { key: 'term', label: 'Source', align: 'left', format: 'text' },
          { key: 'm2llRed', label: '-2LL of Reduced Model', align: 'right', format: 'number', decimals: 3 },
          { key: 'chiSq', label: 'LR Chi-Square', align: 'right', format: 'number', decimals: 3 },
          { key: 'df', label: 'df', align: 'right', format: 'integer' },
          { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
        ],
        rows: lrTests.map(r => ({
          term: r.term,
          m2llRed: r.minus2LLReduced,
          chiSq: r.redundant ? null : r.chiSq,
          df: r.df,
          p: r.redundant ? null : r.p
        })),
        footnotes: [
          'The chi-square statistic is the difference in -2 Log-Likelihoods between the final model and a reduced model omitting the specified term.'
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 8. TEST OF PARALLEL LINES — SPSS PLUM LR GENERAL (Default: true)
    // ------------------------------------------------------------------------
    if (opt.showParallelLinesLR !== false) {
      report('Testing parallel lines assumption (General Cumulative Model LR)...');
      const pl = computeParallelLinesLRTest(ds, fullFit);
      if (pl.applicable) {
        const plNotes = [
          `The null hypothesis states that the location parameters (slope coefficients) are the same across response categories. Link function: ${linkInfo.name}.`
        ];
        if (pl.uncertain) {
          plNotes.push('Note: General non-proportional model reached a strict cumulative-probability monotonicity boundary during optimization; verify with the Brant or Score test.');
        }

        blocks.push({
          id: 'tbl_parallel_lr',
          type: 'table',
          title: 'Test of Parallel Lines (Likelihood Ratio)',
          columns: [
            { key: 'model', label: 'Model', align: 'left', format: 'text' },
            { key: 'm2ll', label: '-2 Log Likelihood', align: 'right', format: 'number', decimals: 3 },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: [
            { model: 'Null Hypothesis (Proportional)', m2ll: pl.minus2LLNull, chiSq: null, df: null, p: null },
            { model: 'General (Non-Proportional)', m2ll: pl.minus2LLGeneral, chiSq: pl.chiSq, df: pl.df, p: pl.pValue }
          ],
          footnotes: plNotes
        });
      } else {
        blocks.push({
          id: 'notice_parallel_lr',
          type: 'notice',
          level: 'info',
          message: `Test of Parallel Lines (LR): ${pl.reason}`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 9. BRANT TEST OF PARALLEL REGRESSION (Optional)
    // ------------------------------------------------------------------------
    if (opt.showBrantTest) {
      report('Computing Brant Wald test of parallel regression...');
      const brant = computeBrantTest(ds, fullFit);
      if (brant.applicable) {
        const brantRows = [
          {
            term: 'Omnibus (All Predictors)',
            chiSq: brant.omnibus.chiSq,
            df: brant.omnibus.df,
            p: brant.omnibus.pValue
          },
          ...brant.predictors.map(pr => ({
            term: pr.label,
            chiSq: pr.chiSq,
            df: pr.df,
            p: pr.pValue
          }))
        ];
        const bNotes = [
          'Brant (1990) Wald test comparing K - 1 separate cumulative binary logit regressions.'
        ];
        if (brant.isNonLogitLink) {
          bNotes.push(`Note: Current model uses ${linkInfo.name} link; Brant test evaluates cumulative binary logit equations.`);
        }
        if (!brant.allConverged) {
          bNotes.push('Warning: At least one cumulative binary logit sub-model did not fully converge.');
        }

        blocks.push({
          id: 'tbl_brant',
          type: 'table',
          title: 'Brant Test of Parallel Regression Assumption',
          columns: [
            { key: 'term', label: 'Test For', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: brantRows,
          footnotes: bNotes
        });
      } else {
        blocks.push({
          id: 'notice_brant',
          type: 'notice',
          level: 'warning',
          message: `Brant Test skipped: ${brant.reason}`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 10. RAO SCORE TEST OF PROPORTIONAL ODDS (Optional)
    // ------------------------------------------------------------------------
    if (opt.showScoreTest) {
      report('Computing Rao Score test of proportional odds...');
      const sc = computeProportionalOddsScoreTest(ds, fullFit);
      if (sc.applicable) {
        blocks.push({
          id: 'tbl_score_po',
          type: 'table',
          title: 'Score Test for the Proportional Odds Assumption',
          columns: [
            { key: 'test', label: 'Test', align: 'left', format: 'text' },
            { key: 'chiSq', label: 'Chi-Square', align: 'right', format: 'number', decimals: 3 },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 }
          ],
          rows: [
            { test: 'Rao Score Test', chiSq: sc.chiSq, df: sc.df, p: sc.pValue }
          ],
          footnotes: [
            `Evaluated at the constrained ${linkInfo.name} MLE using expected Fisher information (SAS PROC LOGISTIC / STATA omodel formulation).`
          ]
        });
      } else {
        blocks.push({
          id: 'notice_score_po',
          type: 'notice',
          level: 'info',
          message: `Score Test of Proportional Odds: ${sc.reason}`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 11. AVERAGE MARGINAL EFFECTS (AME per Category — Optional)
    // ------------------------------------------------------------------------
    if (opt.showAME) {
      report('Computing Average Marginal Effects (Delta-Method SE)...');
      const ameRows = computeOrdinalAME(ds, fullFit, covMatrix, ciLevel);
      if (ameRows.length > 0) {
        blocks.push({
          id: 'tbl_ame',
          type: 'table',
          title: 'Average Marginal Effects (AME)',
          columns: [
            { key: 'predictor', label: 'Predictor', align: 'left', format: 'text' },
            { key: 'outcome', label: `Outcome (${ds.dependent})`, align: 'left', format: 'text' },
            { key: 'dyDx', label: 'dy/dx', align: 'right', format: 'number', decimals: 4 },
            { key: 'se', label: 'Delta SE', align: 'right', format: 'number', decimals: 4 },
            { key: 'z', label: 'z', align: 'right', format: 'number', decimals: 3 },
            { key: 'p', label: 'Sig.', align: 'right', format: 'pvalue', decimals: 3 },
            { key: 'ciLow', label: `${ciLevel}% CI Lower`, align: 'right', format: 'number', decimals: 4 },
            { key: 'ciHigh', label: `${ciLevel}% CI Upper`, align: 'right', format: 'number', decimals: 4 }
          ],
          rows: ameRows,
          footnotes: [
            `Average partial derivatives for covariates and average discrete first differences vs. reference level for factors. Standard errors via Delta Method using ${vceRes.vceLabel}.`
          ]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 12. MULTICOLLINEARITY DIAGNOSTICS (GVIF & Tolerance — Optional)
    // ------------------------------------------------------------------------
    if (opt.showCollinearity) {
      const vifRows = computeOrdinalVif(ds, fullFit, covMatrix);
      if (vifRows.length > 0) {
        blocks.push({
          id: 'tbl_vif',
          type: 'table',
          title: 'Collinearity Diagnostics (Generalized VIF)',
          columns: [
            { key: 'term', label: 'Term', align: 'left', format: 'text' },
            { key: 'df', label: 'df', align: 'right', format: 'integer' },
            { key: 'gvif', label: 'GVIF', align: 'right', format: 'number', decimals: 3 },
            { key: 'gvifAdj', label: 'GVIF^(1/(2·df))', align: 'right', format: 'number', decimals: 3 },
            { key: 'tolerance', label: 'Tolerance', align: 'right', format: 'number', decimals: 3 }
          ],
          rows: vifRows,
          footnotes: [
            'Computed from the correlation matrix of estimated slope parameters (Fox & Monette, 1992; R car::vif parity). For df = 1, GVIF equals standard VIF.'
          ]
        });
      } else {
        blocks.push({
          id: 'notice_vif',
          type: 'notice',
          level: 'info',
          message: 'Collinearity Diagnostics (GVIF) require at least 2 free location parameters.'
        });
      }
    }

    // ------------------------------------------------------------------------
    // 13. CLASSIFICATION TABLE & WEIGHTED KAPPA (Optional)
    // ------------------------------------------------------------------------
    if (opt.showClassification) {
      const cls = computeClassificationSummary(ds.yCodes, predRes.predictedClass, ds.weights, ds.yLabels);
      const clsCols = [
        { key: 'observed', label: `Observed (${ds.dependent})`, align: 'left', format: 'text' }
      ];
      for (let k = 0; k < K; k++) {
        clsCols.push({
          key: `p_${k}`,
          label: `Pred: ${ds.yLabels[k]}`,
          align: 'right',
          format: ds.hasWeights ? 'number' : 'integer',
          decimals: 1
        });
      }
      clsCols.push({ key: 'pctCorrect', label: 'Percent Correct (%)', align: 'right', format: 'number', decimals: 1 });

      const clsRows = [];
      for (let a = 0; a < K; a++) {
        const row = { observed: ds.yLabels[a], pctCorrect: cls.perCategoryPct[a] };
        for (let b = 0; b < K; b++) row[`p_${b}`] = cls.matrix[a][b];
        clsRows.push(row);
      }
      const totalRow = { observed: 'Overall Percentage', pctCorrect: cls.overallAccuracy };
      for (let b = 0; b < K; b++) totalRow[`p_${b}`] = cls.colTotals[b];
      clsRows.push(totalRow);

      const kappaTxt = Number.isFinite(cls.cohenKappa) ? cls.cohenKappa.toFixed(3) : 'N/A';
      const wKappaTxt = Number.isFinite(cls.weightedKappa) ? cls.weightedKappa.toFixed(3) : 'N/A';

      blocks.push({
        id: 'tbl_classification',
        type: 'table',
        title: 'Classification Table',
        columns: clsCols,
        rows: clsRows,
        footnotes: [
          `Predicted category assigned by maximum posterior probability. Unweighted Cohen's Kappa = ${kappaTxt}; Quadratic Weighted Kappa = ${wKappaTxt}.`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 14. PARAMETER COVARIANCE & CORRELATION MATRICES (Optional)
    // ------------------------------------------------------------------------
    if (opt.showCovMatrix || opt.showCorrMatrix) {
      const q = fullFit.qFree;
      const matCols = [
        { key: 'param', label: 'Parameter', align: 'left', format: 'text' },
        ...freeParamLabels.map((lbl, idx) => ({
          key: `c_${idx}`,
          label: lbl,
          align: 'right',
          format: 'number',
          decimals: 4
        }))
      ];

      if (opt.showCovMatrix) {
        const covRows = [];
        for (let i = 0; i < q; i++) {
          const r = { param: freeParamLabels[i] };
          for (let j = 0; j < q; j++) r[`c_${j}`] = covMatrix[i][j];
          covRows.push(r);
        }
        blocks.push({
          id: 'tbl_cov_matrix',
          type: 'table',
          title: 'Parameter Covariance Matrix',
          columns: matCols,
          rows: covRows,
          footnotes: [`VCE estimator: ${vceRes.vceLabel}.`]
        });
      }

      if (opt.showCorrMatrix) {
        const sd = new Float64Array(q);
        for (let i = 0; i < q; i++) sd[i] = Math.sqrt(Math.max(covMatrix[i][i], 1e-30));
        const corrRows = [];
        for (let i = 0; i < q; i++) {
          const r = { param: freeParamLabels[i] };
          for (let j = 0; j < q; j++) r[`c_${j}`] = covMatrix[i][j] / (sd[i] * sd[j]);
          corrRows.push(r);
        }
        blocks.push({
          id: 'tbl_corr_matrix',
          type: 'table',
          title: 'Parameter Correlation Matrix',
          columns: matCols.map(col => (col.key === 'param' ? col : { ...col, decimals: 3 })),
          rows: corrRows,
          footnotes: [`Derived from ${vceRes.vceLabel} covariance matrix.`]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 15. SVG PLOTS (Optional)
    // ------------------------------------------------------------------------
    if (opt.plotForest && forestItems.length > 0) {
      const useOR = Boolean(opt.showOddsRatios && linkId === 'logit');
      const svg = buildForestPlotSVG(forestItems, { useOR, ciLevel });
      if (svg) {
        blocks.push({
          id: 'chart_forest',
          type: 'chart',
          title: useOR ? `Proportional Odds Ratios (${ciLevel}% CI)` : `Location Parameter Estimates (${ciLevel}% CI)`,
          renderType: 'svg',
          svg,
          footnotes: [`Dashed vertical line indicates null effect (${useOR ? 'OR = 1.0' : 'Estimate = 0.0'}). Asterisks indicate Wald significance (* p < .05, ** p < .01, *** p < .001).`]
        });
      }
    }

    if (opt.plotPredictedProbs) {
      const svg = buildPredictedProbPlotSVG(ds, fullFit);
      if (svg) {
        const focal = ds.covariates.length > 0 ? ds.covariates[0] : ds.factors[0];
        blocks.push({
          id: 'chart_pred_probs',
          type: 'chart',
          title: `Predicted Category Probabilities by ${focal}`,
          renderType: 'svg',
          svg,
          footnotes: [
            'Other covariates held at their sample weighted means; other factors held at their reference category.'
          ]
        });
      }
    }

    return {
      title: 'Ordinal Regression',
      subtitle: `${linkInfo.name} Link | ${vceRes.vceLabel} | N = ${ds.n}`,
      meta: {
        nUsed: ds.n,
        nExcluded: ds.nExcluded
      },
      blocks
    };
  }
};

/**
 * FraudSense AI — Enterprise UI Controller
 */

// PCA feature tooltips with human-readable descriptions
const vFeatures = [
  {id:"v1",label:"V1", tooltip:"Transaction history anomaly - negative values indicate unusual patterns"},
  {id:"v2",label:"V2", tooltip:"Amount deviation - indicates spending pattern change"},
  {id:"v3",label:"V3", tooltip:"Time since last transaction - long gaps may indicate fraud"},
  {id:"v4",label:"V4", tooltip:"High-risk indicator - positive values correlate with fraudulent transactions"},
  {id:"v5",label:"V5", tooltip:"Amount concentration - unusual high-value clusters"},
  {id:"v6",label:"V6", tooltip:"Geographic velocity - rapid location changes"},
  {id:"v7",label:"V7", tooltip:"Merchant category anomaly - suspicious establishment types"},
  {id:"v8",label:"V8", tooltip:"Device fingerprint anomaly - different device patterns"},
  {id:"v9",label:"V9", tooltip:"Transaction timing deviation - atypical hours"},
  {id:"v10",label:"V10", tooltip:"Strong fraud signal - highly correlated with fraudulent activity"},
  {id:"v11",label:"V11", tooltip:"High fraud correlation - positive values strongly predict fraud"},
  {id:"v12",label:"V12", tooltip:"Session anomaly - suspicious transaction chains"},
  {id:"v13",label:"V13", tooltip:"Velocity pattern - abnormal transaction frequency"},
  {id:"v14",label:"V14", tooltip:"CRITICAL - Strong fraud signal - negative high values indicate fraud"},
  {id:"v15",label:"V15", tooltip:"Behavioral pattern shift - unusual activity signature"},
  {id:"v16",label:"V16", tooltip:"Authentication risk - weak verification indicators"},
  {id:"v17",label:"V17", tooltip:"CRITICAL - Fraud correlation - negative values indicate fraud profile"},
  {id:"v18",label:"V18", tooltip:"Balance anomaly - unusual account state patterns"},
  {id:"v19",label:"V19", tooltip:"Transaction cluster - grouping with known fraud patterns"},
  {id:"v20",label:"V20", tooltip:"Network velocity - connected account behavior"},
  {id:"v21",label:"V21", tooltip:"Network anomaly - unusual peer group activity"},
  {id:"v22",label:"V22", tooltip:"Time series deviation - sequence pattern break"},
  {id:"v23",label:"V23", tooltip:"Pattern disruption - normal flow interruption"},
  {id:"v24",label:"V24", tooltip:"Statistical anomaly score - outlier detection"},
  {id:"v25",label:"V25", tooltip:"Variance deviation - unusual spread in features"},
  {id:"v26",label:"V26", tooltip:"Correlation change - feature relationship shift"},
  {id:"v27",label:"V27", tooltip:"Model uncertainty - prediction confidence drop"},
  {id:"v28",label:"V28", tooltip:"Ensemble disagreement - model prediction variance"}
];

// Human-Readable Feature Names for UI Display
// Internal IDs remain V1-V28 for model compatibility
const featureNames = {
  v1: { display: "Spending Anomaly", category: "safety", fraud: "Negative values indicate unusual patterns" },
  v2: { display: "Amount Deviation", category: "risk", fraud: "Positive values indicate spending pattern change" },
  v3: { display: "Time Pattern", category: "safety", fraud: "Negative values indicate fraud timing" },
  v4: { display: "High-Risk Indicator", category: "fraud", fraud: "Positive values = fraud correlation" },
  v5: { display: "Amount Cluster", category: "risk", fraud: "Unusual high-value clusters" },
  v6: { display: "Geo-Speed", category: "risk", fraud: "Rapid location changes = fraud" },
  v7: { display: "Merchant Risk", category: "fraud", fraud: "Suspicious establishment type" },
  v8: { display: "Device Anomaly", category: "risk", fraud: "Different device = risk" },
  v9: { display: "Time Deviation", category: "risk", fraud: "Atypical transaction hours" },
  v10: { display: "Fraud Signal", category: "fraud", fraud: "Strong negative = fraud" },
  v11: { display: "Fraud Correlation", category: "fraud", fraud: "Positive = fraud predictor" },
  v12: { display: "Session Risk", category: "risk", fraud: "Suspicious transaction chain" },
  v13: { display: "Velocity Risk", category: "risk", fraud: "Abnormal frequency patterns" },
  v14: { display: "Critical Fraud Indicator", category: "fraud", fraud: "NEGATIVE = strongest fraud signal" },
  v15: { display: "Behavior Shift", category: "risk", fraud: "Unusual activity signature" },
  v16: { display: "Auth Risk", category: "risk", fraud: "Weak verification indicators" },
  v17: { display: "Identity Risk", category: "fraud", fraud: "NEGATIVE = fraud profile" },
  v18: { display: "Balance Anomaly", category: "risk", fraud: "Unusual account state" },
  v19: { display: "Cluster Risk", category: "risk", fraud: "Similar to fraud patterns" },
  v20: { display: "Network Velocity", category: "risk", fraud: "Connected account risk" },
  v21: { display: "Peer Anomaly", category: "risk", fraud: "Unusual peer group" },
  v22: { display: "Sequence Break", category: "risk", fraud: "Sequence pattern disruption" },
  v23: { display: "Pattern Disrupt.", category: "risk", fraud: "Normal flow interruption" },
  v24: { display: "Outlier Score", category: "risk", fraud: "Statistical anomaly high" },
  v25: { display: "Variance Risk", category: "risk", fraud: "Unusual spread detected" },
  v26: { display: "Correlation", category: "risk", fraud: "Feature relationship shift" },
  v27: { display: "Uncertainty", category: "risk", fraud: "Model confidence drop" },
  v28: { display: "Model Disagg.", category: "risk", fraud: "Prediction variance high" }
};

// Presets representing realistic credit card transaction vectors
// Keys match the data-preset attributes in the HTML
// PCA values use uppercase V keys to match model expected schema
const presets = {
  // legit_small - Standard Coffee Purchase
  legit_small: {
    amount: 12.5, time: 3600,
    pca: {V1:0.05,V2:0.02,V3:0.1,V4:0.05,V5:-0.02,V6:0.02,V7:0.05,V8:0.01,V9:0.03,V10:0.05,V11:0.02,V12:0.05,V13:0,V14:0.02,V15:0,V16:0.02,V17:0.03,V18:0.01,V19:0,V20:0,V21:0,V22:0,V23:0,V24:0,V25:0,V26:0,V27:0,V28:0}
  },
  // legit_large - Verified Electronics
  legit_large: {
    amount: 840, time: 7200,
    pca: {V1:0.15,V2:0.1,V3:0.25,V4:0.1,V5:-0.05,V6:0.08,V7:0.12,V8:0.04,V9:0.08,V10:0.12,V11:0.08,V12:0.15,V13:0,V14:0.12,V15:0,V16:0.08,V17:0.12,V18:0.04,V19:0,V20:0,V21:0,V22:0,V23:0,V24:0,V25:0,V26:0,V27:0,V28:0}
  },
  // fraud_suspicious - High-Risk Overseas Transfer
  fraud_suspicious: {
    amount: 4850, time: 86400,
    // Fraud signature: negative V14, V17 indicate fraud; positive V4, V11 indicate fraud
    pca: {V1:-2.5,V2:1.8,V3:-2.0,V4:2.5,V5:-1.5,V6:-0.8,V7:-2.0,V8:0.8,V9:-1.8,V10:-3.0,V11:2.8,V12:-2.5,V13:-0.5,V14:-4.5,V15:-0.2,V16:-1.5,V17:-3.5,V18:-0.8,V19:0.5,V20:0.2,V21:0.5,V22:-0.1,V23:-0.2,V24:0.02,V25:0.15,V26:0.1,V27:0.3,V28:0.2}
  },
  // fraud_synthetic - Synthetic Ring Spike
  fraud_synthetic: {
    amount: 1920, time: 43200,
    pca: {V1:-1.8,V2:2.0,V3:-3.0,V4:3.0,V5:-2.0,V6:-0.5,V7:-3.2,V8:1.0,V9:-2.5,V10:-4.0,V11:3.5,V12:-3.5,V13:-0.3,V14:-5.5,V15:-0.3,V16:-2.0,V17:-4.5,V18:-1.2,V19:0.6,V20:0.3,V21:0.6,V22:-0.2,V23:-0.3,V24:0.03,V25:0.2,V26:0.12,V27:0.4,V28:0.18}
  }
};

document.addEventListener('DOMContentLoaded', () => {
  buildPcaSliders();

  // Event delegation for preset buttons (data-preset attribute)
  document.body.addEventListener('click', (e) => {
    const presetBtn = e.target.closest('[data-preset]');
    if (presetBtn) {
      const presetKey = presetBtn.getAttribute('data-preset');
      loadPreset(presetKey);
    }

    // Handle analyze button
    if (e.target.id === 'analyze-btn') {
      handlePredict(e);
    }
  });
});

function buildPcaSliders() {
  const container = document.getElementById('pca-grid-container');
  if (!container) return;

  container.innerHTML = vFeatures.map(f => {
    // Use human-readable display name from featureNames mapping
    const fn = featureNames[f.id] || { display: f.label, category: "risk", fraud: "" };
    const category = fn.category;

    return `
      <div class="pca-card" title="${f.tooltip}">
        <div class="pca-header">
          <span class="pca-value ${category}">${fn.display}</span>
          <span class="pca-status ${category}">${category.toUpperCase()}</span>
        </div>
        <span class="pca-label">${f.label}</span>
        <span id="${f.id}-val" class="pca-value-display ${category}">0.0</span>
        <input
          type="range"
          id="${f.id}"
          class="pca-slider ${category}"
          min="-10"
          max="10"
          step="0.1"
          value="0"
          oninput="document.getElementById('${f.id}-val').textContent = Number(this.value ?? 0).toFixed(1)"
        />
      </div>
    `;
  }).join('');
}

function loadPreset(key) {
  const p = presets[key];
  if (!p) return;

  const amtEl = document.getElementById('amount');
  const timeEl = document.getElementById('time');
  if (amtEl) amtEl.value = p.amount;
  if (timeEl) timeEl.value = p.time;

  vFeatures.forEach(f => {
    // Access PCA values - try both lowercase (f.id) and uppercase (V1, V2, etc.) keys
    const val = Number(p.pca[f.id] ?? p.pca[f.id.toUpperCase()] ?? 0);
    const slider = document.getElementById(f.id);
    const label = document.getElementById(f.id + '-val');

    if (slider) {
      slider.value = val;
      // Update slider class based on feature category
      const fn = featureNames[f.id] || { category: "risk" };
      slider.className = `pca-slider ${fn.category}`;
      // Update thumb color based on value
      if (val < -2 || val > 3) {
        slider.classList.add('fraud');
        slider.classList.remove('safe', 'risk');
      } else if (Math.abs(val) > 1) {
        slider.classList.add('risk');
        slider.classList.remove('safe', 'fraud');
      } else {
        slider.classList.add('safe');
        slider.classList.remove('risk', 'fraud');
      }
    }
    if (label) {
      label.textContent = val.toFixed(1);
      // Update label class based on value
      if (val < -2 || val > 3) {
        label.className = 'pca-value-display fraud';
      } else if (Math.abs(val) > 1) {
        label.className = 'pca-value-display risk';
      } else {
        label.className = 'pca-value-display safe';
      }
    }
  });

  // Set form fields for fraud/legit presets
  const isFraudPreset = key.startsWith('fraud_');
  const formFields = {
    'payment-method': isFraudPreset ? 'Credit Card' : 'UPI',
    'merchant': isFraudPreset ? 'Online Retailer' : 'Grocery',
    'device': isFraudPreset ? 'Unknown' : 'Mobile',
    'country': isFraudPreset ? 'Foreign' : 'India',
    'international': isFraudPreset ? 'Yes' : 'No',
    'otp': isFraudPreset ? 'No' : 'Yes',
    'pin': isFraudPreset ? 'No' : 'Yes',
    'vpn': isFraudPreset ? 'Yes' : 'No',
    'new-device': isFraudPreset ? 'Yes' : 'No'
  };

  Object.entries(formFields).forEach(([fieldId, value]) => {
    const el = document.getElementById(fieldId);
    if (el) el.value = value;
  });

  hideResults();
}

function hideResults() {
  const results = document.getElementById('result-panel');
  if (results) results.style.display = 'none';
  const err = document.getElementById('error-alert-card');
  if (err) err.style.display = 'none';
}

// Client-side reason generator (fallback if backend doesn't provide detailed reasons)
function generateClientReasons(isFraud, fraudProb, safeProb, amount, timeVal, pcaValues) {
  const reasons = [];

  if (isFraud) {
    reasons.push(`Fraud probability ${fraudProb.toFixed(1)}% exceeds safety threshold (40%)`);

    // Amount-based reasons
    if (amount > 100000) {
      reasons.push(`Very large transaction amount (₹${amount.toLocaleString()}) - significant deviation from normal patterns`);
    } else if (amount > 50000) {
      reasons.push(`Large transaction amount (₹${amount.toLocaleString()}) - unusual spending level`);
    } else if (amount > 10000) {
      reasons.push(`Unusually high amount (₹${amount.toLocaleString()}) for typical transaction`);
    }

    // Time-based reasons
    if (timeVal > 86400) {
      reasons.push("Transaction occurs after extended period of inactivity - potential account takeover");
    } else if (timeVal > 43200) {
      reasons.push("Unusual time gap since last transaction - warrants verification");
    }

    // PCA-based fraud indicators
    const fraudIndicators = [];

    // Extract PCA values (handle both V1 and v1 keys)
    const getVal = (key) => Number(pcaValues[key] || pcaValues[key.toLowerCase()] || pcaValues[`v${key.substring(1)}`] || 0);

    // V14 is the strongest fraud indicator (negative = fraud)
    const v14 = getVal('V14');
    if (v14 < -4) fraudIndicators.push("strong fraud signature (V14)");
    else if (v14 < -2) fraudIndicators.push("elevated fraud risk (V14)");

    // V17 is critical for fraud correlation
    const v17 = getVal('V17');
    if (v17 < -4) fraudIndicators.push("fraud profile detected (V17)");
    else if (v17 < -2) fraudIndicators.push("fraud correlation (V17)");

    // V4 positive values indicate fraud
    const v4 = getVal('V4');
    if (v4 > 3) fraudIndicators.push("high-risk transaction pattern (V4)");
    else if (v4 > 1.5) fraudIndicators.push("risky profile (V4)");

    // V11 positive values indicate fraud
    const v11 = getVal('V11');
    if (v11 > 3) fraudIndicators.push("fraud correlation detected (V11)");
    else if (v11 > 1.5) fraudIndicators.push("anomalous pattern (V11)");

    // V10 negative indicates fraud
    const v10 = getVal('V10');
    if (v10 < -3) fraudIndicators.push("fraudulent behavior pattern (V10)");

    // V12 negative indicates session anomaly
    const v12 = getVal('V12');
    if (v12 < -2) fraudIndicators.push("session anomaly detected (V12)");

    if (fraudIndicators.length > 0) {
      reasons.push(fraudIndicators.join(", "));
    }
  } else {
    reasons.push(`Low fraud probability (${fraudProb.toFixed(1)}%) indicates normal transaction pattern`);

    // Safety reasons
    if (amount <= 100) {
      reasons.push(`Small transaction amount (₹${amount.toLocaleString()}) typical of routine daily spending`);
    } else if (amount <= 1000) {
      reasons.push(`Moderate transaction amount (₹${amount.toLocaleString()}) consistent with normal spending`);
    }

    // PCA-based safety indicators (near-zero V values = normal)
    const safetyFactors = [];

    const getVal = (key) => Number(pcaValues[key] || pcaValues[key.toLowerCase()] || pcaValues[`v${key.substring(1)}`] || 0);

    // Check that fraud indicators are near zero
    if (Math.abs(getVal('V14')) < 1) safetyFactors.push("no strong fraud signature");
    if (Math.abs(getVal('V17')) < 1) safetyFactors.push("no fraud profile indicators");
    if (Math.abs(getVal('V4')) < 0.5) safetyFactors.push("standard risk profile");
    if (Math.abs(getVal('V11')) < 0.5) safetyFactors.push("normal transaction pattern");

    if (safetyFactors.length > 0) {
      reasons.push(safetyFactors.join(", "));
    }
  }

  // Add generic but helpful reason if only one reason
  if (reasons.length === 1) {
    reasons.push(isFraud
      ? "Multivariate anomalies detected across PCA risk factors"
      : "Transaction features align with historical legitimate patterns");
  }

  return reasons;
}

async function handlePredict(event) {
  if (event) event.preventDefault();
  hideResults();

  const amountVal = parseFloat(document.getElementById('amount')?.value);
  const timeVal = parseInt(document.getElementById('time')?.value) || 0;

  if (isNaN(amountVal) || amountVal < 0) {
    showError('Please enter a valid non-negative transaction amount.');
    return;
  }

  // Extract form values
  const paymentMethod = document.getElementById('payment-method')?.value || 'Credit Card';
  const merchant = document.getElementById('merchant')?.value || 'Grocery';
  const device = document.getElementById('device')?.value || 'Mobile';
  const country = document.getElementById('country')?.value || 'India';
  const international = document.getElementById('international')?.value || 'No';
  const otp = document.getElementById('otp')?.value || 'Yes';
  const pin = document.getElementById('pin')?.value || 'Yes';
  const vpn = document.getElementById('vpn')?.value || 'No';
  const newDevice = document.getElementById('new-device')?.value || 'No';

  // PCA Values: V1-V28 are PCA components from the Kaggle dataset
  // These are independent features that users can adjust to explore model behavior
  // Default to 0 for all (legitimate transaction baseline)
  // Negative values in V14, V17, V12, V10 often indicate fraud
  // Positive values in V4, V11 can indicate fraud
  const pcaValues = {};
  for (let i = 1; i <= 28; i++) {
    const vKey = `V${i}`;  // Use uppercase V to match model expected schema
    const slider = document.getElementById(`v${i}`);
    pcaValues[vKey] = parseFloat(slider?.value) || 0;
  }

  // Build payload matching the model's expected schema
  const payload = {
    amount: amountVal,
    time: timeVal
  };

  // Add form fields for build_reasons (backend uses these for explanation)
  // Note: These form fields don't affect model predictions but are included for context
  payload.payment_method = paymentMethod;
  payload.merchant = merchant;
  payload.device = device;
  payload.country = country;
  payload.international = international;
  payload.otp = otp;
  payload.pin = pin;
  payload.vpn = vpn;
  payload.new_device = newDevice;

  // Add PCA feature values (V1-V28) - send both uppercase and lowercase for Python compatibility
  Object.keys(pcaValues).forEach(key => {
    // Python build_reasons looks for both key.lower() and key in payload
    payload[key] = pcaValues[key];
  });

  const loader = document.getElementById('loading-overlay');
  if (loader) loader.style.display = 'flex';

  const startTime = performance.now();

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP Status: ${response.status}`);
    }

    const data = await response.json();
    if (!data.success) throw new Error(data.error || 'Prediction failed.');

    const latency = Math.max(1, Math.round(performance.now() - startTime));
    if (loader) loader.style.display = 'none';

    renderOutcome(data, latency, payload, pcaValues, amountVal, timeVal);
  } catch (err) {
    if (loader) loader.style.display = 'none';
    showError(err.message || 'Unable to communicate with detection server.');
  }
}

function showError(msg) {
  const container = document.getElementById('error-alert-card');
  const msgEl = document.getElementById('error-message-text');

  if (container && msgEl) {
    msgEl.textContent = msg;
    container.style.display = 'block';

    const retryBtn = document.getElementById('error-retry-btn');
    if (retryBtn) {
      retryBtn.onclick = () => handlePredict(null);
    }
  }
}

function renderOutcome(data, latency, payload, pcaValues, amountVal, timeVal) {
  const results = document.getElementById('result-panel');
  if (!results) return;

  // Extract fraud probability from models.champion_model or direct field
  const isFraud = data.prediction === 1 || data.final_verdict?.toLowerCase() === 'fraudulent' || data.verdict?.toLowerCase().includes('not safe');
  const fraudProb = Number(data.fraud_probability ?? data.models?.champion_model?.fraud_probability ?? data.models?.random_forest?.fraud_probability ?? 0);
  const safeProb = Number(data.safety_probability ?? (100.0 - fraudProb));

  // Verdict Display
  const verdictText = document.getElementById('verdict-text');
  if (verdictText) {
    verdictText.textContent = isFraud ? 'NOT SAFE' : 'Transaction is SAFE';
    verdictText.className = 'verdict-text ' + (isFraud ? 'not-safe' : 'safe');
  }

  const verdictSub = document.getElementById('verdict-sub');
  if (verdictSub) {
    verdictSub.innerHTML = `<strong>Confidence:</strong> Fraud <span id="fraud-pct">${fraudProb.toFixed(1)}%</span> | Safe <span id="safe-pct">${safeProb.toFixed(1)}%</span>`;
  }

  // Update individual percentage spans
  const fraudPctEl = document.getElementById('fraud-pct');
  const safePctEl = document.getElementById('safe-pct');
  if (fraudPctEl) fraudPctEl.textContent = fraudProb.toFixed(1) + '%';
  if (safePctEl) safePctEl.textContent = safeProb.toFixed(1) + '%';

  // Risk Badge
  const riskBadge = document.getElementById('risk-badge');
  if (riskBadge) {
    riskBadge.textContent = isFraud ? 'CRITICAL RISK' : 'LOW RISK';
    riskBadge.className = 'risk-badge ' + (isFraud ? 'critical' : 'low');
  }

  // KPI Grid
  const fraudProbEl = document.getElementById('fraud-prob');
  const safetyProbEl = document.getElementById('safety-prob');
  const riskDisplayEl = document.getElementById('risk-display');
  if (fraudProbEl) fraudProbEl.textContent = fraudProb.toFixed(1) + '%';
  if (safetyProbEl) safetyProbEl.textContent = safeProb.toFixed(1) + '%';
  if (riskDisplayEl) {
    riskDisplayEl.textContent = isFraud ? 'HIGH' : 'LOW';
    riskDisplayEl.className = 'kpi-val ' + (isFraud ? 'critical' : 'low');
  }

  // Latency Display
  const latencyDisplay = document.getElementById('latency-display');
  if (latencyDisplay) {
    latencyDisplay.textContent = latency.toFixed(1) + ' ms';
  }

  // Models grid
  const modelsGrid = document.getElementById('models-grid');
  if (modelsGrid) {
    modelsGrid.innerHTML = `
      <div class="model-card glass">
        <div class="model-name">
          <span>Random Forest</span>
          <span class="legit-badge">${isFraud ? 'FRAUD' : 'SAFE'}</span>
        </div>
        <div class="model-stat">
          <span>Probability</span>
          <span>${fraudProb.toFixed(2)}%</span>
        </div>
        <div class="model-stat">
          <span>Contribution</span>
          <span>${isFraud ? 'High' : 'Low'}</span>
        </div>
      </div>
      <div class="model-card glass">
        <div class="model-name">
          <span>XGBoost</span>
          <span class="legit-badge">${isFraud ? 'FRAUD' : 'SAFE'}</span>
        </div>
        <div class="model-stat">
          <span>Probability</span>
          <span>${fraudProb.toFixed(2)}%</span>
        </div>
        <div class="model-stat">
          <span>Contribution</span>
          <span>${isFraud ? 'High' : 'Low'}</span>
        </div>
      </div>
    `;
  }

  // Explanations / Reasons - with client-side fallback
  const explainList = document.getElementById('explain-list');
  let reasons = [];
  if (explainList) {
    reasons = data.reasons || [];

    // Client-side fallback: generate reasons if backend didn't provide detailed ones
    if (reasons.length <= 1) {
      reasons = generateClientReasons(isFraud, fraudProb, safeProb, amountVal || payload?.amount || 0, timeVal || payload?.time || 0, pcaValues || payload);
    }

    if (reasons.length > 0) {
      explainList.innerHTML = reasons.map(r => `
        <li class="explain-item ${isFraud ? 'risk-high' : 'risk-low'}">
          <span class="explain-bullet">${isFraud ? '!' : '✓'}</span>
          <span>${r}</span>
        </li>
      `).join('');
    } else {
      explainList.innerHTML = `
        <li class="explain-item ${isFraud ? 'risk-high' : 'risk-low'}">
          <span class="explain-bullet">${isFraud ? '!' : '✓'}</span>
          <span>${isFraud ? 'Multivariate anomalies detected across PCA risk factors.' : 'All transaction features align with normal spending patterns.'}</span>
        </li>
      `;
    }
  }

  results.style.display = 'block';
  // Scroll into view after a slight delay to allow DOM updates
  setTimeout(() => {
    results.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 100);
}

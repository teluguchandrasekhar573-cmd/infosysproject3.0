/* ============================================================
   SalesGenieAI - Shared Application JavaScript
   ============================================================ */

const API = 'http://localhost:8001/api';

/* ── Auth helpers ────────────────────────────────────────── */
const Auth = {
  getToken:  () => localStorage.getItem('sg_token'),
  getUser:   () => JSON.parse(localStorage.getItem('sg_user') || '{}'),
  setToken:  (t) => localStorage.setItem('sg_token', t),
  setUser:   (u) => localStorage.setItem('sg_user', JSON.stringify(u)),
  clear:     () => { localStorage.removeItem('sg_token'); localStorage.removeItem('sg_user'); },
  isLoggedIn:() => !!localStorage.getItem('sg_token'),
  headers:   () => ({
    'Content-Type': 'application/json',
    'Authorization': 'Bearer ' + (localStorage.getItem('sg_token') || '')
  })
};

/* ── API fetch wrapper ───────────────────────────────────── */
async function apiFetch(path, options = {}) {
  const url = API + path;
  const cfg = {
    headers: Auth.headers(),
    ...options,
  };
  if (options.body && typeof options.body === 'object' && !(options.body instanceof FormData)) {
    cfg.body = JSON.stringify(options.body);
  }
  try {
    const res = await fetch(url, cfg);
    if (res.status === 401) { Auth.clear(); window.location.href = '/app/login.html'; return null; }
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const ct = res.headers.get('content-type') || '';
    if (ct.includes('application/json')) return res.json();
    return res;
  } catch (err) {
    console.error('API error:', path, err);
    throw err;
  }
}

/* ── Toast notifications ─────────────────────────────────── */
function showToast(message, type = 'info', duration = 3500) {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const icons = { success: '✅', error: '❌', warning: '⚠️', info: 'ℹ️' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${message}</span>`;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), duration);
}

/* ── Modal helpers ───────────────────────────────────────── */
function openModal(id)  { document.getElementById(id)?.classList.add('open'); }
function closeModal(id) { document.getElementById(id)?.classList.remove('open'); }

/* ── Format helpers ──────────────────────────────────────── */
function fmtCurrency(val, currency = 'USD') {
  return new Intl.NumberFormat('en-US', { style: 'currency', currency, maximumFractionDigits: 0 }).format(val || 0);
}
function fmtNumber(val)   { return new Intl.NumberFormat('en-US').format(val || 0); }
function fmtPct(val)      { return (val || 0).toFixed(1) + '%'; }
function fmtDate(str)     {
  if (!str) return '—';
  return new Date(str).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}
function timeAgo(str) {
  if (!str) return '—';
  const diff = Date.now() - new Date(str).getTime();
  const min = Math.floor(diff / 60000);
  if (min < 60) return `${min}m ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h ago`;
  return `${Math.floor(hr / 24)}d ago`;
}
function capitalize(str) { return str ? str.charAt(0).toUpperCase() + str.slice(1) : ''; }

/* ── Score badge helper ──────────────────────────────────── */
function scoreBadge(score) {
  const cat = score >= 80 ? 'Very Hot' : score >= 60 ? 'Hot' : score >= 40 ? 'Warm' : 'Cold';
  const cls = { 'Very Hot': 'red', 'Hot': 'orange', 'Warm': 'yellow', 'Cold': 'blue' }[cat];
  return `<span class="badge badge-${cls}">${cat} (${score})</span>`;
}

function riskBadge(level) {
  const cls = { Critical: 'red', High: 'orange', Medium: 'yellow', Low: 'green', Minimal: 'blue' }[level] || 'gray';
  return `<span class="badge badge-${cls}">${level}</span>`;
}

function segmentBadge(segment) {
  const cls = { VIP: 'purple', Premium: 'blue', Regular: 'green',
    New: 'cyan', Inactive: 'gray', 'High Value': 'orange', 'At Risk': 'red' }[segment] || 'gray';
  return `<span class="badge badge-${cls}">${segment}</span>`;
}

/* ── Sidebar active link ─────────────────────────────────── */
function initNav() {
  const page = window.location.pathname.split('/').pop() || 'index.html';
  document.querySelectorAll('.nav-item').forEach(el => {
    if (el.getAttribute('href') === page) el.classList.add('active');
  });

  // Populate user info
  const user = Auth.getUser();
  document.querySelectorAll('.user-name').forEach(el => el.textContent = user.full_name || 'User');
  document.querySelectorAll('.user-role').forEach(el => el.textContent = capitalize(user.role?.replace('_', ' ') || 'User'));
  document.querySelectorAll('.user-avatar').forEach(el => el.textContent = (user.full_name || 'U')[0].toUpperCase());

  // Mobile sidebar toggle
  const toggle = document.getElementById('sidebar-toggle');
  const sidebar = document.getElementById('sidebar');
  if (toggle && sidebar) {
    toggle.addEventListener('click', () => sidebar.classList.toggle('open'));
  }

  // Logout
  document.querySelectorAll('#logout-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      Auth.clear();
      window.location.href = 'login.html';
    });
  });
}

/* ── Redirect guards ─────────────────────────────────────── */
function requireAuth() {
  if (!Auth.isLoggedIn()) window.location.href = '/app/login.html';
}
function redirectIfLoggedIn() {
  if (Auth.isLoggedIn()) window.location.href = '/app/dashboard.html';
}

/* ── Chart.js default config ─────────────────────────────── */
function chartDefaults() {
  if (typeof Chart === 'undefined') return;
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.color = '#64748b';
  Chart.defaults.plugins.legend.labels.padding = 16;
  Chart.defaults.plugins.tooltip.backgroundColor = '#0f172a';
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
}

const CHART_COLORS = {
  primary:  'rgba(99,102,241,1)',
  primaryA: 'rgba(99,102,241,0.12)',
  success:  'rgba(34,197,94,1)',
  successA: 'rgba(34,197,94,0.12)',
  warning:  'rgba(234,179,8,1)',
  danger:   'rgba(239,68,68,1)',
  info:     'rgba(14,165,233,1)',
  purple:   'rgba(124,58,237,1)',
  palette:  ['#6366f1','#22c55e','#0ea5e9','#eab308','#ef4444','#f97316','#7c3aed','#ec4899'],
};

/* ── Generic line chart ──────────────────────────────────── */
function renderLineChart(canvasId, labels, datasets, yPrefix = '') {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  if (ctx._chartInstance) ctx._chartInstance.destroy();
  const chart = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: datasets.length > 1 } },
      scales: {
        y: {
          grid: { color: '#f1f5f9' },
          ticks: { callback: v => yPrefix + fmtNumber(v) }
        },
        x: { grid: { display: false } }
      }
    }
  });
  ctx._chartInstance = chart;
  return chart;
}

/* ── Generic bar chart ───────────────────────────────────── */
function renderBarChart(canvasId, labels, datasets, yPrefix = '') {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  if (ctx._chartInstance) ctx._chartInstance.destroy();
  const chart = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: datasets.length > 1 } },
      scales: {
        y: { grid: { color: '#f1f5f9' }, ticks: { callback: v => yPrefix + fmtNumber(v) } },
        x: { grid: { display: false } }
      }
    }
  });
  ctx._chartInstance = chart;
  return chart;
}

/* ── Generic doughnut chart ──────────────────────────────── */
function renderDoughnutChart(canvasId, labels, data, colors) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  if (ctx._chartInstance) ctx._chartInstance.destroy();
  const chart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{ data, backgroundColor: colors || CHART_COLORS.palette, borderWidth: 0, hoverOffset: 4 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false, cutout: '70%',
      plugins: { legend: { position: 'bottom' } }
    }
  });
  ctx._chartInstance = chart;
  return chart;
}

/* ── Init on every page ──────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  chartDefaults();
  initNav();
});

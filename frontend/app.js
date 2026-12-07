const state = {
  user: null,
  authMode: 'login',
  files: [],
  selectedScope: null,
  previewFilename: null,
  settings: null,
  modalProvider: 'gemini',
  chatHistory: [],
  summaryRaw: '',
  flashcards: [],
  flashcardIdx: 0,
  flashcardFlipped: false,
  flashcardKnown: new Set(),
  quizQuestions: [],
  quizAnswers: {},
  studyMode: 'flashcards',
};

if (window.marked) {
  marked.setOptions({ breaks: true, gfm: true });
}

function renderMarkdown(mdText) {
  if (!window.marked) return escapeHtml(mdText);
  return marked.parse(mdText || '');
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDate(isoStr) {
  if (!isoStr) return '—';
  try {
    return new Date(isoStr).toLocaleString('tr-TR', {
      day: '2-digit',
      month: '2-digit',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return isoStr;
  }
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  const colors = {
    info: 'bg-slate-800 border-slate-700 text-slate-100',
    success: 'bg-emerald-950/90 border-emerald-500/40 text-emerald-200',
    warning: 'bg-amber-950/90 border-amber-500/40 text-amber-200',
    error: 'bg-rose-950/90 border-rose-500/40 text-rose-200',
  };
  const toast = document.createElement('div');
  toast.className = `px-4 py-3 rounded-xl border shadow-xl text-xs font-medium flex items-center gap-2.5 backdrop-blur-md transition-all ${colors[type] || colors.info}`;
  toast.innerHTML = `<span class="flex-1">${escapeHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(6px)';
    setTimeout(() => toast.remove(), 250);
  }, 4200);
}

async function apiFetch(url, options = {}) {
  const token = localStorage.getItem('mindvault_token');
  const headers = new Headers(options.headers || {});
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  const res = await fetch(url, { ...options, headers, credentials: 'same-origin' });
  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }

  if (res.status === 401 && !url.startsWith('/api/auth/')) {
    handleUnauthorized();
    throw new Error((data && data.detail) || 'Oturum gerekli.');
  }

  if (!res.ok) {
    if (data && data.error === 'API_KEY_MISSING') {
      showToast(data.detail || 'API anahtarı gerekli.', 'warning');
      openSettingsModal();
      throw new Error('API_KEY_MISSING');
    }
    const msg = (data && (data.detail || data.message)) || `Sunucu hatası (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

// ---------------- Initialization & Auth ----------------
document.addEventListener('DOMContentLoaded', async () => {
  initDropZone();
  initChatTextarea();
  switchTab('chat');
  await checkAuthAndBoot();
  if (window.lucide) lucide.createIcons();
});

async function checkAuthAndBoot() {
  try {
    const status = await apiFetch('/api/auth/status');
    const notice = document.getElementById('firstAdminNotice');
    if (notice) {
      notice.classList.toggle('hidden', !status.allow_first_admin);
    }

    if (status.authenticated && status.user) {
      await onAuthenticated(status.user);
    } else {
      switchAuthTab(status.has_users ? 'login' : 'register');
      openAuthModal();
    }
  } catch (err) {
    console.error('Auth status error:', err);
    openAuthModal();
  }
}

function handleUnauthorized() {
  localStorage.removeItem('mindvault_token');
  state.user = null;
  openAuthModal();
}

function openAuthModal() {
  const modal = document.getElementById('authModal');
  modal.classList.remove('hidden');
  modal.classList.add('flex');
  document.getElementById('authErrorBox').classList.add('hidden');
  if (window.lucide) lucide.createIcons();
}

function closeAuthModal() {
  const modal = document.getElementById('authModal');
  modal.classList.add('hidden');
  modal.classList.remove('flex');
}

function switchAuthTab(mode) {
  state.authMode = mode;
  const loginBtn = document.getElementById('authTabLogin');
  const regBtn = document.getElementById('authTabRegister');
  const fullNameGrp = document.getElementById('authFullNameGroup');
  const submitBtn = document.getElementById('authSubmitBtn');
  document.getElementById('authErrorBox').classList.add('hidden');

  if (mode === 'login') {
    loginBtn.className = 'py-2 rounded-lg text-xs font-semibold transition bg-indigo-600 text-white cursor-pointer';
    regBtn.className = 'py-2 rounded-lg text-xs font-semibold transition text-slate-400 hover:text-white cursor-pointer';
    fullNameGrp.classList.add('hidden');
    submitBtn.textContent = 'Giriş Yap';
  } else {
    regBtn.className = 'py-2 rounded-lg text-xs font-semibold transition bg-indigo-600 text-white cursor-pointer';
    loginBtn.className = 'py-2 rounded-lg text-xs font-semibold transition text-slate-400 hover:text-white cursor-pointer';
    fullNameGrp.classList.remove('hidden');
    submitBtn.textContent = 'Hesap Oluştur ve Başla';
  }
}

async function submitAuthForm(e) {
  e.preventDefault();
  const errBox = document.getElementById('authErrorBox');
  const btn = document.getElementById('authSubmitBtn');
  errBox.classList.add('hidden');
  btn.disabled = true;

  const username = document.getElementById('authUsername').value.trim();
  const password = document.getElementById('authPassword').value;
  const fullName = document.getElementById('authFullName').value.trim();

  try {
    const endpoint = state.authMode === 'login' ? '/api/auth/login' : '/api/auth/register';
    const payload =
      state.authMode === 'login'
        ? { username, password }
        : { username, password, full_name: fullName };

    const res = await apiFetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (res.access_token) {
      localStorage.setItem('mindvault_token', res.access_token);
    }
    closeAuthModal();
    await onAuthenticated(res.user);
    showToast(`Hoş geldiniz, ${res.user.username}!`, 'success');
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
  }
}

async function onAuthenticated(user) {
  state.user = user;
  state.selectedScope = null;
  state.previewFilename = null;
  clearChat();

  const badge = document.getElementById('userHeaderBadge');
  const nameEl = document.getElementById('userHeaderName');
  const roleBadge = document.getElementById('userRoleBadge');
  const adminTabBtn = document.getElementById('adminTabBtn');
  const persistEnvRow = document.getElementById('persistEnvRow');

  badge.classList.remove('hidden');
  badge.classList.add('flex');
  nameEl.textContent = user.username;

  const isAdmin = user.role === 'admin';
  roleBadge.classList.toggle('hidden', !isAdmin);
  adminTabBtn.classList.toggle('hidden', !isAdmin);
  adminTabBtn.classList.toggle('flex', isAdmin);
  if (persistEnvRow) persistEnvRow.classList.toggle('hidden', !isAdmin);

  await Promise.all([loadSettings(), loadFiles()]);
  if (isAdmin) {
    loadAdminOverview();
  }
  if (window.lucide) lucide.createIcons();
}

async function logoutUser() {
  try {
    await apiFetch('/api/auth/logout', { method: 'POST' });
  } catch {
    // ignore
  }
  localStorage.removeItem('mindvault_token');
  state.user = null;
  state.files = [];
  renderFileList();
  clearChat();
  document.getElementById('userHeaderBadge').classList.add('hidden');
  document.getElementById('adminTabBtn').classList.add('hidden');
  switchTab('chat');
  await checkAuthAndBoot();
}

// ---------------- Settings Modal ----------------
async function loadSettings() {
  try {
    const s = await apiFetch('/api/settings');
    state.settings = s;
    state.modalProvider = s.provider;
    updateSettingsUI();
  } catch (err) {
    console.error('Settings load error:', err);
  }
}

function updateSettingsUI() {
  const s = state.settings;
  if (!s) return;

  const dot = document.getElementById('apiStatusDot');
  const txt = document.getElementById('apiStatusText');
  const banner = document.getElementById('apiMissingBanner');
  const mini = document.getElementById('providerMiniLabel');

  const modelLabel =
    s.provider === 'local'
      ? 'çevrimdışı-yerel'
      : s.provider === 'gemini'
      ? s.gemini_chat_model
      : s.openai_chat_model;
  mini.textContent = `${s.provider} • ${modelLabel}`;

  if (s.active_key_configured) {
    dot.className = 'w-2 h-2 rounded-full bg-emerald-400 shadow-sm shadow-emerald-400/50';
    txt.textContent =
      s.provider === 'local'
        ? 'Anahtarsız (Yerel) Hazır'
        : `${s.provider === 'gemini' ? 'Gemini' : 'OpenAI'} Hazır`;
    banner.classList.add('hidden');
  } else {
    dot.className = 'w-2 h-2 rounded-full bg-amber-400 animate-pulse';
    txt.textContent = 'API Anahtarı Eksik';
    banner.classList.remove('hidden');
  }
}

function openSettingsModal() {
  const s = state.settings;
  if (s) {
    selectProviderTab(s.provider);
    document.getElementById('geminiChatModelInput').value = s.gemini_chat_model || 'gemini-3.5-flash-lite';
    document.getElementById('geminiEmbedModelInput').value = s.gemini_embedding_model || 'gemini-embedding-001';
    document.getElementById('openaiChatModelInput').value = s.openai_chat_model || 'gpt-4o-mini';
    document.getElementById('openaiEmbedModelInput').value = s.openai_embedding_model || 'text-embedding-3-small';

    document.getElementById('geminiApiKeyInput').value = '';
    document.getElementById('openaiApiKeyInput').value = '';
    document.getElementById('geminiKeyHint').textContent = s.gemini_api_key_set
      ? `Mevcut kayıtlı anahtar: ${s.gemini_api_key_masked} (değiştirmek istemiyorsanız boş bırakın)`
      : 'Henüz Gemini API anahtarı girilmedi.';
    document.getElementById('openaiKeyHint').textContent = s.openai_api_key_set
      ? `Mevcut kayıtlı anahtar: ${s.openai_api_key_masked} (değiştirmek istemiyorsanız boş bırakın)`
      : 'Henüz OpenAI API anahtarı girilmedi.';
  }
  const modal = document.getElementById('settingsModal');
  modal.classList.remove('hidden');
  modal.classList.add('flex');
  if (window.lucide) lucide.createIcons();
}

function closeSettingsModal() {
  const modal = document.getElementById('settingsModal');
  modal.classList.add('hidden');
  modal.classList.remove('flex');
}

function selectProviderTab(provider) {
  state.modalProvider = provider;
  const btns = {
    gemini: document.getElementById('provGeminiBtn'),
    openai: document.getElementById('provOpenaiBtn'),
    local: document.getElementById('provLocalBtn'),
  };
  const fields = {
    gemini: document.getElementById('geminiFields'),
    openai: document.getElementById('openaiFields'),
    local: document.getElementById('localFields'),
  };

  Object.keys(btns).forEach((key) => {
    const active = key === provider;
    if (btns[key]) {
      btns[key].className = active
        ? 'px-2.5 py-2 rounded-xl border text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer bg-indigo-600/20 border-indigo-500 text-indigo-200'
        : 'px-2.5 py-2 rounded-xl border text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200';
    }
    if (fields[key]) {
      fields[key].classList.toggle('hidden', !active);
    }
  });
}

async function enableLocalOfflineMode() {
  try {
    state.settings = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider: 'local', persist_to_env: true }),
    });
    updateSettingsUI();
    showToast('Çevrimdışı (API Anahtarsız) Yerel Mod etkinleştirildi!', 'success');
    await loadFiles();
    const hasUnindexed = state.files.some((f) => !f.indexed);
    if (hasUnindexed) {
      await reindexAllNotes();
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function saveSettings(e) {
  e.preventDefault();
  const btn = document.getElementById('saveSettingsBtn');
  btn.disabled = true;
  btn.textContent = 'Kaydediliyor...';

  try {
    const payload = {
      provider: state.modalProvider,
      gemini_chat_model: document.getElementById('geminiChatModelInput').value.trim(),
      gemini_embedding_model: document.getElementById('geminiEmbedModelInput').value.trim(),
      openai_chat_model: document.getElementById('openaiChatModelInput').value.trim(),
      openai_embedding_model: document.getElementById('openaiEmbedModelInput').value.trim(),
      persist_to_env: document.getElementById('persistEnvCheckbox').checked,
    };

    const gKey = document.getElementById('geminiApiKeyInput').value.trim();
    const oKey = document.getElementById('openaiApiKeyInput').value.trim();
    if (gKey) payload.gemini_api_key = gKey;
    if (oKey) payload.openai_api_key = oKey;

    state.settings = await apiFetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    updateSettingsUI();
    closeSettingsModal();
    showToast('Ayarlar başarıyla güncellendi!', 'success');
    await loadFiles();

    const hasUnindexed = state.files.some((f) => !f.indexed);
    if (state.settings.active_key_configured && hasUnindexed) {
      await reindexAllNotes();
    }
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Kaydet ve Uygula';
  }
}

// ---------------- File Management & Indexing ----------------
async function loadFiles() {
  if (!state.user) return;
  try {
    const files = await apiFetch('/api/files');
    state.files = files;
    renderFileList();
    renderScopeSelect();
  } catch (err) {
    if (!err.message.includes('Oturum')) {
      showToast(`Dosyalar yüklenemedi: ${err.message}`, 'error');
    }
  }
}

function renderScopeSelect() {
  const select = document.getElementById('workspaceScopeSelect');
  const current = state.selectedScope || '';
  select.innerHTML = '<option value="">Tüm Notlar</option>';
  state.files.forEach((f) => {
    const opt = document.createElement('option');
    opt.value = f.filename;
    opt.textContent = f.filename;
    select.appendChild(opt);
  });
  select.value = current;
}

function selectScope(filename) {
  state.selectedScope = filename || null;
  renderFileList();
  renderScopeSelect();
}

function renderFileList() {
  const listEl = document.getElementById('fileList');
  const countBadge = document.getElementById('fileCountBadge');
  const totalChunksEl = document.getElementById('totalChunksStat');

  countBadge.textContent = state.files.length;
  const totalChunks = state.files.reduce((acc, f) => acc + (f.chunk_count || 0), 0);
  totalChunksEl.textContent = totalChunks;

  if (!state.files.length) {
    listEl.innerHTML = `
      <div class="p-6 text-center text-xs text-slate-500">
        <p>Henüz hiç not yok.</p>
        <p class="mt-1">Yukarıdan .md, .txt veya .pdf dosyası yükleyin.</p>
      </div>`;
    return;
  }

  listEl.innerHTML = '';
  state.files.forEach((file) => {
    const isSelected = state.selectedScope === file.filename;
    const extBadgeColor = {
      '.md': 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30',
      '.txt': 'bg-sky-500/20 text-sky-300 border-sky-500/30',
      '.pdf': 'bg-rose-500/20 text-rose-300 border-rose-500/30',
    }[file.extension] || 'bg-slate-700 text-slate-300';

    const card = document.createElement('div');
    card.className = `group rounded-xl p-2.5 border transition cursor-pointer ${
      isSelected
        ? 'bg-indigo-600/15 border-indigo-500/50 shadow-sm'
        : 'bg-slate-900/50 border-slate-800/80 hover:border-slate-700 hover:bg-slate-900/90'
    }`;

    card.onclick = () => selectScope(isSelected ? null : file.filename);

    card.innerHTML = `
      <div class="flex items-start justify-between gap-2">
        <div class="min-w-0 flex-1">
          <div class="flex items-center gap-1.5">
            <span class="px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold border ${extBadgeColor}">
              ${escapeHtml(file.extension.replace('.', '').toUpperCase())}
            </span>
            <span class="text-xs font-medium text-slate-100 truncate" title="${escapeHtml(file.filename)}">
              ${escapeHtml(file.filename)}
            </span>
          </div>
          <div class="mt-1.5 flex items-center gap-2 text-[10px]">
            ${
              file.indexed
                ? `<span class="inline-flex items-center gap-1 text-emerald-400 font-medium">
                     <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                     İndekslendi • ${file.chunk_count} parça
                   </span>`
                : `<span class="inline-flex items-center gap-1 text-amber-400 font-medium">
                     <span class="w-1.5 h-1.5 rounded-full bg-amber-400"></span>
                     İndekslenmedi
                   </span>`
            }
            <span class="text-slate-500">• ${formatBytes(file.size_bytes)}</span>
          </div>
        </div>
        <div class="flex items-center gap-1 shrink-0 opacity-80 group-hover:opacity-100">
          <button type="button" title="Önizle"
            onclick="event.stopPropagation(); previewFile('${escapeHtml(file.filename)}')"
            class="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-indigo-300 transition cursor-pointer">
            <i data-lucide="eye" class="w-3.5 h-3.5"></i>
          </button>
          <button type="button" title="Yeniden İndeksle"
            onclick="event.stopPropagation(); reindexSingleFile('${escapeHtml(file.filename)}')"
            class="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-emerald-300 transition cursor-pointer">
            <i data-lucide="refresh-cw" class="w-3.5 h-3.5"></i>
          </button>
          <button type="button" title="Sil"
            onclick="event.stopPropagation(); deleteFile('${escapeHtml(file.filename)}')"
            class="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-rose-400 transition cursor-pointer">
            <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
          </button>
        </div>
      </div>
    `;
    listEl.appendChild(card);
  });

  if (window.lucide) lucide.createIcons();
}

function initDropZone() {
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) uploadFileList(e.target.files);
    e.target.value = '';
  });

  ['dragenter', 'dragover'].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add('dropzone-active');
    });
  });

  ['dragleave', 'drop'].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove('dropzone-active');
    });
  });

  dropZone.addEventListener('drop', (e) => {
    if (e.dataTransfer?.files?.length) {
      uploadFileList(e.dataTransfer.files);
    }
  });
}

async function uploadFileList(fileList) {
  const formData = new FormData();
  for (const file of fileList) {
    formData.append('files', file);
  }

  showToast('Dosyalar kişisel alanınıza yükleniyor...', 'info');
  try {
    const res = await apiFetch('/api/files/upload', {
      method: 'POST',
      body: formData,
    });
    showToast(res.message, res.indexed ? 'success' : 'warning');
    if (res.warnings?.length && res.indexed) {
      res.warnings.forEach((w) => showToast(w, 'warning'));
    }
    await loadFiles();
    if (res.saved_files && res.saved_files.length === 1) {
      selectScope(res.saved_files[0]);
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function deleteFile(filename) {
  if (!confirm(`"${filename}" dosyasını ve vektör indeksinizdeki parçalarını silmek istediğinize emin misiniz?`)) {
    return;
  }
  try {
    const res = await apiFetch(`/api/files/${encodeURIComponent(filename)}`, { method: 'DELETE' });
    showToast(res.message, 'success');
    if (state.selectedScope === filename) selectScope(null);
    if (state.previewFilename === filename) {
      state.previewFilename = null;
      document.getElementById('previewEmpty').classList.remove('hidden');
      document.getElementById('previewContainer').classList.add('hidden');
    }
    await loadFiles();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function reindexSingleFile(filename) {
  showToast(`"${filename}" indeksleniyor...`, 'info');
  try {
    const res = await apiFetch(`/api/index?filename=${encodeURIComponent(filename)}`, { method: 'POST' });
    showToast(res.message, 'success');
    await loadFiles();
    if (state.previewFilename === filename) previewFile(filename);
  } catch (err) {
    if (err.message !== 'API_KEY_MISSING') showToast(err.message, 'error');
  }
}

async function reindexAllNotes() {
  const btn = document.getElementById('reindexAllBtn');
  btn.disabled = true;
  showToast('Notlarınız ChromaDB ile yeniden indeksleniyor...', 'info');
  try {
    const res = await apiFetch('/api/index', { method: 'POST' });
    showToast(res.message, 'success');
    await loadFiles();
  } catch (err) {
    if (err.message !== 'API_KEY_MISSING') showToast(err.message, 'error');
  } finally {
    btn.disabled = false;
  }
}

// ---------------- Tabs ----------------
function switchTab(tabName) {
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.add('hidden'));
  const target = document.getElementById(`tab-${tabName}`);
  if (target) target.classList.remove('hidden');

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const isActive = btn.dataset.tab === tabName;
    const isHiddenAdmin = btn.id === 'adminTabBtn' && state.user?.role !== 'admin';
    if (isHiddenAdmin) return;
    btn.className = isActive
      ? 'tab-btn active flex items-center gap-1.5 px-2.5 lg:px-3.5 py-1.5 rounded-lg text-[11px] lg:text-xs font-semibold whitespace-nowrap shrink-0 transition cursor-pointer bg-indigo-600/20 text-indigo-300 border border-indigo-500/30'
      : 'tab-btn flex items-center gap-1.5 px-2.5 lg:px-3.5 py-1.5 rounded-lg text-[11px] lg:text-xs font-medium whitespace-nowrap shrink-0 transition cursor-pointer text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent';
  });

  if (tabName === 'admin' && state.user?.role === 'admin') {
    loadAdminOverview();
  }
}

// ---------------- File Preview ----------------
async function previewFile(filename) {
  switchTab('preview');
  state.previewFilename = filename;

  try {
    const data = await apiFetch(`/api/files/${encodeURIComponent(filename)}/content`);
    renderPreviewData(data);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function renderPreviewData(data) {
  document.getElementById('previewEmpty').classList.add('hidden');
  document.getElementById('previewContainer').classList.remove('hidden');

  document.getElementById('previewFilename').textContent = data.filename;
  const badge = document.getElementById('previewIndexBadge');
  if (data.indexed) {
    badge.className = 'px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30';
    badge.textContent = `İndekslendi • ${data.chunk_count} parça`;
  } else {
    badge.className = 'px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30';
    badge.textContent = 'Henüz İndekslenmedi';
  }

  document.getElementById('previewMetaStats').textContent = `${data.char_count.toLocaleString('tr-TR')} karakter • ${formatBytes(data.size_bytes)}`;

  const body = document.getElementById('previewBody');
  if (data.extension === '.md') {
    body.innerHTML = renderMarkdown(data.content);
  } else {
    body.innerHTML = `<pre class="whitespace-pre-wrap text-sm leading-relaxed text-slate-200 font-sans">${escapeHtml(data.content)}</pre>`;
  }
}

function reindexSelectedPreview() {
  if (state.previewFilename) reindexSingleFile(state.previewFilename);
}

// ---------------- RAG Chat ----------------
function initChatTextarea() {
  const input = document.getElementById('chatInput');
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      document.getElementById('chatForm').requestSubmit();
    }
  });
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 144) + 'px';
  });
}

function askSuggestedQuestion(btn) {
  const text = btn.textContent.trim().replace(/^"|"$/g, '');
  document.getElementById('chatInput').value = text;
  document.getElementById('chatForm').requestSubmit();
}

function clearChat() {
  state.chatHistory = [];
  const box = document.getElementById('chatMessages');
  const welcome = document.getElementById('chatWelcome');
  box.innerHTML = '';
  if (welcome) {
    welcome.classList.remove('hidden');
    box.appendChild(welcome);
  }
}

function appendChatBubble(role, content, citations = []) {
  const welcome = document.getElementById('chatWelcome');
  if (welcome) welcome.classList.add('hidden');

  const box = document.getElementById('chatMessages');
  const wrapper = document.createElement('div');
  wrapper.className = role === 'user' ? 'flex justify-end' : 'flex justify-start';

  if (role === 'user') {
    wrapper.innerHTML = `
      <div class="max-w-2xl rounded-2xl rounded-br-sm bg-indigo-600 text-white px-4 py-3 text-sm leading-relaxed shadow-md">
        ${escapeHtml(content).replace(/\n/g, '<br>')}
      </div>
    `;
  } else {
    let citationsHtml = '';
    if (citations && citations.length) {
      const items = citations
        .map(
          (c) => `
          <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 hover:border-indigo-500/40 transition">
            <div class="flex items-center justify-between gap-2 mb-1">
              <button type="button" onclick="previewFile('${escapeHtml(c.source)}')"
                class="inline-flex items-center gap-1.5 text-[11px] font-semibold text-indigo-300 hover:underline cursor-pointer">
                <i data-lucide="file-text" class="w-3 h-3"></i>
                <span>${escapeHtml(c.source)}</span>
              </button>
              <span class="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400 truncate max-w-[180px]" title="${escapeHtml(c.section)}">
                ${escapeHtml(c.section)}
              </span>
            </div>
            <p class="text-[11px] text-slate-400 leading-relaxed">${escapeHtml(c.snippet)}</p>
          </div>`
        )
        .join('');

      citationsHtml = `
        <div class="mt-3 pt-3 border-t border-slate-800/90">
          <div class="flex items-center gap-1.5 text-[11px] font-semibold text-slate-400 mb-2">
            <i data-lucide="quote" class="w-3.5 h-3.5 text-indigo-400"></i>
            <span>Kaynak Alıntıları (${citations.length})</span>
          </div>
          <div class="grid sm:grid-cols-2 gap-2">${items}</div>
        </div>
      `;
    }

    wrapper.innerHTML = `
      <div class="max-w-3xl w-full rounded-2xl rounded-bl-sm bg-surface border border-slate-800 px-5 py-4 shadow-md">
        <div class="prose-pkm text-sm">${renderMarkdown(content)}</div>
        ${citationsHtml}
      </div>
    `;
  }

  box.appendChild(wrapper);
  box.scrollTop = box.scrollHeight;
  if (window.lucide) lucide.createIcons();
}

function showChatTyping() {
  const box = document.getElementById('chatMessages');
  const el = document.createElement('div');
  el.id = 'chatTypingIndicator';
  el.className = 'flex justify-start';
  el.innerHTML = `
    <div class="rounded-2xl bg-surface border border-slate-800 px-4 py-3 flex items-center gap-1.5">
      <span class="w-2 h-2 rounded-full bg-indigo-400 typing-dot"></span>
      <span class="w-2 h-2 rounded-full bg-indigo-400 typing-dot"></span>
      <span class="w-2 h-2 rounded-full bg-indigo-400 typing-dot"></span>
      <span class="text-xs text-slate-400 ml-2">Notlarınız taranıyor...</span>
    </div>
  `;
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
}

function hideChatTyping() {
  const el = document.getElementById('chatTypingIndicator');
  if (el) el.remove();
}

async function sendChatMessage(e) {
  e.preventDefault();
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSendBtn');
  const question = input.value.trim();
  if (!question) return;

  input.value = '';
  input.style.height = 'auto';
  appendChatBubble('user', question);
  sendBtn.disabled = true;
  showChatTyping();

  try {
    const res = await apiFetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        filename: state.selectedScope,
        history: state.chatHistory,
      }),
    });

    hideChatTyping();
    appendChatBubble('assistant', res.answer, res.citations);
    state.chatHistory.push({ role: 'user', content: question });
    state.chatHistory.push({ role: 'assistant', content: res.answer });
    await loadFiles();
  } catch (err) {
    hideChatTyping();
    if (err.message !== 'API_KEY_MISSING') {
      appendChatBubble('assistant', `**Hata:** ${err.message}`);
    }
  } finally {
    sendBtn.disabled = false;
  }
}

// ---------------- Auto Summary ----------------
async function runGenerateSummary() {
  const btn = document.getElementById('generateSummaryBtn');
  const container = document.getElementById('summaryContent');
  const copyBtn = document.getElementById('copySummaryBtn');

  btn.disabled = true;
  copyBtn.classList.add('hidden');
  container.innerHTML = `
    <div class="max-w-3xl mx-auto mt-12 text-center space-y-3">
      <div class="w-10 h-10 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin"></div>
      <p class="text-xs text-slate-300 font-medium">Tüm sayfalar ve bölümler taranarak tam özet oluşturuluyor...</p>
      <p class="text-[11px] text-slate-500">Büyük PDF dosyalarında tüm sayfaların eksiksiz işlenmesi 10–25 saniye sürebilir.</p>
    </div>
  `;

  try {
    const res = await apiFetch('/api/summary', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: state.selectedScope }),
    });

    state.summaryRaw = res.summary;
    copyBtn.classList.remove('hidden');
    copyBtn.classList.add('inline-flex');

    const sourcesHtml = res.sources
      .map((s) => `<span class="px-2 py-0.5 rounded-md bg-slate-800 border border-slate-700 text-[11px] text-slate-300">${escapeHtml(s)}</span>`)
      .join(' ');

    container.innerHTML = `
      <div class="max-w-3xl mx-auto space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
          <div class="text-xs text-slate-400">Kapsam: <strong class="text-indigo-300">${escapeHtml(res.scope)}</strong></div>
          <div class="flex flex-wrap gap-1.5">${sourcesHtml}</div>
        </div>
        <div class="bg-surface/80 border border-slate-800 rounded-2xl p-6 prose-pkm">
          ${renderMarkdown(res.summary)}
        </div>
      </div>
    `;
  } catch (err) {
    if (err.message !== 'API_KEY_MISSING') {
      container.innerHTML = `<div class="max-w-xl mx-auto p-4 rounded-xl bg-rose-950/50 border border-rose-500/30 text-xs text-rose-200">${escapeHtml(err.message)}</div>`;
    }
  } finally {
    btn.disabled = false;
  }
}

async function copySummary() {
  if (!state.summaryRaw) return;
  await navigator.clipboard.writeText(state.summaryRaw);
  showToast('Özet panoya kopyalandı.', 'success');
}

// ---------------- Study Studio: Flashcards & Quiz ----------------
function switchStudyMode(mode) {
  state.studyMode = mode;
  const fBtn = document.getElementById('modeFlashcardBtn');
  const qBtn = document.getElementById('modeQuizBtn');
  const fCtrl = document.getElementById('flashcardControls');
  const qCtrl = document.getElementById('quizControls');
  const fView = document.getElementById('flashcardsView');
  const qView = document.getElementById('quizView');

  if (mode === 'flashcards') {
    fBtn.className = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold transition bg-indigo-600 text-white cursor-pointer';
    qBtn.className = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold transition text-slate-400 hover:text-white cursor-pointer';
    fCtrl.classList.remove('hidden');
    qCtrl.classList.add('hidden');
    fView.classList.remove('hidden');
    qView.classList.add('hidden');
  } else {
    qBtn.className = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold transition bg-emerald-600 text-white cursor-pointer';
    fBtn.className = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold transition text-slate-400 hover:text-white cursor-pointer';
    qCtrl.classList.remove('hidden');
    fCtrl.classList.add('hidden');
    qView.classList.remove('hidden');
    fView.classList.add('hidden');
  }
}

async function runGenerateFlashcards() {
  const btn = document.getElementById('generateFlashcardsBtn');
  const stage = document.getElementById('flashcardsStage');
  const count = parseInt(document.getElementById('flashcardCount').value, 10) || 8;

  btn.disabled = true;
  stage.innerHTML = `
    <div class="mt-12 text-center space-y-3">
      <div class="w-10 h-10 mx-auto border-2 border-indigo-500 border-t-transparent rounded-full animate-spin"></div>
      <p class="text-xs text-slate-400">Tüm sayfalar taranarak ${count} adet çalışma kartı oluşturuluyor...</p>
    </div>
  `;

  try {
    const res = await apiFetch('/api/flashcards', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: state.selectedScope, count }),
    });
    state.flashcards = res.cards || [];
    state.flashcardIdx = 0;
    state.flashcardFlipped = false;
    state.flashcardKnown = new Set();
    renderFlashcardsStage(res.scope);
  } catch (err) {
    if (err.message !== 'API_KEY_MISSING') {
      stage.innerHTML = `<div class="p-4 rounded-xl bg-rose-950/50 border border-rose-500/30 text-xs text-rose-200">${escapeHtml(err.message)}</div>`;
    }
  } finally {
    btn.disabled = false;
  }
}

function renderFlashcardsStage(scopeLabel = state.selectedScope || 'Tüm Notlar') {
  const stage = document.getElementById('flashcardsStage');
  if (!state.flashcards.length) return;

  const card = state.flashcards[state.flashcardIdx];
  const total = state.flashcards.length;
  const knownCount = state.flashcardKnown.size;
  const isKnown = state.flashcardKnown.has(state.flashcardIdx);

  stage.innerHTML = `
    <div class="space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div class="text-slate-400">
          Kapsam: <strong class="text-indigo-300">${escapeHtml(scopeLabel)}</strong>
          • Kart <strong class="text-white">${state.flashcardIdx + 1} / ${total}</strong>
        </div>
        <div class="flex items-center gap-3">
          <span class="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-medium">
            Öğrenilen: ${knownCount} / ${total}
          </span>
          <button onclick="shuffleFlashcards()" class="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer">
            <i data-lucide="shuffle" class="w-3.5 h-3.5"></i>
            <span>Karıştır</span>
          </button>
        </div>
      </div>

      <div class="flashcard-perspective h-72 sm:h-80">
        <div id="activeFlashcardInner" onclick="flipActiveFlashcard()"
          class="flashcard-inner ${state.flashcardFlipped ? 'is-flipped' : ''}">
          <div class="flashcard-face bg-gradient-to-br from-surface to-card border border-slate-700/80 p-7 flex flex-col justify-between shadow-2xl">
            <div class="flex items-center justify-between">
              <span class="px-2.5 py-1 rounded-md bg-indigo-500/15 border border-indigo-500/30 text-[11px] font-medium text-indigo-300">
                ${escapeHtml(card.topic || 'Kavram')}
              </span>
              <span class="text-[11px] text-slate-500">Ön Yüz • Çevirmek için tıkla</span>
            </div>
            <div class="text-center px-3">
              <p class="text-lg sm:text-xl font-semibold text-white leading-snug">${escapeHtml(card.front)}</p>
            </div>
            <div class="flex items-center justify-between text-[11px] text-slate-500">
              <span>Kaynak: ${escapeHtml(card.source || '')}</span>
              <span class="inline-flex items-center gap-1 text-indigo-400">
                <i data-lucide="rotate-cw" class="w-3 h-3"></i> Cevabı Gör
              </span>
            </div>
          </div>

          <div class="flashcard-face flashcard-back bg-gradient-to-br from-indigo-950/90 to-slate-900 border border-indigo-500/40 p-7 flex flex-col justify-between shadow-2xl">
            <div class="flex items-center justify-between">
              <span class="px-2.5 py-1 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-[11px] font-medium text-emerald-300">
                Açıklama / Cevap
              </span>
              <span class="text-[11px] text-slate-400">Arka Yüz</span>
            </div>
            <div class="text-center px-3 overflow-y-auto max-h-44">
              <p class="text-base sm:text-lg text-slate-100 leading-relaxed">${escapeHtml(card.back)}</p>
            </div>
            <div class="flex items-center justify-between text-[11px] text-slate-400">
              <span>${escapeHtml(card.source || '')}</span>
              <span class="inline-flex items-center gap-1 text-indigo-300">
                <i data-lucide="rotate-cw" class="w-3 h-3"></i> Soruya Dön
              </span>
            </div>
          </div>
        </div>
      </div>

      <div class="flex items-center justify-between gap-3">
        <button onclick="prevFlashcard()" class="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 flex items-center gap-1.5 cursor-pointer">
          <i data-lucide="chevron-left" class="w-4 h-4"></i> Önceki
        </button>

        <button onclick="toggleFlashcardKnown()" class="px-4 py-2 rounded-xl border text-xs font-semibold flex items-center gap-1.5 transition cursor-pointer ${
          isKnown
            ? 'bg-emerald-600/20 border-emerald-500 text-emerald-300'
            : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200'
        }">
          <i data-lucide="check" class="w-4 h-4"></i>
          <span>${isKnown ? 'Öğrenildi İşaretli' : 'Bunu Biliyorum'}</span>
        </button>

        <button onclick="nextFlashcard()" class="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-medium text-white flex items-center gap-1.5 cursor-pointer">
          Sonraki <i data-lucide="chevron-right" class="w-4 h-4"></i>
        </button>
      </div>

      <div class="flex flex-wrap justify-center gap-1.5 pt-2">
        ${state.flashcards
          .map((_, idx) => {
            const active = idx === state.flashcardIdx;
            const known = state.flashcardKnown.has(idx);
            let cls = 'bg-slate-800 text-slate-400 border-slate-700';
            if (active) cls = 'bg-indigo-600 text-white border-indigo-400';
            else if (known) cls = 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
            return `<button onclick="jumpFlashcard(${idx})" class="w-7 h-7 rounded-lg border text-[11px] font-semibold cursor-pointer ${cls}">${idx + 1}</button>`;
          })
          .join('')}
      </div>
    </div>
  `;
  if (window.lucide) lucide.createIcons();
}

function flipActiveFlashcard() {
  state.flashcardFlipped = !state.flashcardFlipped;
  const inner = document.getElementById('activeFlashcardInner');
  if (inner) inner.classList.toggle('is-flipped', state.flashcardFlipped);
}

function nextFlashcard() {
  if (!state.flashcards.length) return;
  state.flashcardIdx = (state.flashcardIdx + 1) % state.flashcards.length;
  state.flashcardFlipped = false;
  renderFlashcardsStage();
}

function prevFlashcard() {
  if (!state.flashcards.length) return;
  state.flashcardIdx = (state.flashcardIdx - 1 + state.flashcards.length) % state.flashcards.length;
  state.flashcardFlipped = false;
  renderFlashcardsStage();
}

function jumpFlashcard(idx) {
  state.flashcardIdx = idx;
  state.flashcardFlipped = false;
  renderFlashcardsStage();
}

function toggleFlashcardKnown() {
  if (state.flashcardKnown.has(state.flashcardIdx)) {
    state.flashcardKnown.delete(state.flashcardIdx);
  } else {
    state.flashcardKnown.add(state.flashcardIdx);
  }
  renderFlashcardsStage();
}

function shuffleFlashcards() {
  for (let i = state.flashcards.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [state.flashcards[i], state.flashcards[j]] = [state.flashcards[j], state.flashcards[i]];
  }
  state.flashcardIdx = 0;
  state.flashcardFlipped = false;
  state.flashcardKnown.clear();
  renderFlashcardsStage();
}

// ---------------- Quiz ----------------
async function runGenerateQuiz() {
  const btn = document.getElementById('generateQuizBtn');
  const stage = document.getElementById('quizStage');
  const count = parseInt(document.getElementById('quizCount').value, 10) || 5;

  btn.disabled = true;
  stage.innerHTML = `
    <div class="mt-12 text-center space-y-3">
      <div class="w-10 h-10 mx-auto border-2 border-emerald-500 border-t-transparent rounded-full animate-spin"></div>
      <p class="text-xs text-slate-400">Tüm sayfalar taranarak ${count} soruluk çoktan seçmeli test hazırlanıyor...</p>
    </div>
  `;

  try {
    const res = await apiFetch('/api/quiz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: state.selectedScope, count }),
    });
    state.quizQuestions = res.questions || [];
    state.quizAnswers = {};
    renderQuizStage(res.scope);
  } catch (err) {
    if (err.message !== 'API_KEY_MISSING') {
      stage.innerHTML = `<div class="p-4 rounded-xl bg-rose-950/50 border border-rose-500/30 text-xs text-rose-200">${escapeHtml(err.message)}</div>`;
    }
  } finally {
    btn.disabled = false;
  }
}

function renderQuizStage(scopeLabel = state.selectedScope || 'Tüm Notlar') {
  const stage = document.getElementById('quizStage');
  if (!state.quizQuestions.length) return;

  const total = state.quizQuestions.length;
  const answeredCount = Object.keys(state.quizAnswers).length;
  const correctCount = state.quizQuestions.reduce((acc, q, idx) => {
    return acc + (state.quizAnswers[idx] === q.correct_index ? 1 : 0);
  }, 0);

  const letters = ['A', 'B', 'C', 'D'];

  const cardsHtml = state.quizQuestions
    .map((q, qIdx) => {
      const userPick = state.quizAnswers[qIdx];
      const isAnswered = userPick !== undefined;

      const optionsHtml = q.options
        .map((opt, optIdx) => {
          let cls = 'bg-slate-900/70 border-slate-700/80 hover:border-indigo-500/60 text-slate-200';
          if (isAnswered) {
            if (optIdx === q.correct_index) {
              cls = 'bg-emerald-500/20 border-emerald-500 text-emerald-200 font-medium';
            } else if (optIdx === userPick) {
              cls = 'bg-rose-500/20 border-rose-500 text-rose-200';
            } else {
              cls = 'bg-slate-900/40 border-slate-800 text-slate-500';
            }
          }
          return `
            <button type="button" ${isAnswered ? 'disabled' : ''} onclick="answerQuizQuestion(${qIdx}, ${optIdx})"
              class="w-full text-left px-3.5 py-2.5 rounded-xl border text-xs flex items-center gap-3 transition ${isAnswered ? 'cursor-default' : 'cursor-pointer'} ${cls}">
              <span class="w-6 h-6 rounded-lg bg-slate-800/90 border border-slate-700 flex items-center justify-center text-[11px] font-bold shrink-0">
                ${letters[optIdx]}
              </span>
              <span class="flex-1">${escapeHtml(opt)}</span>
            </button>
          `;
        })
        .join('');

      const explanationHtml = isAnswered
        ? `<div class="mt-3 p-3 rounded-xl text-xs leading-relaxed border ${
            userPick === q.correct_index
              ? 'bg-emerald-950/40 border-emerald-500/30 text-emerald-200'
              : 'bg-amber-950/40 border-amber-500/30 text-amber-200'
          }">
            <strong>${userPick === q.correct_index ? 'Doğru!' : 'Yanlış.'}</strong> ${escapeHtml(q.explanation)}
            <span class="block text-[10px] opacity-75 mt-1">Kaynak: ${escapeHtml(q.source || '')}</span>
          </div>`
        : '';

      return `
        <div class="rounded-2xl bg-surface/80 border border-slate-800 p-5 space-y-3">
          <div class="flex items-start justify-between gap-2">
            <h4 class="text-sm font-semibold text-white leading-snug">
              <span class="text-indigo-400 mr-1.5">${qIdx + 1}.</span>${escapeHtml(q.question)}
            </h4>
          </div>
          <div class="space-y-2">${optionsHtml}</div>
          ${explanationHtml}
        </div>
      `;
    })
    .join('');

  stage.innerHTML = `
    <div class="space-y-4 pb-8">
      <div class="sticky top-0 z-10 bg-obsidian/95 backdrop-blur-md py-2.5 px-4 rounded-xl border border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div class="text-xs text-slate-400">
          Kapsam: <strong class="text-emerald-300">${escapeHtml(scopeLabel)}</strong>
          • Cevaplanan: <strong class="text-white">${answeredCount}/${total}</strong>
        </div>
        <div class="flex items-center gap-3">
          <span class="px-3 py-1 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-xs font-semibold text-indigo-200">
            Skor: ${correctCount} / ${total}
          </span>
          <button onclick="resetQuizAnswers()" class="px-3 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 cursor-pointer">
            Sıfırla
          </button>
        </div>
      </div>
      ${cardsHtml}
    </div>
  `;
}

function answerQuizQuestion(qIdx, optIdx) {
  if (state.quizAnswers[qIdx] !== undefined) return;
  state.quizAnswers[qIdx] = optIdx;
  renderQuizStage();
}

function resetQuizAnswers() {
  state.quizAnswers = {};
  renderQuizStage();
}

// ---------------- Admin Panel (SQLite Data Structure & Audit) ----------------
async function loadAdminOverview() {
  if (state.user?.role !== 'admin') return;
  const container = document.getElementById('adminPanelContent');
  try {
    const data = await apiFetch('/api/admin/overview');
    const st = data.stats;

    const usersRows = (data.users || [])
      .map(
        (u) => `
        <tr class="border-t border-slate-800/80 hover:bg-slate-900/50">
          <td class="px-3 py-2.5 font-mono text-slate-400">#${u.id}</td>
          <td class="px-3 py-2.5 font-medium text-white">${escapeHtml(u.username)}</td>
          <td class="px-3 py-2.5 text-slate-300">${escapeHtml(u.full_name)}</td>
          <td class="px-3 py-2.5">
            <span class="px-2 py-0.5 rounded text-[10px] font-semibold ${
              u.role === 'admin'
                ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                : 'bg-slate-800 text-slate-300'
            }">${u.role === 'admin' ? 'Yönetici' : 'Kullanıcı'}</span>
          </td>
          <td class="px-3 py-2.5 text-slate-200">${u.doc_count} dosya (${u.total_chunks} parça)</td>
          <td class="px-3 py-2.5 text-slate-400">${formatDate(u.last_login_at)}</td>
          <td class="px-3 py-2.5 text-right">
            ${
              u.role !== 'admin'
                ? `<button onclick="adminDeleteUser(${u.id}, '${escapeHtml(u.username)}')" class="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/30 text-rose-300 text-[11px] cursor-pointer">Sil</button>`
                : '<span class="text-[11px] text-slate-500">—</span>'
            }
          </td>
        </tr>`
      )
      .join('');

    const docRows = (data.documents || [])
      .map(
        (d) => `
        <tr class="border-t border-slate-800/80 hover:bg-slate-900/50">
          <td class="px-3 py-2.5 font-medium text-indigo-300">${escapeHtml(d.username)}</td>
          <td class="px-3 py-2.5 text-white">${escapeHtml(d.filename)}</td>
          <td class="px-3 py-2.5 text-slate-400">${formatBytes(d.size_bytes)}</td>
          <td class="px-3 py-2.5">
            ${
              d.indexed
                ? `<span class="text-emerald-400 font-medium">${d.chunk_count} parça</span>`
                : '<span class="text-amber-400">İndekslenmedi</span>'
            }
          </td>
          <td class="px-3 py-2.5 text-slate-400">${formatDate(d.updated_at)}</td>
          <td class="px-3 py-2.5 text-right space-x-1.5">
            <button onclick="adminPreviewDoc(${d.user_id}, '${escapeHtml(d.filename)}')" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-300 text-[11px] cursor-pointer">Önizle</button>
            <button onclick="adminDeleteDoc(${d.user_id}, '${escapeHtml(d.filename)}')" class="px-2 py-1 rounded bg-rose-500/15 hover:bg-rose-500/30 text-rose-300 text-[11px] cursor-pointer">Sil</button>
          </td>
        </tr>`
      )
      .join('');

    const logRows = (data.logs || [])
      .slice(0, 25)
      .map(
        (l) => `
        <tr class="border-t border-slate-800/80">
          <td class="px-3 py-2 text-slate-400 whitespace-nowrap">${formatDate(l.created_at)}</td>
          <td class="px-3 py-2 font-medium text-indigo-300">${escapeHtml(l.username)}</td>
          <td class="px-3 py-2 font-mono text-[11px] text-emerald-300">${escapeHtml(l.action)}</td>
          <td class="px-3 py-2 text-slate-300">${escapeHtml(l.detail)}</td>
        </tr>`
      )
      .join('');

    container.innerHTML = `
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div class="rounded-xl bg-surface border border-slate-800 p-4">
          <div class="text-[11px] text-slate-400">Toplam Kullanıcı</div>
          <div class="text-2xl font-bold text-white mt-1">${st.total_users}</div>
        </div>
        <div class="rounded-xl bg-surface border border-slate-800 p-4">
          <div class="text-[11px] text-slate-400">Tüm Kullanıcı Dosyaları</div>
          <div class="text-2xl font-bold text-indigo-300 mt-1">${st.total_documents}</div>
        </div>
        <div class="rounded-xl bg-surface border border-slate-800 p-4">
          <div class="text-[11px] text-slate-400">Toplam Vektör Parçası</div>
          <div class="text-2xl font-bold text-emerald-300 mt-1">${st.total_chunks}</div>
        </div>
        <div class="rounded-xl bg-surface border border-slate-800 p-4">
          <div class="text-[11px] text-slate-400">Toplam Depolama</div>
          <div class="text-2xl font-bold text-slate-100 mt-1">${formatBytes(st.total_bytes)}</div>
        </div>
      </div>

      <div class="rounded-2xl bg-surface border border-slate-800 overflow-hidden">
        <div class="px-4 py-3 border-b border-slate-800 text-xs font-semibold text-white">Kayıtlı Kullanıcılar</div>
        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead class="bg-slate-900/70 text-slate-400">
              <tr>
                <th class="px-3 py-2">ID</th>
                <th class="px-3 py-2">Kullanıcı Adı</th>
                <th class="px-3 py-2">Ad Soyad</th>
                <th class="px-3 py-2">Rol</th>
                <th class="px-3 py-2">İçerik</th>
                <th class="px-3 py-2">Son Giriş</th>
                <th class="px-3 py-2 text-right">İşlem</th>
              </tr>
            </thead>
            <tbody>${usersRows || '<tr><td colspan="7" class="p-4 text-center text-slate-500">Kullanıcı yok.</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="rounded-2xl bg-surface border border-slate-800 overflow-hidden">
        <div class="px-4 py-3 border-b border-slate-800 text-xs font-semibold text-white">Tüm Kullanıcıların Yüklediği Dosyalar</div>
        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead class="bg-slate-900/70 text-slate-400">
              <tr>
                <th class="px-3 py-2">Kullanıcı</th>
                <th class="px-3 py-2">Dosya Adı</th>
                <th class="px-3 py-2">Boyut</th>
                <th class="px-3 py-2">İndeks</th>
                <th class="px-3 py-2">Güncelleme</th>
                <th class="px-3 py-2 text-right">İşlem</th>
              </tr>
            </thead>
            <tbody>${docRows || '<tr><td colspan="6" class="p-4 text-center text-slate-500">Henüz dosya yok.</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="rounded-2xl bg-surface border border-slate-800 overflow-hidden">
        <div class="px-4 py-3 border-b border-slate-800 text-xs font-semibold text-white">Son Sistem Aktiviteleri</div>
        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead class="bg-slate-900/70 text-slate-400">
              <tr>
                <th class="px-3 py-2">Tarih</th>
                <th class="px-3 py-2">Kullanıcı</th>
                <th class="px-3 py-2">İşlem</th>
                <th class="px-3 py-2">Detay</th>
              </tr>
            </thead>
            <tbody>${logRows || '<tr><td colspan="4" class="p-4 text-center text-slate-500">Kayıt yok.</td></tr>'}</tbody>
          </table>
        </div>
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<div class="p-4 rounded-xl bg-rose-950/50 border border-rose-500/30 text-xs text-rose-200">${escapeHtml(err.message)}</div>`;
  }
}

async function adminPreviewDoc(userId, filename) {
  try {
    const data = await apiFetch(`/api/admin/users/${userId}/files/${encodeURIComponent(filename)}/content`);
    switchTab('preview');
    renderPreviewData(data);
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function adminDeleteDoc(userId, filename) {
  if (!confirm(`Kullanıcı #${userId} içindeki "${filename}" dosyasını silmek istediğinize emin misiniz?`)) return;
  try {
    await apiFetch(`/api/admin/users/${userId}/files/${encodeURIComponent(filename)}`, { method: 'DELETE' });
    showToast('Dosya yönetici tarafından silindi.', 'success');
    loadAdminOverview();
    loadFiles();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function adminDeleteUser(userId, username) {
  if (!confirm(`"${username}" kullanıcısını ve tüm dosyalarını kalıcı olarak silmek istiyor musunuz?`)) return;
  try {
    await apiFetch(`/api/admin/users/${userId}`, { method: 'DELETE' });
    showToast(`"${username}" silindi.`, 'success');
    loadAdminOverview();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

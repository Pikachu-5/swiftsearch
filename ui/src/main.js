const { invoke } = window.__TAURI__.core;

// ═══════════════════════════════════════════════════════════════════
// State
// ═══════════════════════════════════════════════════════════════════

let searchTimeout = null;
const DEBOUNCE_MS = 200;

// ═══════════════════════════════════════════════════════════════════
// DOM References
// ═══════════════════════════════════════════════════════════════════

const searchInput = document.getElementById('search-input');
const latencyDisplay = document.getElementById('latency-display');
const resultCount = document.getElementById('result-count');
const resultsContainer = document.getElementById('results-container');
const emptyState = document.getElementById('empty-state');
const indexStatusHint = document.getElementById('index-status-hint');
const settingsBtn = document.getElementById('settings-btn');
const settingsModal = document.getElementById('settings-modal');
const closeSettings = document.getElementById('close-settings');
const addIndexBtn = document.getElementById('add-index-btn');
const indexPathInput = document.getElementById('index-path-input');
const settingsIndexStatus = document.getElementById('settings-index-status');
const extFilter = document.getElementById('ext-filter');
const resultLimit = document.getElementById('result-limit');

// ═══════════════════════════════════════════════════════════════════
// Search
// ═══════════════════════════════════════════════════════════════════

searchInput.addEventListener('input', () => {
    clearTimeout(searchTimeout);
    searchTimeout = setTimeout(doSearch, DEBOUNCE_MS);
});

searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        clearTimeout(searchTimeout);
        doSearch();
    }
});

async function doSearch() {
    const query = searchInput.value.trim();
    if (!query) {
        showEmptyState();
        return;
    }

    const k = parseInt(resultLimit.value) || 50;
    const extRaw = extFilter.value.trim();
    const extensions = extRaw ? extRaw.split(',').map(s => s.trim()).filter(Boolean) : null;

    try {
        const response = await invoke('search', {
            query,
            k,
            extensions,
        });

        renderResults(response.results, response.latency_ms, query);
    } catch (err) {
        console.error('Search error:', err);
        showError(err.toString());
    }
}

// ═══════════════════════════════════════════════════════════════════
// Rendering
// ═══════════════════════════════════════════════════════════════════

function renderResults(results, latencyMs, query) {
    // Update meta
    latencyDisplay.textContent = `${latencyMs.toFixed(1)}ms`;
    latencyDisplay.classList.add('visible');
    resultCount.textContent = `${results.length} result${results.length !== 1 ? 's' : ''}`;

    if (results.length === 0) {
        resultsContainer.innerHTML = `
            <div class="empty-state">
                <p>No results found for "${escapeHtml(query)}"</p>
                <p class="empty-hint">Try a different search term or check your indexed directories</p>
            </div>
        `;
        return;
    }

    resultsContainer.innerHTML = results.map((r, i) => `
        <div class="result-item" style="animation-delay: ${i * 30}ms" data-path="${escapeHtml(r.path)}">
            <div class="result-header">
                <span class="result-path">${escapeHtml(r.path)}</span>
                <span class="result-score">${(r.score * 100).toFixed(0)}%</span>
            </div>
            <div class="result-meta">
                <span><span class="meta-badge">${escapeHtml(r.filetype || '?')}</span></span>
                <span>${formatSize(r.size)}</span>
                ${r.mtime ? `<span>${formatDate(r.mtime)}</span>` : ''}
            </div>
            <div class="result-snippet">${r.snippet || ''}</div>
            <div class="result-actions">
                <button onclick="openFile('${escapeJs(r.path)}')">Open File</button>
                <button onclick="openFolder('${escapeJs(r.path)}')">Open Folder</button>
                <button onclick="copyPath('${escapeJs(r.path)}')">Copy Path</button>
            </div>
        </div>
    `).join('');
}

function showEmptyState() {
    latencyDisplay.classList.remove('visible');
    resultCount.textContent = '';
    resultsContainer.innerHTML = '';
    resultsContainer.appendChild(emptyState);
    emptyState.style.display = 'flex';
}

function showError(msg) {
    resultsContainer.innerHTML = `
        <div class="empty-state">
            <p style="color: var(--error)">Error: ${escapeHtml(msg)}</p>
        </div>
    `;
}

// ═══════════════════════════════════════════════════════════════════
// File Actions
// ═══════════════════════════════════════════════════════════════════

window.openFile = async function(path) {
    try {
        await invoke('open_file', { path });
    } catch (e) {
        console.error('Failed to open file:', e);
    }
};

window.openFolder = async function(path) {
    try {
        await invoke('open_folder', { path });
    } catch (e) {
        console.error('Failed to open folder:', e);
    }
};

window.copyPath = async function(path) {
    try {
        await navigator.clipboard.writeText(path);
    } catch (e) {
        // Fallback
        const el = document.createElement('textarea');
        el.value = path;
        document.body.appendChild(el);
        el.select();
        document.execCommand('copy');
        document.body.removeChild(el);
    }
};

// ═══════════════════════════════════════════════════════════════════
// Settings
// ═══════════════════════════════════════════════════════════════════

settingsBtn.addEventListener('click', () => {
    settingsModal.classList.remove('hidden');
    refreshIndexStatus();
});

closeSettings.addEventListener('click', () => {
    settingsModal.classList.add('hidden');
});

document.querySelector('.modal-backdrop')?.addEventListener('click', () => {
    settingsModal.classList.add('hidden');
});

addIndexBtn.addEventListener('click', async () => {
    const path = indexPathInput.value.trim();
    if (!path) return;

    addIndexBtn.textContent = 'Indexing...';
    addIndexBtn.disabled = true;

    try {
        const stats = await invoke('index_directory', { path });
        settingsIndexStatus.innerHTML = `
            <div>✓ Indexed <strong>${stats.files_indexed}</strong> files in ${stats.elapsed_secs.toFixed(1)}s</div>
            <div>${stats.docs_per_sec.toFixed(0)} docs/sec · ${stats.mb_processed.toFixed(1)} MB</div>
        `;
        indexPathInput.value = '';
    } catch (e) {
        settingsIndexStatus.innerHTML = `<span style="color: var(--error)">Error: ${escapeHtml(e.toString())}</span>`;
    } finally {
        addIndexBtn.textContent = 'Add & Index';
        addIndexBtn.disabled = false;
    }
});

async function refreshIndexStatus() {
    try {
        const status = await invoke('get_index_status');
        settingsIndexStatus.innerHTML = `
            <div>Total files tracked: <strong>${status.total}</strong></div>
            <div>Indexed: ${status.indexed} · Pending: ${status.pending}</div>
        `;
        indexStatusHint.textContent = `${status.indexed} files indexed`;
    } catch (e) {
        settingsIndexStatus.innerHTML = `<span style="color: var(--text-muted)">No index found</span>`;
        indexStatusHint.textContent = 'No files indexed yet — open Settings to add directories';
    }
}

// ═══════════════════════════════════════════════════════════════════
// Utilities
// ═══════════════════════════════════════════════════════════════════

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

function escapeJs(str) {
    return str.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1048576).toFixed(1)} MB`;
}

function formatDate(dateStr) {
    try {
        const d = new Date(dateStr);
        return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
    } catch {
        return dateStr;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Init
// ═══════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    searchInput.focus();
    refreshIndexStatus();
});

'use strict';

const fs = require('node:fs');
const http = require('node:http');
const https = require('node:https');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const { execFile } = require('node:child_process');

const USER_AGENT = 'hf-downloader/1.0';
const DEFAULT_HF_ENDPOINT = 'https://huggingface.co';
const DEFAULT_HF_MIRROR = 'https://hf-mirror.com';
const DEFAULT_MODELSCOPE_BASE = 'https://modelscope.cn';
const MAX_REDIRECTS = 10;
const MAX_TREE_DIRS = 40;
const MAX_README_BYTES = 64 * 1024;

const NON_MODEL_PREFIXES = new Set([
  'datasets',
  'spaces',
  'docs',
  'blog',
  'papers',
  'organizations',
  'settings',
  'login',
  'join',
  'models',
  'tasks',
  'pricing',
  'enterprise',
]);

const META_FILENAMES = new Set([
  'readme.md',
  'config.json',
  'generation_config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'merges.txt',
  'tokenizer.model',
  'license',
  'license.txt',
  'notice',
  '.gitattributes',
]);

const VARIANT_DIR_NAMES = new Set([
  'onnx',
  'openvino',
  'fp16',
  'bf16',
  'int4',
  'int8',
  'mlx',
  'awq',
  'gptq',
  'gguf',
]);

const GGUF_SHARD_RE = /-\d{5}-of-\d{5}$/i;
const GGUF_QUANT_RE = /(?:^|[._-])((?:IQ|Q)\d(?:_[A-Z0-9_]+)?|(?:BF|F)16|F32)(?:$|[._-])/i;

class HttpRequestError extends Error {
  constructor(status, message, url = '') {
    super(message);
    this.name = 'HttpRequestError';
    this.status = status;
    this.url = url;
  }
}

function expandHome(p, homedir = os.homedir()) {
  if (!p || typeof p !== 'string') return p;
  if (p === '~') return homedir;
  if (p.startsWith('~/') || p.startsWith('~\\')) {
    return path.join(homedir, p.slice(2));
  }
  return p;
}

function getDefaultHfCacheDir(env = process.env, homedir = os.homedir()) {
  const pick = (k) => {
    const v = env && typeof env[k] === 'string' ? env[k].trim() : '';
    return v ? path.resolve(expandHome(v, homedir)) : '';
  };
  const hubCache = pick('HF_HUB_CACHE') || pick('HUGGINGFACE_HUB_CACHE');
  if (hubCache) return hubCache;
  const hfHome = pick('HF_HOME');
  if (hfHome) return path.join(hfHome, 'hub');
  const xdg = pick('XDG_CACHE_HOME') || path.join(homedir, '.cache');
  return path.join(xdg, 'huggingface', 'hub');
}

function normalizeSha256(val) {
  const s = String(val || '').trim().toLowerCase();
  return /^[a-f0-9]{64}$/.test(s) ? s : '';
}

function normalizeGitOid(val) {
  const s = String(val || '').trim().toLowerCase();
  return /^[a-f0-9]{40}$/.test(s) ? s : '';
}

function normalizeBlobId(val) {
  const s = String(val || '').trim().toLowerCase();
  return /^[a-f0-9]{40,64}$/.test(s) ? s : '';
}

function hfRepoFolderName(repoId) {
  const parts = String(repoId || '')
    .trim()
    .split('/')
    .filter(Boolean);
  return ['models', ...parts].join('--').replace(/[<>:"\\|?*]/g, '_');
}

function computeFileSha256(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolve(hash.digest('hex')));
    stream.on('error', reject);
  });
}

function maskToken(token) {
  if (!token) return '';
  if (token.length <= 8) return '****';
  const prefix = token.startsWith('hf_') ? token.slice(0, 3) : token.slice(0, 2);
  return `${prefix}****${token.slice(-4)}`;
}

function clampInt(val, min, max, fallback) {
  const n = Number.parseInt(val, 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

class ConfigStore {
  constructor(filePath, defaultDownloadDir, legacyDefaultDirs = []) {
    this.filePath = path.resolve(filePath);
    this.defaultDownloadDir = defaultDownloadDir
      ? path.resolve(expandHome(defaultDownloadDir))
      : getDefaultHfCacheDir();
    this.legacyDefaultDirs = [
      path.resolve(path.join(os.homedir(), 'Downloads', 'hf_models')),
      ...(Array.isArray(legacyDefaultDirs) ? legacyDefaultDirs : [])
        .filter(Boolean)
        .map((d) => path.resolve(expandHome(d))),
    ];
    this.data = this._defaults();
    this._load();
  }

  _defaults() {
    return {
      config_version: 2,
      use_hf_mirror: false,
      hf_mirror_url: DEFAULT_HF_MIRROR,
      check_modelscope: true,
      hf_token: '',
      download_dir: this.defaultDownloadDir,
      max_concurrent_files: 3,
      threads_per_file: 4,
    };
  }

  _isSamePath(a, b) {
    const pa = path.resolve(expandHome(a));
    const pb = path.resolve(expandHome(b));
    return process.platform === 'win32' ? pa.toLowerCase() === pb.toLowerCase() : pa === pb;
  }

  _load() {
    if (!fs.existsSync(this.filePath)) return;
    let migrated = false;
    try {
      const raw = JSON.parse(fs.readFileSync(this.filePath, 'utf8'));
      if (raw && typeof raw === 'object') {
        const ver = Number(raw.config_version || 0);
        if (ver < 2) {
          if (
            typeof raw.download_dir === 'string' &&
            raw.download_dir.trim() &&
            this.legacyDefaultDirs.some((d) => this._isSamePath(raw.download_dir, d))
          ) {
            delete raw.download_dir;
          }
          this._applyPatch(raw);
          this.data.config_version = 2;
          migrated = true;
        } else {
          this._applyPatch(raw);
          this.data.config_version = ver;
        }
      }
    } catch {
      // Ignore corrupt config on startup
    }
    if (migrated) {
      try {
        this._save();
      } catch {
        // Best-effort migration persistence
      }
    }
  }

  _applyPatch(patch) {
    if (Object.hasOwn(patch, 'use_hf_mirror')) {
      this.data.use_hf_mirror = Boolean(patch.use_hf_mirror);
    }
    if (Object.hasOwn(patch, 'check_modelscope')) {
      this.data.check_modelscope = Boolean(patch.check_modelscope);
    }
    if (typeof patch.hf_mirror_url === 'string') {
      let mirror = patch.hf_mirror_url.trim().replace(/\/+$/, '');
      if (mirror) {
        if (!/^https?:\/\//i.test(mirror)) mirror = `https://${mirror}`;
        this.data.hf_mirror_url = mirror;
      }
    }
    if (patch.clear_token) {
      this.data.hf_token = '';
    } else if (Object.hasOwn(patch, 'hf_token') && patch.hf_token != null) {
      this.data.hf_token = String(patch.hf_token).trim();
    }
    if (typeof patch.download_dir === 'string' && patch.download_dir.trim()) {
      this.data.download_dir = path.resolve(expandHome(patch.download_dir.trim()));
    }
    if (Object.hasOwn(patch, 'max_concurrent_files')) {
      this.data.max_concurrent_files = clampInt(
        patch.max_concurrent_files,
        1,
        8,
        this.data.max_concurrent_files
      );
    }
    if (Object.hasOwn(patch, 'threads_per_file')) {
      this.data.threads_per_file = clampInt(
        patch.threads_per_file,
        1,
        16,
        this.data.threads_per_file
      );
    }
  }

  _save() {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    fs.writeFileSync(this.filePath, JSON.stringify(this.data, null, 2), 'utf8');
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(this.filePath, 0o600);
      } catch {
        // Best-effort permission hardening
      }
    }
  }

  getInternal() {
    return { ...this.data };
  }

  activeHfEndpoint() {
    return this.data.use_hf_mirror
      ? this.data.hf_mirror_url || DEFAULT_HF_MIRROR
      : DEFAULT_HF_ENDPOINT;
  }

  publicDict() {
    return {
      use_hf_mirror: this.data.use_hf_mirror,
      hf_mirror_url: this.data.hf_mirror_url,
      check_modelscope: this.data.check_modelscope,
      download_dir: this.data.download_dir,
      default_download_dir: this.defaultDownloadDir,
      has_token: Boolean(this.data.hf_token),
      token_preview: maskToken(this.data.hf_token),
      max_concurrent_files: this.data.max_concurrent_files,
      threads_per_file: this.data.threads_per_file,
    };
  }

  update(patch) {
    this._applyPatch(patch || {});
    this._save();
    return this.publicDict();
  }
}

function stripHeaderCI(headers, name) {
  const lower = name.toLowerCase();
  const out = {};
  for (const [k, v] of Object.entries(headers || {})) {
    if (k.toLowerCase() !== lower) out[k] = v;
  }
  return out;
}

function requestStream(urlStr, options = {}) {
  const {
    method = 'GET',
    headers = {},
    body = null,
    timeout = 20000,
    signal = null,
    redirectsLeft = MAX_REDIRECTS,
  } = options;

  return new Promise((resolve, reject) => {
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      reject(new HttpRequestError(0, `无效 URL: ${urlStr}`, urlStr));
      return;
    }

    const client = parsed.protocol === 'https:' ? https : http;
    const reqHeaders = { 'User-Agent': USER_AGENT, ...headers };

    let settled = false;
    const finishErr = (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    };

    const req = client.request(
      parsed,
      {
        method,
        headers: reqHeaders,
        timeout,
        signal: signal || undefined,
      },
      (res) => {
        const status = res.statusCode || 0;
        if ([301, 302, 303, 307, 308].includes(status) && res.headers.location) {
          res.resume();
          if (redirectsLeft <= 0) {
            finishErr(new HttpRequestError(status, '重定向次数过多', urlStr));
            return;
          }
          const nextUrl = new URL(res.headers.location, parsed);
          let nextHeaders = { ...headers };
          if (nextUrl.host.toLowerCase() !== parsed.host.toLowerCase()) {
            nextHeaders = stripHeaderCI(nextHeaders, 'authorization');
          }
          const nextMethod = status === 303 && method !== 'HEAD' ? 'GET' : method;
          const nextBody = nextMethod === 'GET' ? null : body;
          settled = true;
          requestStream(nextUrl.toString(), {
            method: nextMethod,
            headers: nextHeaders,
            body: nextBody,
            timeout,
            signal,
            redirectsLeft: redirectsLeft - 1,
          }).then(resolve, reject);
          return;
        }

        if (status >= 400) {
          const chunks = [];
          let total = 0;
          res.on('data', (chunk) => {
            if (total < 1024) {
              chunks.push(chunk);
              total += chunk.length;
            }
          });
          res.on('end', () => {
            const detail = Buffer.concat(chunks).toString('utf8').trim();
            finishErr(
              new HttpRequestError(status, detail || `HTTP ${status}`, urlStr)
            );
          });
          res.on('error', (err) => {
            finishErr(new HttpRequestError(status, err.message, urlStr));
          });
          return;
        }

        settled = true;
        resolve({ status, headers: res.headers, stream: res, url: urlStr });
      }
    );

    req.on('timeout', () => {
      req.destroy(new HttpRequestError(0, '请求超时', urlStr));
    });

    req.on('error', (err) => {
      if (err instanceof HttpRequestError) {
        finishErr(err);
      } else if (err.name === 'AbortError') {
        finishErr(err);
      } else {
        finishErr(new HttpRequestError(0, `网络请求失败: ${err.message}`, urlStr));
      }
    });

    if (body) req.write(body);
    req.end();
  });
}

function readStreamLimited(stream, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let done = false;
    stream.on('data', (chunk) => {
      if (done) return;
      const remain = maxBytes - total;
      if (remain <= 0) {
        done = true;
        stream.destroy();
        resolve(Buffer.concat(chunks));
        return;
      }
      if (chunk.length > remain) {
        chunks.push(chunk.subarray(0, remain));
        total += remain;
        done = true;
        stream.destroy();
        resolve(Buffer.concat(chunks));
      } else {
        chunks.push(chunk);
        total += chunk.length;
      }
    });
    stream.on('end', () => {
      if (!done) resolve(Buffer.concat(chunks));
    });
    stream.on('close', () => {
      if (!done) resolve(Buffer.concat(chunks));
    });
    stream.on('error', (err) => {
      if (!done) reject(err);
    });
  });
}

async function httpJson(urlStr, options = {}) {
  const { method = 'GET', headers = {}, body = null, timeout = 15000 } = options;
  const reqHeaders = { Accept: 'application/json', ...headers };
  let payload = null;
  if (body != null) {
    payload = Buffer.from(JSON.stringify(body), 'utf8');
    reqHeaders['Content-Type'] = 'application/json';
    reqHeaders['Content-Length'] = String(payload.length);
  }
  const resp = await requestStream(urlStr, {
    method,
    headers: reqHeaders,
    body: payload,
    timeout,
  });
  const buf = await readStreamLimited(resp.stream, 10 * 1024 * 1024);
  const text = buf.toString('utf8');
  return {
    data: text ? JSON.parse(text) : null,
    headers: resp.headers,
  };
}

async function httpText(urlStr, options = {}) {
  const { headers = {}, timeout = 12000, maxBytes = MAX_README_BYTES } = options;
  const resp = await requestStream(urlStr, { headers, timeout });
  const buf = await readStreamLimited(resp.stream, maxBytes);
  return buf.toString('utf8');
}

function parseHfInput(raw) {
  const text = String(raw || '').trim();
  if (!text) {
    throw new Error('请输入 HuggingFace 模型链接或仓库 ID（例如 Qwen/Qwen2.5-7B-Instruct）');
  }

  let pathStr = '';
  if (/^https?:\/\//i.test(text)) {
    pathStr = new URL(text).pathname;
  } else if (text.includes('huggingface.co/') || text.includes('hf-mirror.com/')) {
    pathStr = new URL(`https://${text}`).pathname;
  } else {
    pathStr = text.split('?')[0].split('#')[0];
  }

  const parts = pathStr.replace(/^\/+|\/+$/g, '').split('/').filter(Boolean);
  if (!parts.length) {
    throw new Error('无法识别模型仓库 ID');
  }

  const firstLower = parts[0].toLowerCase();
  if (firstLower === 'datasets' || firstLower === 'spaces') {
    throw new Error(`暂不支持 ${firstLower} 仓库，请输入模型 (Model) 链接或仓库 ID`);
  }
  if (NON_MODEL_PREFIXES.has(firstLower)) {
    throw new Error('链接不是有效的 HuggingFace 模型页面');
  }

  let repoId = '';
  let revision = null;
  if (parts.length === 1) {
    repoId = parts[0];
  } else if (['tree', 'blob', 'resolve', 'raw'].includes(parts[1])) {
    repoId = parts[0];
    if (parts.length >= 3) revision = decodeURIComponent(parts[2]);
  } else {
    repoId = `${parts[0]}/${parts[1]}`;
    if (parts.length >= 4 && ['tree', 'blob', 'resolve', 'raw'].includes(parts[2])) {
      revision = decodeURIComponent(parts[3]);
    }
  }

  if (!/^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)?$/.test(repoId)) {
    throw new Error(`无效的模型仓库名称: ${repoId}`);
  }

  return { repoId, revision };
}

function stripFrontmatter(readme) {
  if (!readme.startsWith('---')) return readme;
  const m = readme.match(/^---\s*\r?\n[\s\S]*?\r?\n---\s*\r?\n?/);
  return m ? readme.slice(m[0].length) : readme;
}

function cleanCardLabel(rawLabel, candidateRepo, currentRepoId) {
  let cleaned = String(rawLabel || '')
    .replace(/<[^>]*>/g, ' ')
    .replace(/[`*_~]/g, '')
    .replace(/^[\s"'[\]()]+|[\s"'[\]()]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();

  const candLower = candidateRepo.toLowerCase();
  const curLower = currentRepoId.toLowerCase();
  const familyLower = curLower.replace(
    /(?:-(?:strata|basalt|splash(?:-\d+bit)?|gguf|fp8|nvfp4|lora|mlx(?:-\d+bit)?))$/i,
    ''
  );
  let suffix = '';
  for (const basePrefix of [curLower, familyLower]) {
    if (
      basePrefix &&
      candLower.startsWith(basePrefix) &&
      candLower.length > basePrefix.length &&
      ['-', '_', '.', '/'].includes(candLower[basePrefix.length])
    ) {
      suffix = candidateRepo.slice(basePrefix.length + 1);
      break;
    }
  }

  const cleanedLower = cleaned.toLowerCase();
  const isShorterSubOfSuffix =
    Boolean(suffix) &&
    cleanedLower.length > 0 &&
    cleanedLower.length < suffix.length &&
    suffix.toLowerCase().includes(cleanedLower);

  if (
    !cleaned ||
    /^https?:\/\//i.test(cleaned) ||
    cleanedLower === candLower ||
    isShorterSubOfSuffix
  ) {
    return suffix || candidateRepo.split('/').pop();
  }
  return cleaned;
}

function extractCardVersions(readmeText, currentRepoId) {
  if (!readmeText) return [];
  const currentNorm = currentRepoId.toLowerCase();
  const seen = new Set();
  const versions = [];

  const maybeAdd = (owner, repo, rawLabel = '') => {
    if (NON_MODEL_PREFIXES.has(owner.toLowerCase())) return;
    const candidate = `${owner}/${repo}`;
    const norm = candidate.toLowerCase();
    if (norm === currentNorm || seen.has(norm)) return;
    seen.add(norm);
    versions.push({
      repo_id: candidate,
      label: cleanCardLabel(rawLabel, candidate, currentRepoId),
    });
  };

  const mdLinkRe =
    /\[([^\]]{1,80})\]\((https?:\/\/(?:huggingface\.co|hf-mirror\.com)\/([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)(?:[^)]*)?)\)/g;
  for (const m of readmeText.matchAll(mdLinkRe)) {
    const isImage = m.index > 0 && readmeText[m.index - 1] === '!';
    maybeAdd(m[3], m[4], isImage ? '' : m[1]);
    if (versions.length >= 20) return versions;
  }

  const htmlLinkRe =
    /<a\b[^>]*href=["'](https?:\/\/(?:huggingface\.co|hf-mirror\.com)\/([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)(?:[^"']*)?)["'][^>]*>([\s\S]{0,120}?)<\/a>/gi;
  for (const m of readmeText.matchAll(htmlLinkRe)) {
    maybeAdd(m[2], m[3], m[4]);
    if (versions.length >= 20) return versions;
  }

  const bareRe =
    /https?:\/\/(?:huggingface\.co|hf-mirror\.com)\/([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)/g;
  for (const m of readmeText.matchAll(bareRe)) {
    maybeAdd(m[1], m[2]);
    if (versions.length >= 20) return versions;
  }

  return versions;
}

function buildVariantPresets(files) {
  if (!files || !files.length) return [];
  if (
    files.some((f) => /\.(strata|basalt)$/i.test(f.path))
  ) {
    return [];
  }

  const metaPaths = files
    .filter((f) => {
      const base = path.posix.basename(f.path).toLowerCase();
      return (
        META_FILENAMES.has(base) ||
        (!f.path.includes('/') && /\.(json|txt|md)$/i.test(f.path))
      );
    })
    .map((f) => f.path);

  const sizeByPath = new Map(files.map((f) => [f.path, Number(f.size || 0)]));
  const sumSize = (list) => list.reduce((acc, p) => acc + (sizeByPath.get(p) || 0), 0);

  const ggufGroups = new Map();
  for (const f of files) {
    if (!f.path.toLowerCase().endsWith('.gguf')) continue;
    const stem = path.posix.basename(f.path, path.posix.extname(f.path));
    const baseStem = stem.replace(GGUF_SHARD_RE, '');
    const qMatch = baseStem.match(GGUF_QUANT_RE);
    const label = qMatch ? qMatch[1].toUpperCase() : baseStem;
    if (!ggufGroups.has(label)) ggufGroups.set(label, []);
    ggufGroups.get(label).push(f.path);
  }

  if (
    ggufGroups.size >= 2 ||
    (ggufGroups.size === 1 && files.length > ggufGroups.values().next().value.length)
  ) {
    return [...ggufGroups.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([label, ggufPaths]) => {
        const selected = [...new Set([...ggufPaths, ...metaPaths])];
        return {
          id: `gguf:${label}`,
          name: `GGUF ${label}`,
          description: `${ggufPaths.length} 个权重文件 + 配置文件`,
          files: selected,
          size: sumSize(selected),
        };
      });
  }

  const dirGroups = new Map();
  let hasRootWeights = false;
  for (const f of files) {
    if (f.path.includes('/')) {
      const top = f.path.split('/', 1)[0];
      if (VARIANT_DIR_NAMES.has(top.toLowerCase())) {
        if (!dirGroups.has(top)) dirGroups.set(top, []);
        dirGroups.get(top).push(f.path);
      }
    } else if (/\.(safetensors|bin|pt|onnx|gguf)$/i.test(f.path)) {
      hasRootWeights = true;
    }
  }

  if (dirGroups.size >= 2 || (dirGroups.size === 1 && hasRootWeights)) {
    const presets = [];
    if (hasRootWeights) {
      const rootFiles = files
        .filter(
          (f) =>
            !f.path.includes('/') ||
            !VARIANT_DIR_NAMES.has(f.path.split('/', 1)[0].toLowerCase())
        )
        .map((f) => f.path);
      presets.push({
        id: 'dir:default',
        name: '默认主目录版本',
        description: `${rootFiles.length} 个文件`,
        files: rootFiles,
        size: sumSize(rootFiles),
      });
    }
    for (const [folder, folderFiles] of [...dirGroups.entries()].sort(([a], [b]) =>
      a.localeCompare(b)
    )) {
      const selected = [...new Set([...folderFiles, ...metaPaths])];
      presets.push({
        id: `dir:${folder}`,
        name: `${folder} 目录版本`,
        description: `${folderFiles.length} 个目录文件`,
        files: selected,
        size: sumSize(selected),
      });
    }
    return presets;
  }

  return [];
}

function parseNextLink(linkHeader) {
  if (!linkHeader) return null;
  for (const part of String(linkHeader).split(',')) {
    if (/rel="?next"?/i.test(part)) {
      const m = part.match(/<([^>]+)>/);
      if (m) return m[1];
    }
  }
  return null;
}

async function fetchHfTree(endpoint, repoId, revision, headers) {
  const encodedRev = encodeURIComponent(revision);
  const queue = [''];
  const files = [];
  let dirRequests = 0;

  while (queue.length && dirRequests < MAX_TREE_DIRS) {
    const subPath = queue.shift();
    const suffix = subPath
      ? `/${subPath.split('/').map(encodeURIComponent).join('/')}`
      : '';
    let nextUrl = `${endpoint}/api/models/${repoId}/tree/${encodedRev}${suffix}`;

    while (nextUrl && dirRequests < MAX_TREE_DIRS) {
      dirRequests += 1;
      const { data: entries, headers: respHeaders } = await httpJson(nextUrl, {
        headers,
        timeout: 15000,
      });
      if (!Array.isArray(entries)) break;

      for (const entry of entries) {
        if (!entry || typeof entry !== 'object' || !entry.path) continue;
        if (entry.type === 'directory') {
          queue.push(entry.path);
        } else if (entry.type === 'file') {
          const size = Number((entry.lfs && entry.lfs.size) || entry.size || 0);
          const sha256 = normalizeSha256(entry.lfs && entry.lfs.oid);
          const etag = sha256 || normalizeGitOid(entry.oid);
          files.push({ path: entry.path, size, sha256, etag });
        }
      }
      nextUrl = parseNextLink(respHeaders.link);
    }
  }

  files.sort((a, b) => a.path.localeCompare(b.path));
  return files;
}

async function inspectHfModel({
  repoId,
  endpoint = DEFAULT_HF_ENDPOINT,
  token = '',
  revision = null,
}) {
  const cleanEndpoint = endpoint.replace(/\/+$/, '');
  const headers = token ? { Authorization: `Bearer ${token}` } : {};

  const { data: meta } = await httpJson(`${cleanEndpoint}/api/models/${repoId}`, {
    headers,
    timeout: 15000,
  });
  if (!meta || typeof meta !== 'object') {
    throw new HttpRequestError(502, '模型接口返回格式无效');
  }

  const revisions = [];
  try {
    const { data: refsData } = await httpJson(
      `${cleanEndpoint}/api/models/${repoId}/refs`,
      { headers, timeout: 10000 }
    );
    if (refsData && typeof refsData === 'object') {
      for (const b of refsData.branches || []) {
        if (b && b.name) {
          revisions.push({
            name: b.name,
            type: 'branch',
            commit: normalizeGitOid(b.targetCommit),
          });
        }
      }
      for (const t of refsData.tags || []) {
        if (t && t.name) {
          revisions.push({
            name: t.name,
            type: 'tag',
            commit: normalizeGitOid(t.targetCommit),
          });
        }
      }
    }
  } catch {
    // Fallback below
  }

  if (!revisions.length) {
    revisions.push({ name: 'main', type: 'branch', commit: normalizeGitOid(meta.sha) });
  }

  const activeRev = revision || revisions[0].name;
  if (revision && !revisions.some((r) => r.name === revision)) {
    revisions.unshift({ name: revision, type: 'ref', commit: normalizeGitOid(revision) });
  }

  const matchedRev = revisions.find((r) => r.name === activeRev);
  let commitSha = (matchedRev && matchedRev.commit) || normalizeGitOid(activeRev);
  if (!commitSha && (activeRev === 'main' || revisions.every((r) => !r.commit))) {
    commitSha = normalizeGitOid(meta.sha);
  }
  if (!commitSha) {
    try {
      const { data: revMeta } = await httpJson(
        `${cleanEndpoint}/api/models/${repoId}/revision/${encodeURIComponent(activeRev)}`,
        { headers, timeout: 8000 }
      );
      if (revMeta && typeof revMeta === 'object') {
        commitSha = normalizeGitOid(revMeta.sha);
      }
    } catch {
      // Ignore optional commit hash lookup failures
    }
  }

  let files = [];
  try {
    files = await fetchHfTree(cleanEndpoint, repoId, activeRev, headers);
  } catch {
    files = (meta.siblings || [])
      .filter((s) => s && s.rfilename)
      .map((s) => ({ path: s.rfilename, size: 0 }));
  }

  let readmeText = '';
  try {
    readmeText = await httpText(
      `${cleanEndpoint}/${repoId}/raw/${encodeURIComponent(activeRev)}/README.md`,
      { headers, timeout: 10000 }
    );
  } catch {
    readmeText = '';
  }

  return {
    repo_id: meta.id || repoId,
    author: meta.author || (repoId.includes('/') ? repoId.split('/')[0] : ''),
    downloads: Number(meta.downloads || 0),
    likes: Number(meta.likes || 0),
    pipeline_tag: meta.pipeline_tag || '',
    gated: Boolean(meta.gated),
    private: Boolean(meta.private),
    endpoint: cleanEndpoint,
    revision: activeRev,
    commit_sha: commitSha,
    revisions,
    files,
    total_size: files.reduce((acc, f) => acc + Number(f.size || 0), 0),
    presets: buildVariantPresets(files),
    card_versions: extractCardVersions(readmeText, repoId),
    card_excerpt: stripFrontmatter(readmeText).trim().slice(0, 48000),
  };
}

function normalizeModelName(name) {
  return String(name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

async function probeModelscopeRepo(candidate, modelscopeBase) {
  try {
    const { data: payload } = await httpJson(
      `${modelscopeBase}/api/v1/models/${candidate}`,
      { timeout: 8000 }
    );
    if (!payload || typeof payload !== 'object') return null;
    if (payload.Code !== 200 && payload.Success !== true) return null;
    if (!payload.Data || typeof payload.Data !== 'object' || !Object.keys(payload.Data).length) {
      return null;
    }
    const defaultRev = payload.Data.Revision || payload.Data.DefaultBranch || 'master';
    return { repo_id: candidate, default_revision: String(defaultRev) };
  } catch {
    return null;
  }
}

async function checkModelscopeMirror(repoId, modelscopeBase = DEFAULT_MODELSCOPE_BASE) {
  const base = modelscopeBase.replace(/\/+$/, '');
  const modelName = repoId.includes('/') ? repoId.split('/', 2)[1] : repoId;

  if (repoId.includes('/')) {
    const exact = await probeModelscopeRepo(repoId, base);
    if (exact) {
      return {
        found: true,
        match_type: 'exact',
        repo_id: exact.repo_id,
        url: `${base}/models/${exact.repo_id}`,
        default_revision: exact.default_revision,
      };
    }
  }

  for (const org of ['LLM-Research', 'AI-ModelScope']) {
    const cand = `${org}/${modelName}`;
    if (cand.toLowerCase() === repoId.toLowerCase()) continue;
    const hit = await probeModelscopeRepo(cand, base);
    if (hit) {
      return {
        found: true,
        match_type: 'candidate',
        repo_id: hit.repo_id,
        url: `${base}/models/${hit.repo_id}`,
        default_revision: hit.default_revision,
      };
    }
  }

  try {
    const { data: searchResp } = await httpJson(`${base}/api/v1/dolphin/models`, {
      method: 'PUT',
      body: {
        Name: modelName,
        PageSize: 6,
        PageNumber: 1,
        SortBy: 'Downloads',
      },
      timeout: 8000,
    });
    const models = searchResp?.Data?.Model?.Models || [];
    const targetNorm = normalizeModelName(modelName);
    for (const item of models) {
      if (!item || !item.Path || !item.Name) continue;
      if (normalizeModelName(item.Name) === targetNorm) {
        const msId = `${item.Path}/${item.Name}`;
        return {
          found: true,
          match_type: msId.toLowerCase() === repoId.toLowerCase() ? 'exact' : 'candidate',
          repo_id: msId,
          url: `${base}/models/${msId}`,
          default_revision: 'master',
        };
      }
    }
  } catch {
    return { found: false };
  }

  return { found: false };
}

async function fetchModelscopeFiles(
  msRepoId,
  revision = null,
  modelscopeBase = DEFAULT_MODELSCOPE_BASE
) {
  const base = modelscopeBase.replace(/\/+$/, '');
  const revisions = revision ? [revision] : ['master', 'main'];
  let lastErr = null;

  for (const rev of revisions) {
    if (!rev) continue;
    const url = `${base}/api/v1/models/${msRepoId}/repo/files?Revision=${encodeURIComponent(
      rev
    )}&Recursive=True`;
    try {
      const { data: payload } = await httpJson(url, { timeout: 15000 });
      const rawFiles = payload?.Data?.Files;
      if (!Array.isArray(rawFiles)) continue;
      const files = rawFiles
        .filter((e) => e && (!e.Type || e.Type === 'blob') && (e.Path || e.Name))
        .map((e) => ({
          path: e.Path || e.Name,
          size: Number(e.Size || 0),
          sha256: normalizeSha256(e.Sha256),
        }))
        .sort((a, b) => a.path.localeCompare(b.path));
      return {
        repo_id: msRepoId,
        revision: rev,
        files,
        total_size: files.reduce((acc, f) => acc + f.size, 0),
        presets: buildVariantPresets(files),
      };
    } catch (err) {
      lastErr = err;
    }
  }

  if (lastErr) throw lastErr;
  throw new HttpRequestError(404, `无法获取 ModelScope 仓库 ${msRepoId} 的文件列表`);
}

function safeTargetPath(baseDir, relPath) {
  if (!relPath || typeof relPath !== 'string') {
    throw new Error('文件路径为空');
  }
  const norm = relPath.replace(/\\/g, '/').trim();
  const firstSeg = norm.split('/')[0];
  if (norm.startsWith('/') || firstSeg.includes(':')) {
    throw new Error(`非法的绝对文件路径: ${relPath}`);
  }
  const parts = norm.split('/').filter(Boolean);
  if (!parts.length || parts.some((p) => p === '.' || p === '..')) {
    throw new Error(`非法的文件路径: ${relPath}`);
  }
  const baseResolved = path.resolve(baseDir);
  const target = path.resolve(baseResolved, ...parts);
  const rel = path.relative(baseResolved, target);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
    throw new Error(`文件路径越界: ${relPath}`);
  }
  return target;
}

function sanitizeRepoDirname(repoId) {
  return String(repoId).trim().replace(/\//g, '--').replace(/[<>:"\\|?*]/g, '_');
}

class DownloadManager {
  constructor({ onChange, storePath = null, multipartMinBytes = 16 * 1024 * 1024 } = {}) {
    this.tasks = new Map();
    this.onChange = typeof onChange === 'function' ? onChange : null;
    this.storePath = storePath ? path.resolve(storePath) : null;
    this.multipartMinBytes = multipartMinBytes;
    this._lastEmitAt = 0;
    this._lastSaveAt = 0;
    this._loadTasks();
  }

  _serializeTask(task) {
    return {
      id: task.id,
      repo_id: task.repo_id,
      source: task.source,
      endpoint: task.endpoint,
      revision: task.revision,
      commit_sha: task.commit_sha || '',
      cache_repo_id: task.cache_repo_id || '',
      cache_revision: task.cache_revision || '',
      blobs_dir: task.blobs_dir || '',
      refs_dir: task.refs_dir || '',
      target_dir: task.target_dir,
      files: task.files,
      max_concurrent_files: task.max_concurrent_files,
      threads_per_file: task.threads_per_file,
      status: task.status,
      total_bytes: task.total_bytes,
      downloaded_bytes: task.downloaded_bytes,
      completed_files: task.completed_files,
      total_files: task.total_files,
      error: task.error,
      created_at: task.created_at,
    };
  }

  _saveTasks(force = false) {
    if (!this.storePath) return;
    const now = Date.now();
    if (!force && now - this._lastSaveAt < 1500) return;
    this._lastSaveAt = now;
    try {
      const payload = [...this.tasks.values()].map((t) => this._serializeTask(t));
      fs.mkdirSync(path.dirname(this.storePath), { recursive: true });
      const tmpPath = `${this.storePath}.tmp`;
      fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2), 'utf8');
      fs.renameSync(tmpPath, this.storePath);
    } catch {
      // Best-effort persistence
    }
  }

  _resolveFilePaths(task, f) {
    const pointerPath = safeTargetPath(task.target_dir, f.path);
    const blobPath =
      task.blobs_dir && f.blob_id ? safeTargetPath(task.blobs_dir, f.blob_id) : null;
    return { pointerPath, blobPath, downloadPath: blobPath || pointerPath };
  }

  async _linkBlobToPointer(blobPath, pointerPath) {
    await fs.promises.mkdir(path.dirname(pointerPath), { recursive: true });
    await fs.promises.rm(pointerPath, { force: true });
    const relTarget = path.relative(path.dirname(pointerPath), blobPath);
    try {
      await fs.promises.symlink(relTarget, pointerPath, 'file');
    } catch (err) {
      if (
        process.platform === 'win32' &&
        (err.code === 'EPERM' || err.code === 'EACCES' || err.code === 'ENOSYS')
      ) {
        await fs.promises.rename(blobPath, pointerPath);
      } else {
        throw err;
      }
    }
  }

  async _ensureFileCached(task, f, pointerPath, blobPath) {
    if (blobPath) {
      await this._linkBlobToPointer(blobPath, pointerPath);
      return;
    }
    if (task.blobs_dir) {
      const blobId = f.sha256 || (await computeFileSha256(pointerPath));
      const fallbackBlob = safeTargetPath(task.blobs_dir, blobId);
      await fs.promises.mkdir(path.dirname(fallbackBlob), { recursive: true });
      if (!fs.existsSync(fallbackBlob)) {
        await fs.promises.rename(pointerPath, fallbackBlob);
      } else {
        await fs.promises.rm(pointerPath, { force: true });
      }
      await this._linkBlobToPointer(fallbackBlob, pointerPath);
    }
  }

  async _writeCacheRef(task) {
    if (
      !task.refs_dir ||
      !task.commit_sha ||
      !task.cache_revision ||
      task.cache_revision.toLowerCase() === task.commit_sha.toLowerCase()
    ) {
      return;
    }
    const refPath = safeTargetPath(task.refs_dir, task.cache_revision);
    await fs.promises.mkdir(path.dirname(refPath), { recursive: true });
    const tmpRef = `${refPath}.tmp`;
    await fs.promises.writeFile(tmpRef, task.commit_sha, 'utf8');
    await fs.promises.rename(tmpRef, refPath);
  }

  _inspectPartialProgress(mpartPath, metaPath, partPath, expected) {
    let mpartBytes = 0;
    let hasMpart = false;
    if (expected > 0 && fs.existsSync(mpartPath)) {
      try {
        const mst = fs.statSync(mpartPath);
        const meta = mst.size === expected ? this._readMeta(metaPath, expected) : null;
        if (meta) {
          hasMpart = true;
          mpartBytes = meta.chunks.reduce((acc, c) => acc + (c.current - c.start), 0);
        }
      } catch {
        // Ignore stat error
      }
    }
    let partBytes = 0;
    let hasPart = false;
    if (fs.existsSync(partPath)) {
      try {
        const sz = fs.statSync(partPath).size;
        if (expected === 0 || sz <= expected) {
          hasPart = true;
          partBytes = sz;
        }
      } catch {
        // Ignore stat error
      }
    }
    if (hasMpart && (!hasPart || mpartBytes >= partBytes)) {
      return { mode: 'mpart', bytes: mpartBytes };
    }
    if (hasPart) {
      return { mode: 'part', bytes: partBytes };
    }
    return { mode: 'none', bytes: 0 };
  }

  _scanTaskDiskProgress(task) {
    if (task.status === 'cancelled') return;
    let downloaded = 0;
    let completed = 0;
    for (const f of task.files) {
      try {
        const expected = Number(f.size || 0);
        const { pointerPath, blobPath, downloadPath } = this._resolveFilePaths(task, f);
        if (fs.existsSync(pointerPath)) {
          const st = fs.statSync(pointerPath);
          if (expected === 0 || st.size === expected) {
            downloaded += st.size;
            completed += 1;
            continue;
          }
        } else if (blobPath && fs.existsSync(blobPath)) {
          const st = fs.statSync(blobPath);
          if (expected === 0 || st.size === expected) {
            downloaded += st.size;
            completed += 1;
            continue;
          }
        }
        const partial = this._inspectPartialProgress(
          `${downloadPath}.mpart`,
          `${downloadPath}.mpart.json`,
          `${downloadPath}.part`,
          expected
        );
        downloaded += partial.bytes;
      } catch {
        // Ignore individual file stat errors
      }
    }
    task.downloaded_bytes = downloaded;
    task.completed_files = completed;
  }

  _loadTasks() {
    if (!this.storePath || !fs.existsSync(this.storePath)) return;
    let normalized = false;
    try {
      const raw = JSON.parse(fs.readFileSync(this.storePath, 'utf8'));
      if (!Array.isArray(raw)) return;
      for (const item of raw) {
        if (!item || typeof item !== 'object' || !item.id || !item.repo_id || !Array.isArray(item.files)) {
          continue;
        }
        let status = String(item.status || 'paused');
        const wasActive = status === 'downloading' || status === 'queued';
        if (wasActive) {
          status = 'paused';
          normalized = true;
        }
        const task = {
          id: String(item.id),
          repo_id: String(item.repo_id),
          source: String(item.source || 'huggingface'),
          endpoint: String(item.endpoint || DEFAULT_HF_ENDPOINT).replace(/\/+$/, ''),
          revision: String(item.revision || 'main'),
          commit_sha: normalizeGitOid(item.commit_sha),
          cache_repo_id: String(item.cache_repo_id || ''),
          cache_revision: String(item.cache_revision || ''),
          blobs_dir: String(item.blobs_dir || ''),
          refs_dir: String(item.refs_dir || ''),
          target_dir: String(item.target_dir || ''),
          files: item.files.map((f) => ({
            path: String(f.path || ''),
            size: Number(f.size || 0),
            sha256: normalizeSha256(f.sha256),
            blob_id: normalizeBlobId(f.blob_id || f.etag || f.sha256),
          })),
          token: '',
          max_concurrent_files: clampInt(item.max_concurrent_files, 1, 8, 3),
          threads_per_file: clampInt(item.threads_per_file, 1, 16, 4),
          status,
          total_bytes: Number(item.total_bytes || 0),
          downloaded_bytes: Number(item.downloaded_bytes || 0),
          current_file: '',
          activeFiles: new Map(),
          completed_files: Number(item.completed_files || 0),
          total_files: Number(item.total_files || item.files.length),
          speed_bps: 0,
          eta_seconds: status === 'completed' ? 0 : null,
          error: String(item.error || ''),
          created_at: Number(item.created_at || Date.now()),
          pauseRequested: status === 'paused',
          cancelRequested: status === 'cancelled',
          abortControllers: new Set(),
          runId: 0,
          runningPromise: null,
        };
        this._scanTaskDiskProgress(task);
        this.tasks.set(task.id, task);
      }
    } catch {
      return;
    }
    if (normalized) {
      this._saveTasks(true);
    }
  }

  static buildFileUrl(source, endpoint, repoId, revision, filePath) {
    const base = endpoint.replace(/\/+$/, '');
    const encRev = encodeURIComponent(revision);
    if (source === 'modelscope') {
      return `${base}/api/v1/models/${repoId}/repo?Revision=${encRev}&FilePath=${encodeURIComponent(
        filePath
      )}`;
    }
    const encPath = filePath.split('/').map(encodeURIComponent).join('/');
    return `${base}/${repoId}/resolve/${encRev}/${encPath}`;
  }

  _snapshot(task) {
    const activeFiles = [...task.activeFiles.values()];
    return {
      id: task.id,
      repo_id: task.repo_id,
      source: task.source,
      endpoint: task.endpoint,
      revision: task.revision,
      target_dir: task.target_dir,
      status: task.status,
      total_bytes: task.total_bytes,
      downloaded_bytes: task.downloaded_bytes,
      current_file: activeFiles.length ? activeFiles[0].path : task.current_file,
      active_files: activeFiles,
      max_concurrent_files: task.max_concurrent_files,
      threads_per_file: task.threads_per_file,
      completed_files: task.completed_files,
      total_files: task.total_files,
      speed_bps: Math.round(task.speed_bps * 10) / 10,
      eta_seconds:
        task.eta_seconds != null ? Math.round(task.eta_seconds * 10) / 10 : null,
      error: task.error,
      created_at: task.created_at,
    };
  }

  _emit(force = false) {
    this._saveTasks(force);
    if (!this.onChange) return;
    const now = Date.now();
    if (!force && now - this._lastEmitAt < 180) return;
    this._lastEmitAt = now;
    this.onChange(this.listTasks());
  }

  listTasks() {
    return [...this.tasks.values()]
      .map((t) => this._snapshot(t))
      .sort((a, b) => b.created_at - a.created_at);
  }

  startDownload({
    repoId,
    source,
    endpoint,
    revision,
    commitSha = '',
    cacheRepoId = '',
    cacheRevision = '',
    files,
    downloadDir,
    token = '',
    maxConcurrentFiles = 3,
    threadsPerFile = 4,
  }) {
    if (!Array.isArray(files) || !files.length) {
      throw new Error('未选择任何要下载的文件');
    }
    const baseDir = path.resolve(expandHome(downloadDir));
    const normCommit = normalizeGitOid(commitSha);
    let targetDir;
    let blobsDir = '';
    let refsDir = '';
    let repoForCache = '';
    let revForCache = '';
    if (normCommit) {
      repoForCache = String(cacheRepoId || repoId).trim();
      revForCache = String(cacheRevision || revision || 'main').trim();
      const repoCacheDir = path.join(baseDir, hfRepoFolderName(repoForCache));
      blobsDir = path.join(repoCacheDir, 'blobs');
      refsDir = path.join(repoCacheDir, 'refs');
      targetDir = path.join(repoCacheDir, 'snapshots', normCommit);
    } else {
      targetDir = path.join(baseDir, sanitizeRepoDirname(repoId));
    }
    const validatedFiles = files.map((f) => {
      const fpath = String(f.path || '');
      safeTargetPath(targetDir, fpath);
      const sha256 = normalizeSha256(f.sha256);
      const blob_id = normCommit ? normalizeBlobId(f.blob_id || f.etag || sha256) : '';
      return {
        path: fpath,
        size: Number(f.size || 0),
        sha256,
        blob_id,
      };
    });

    const task = {
      id: crypto.randomBytes(5).toString('hex'),
      repo_id: repoId,
      source,
      endpoint: endpoint.replace(/\/+$/, ''),
      revision,
      commit_sha: normCommit,
      cache_repo_id: repoForCache,
      cache_revision: revForCache,
      blobs_dir: blobsDir,
      refs_dir: refsDir,
      target_dir: targetDir,
      files: validatedFiles,
      token: source === 'modelscope' ? '' : token,
      max_concurrent_files: clampInt(maxConcurrentFiles, 1, 8, 3),
      threads_per_file: clampInt(threadsPerFile, 1, 16, 4),
      status: 'queued',
      total_bytes: validatedFiles.reduce((acc, f) => acc + f.size, 0),
      downloaded_bytes: 0,
      current_file: '',
      activeFiles: new Map(),
      completed_files: 0,
      total_files: validatedFiles.length,
      speed_bps: 0,
      eta_seconds: null,
      error: '',
      created_at: Date.now(),
      pauseRequested: false,
      cancelRequested: false,
      abortControllers: new Set(),
      runId: 0,
      runningPromise: null,
    };

    this.tasks.set(task.id, task);
    this._emit(true);
    const runId = ++task.runId;
    task.runningPromise = this._runTask(task, runId);
    return this._snapshot(task);
  }

  _readMeta(metaPath, expectedSize) {
    if (!fs.existsSync(metaPath)) return null;
    try {
      const raw = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
      if (
        raw &&
        Number(raw.totalSize) === expectedSize &&
        Array.isArray(raw.chunks) &&
        raw.chunks.length > 0 &&
        raw.chunks.every(
          (c) =>
            Number.isInteger(c.start) &&
            Number.isInteger(c.end) &&
            Number.isInteger(c.current) &&
            c.current >= c.start &&
            c.current <= c.end + 1
        )
      ) {
        return raw;
      }
    } catch {
      // Ignore invalid meta file
    }
    return null;
  }

  _isTaskStopped(task, runId = task.runId) {
    return task.cancelRequested || task.pauseRequested || task.runId !== runId;
  }

  async _probeRangeSupport(task, url, runId = task.runId) {
    let lastError = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      if (this._isTaskStopped(task, runId)) {
        return { supportsRange: false, totalSize: 0, error: null };
      }
      const ac = new AbortController();
      task.abortControllers.add(ac);
      try {
        const headers = {
          Range: 'bytes=0-0',
          'Accept-Encoding': 'identity',
        };
        if (task.token) headers.Authorization = `Bearer ${task.token}`;
        const resp = await requestStream(url, {
          headers,
          timeout: 20000,
          signal: ac.signal,
        });
        resp.stream.resume();
        const cr = String(resp.headers['content-range'] || '');
        const match = cr.match(/bytes\s+0-0\/(\d+)/i);
        if (resp.status === 206 && match) {
          return { supportsRange: true, totalSize: Number(match[1]), error: null };
        }
        return { supportsRange: false, totalSize: 0, error: null };
      } catch (err) {
        if (this._isTaskStopped(task, runId)) throw err;
        if (err instanceof HttpRequestError && err.status >= 400 && err.status < 500) {
          return { supportsRange: false, totalSize: 0, error: err };
        }
        lastError = err;
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 300));
          continue;
        }
      } finally {
        task.abortControllers.delete(ac);
      }
    }
    return { supportsRange: false, totalSize: 0, error: lastError };
  }

  async _verifySha256OrThrow(filePath, expectedSha256, cleanupPaths, resetFn) {
    if (!expectedSha256) return;
    const actual = await computeFileSha256(filePath);
    if (actual !== expectedSha256) {
      for (const p of cleanupPaths) {
        await fs.promises.rm(p, { force: true }).catch(() => {});
      }
      if (resetFn) resetFn();
      throw new Error(
        `SHA-256 校验失败 (预期 ${expectedSha256.slice(0, 12)}...，实际 ${actual.slice(0, 12)}...)，已清理损坏文件`
      );
    }
  }

  async _downloadFileMultipart(
    task,
    f,
    url,
    finalPath,
    totalSize,
    onDeltaBytes,
    resetFileBytes,
    runId = task.runId
  ) {
    const mpartPath = `${finalPath}.mpart`;
    const metaPath = `${mpartPath}.json`;
    const metaTmpPath = `${metaPath}.tmp`;
    const legacyPartPath = `${finalPath}.part`;

    let meta = fs.existsSync(mpartPath) ? this._readMeta(metaPath, totalSize) : null;

    if (!meta && fs.existsSync(legacyPartPath)) {
      const st = await fs.promises.stat(legacyPartPath);
      if (st.size > 0 && st.size <= totalSize) {
        return false;
      }
    }

    let fh;
    if (!meta) {
      const numThreads = Math.min(task.threads_per_file, totalSize);
      const baseChunk = Math.floor(totalSize / numThreads);
      const chunks = [];
      let cursor = 0;
      for (let i = 0; i < numThreads; i++) {
        const end = i === numThreads - 1 ? totalSize - 1 : cursor + baseChunk - 1;
        chunks.push({ start: cursor, end, current: cursor });
        cursor = end + 1;
      }
      meta = { totalSize, chunks };
      resetFileBytes(f.path, 0);
      fh = await fs.promises.open(mpartPath, 'w+');
      await fh.truncate(totalSize);
      await fs.promises.writeFile(metaTmpPath, JSON.stringify(meta), 'utf8');
      await fs.promises.rename(metaTmpPath, metaPath);
    } else {
      const st = await fs.promises.stat(mpartPath);
      if (st.size !== totalSize) {
        await fs.promises.rm(mpartPath, { force: true });
        await fs.promises.rm(metaPath, { force: true });
        resetFileBytes(f.path, 0);
        return this._downloadFileMultipart(task, f, url, finalPath, totalSize, onDeltaBytes, resetFileBytes);
      }
      fh = await fs.promises.open(mpartPath, 'r+');
    }

    const pendingChunks = meta.chunks.filter((c) => c.current <= c.end);
    const concurrency = Math.max(
      1,
      Math.min(task.threads_per_file, pendingChunks.length || 1)
    );
    task.activeFiles.set(f.path, { path: f.path, threads: concurrency });
    this._emit(true);

    let lastMetaWrite = Date.now();
    let metaWriteChain = Promise.resolve();
    const saveMeta = (force = false) => {
      const now = Date.now();
      if (!force && now - lastMetaWrite < 1200) return metaWriteChain;
      lastMetaWrite = now;
      const snapshot = JSON.stringify(meta);
      metaWriteChain = metaWriteChain
        .then(async () => {
          await fs.promises.writeFile(metaTmpPath, snapshot, 'utf8');
          await fs.promises.rename(metaTmpPath, metaPath);
        })
        .catch(() => {});
      return metaWriteChain;
    };

    const runChunk = async (chunk) => {
      let retries = 0;
      while (chunk.current <= chunk.end) {
        if (this._isTaskStopped(task, runId)) return;
        const before = chunk.current;
        const ac = new AbortController();
        task.abortControllers.add(ac);
        try {
          const headers = {
            Range: `bytes=${chunk.current}-${chunk.end}`,
            'Accept-Encoding': 'identity',
          };
          if (task.token) headers.Authorization = `Bearer ${task.token}`;
          const resp = await requestStream(url, {
            headers,
            timeout: 30000,
            signal: ac.signal,
          });
          if (resp.status !== 206) {
            resp.stream.destroy();
            const err = new Error(`服务器未返回 206 分片响应 (HTTP ${resp.status})`);
            err.noRetry = true;
            throw err;
          }

          const cr = String(resp.headers['content-range'] || '');
          const crMatch = cr.match(/^bytes\s+(\d+)-(\d+)\/(\d+)$/i);
          if (
            !crMatch ||
            Number(crMatch[1]) !== chunk.current ||
            Number(crMatch[3]) !== totalSize
          ) {
            resp.stream.destroy();
            const err = new Error(`分片 Content-Range 校验失败: ${cr || '缺失'}`);
            err.noRetry = true;
            throw err;
          }

          for await (const buf of resp.stream) {
            if (this._isTaskStopped(task, runId)) return;
            const remain = chunk.end - chunk.current + 1;
            if (remain <= 0) break;
            const slice = buf.length > remain ? buf.subarray(0, remain) : buf;
            const writeOffset = chunk.current;
            let written = 0;
            while (written < slice.length) {
              const res = await fh.write(
                slice,
                written,
                slice.length - written,
                writeOffset + written
              );
              written += res.bytesWritten;
            }
            chunk.current = writeOffset + slice.length;
            onDeltaBytes(slice.length);
            saveMeta(false);
          }

          if (!resp.stream.complete && chunk.current <= chunk.end) {
            throw new Error('分片响应流意外中断');
          }
          retries = 0;
        } catch (err) {
          if (this._isTaskStopped(task, runId)) return;
          if (
            err instanceof HttpRequestError &&
            [400, 401, 403, 404, 416].includes(err.status)
          ) {
            throw err;
          }
          if (err && err.noRetry) throw err;
          if (chunk.current > before) {
            retries = 0;
            await new Promise((r) => setTimeout(r, 300));
            continue;
          }
          retries += 1;
          if (retries > 8) throw err;
          await new Promise((r) => setTimeout(r, Math.min(5000, 500 * retries)));
        } finally {
          task.abortControllers.delete(ac);
        }
      }
    };

    try {
      const chunkQueue = [...pendingChunks];
      const chunkWorker = async () => {
        while (!this._isTaskStopped(task, runId)) {
          const chunk = chunkQueue.shift();
          if (!chunk) break;
          await runChunk(chunk);
        }
      };
      const results = await Promise.allSettled(
        Array.from({ length: concurrency }, () => chunkWorker())
      );
      const rejected = results.find((r) => r.status === 'rejected');
      if (rejected && !this._isTaskStopped(task, runId)) {
        throw rejected.reason;
      }
    } finally {
      if (!task.cancelRequested) {
        await saveMeta(true);
      }
      await fh.close();
    }

    if (this._isTaskStopped(task, runId)) {
      return true;
    }

    const allComplete = meta.chunks.every((c) => c.current === c.end + 1);
    const finalStat = await fs.promises.stat(mpartPath);
    if (!allComplete || finalStat.size !== totalSize) {
      throw new Error(`分片下载大小不完整 (${finalStat.size}/${totalSize})`);
    }

    if (f.sha256) {
      task.activeFiles.set(f.path, { path: f.path, threads: 0, verifying: true });
      this._emit(true);
      await this._verifySha256OrThrow(
        mpartPath,
        f.sha256,
        [mpartPath, metaPath, metaTmpPath],
        () => resetFileBytes(f.path, 0)
      );
    }

    await fs.promises.rename(mpartPath, finalPath);
    await fs.promises.rm(metaPath, { force: true });
    await fs.promises.rm(metaTmpPath, { force: true });
    return true;
  }

  async _downloadFileSingle(
    task,
    f,
    url,
    finalPath,
    partPath,
    expected,
    resetFileBytes,
    runId = task.runId
  ) {
    let offset = 0;
    if (fs.existsSync(partPath)) {
      offset = (await fs.promises.stat(partPath)).size;
      if (expected > 0 && offset > expected) {
        await fs.promises.rm(partPath, { force: true });
        offset = 0;
      } else if (expected > 0 && offset === expected) {
        if (f.sha256) {
          task.activeFiles.set(f.path, { path: f.path, threads: 0, verifying: true });
          this._emit(true);
          try {
            await this._verifySha256OrThrow(partPath, f.sha256, [partPath], () =>
              resetFileBytes(f.path, 0)
            );
          } catch {
            offset = 0;
          }
        }
        if (offset === expected) {
          await fs.promises.rename(partPath, finalPath);
          resetFileBytes(f.path, expected);
          return;
        }
      }
    }

    task.activeFiles.set(f.path, { path: f.path, threads: 1 });
    this._emit(true);

    let fileBytes = offset;
    let consecutiveErrors = 0;
    let restartedFromZero = false;
    let addedUnknownTotal = false;
    const MAX_CONSECUTIVE_ERRORS = 8;

    while (true) {
      if (this._isTaskStopped(task, runId)) return;

      const startOffset = fileBytes;
      const headers = { 'Accept-Encoding': 'identity' };
      if (task.token) headers.Authorization = `Bearer ${task.token}`;
      if (startOffset > 0) headers.Range = `bytes=${startOffset}-`;

      const ac = new AbortController();
      task.abortControllers.add(ac);
      let resp;
      try {
        resp = await requestStream(url, {
          headers,
          timeout: 30000,
          signal: ac.signal,
        });
      } catch (err) {
        task.abortControllers.delete(ac);
        if (this._isTaskStopped(task, runId)) return;
        if (err instanceof HttpRequestError) {
          if (err.status === 416) {
            if (expected > 0 && startOffset < expected) {
              throw new Error(
                `远端文件大小已变更 (HTTP 416，本地偏移 ${startOffset} < 预期 ${expected})，请重新解析模型`
              );
            }
            if ((expected === 0 || startOffset >= expected) && !restartedFromZero) {
              await fs.promises.rm(partPath, { force: true });
              restartedFromZero = true;
              fileBytes = 0;
              resetFileBytes(f.path, 0);
              continue;
            }
            throw err;
          }
          if ([400, 401, 403, 404].includes(err.status)) {
            throw err;
          }
        }
        consecutiveErrors += 1;
        if (consecutiveErrors > MAX_CONSECUTIVE_ERRORS) throw err;
        await new Promise((r) => setTimeout(r, Math.min(5000, 500 * consecutiveErrors)));
        continue;
      }

      const append = resp.status === 206 && startOffset > 0;
      if (append) {
        const cr = String(resp.headers['content-range'] || '');
        const crMatch = cr.match(/^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i);
        if (
          crMatch &&
          crMatch[3] !== '*' &&
          expected > 0 &&
          Number(crMatch[3]) !== expected
        ) {
          resp.stream.destroy();
          task.abortControllers.delete(ac);
          throw new Error(
            `远端文件大小已变更 (预期 ${expected}，服务器返回 ${crMatch[3]})，请重新解析模型`
          );
        }
        if (!crMatch || Number(crMatch[1]) !== startOffset) {
          resp.stream.destroy();
          task.abortControllers.delete(ac);
          if (!restartedFromZero) {
            await fs.promises.rm(partPath, { force: true });
            restartedFromZero = true;
            fileBytes = 0;
            resetFileBytes(f.path, 0);
            continue;
          }
          throw new Error(`断点续传 Content-Range 校验失败: ${cr || '缺失'}`);
        }
      } else {
        const clHdr = resp.headers['content-length'];
        if (
          expected > 0 &&
          clHdr !== undefined &&
          Number.isFinite(Number(clHdr)) &&
          Number(clHdr) !== expected
        ) {
          resp.stream.destroy();
          task.abortControllers.delete(ac);
          throw new Error(
            `远端文件大小已变更 (预期 ${expected}，服务器返回 ${clHdr})，请重新解析模型`
          );
        }
        if (startOffset > 0) {
          if (restartedFromZero) {
            resp.stream.destroy();
            task.abortControllers.delete(ac);
            throw new Error('服务器不支持断点续传且重复重置下载');
          }
          restartedFromZero = true;
        }
        fileBytes = 0;
        resetFileBytes(f.path, 0);
      }

      if (expected === 0 && !addedUnknownTotal && resp.headers['content-length']) {
        const cl = Number(resp.headers['content-length']);
        if (Number.isFinite(cl) && cl > 0) {
          task.total_bytes += fileBytes + cl;
          addedUnknownTotal = true;
        }
      }

      const beforeBytes = fileBytes;
      const fh = await fs.promises.open(partPath, append ? 'r+' : 'w+');
      let streamErr = null;
      try {
        for await (const buf of resp.stream) {
          if (this._isTaskStopped(task, runId)) return;
          const writeOffset = fileBytes;
          let written = 0;
          while (written < buf.length) {
            const res = await fh.write(
              buf,
              written,
              buf.length - written,
              writeOffset + written
            );
            written += res.bytesWritten;
          }
          fileBytes = writeOffset + buf.length;
          resetFileBytes(f.path, fileBytes);
        }
      } catch (err) {
        if (this._isTaskStopped(task, runId)) return;
        streamErr = err;
      } finally {
        await fh.close();
        task.abortControllers.delete(ac);
      }

      if (this._isTaskStopped(task, runId)) return;

      if (streamErr || !resp.stream.complete || (expected > 0 && fileBytes < expected)) {
        if (fileBytes > beforeBytes) {
          consecutiveErrors = 0;
          await new Promise((r) => setTimeout(r, 300));
          continue;
        }
        consecutiveErrors += 1;
        if (consecutiveErrors > MAX_CONSECUTIVE_ERRORS) {
          if (streamErr) throw streamErr;
          if (!resp.stream.complete) throw new Error('HTTP 响应流意外中断');
          throw new Error(`文件下载不完整 (${fileBytes}/${expected})`);
        }
        await new Promise((r) => setTimeout(r, Math.min(5000, 500 * consecutiveErrors)));
        continue;
      }
      break;
    }

    if (this._isTaskStopped(task, runId)) return;

    const st = await fs.promises.stat(partPath);
    if (expected > 0 && st.size !== expected) {
      throw new Error(`文件大小校验失败 (${st.size}/${expected})`);
    }

    if (f.sha256) {
      task.activeFiles.set(f.path, { path: f.path, threads: 0, verifying: true });
      this._emit(true);
      await this._verifySha256OrThrow(partPath, f.sha256, [partPath], () =>
        resetFileBytes(f.path, 0)
      );
    }

    await fs.promises.rename(partPath, finalPath);
  }

  async _runTask(task, runId = task.runId) {
    const targetRoot = task.target_dir;
    try {
      await fs.promises.mkdir(targetRoot, { recursive: true });
      if (task.blobs_dir) {
        await fs.promises.mkdir(task.blobs_dir, { recursive: true });
        await this._writeCacheRef(task);
      }
    } catch (err) {
      if (task.runId === runId) {
        task.status = 'error';
        task.error = `无法创建下载目录: ${err.message}`;
        this._emit(true);
      }
      return;
    }

    if (this._isTaskStopped(task, runId)) {
      if (task.runId === runId) {
        task.status = task.cancelRequested ? 'cancelled' : 'paused';
        this._emit(true);
      }
      return;
    }

    task.status = 'downloading';
    task.error = '';
    task.activeFiles.clear();

    const fileBytesMap = new Map();
    const pendingFiles = [];
    let completedFiles = 0;

    for (const f of task.files) {
      const expected = Number(f.size || 0);
      const { pointerPath, blobPath, downloadPath } = this._resolveFilePaths(task, f);
      const mpartPath = `${downloadPath}.mpart`;
      const metaPath = `${mpartPath}.json`;
      const partPath = `${downloadPath}.part`;

      if (fs.existsSync(pointerPath)) {
        const stat = await fs.promises.stat(pointerPath);
        if (expected === 0 || stat.size === expected) {
          let intact = true;
          if (f.sha256) {
            const actual = await computeFileSha256(pointerPath);
            if (actual !== f.sha256) {
              intact = false;
              await fs.promises.rm(pointerPath, { force: true });
              if (blobPath) await fs.promises.rm(blobPath, { force: true });
            }
          }
          if (intact) {
            fileBytesMap.set(f.path, stat.size);
            completedFiles += 1;
            continue;
          }
        }
      } else if (blobPath && fs.existsSync(blobPath)) {
        const stat = await fs.promises.stat(blobPath);
        if (expected === 0 || stat.size === expected) {
          let intact = true;
          if (f.sha256) {
            const actual = await computeFileSha256(blobPath);
            if (actual !== f.sha256) {
              intact = false;
              await fs.promises.rm(blobPath, { force: true });
            }
          }
          if (intact) {
            await this._linkBlobToPointer(blobPath, pointerPath);
            fileBytesMap.set(f.path, stat.size);
            completedFiles += 1;
            continue;
          }
        }
      }

      const partial = this._inspectPartialProgress(mpartPath, metaPath, partPath, expected);
      fileBytesMap.set(f.path, partial.bytes);
      pendingFiles.push(f);
    }

    let totalDownloaded = [...fileBytesMap.values()].reduce((a, b) => a + b, 0);
    task.completed_files = completedFiles;
    task.downloaded_bytes = totalDownloaded;
    this._emit(true);

    let windowStart = Date.now();
    let windowBytes = 0;
    const updateSpeed = () => {
      const now = Date.now();
      const elapsed = (now - windowStart) / 1000;
      if (elapsed >= 0.3) {
        task.speed_bps = windowBytes / elapsed;
        const remaining = Math.max(0, task.total_bytes - task.downloaded_bytes);
        task.eta_seconds =
          task.speed_bps > 0 && task.total_bytes > 0 ? remaining / task.speed_bps : null;
        if (elapsed >= 2.0) {
          windowStart = now;
          windowBytes = 0;
        }
      }
    };

    const addDeltaBytes = (filePath, delta) => {
      fileBytesMap.set(filePath, (fileBytesMap.get(filePath) || 0) + delta);
      totalDownloaded += delta;
      windowBytes += delta;
      task.downloaded_bytes = totalDownloaded;
      updateSpeed();
      this._emit();
    };

    const resetFileBytes = (filePath, newVal) => {
      const prev = fileBytesMap.get(filePath) || 0;
      const diff = newVal - prev;
      fileBytesMap.set(filePath, newVal);
      totalDownloaded += diff;
      if (diff > 0) windowBytes += diff;
      task.downloaded_bytes = totalDownloaded;
      updateSpeed();
      this._emit();
    };

    try {
      const queue = [...pendingFiles];
      const inFlightBlobs = new Map();
      let firstError = null;

      const worker = async () => {
        while (!firstError && !this._isTaskStopped(task, runId)) {
          const f = queue.shift();
          if (!f) break;

          const expected = Number(f.size || 0);
          const { pointerPath, blobPath, downloadPath } = this._resolveFilePaths(task, f);
          const partPath = `${downloadPath}.part`;

          try {
            const existing = blobPath ? inFlightBlobs.get(blobPath) : null;
            if (existing) {
              await existing.promise;
              if (this._isTaskStopped(task, runId)) break;
              if (fs.existsSync(blobPath)) {
                await this._linkBlobToPointer(blobPath, pointerPath);
              } else if (fs.existsSync(existing.pointerPath)) {
                await fs.promises.mkdir(path.dirname(pointerPath), { recursive: true });
                await fs.promises.rm(pointerPath, { force: true });
                await fs.promises.copyFile(existing.pointerPath, pointerPath);
              } else {
                throw new Error(`共享缓存文件缺失: ${f.path}`);
              }
              const doneSize = expected > 0 ? expected : (await fs.promises.stat(pointerPath)).size;
              resetFileBytes(f.path, doneSize);
              task.completed_files += 1;
              this._emit(true);
              continue;
            }

            if (blobPath && fs.existsSync(blobPath)) {
              const st = await fs.promises.stat(blobPath);
              if (expected === 0 || st.size === expected) {
                let intact = true;
                if (f.sha256) {
                  const actual = await computeFileSha256(blobPath);
                  if (actual !== f.sha256) {
                    intact = false;
                    await fs.promises.rm(blobPath, { force: true });
                  }
                }
                if (intact) {
                  await this._linkBlobToPointer(blobPath, pointerPath);
                  resetFileBytes(f.path, st.size);
                  task.completed_files += 1;
                  this._emit(true);
                  continue;
                }
              }
            }

            await fs.promises.mkdir(path.dirname(downloadPath), { recursive: true });
            const urlRevision =
              task.source !== 'modelscope' && task.commit_sha ? task.commit_sha : task.revision;
            const url = DownloadManager.buildFileUrl(
              task.source,
              task.endpoint,
              task.repo_id,
              urlRevision,
              f.path
            );

            const runDownload = async () => {
              const mpartPath = `${downloadPath}.mpart`;
              const metaPath = `${mpartPath}.json`;
              const partial = this._inspectPartialProgress(
                mpartPath,
                metaPath,
                partPath,
                expected
              );
              const wantMultipart =
                partial.mode === 'mpart' ||
                (partial.mode === 'none' &&
                  task.threads_per_file > 1 &&
                  expected >= this.multipartMinBytes);

              let handled = false;
              if (wantMultipart) {
                const probe = await this._probeRangeSupport(task, url, runId);
                if (this._isTaskStopped(task, runId)) return;
                if (
                  probe.supportsRange &&
                  expected > 0 &&
                  probe.totalSize > 0 &&
                  probe.totalSize !== expected
                ) {
                  throw new Error(
                    `远端文件大小已变更 (预期 ${expected}，服务器返回 ${probe.totalSize})，请重新解析模型`
                  );
                }
                if (partial.mode === 'mpart' && !probe.supportsRange && probe.error) {
                  throw probe.error;
                }
                if (probe.supportsRange && (expected === 0 || probe.totalSize === expected)) {
                  if (partial.mode === 'mpart') {
                    await fs.promises.rm(partPath, { force: true });
                  }
                  handled = await this._downloadFileMultipart(
                    task,
                    f,
                    url,
                    downloadPath,
                    expected,
                    (delta) => addDeltaBytes(f.path, delta),
                    resetFileBytes,
                    runId
                  );
                }
              }

              if (!handled && !this._isTaskStopped(task, runId)) {
                for (const p of [mpartPath, metaPath, `${metaPath}.tmp`]) {
                  await fs.promises.rm(p, { force: true });
                }
                await this._downloadFileSingle(
                  task,
                  f,
                  url,
                  downloadPath,
                  partPath,
                  expected,
                  resetFileBytes,
                  runId
                );
              }
            };

            const dlPromise = runDownload();
            if (blobPath) {
              inFlightBlobs.set(blobPath, { promise: dlPromise, pointerPath });
            }
            try {
              await dlPromise;
            } finally {
              if (blobPath) inFlightBlobs.delete(blobPath);
            }

            if (this._isTaskStopped(task, runId)) break;

            await this._ensureFileCached(task, f, pointerPath, blobPath);

            task.activeFiles.delete(f.path);
            task.completed_files += 1;
            this._emit(true);
          } catch (err) {
            task.activeFiles.delete(f.path);
            if (!this._isTaskStopped(task, runId) && !firstError) {
              firstError = err;
              for (const ac of task.abortControllers) ac.abort();
            }
            break;
          }
        }
      };

      const workerCount = Math.min(task.max_concurrent_files, queue.length);
      if (workerCount > 0) {
        await Promise.all(Array.from({ length: workerCount }, () => worker()));
      }

      if (firstError) throw firstError;

      if (task.runId !== runId) return;

      if (task.cancelRequested) {
        task.status = 'cancelled';
        task.speed_bps = 0;
        task.eta_seconds = null;
        this._emit(true);
        return;
      }
      if (task.pauseRequested) {
        task.status = 'paused';
        task.speed_bps = 0;
        task.eta_seconds = null;
        this._emit(true);
        return;
      }

      task.status = 'completed';
      task.current_file = '';
      task.activeFiles.clear();
      task.speed_bps = 0;
      task.eta_seconds = 0;
      if (task.total_bytes === 0) task.total_bytes = task.downloaded_bytes;
      this._emit(true);
    } catch (err) {
      if (task.runId !== runId) return;
      if (task.cancelRequested) {
        task.status = 'cancelled';
      } else if (task.pauseRequested) {
        task.status = 'paused';
      } else {
        task.status = 'error';
        task.error = err.message || String(err);
      }
      task.activeFiles.clear();
      task.speed_bps = 0;
      task.eta_seconds = null;
      this._emit(true);
    }
  }

  async _cleanupParts(task) {
    for (const f of task.files) {
      try {
        const { pointerPath, downloadPath } = this._resolveFilePaths(task, f);
        for (const basePath of new Set([downloadPath, pointerPath])) {
          for (const p of [
            `${basePath}.mpart`,
            `${basePath}.mpart.json`,
            `${basePath}.mpart.json.tmp`,
            `${basePath}.part`,
            `${basePath}.part.meta.json`,
          ]) {
            await fs.promises.rm(p, { force: true });
          }
        }
      } catch {
        // Ignore cleanup errors
      }
    }
  }

  pause(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`任务不存在: ${taskId}`);
    if (task.status === 'queued' || task.status === 'downloading') {
      task.pauseRequested = true;
      task.runId = (task.runId || 0) + 1;
      task.status = 'paused';
      task.speed_bps = 0;
      task.eta_seconds = null;
      for (const ac of task.abortControllers) ac.abort();
      this._emit(true);
    }
    return this._snapshot(task);
  }

  resume(taskId, options = {}) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`任务不存在: ${taskId}`);
    if (task.status !== 'paused' && task.status !== 'error') {
      return this._snapshot(task);
    }
    if (options && typeof options === 'object') {
      if (options.token !== undefined && task.source !== 'modelscope') {
        task.token = String(options.token || '');
      }
      if (options.maxConcurrentFiles !== undefined) {
        task.max_concurrent_files = clampInt(
          options.maxConcurrentFiles,
          1,
          8,
          task.max_concurrent_files
        );
      }
      if (options.threadsPerFile !== undefined) {
        task.threads_per_file = clampInt(
          options.threadsPerFile,
          1,
          16,
          task.threads_per_file
        );
      }
    }
    const prev = task.runningPromise || Promise.resolve();
    const resumeRunId = (task.runId || 0) + 1;
    task.runId = resumeRunId;
    task.pauseRequested = false;
    task.cancelRequested = false;
    task.status = 'queued';
    task.error = '';
    this._emit(true);
    task.runningPromise = prev
      .catch(() => {})
      .then(() => {
        if (this._isTaskStopped(task, resumeRunId)) return;
        return this._runTask(task, resumeRunId);
      });
    return this._snapshot(task);
  }

  cancel(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`任务不存在: ${taskId}`);
    task.cancelRequested = true;
    task.runId = (task.runId || 0) + 1;
    task.status = 'cancelled';
    task.speed_bps = 0;
    task.eta_seconds = null;
    for (const ac of task.abortControllers) ac.abort();
    const wait = task.runningPromise || Promise.resolve();
    wait
      .catch(() => {})
      .finally(() => this._cleanupParts(task));
    this._emit(true);
    return this._snapshot(task);
  }

  remove(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`任务不存在: ${taskId}`);
    if (task.status === 'downloading' || task.status === 'queued') {
      throw new Error('请先暂停或取消正在进行的下载任务');
    }
    this.tasks.delete(taskId);
    this._emit(true);
    return { removed: taskId };
  }

  shutdown() {
    for (const task of this.tasks.values()) {
      if (task.status === 'downloading' || task.status === 'queued') {
        task.pauseRequested = true;
        task.runId = (task.runId || 0) + 1;
        task.status = 'paused';
        task.speed_bps = 0;
        task.eta_seconds = null;
        for (const ac of task.abortControllers) ac.abort();
      }
    }
    this._saveTasks(true);
  }
}

function execFileText(cmd, args, timeout = 2500) {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, { timeout, windowsHide: true }, (err, stdout) => {
      if (err) reject(err);
      else resolve(String(stdout || ''));
    });
  });
}

async function detectHardware() {
  const platform = process.platform;
  const arch = process.arch;
  const ramGb = Math.max(1, Math.round(os.totalmem() / 1024 ** 3));
  const cpuModel = (os.cpus()[0] && os.cpus()[0].model ? os.cpus()[0].model : '').trim();

  if (platform === 'darwin' && arch === 'arm64') {
    const gpuName = cpuModel || 'Apple Silicon';
    const genMatch = gpuName.match(/\bM(\d+)\b/i);
    const appleSiliconGen = genMatch ? Number.parseInt(genMatch[1], 10) : null;
    return {
      platform,
      arch,
      ram_gb: ramGb,
      cpu_model: cpuModel,
      is_apple_silicon: true,
      apple_silicon_gen: appleSiliconGen,
      gpu_vendor: 'apple',
      gpu_name: gpuName,
      gpu_count: 1,
      vram_gb: ramGb,
      total_vram_gb: ramGb,
      unified_memory: true,
      is_blackwell: false,
      compute_cap: null,
      summary: `${gpuName} · ${ramGb} GB 统一内存`,
    };
  }

  try {
    const out = await execFileText(
      'nvidia-smi',
      ['--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader,nounits'],
      2500
    );
    const gpus = out
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const parts = line.split(',').map((s) => s.trim());
        const name = parts[0] || 'NVIDIA GPU';
        const mib = Number(parts[1] || 0);
        const cc = Number.parseFloat(parts[2] || '0');
        return {
          name,
          vram_gb: Number.isFinite(mib) && mib > 0 ? Math.round(mib / 1024) : 0,
          compute_cap: Number.isFinite(cc) && cc > 0 ? cc : null,
        };
      })
      .filter((g) => g.vram_gb > 0 || g.name);

    if (gpus.length) {
      const maxVram = Math.max(...gpus.map((g) => g.vram_gb));
      const totalVram = gpus.reduce((acc, g) => acc + g.vram_gb, 0);
      const maxCc = gpus.reduce(
        (acc, g) => (g.compute_cap != null && g.compute_cap > acc ? g.compute_cap : acc),
        0
      );
      const isBlackwell = gpus.some(
        (g) =>
          (g.compute_cap != null && g.compute_cap >= 12.0) ||
          /RTX\s*50\d{2}|B100|B200|GB200|Blackwell/i.test(g.name)
      );
      const gpuName = gpus.length > 1 ? `${gpus[0].name} ×${gpus.length}` : gpus[0].name;
      return {
        platform,
        arch,
        ram_gb: ramGb,
        cpu_model: cpuModel,
        is_apple_silicon: false,
        apple_silicon_gen: null,
        gpu_vendor: 'nvidia',
        gpu_name: gpuName,
        gpu_count: gpus.length,
        vram_gb: maxVram || null,
        total_vram_gb: totalVram || null,
        unified_memory: false,
        is_blackwell: isBlackwell,
        compute_cap: maxCc || null,
        summary: maxVram
          ? `${gpuName} (${maxVram} GB VRAM) · ${ramGb} GB 内存`
          : `${gpuName} · ${ramGb} GB 内存`,
      };
    }
  } catch {
    // nvidia-smi unavailable
  }

  if (platform === 'win32') {
    try {
      const psOut = await execFileText(
        'powershell',
        [
          '-NoProfile',
          '-Command',
          'Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress',
        ],
        3000
      );
      const parsed = JSON.parse(psOut.trim() || 'null');
      const list = Array.isArray(parsed) ? parsed : parsed ? [parsed] : [];
      const sorted = list
        .filter((x) => x && x.Name)
        .sort((a, b) => Number(b.AdapterRAM || 0) - Number(a.AdapterRAM || 0));
      if (sorted.length) {
        const gpuName = String(sorted[0].Name).trim();
        const vendor = /radeon|amd/i.test(gpuName)
          ? 'amd'
          : /intel/i.test(gpuName)
            ? 'intel'
            : 'other';
        return {
          platform,
          arch,
          ram_gb: ramGb,
          cpu_model: cpuModel,
          is_apple_silicon: false,
          apple_silicon_gen: null,
          gpu_vendor: vendor,
          gpu_name: gpuName,
          gpu_count: sorted.length,
          vram_gb: null,
          total_vram_gb: null,
          unified_memory: false,
          is_blackwell: false,
          compute_cap: null,
          summary: `${gpuName} · ${ramGb} GB 内存`,
        };
      }
    } catch {
      // WMI fallback failed
    }
  }

  return {
    platform,
    arch,
    ram_gb: ramGb,
    cpu_model: cpuModel,
    is_apple_silicon: false,
    apple_silicon_gen: null,
    gpu_vendor: 'unknown',
    gpu_name: '',
    gpu_count: 0,
    vram_gb: null,
    total_vram_gb: null,
    unified_memory: false,
    is_blackwell: false,
    compute_cap: null,
    summary: `${cpuModel || arch} · ${ramGb} GB 内存`,
  };
}

const SPLASH_FAMILIES = [
  {
    name: 'Qwen4-35B-A3B',
    re: /qwen4[-_.]?35b[-_.]?a3b/i,
    draftRepo: 'incoai/Qwen4-35B-A3B-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16'],
    mlxReplacement: 'mlx-community/Qwen4-35B-A3B-4bit',
  },
  {
    name: 'Qwen3.8-27B',
    re: /qwen3\.?8[-_.]?27b/i,
    draftRepo: 'incoai/Qwen3.8-27B-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16'],
    mlxReplacement: 'mlx-community/Qwen3.8-27B-4bit',
  },
  {
    name: 'Qwen3.6-35B-A3B',
    re: /qwen3\.?6[-_.]?35b[-_.]?a3b/i,
    draftRepo: 'incoai/Qwen3.6-35B-A3B-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16'],
    mlxReplacement: 'mlx-community/Qwen3.6-35B-A3B-4bit',
  },
  {
    name: 'Qwen3.5-122B-A10B',
    re: /(?:qwen3\.?5[-_.]?122b|ornith[-_.]?1\.?5[-_.]?122b)/i,
    draftRepo: 'incoai/Ornith-1.5-122B-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16'],
    mlxReplacement: 'ornith-ai/Ornith-1.5-122B-MLX-4bit',
  },
  {
    name: 'Qwen3.8-Flash-Next',
    re: /qwen3\.?8[-_.]?flash[-_.]?next/i,
    draftRepo: 'incoai/Qwen3.8-Flash-Next-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16'],
    mlxReplacement: 'mlx-community/Qwen3.8-Flash-Next-4bit',
  },
  {
    name: 'Flint',
    re: /(?:^|[/_-])flint(?:[/_.-]|$)/i,
    draftRepo: 'incoai/Flint-DFlash2',
    vision: false,
    projectors: [],
    mlxReplacement: 'mlx-community/flint-mixed-3-4bit',
  },
  {
    name: 'Inkling-2-Mini',
    re: /inkling[-_.]?2[-_.]?mini/i,
    draftRepo: 'incoai/Inkling-2-Mini-DFlash2',
    vision: true,
    projectors: ['BF16', 'F32', 'F16', 'Q8_0'],
    mlxReplacement: 'mlx-community/Inkling-2-Mini-4bit',
  },
];

function matchSplashFamily(repoId) {
  const id = String(repoId || '');
  return SPLASH_FAMILIES.find((fam) => fam.re.test(id)) || null;
}

function analyzeSplashAdaptation(repoId, files, hardware) {
  const repo = String(repoId || '');
  if (/(?:^|[-_/])dflash2?(?:[-_.]|$)/i.test(repo)) return null;

  const hasLegacySplashPkg =
    files.some((f) => f.path.toLowerCase() === 'manifest.json') &&
    files.some((f) => f.path.toLowerCase().startsWith('target/') && f.path.toLowerCase().endsWith('.bin')) &&
    files.some((f) => f.path.toLowerCase().startsWith('draft/') && f.path.toLowerCase().endsWith('.bin'));

  const hasSplashPrep =
    files.some((f) => f.path.toLowerCase() === 'splash-prep.json') ||
    /-splash(?:-\d+bit)?$/i.test(repo);

  const family = matchSplashFamily(repo);
  const isGgufCompanion = (p) => {
    const lower = p.toLowerCase();
    const base = path.posix.basename(lower);
    return (
      lower.startsWith('engram/') ||
      base.includes('mmproj') ||
      /(?:^|[._-])imatrix(?:[._-]|$)/.test(base) ||
      base.endsWith('.imatrix.gguf') ||
      /(?:^|[-_./])(mtp|dflash)(?:[-_.]|$)/.test(lower)
    );
  };
  const targetGgufs = files.filter(
    (f) => f.path.toLowerCase().endsWith('.gguf') && !isGgufCompanion(f.path)
  );
  const hasSafetensors = files.some((f) => f.path.toLowerCase().endsWith('.safetensors'));
  const isSplashGguf = Boolean((family || hasSplashPrep) && targetGgufs.length > 0);
  const isSplashMlx = Boolean(
    !isSplashGguf &&
      !hasLegacySplashPkg &&
      ((hasSafetensors && (family && /mlx|[2-8]bit|nvfp4|mxfp4|splash/i.test(repo))) ||
        (hasSafetensors && hasSplashPrep))
  );

  if (!hasLegacySplashPkg && !isSplashGguf && !isSplashMlx) return null;

  const ramGb = Number(hardware.ram_gb || 16);
  const genMatch = hardware.gpu_name ? hardware.gpu_name.match(/\bM(\d+)\b/i) : null;
  const chipGen = Number.isFinite(hardware.apple_silicon_gen)
    ? hardware.apple_silicon_gen
    : genMatch
      ? Number.parseInt(genMatch[1], 10)
      : null;

  let compatible = Boolean(hardware.is_apple_silicon && (!chipGen || chipGen >= 3));
  let warning = null;
  if (!hardware.is_apple_silicon) {
    warning =
      'Splash 仅支持 Apple Silicon (M3 及以上) Mac。若为其他 Mac 设备代下载可继续；本机运行建议使用对应平台引擎。';
  } else if (chipGen && chipGen < 3) {
    warning = `检测到 ${hardware.gpu_name}，Splash 需要 Apple M3 及以上芯片与 macOS 26.4+；本机可能无法直接运行。`;
  }

  // 1) Legacy Splash pre-packed repo (incoai/*-Splash)
  if (hasLegacySplashPkg) {
    const visionFiles = files.filter((f) => f.path.toLowerCase().startsWith('vision/'));
    const requiredFiles = files
      .filter((f) => !f.path.toLowerCase().startsWith('vision/'))
      .map((f) => f.path);
    const mlxTarget = family ? family.mlxReplacement : null;
    const legacyWarn = mlxTarget
      ? `新版 Splash 已弃用 manifest.json 预打包格式，官方推荐直接运行上游 MLX 仓库 (${mlxTarget})。`
      : '新版 Splash 已弃用 manifest.json 预打包格式，建议改用 Splash 支持的上游 MLX 或 GGUF 仓库。';
    warning = warning ? `${legacyWarn} ${warning}` : legacyWarn;

    const groups = [];
    if (visionFiles.length) {
      groups.push({
        id: 'extras',
        title: '可选扩展组件',
        mode: 'multi',
        recommendedIds: ['vision'],
        options: [
          {
            id: 'vision',
            label: 'Vision 多模态视觉编码器',
            desc: '推荐 · 仅图文理解时需要',
            size: visionFiles.reduce((acc, f) => acc + Number(f.size || 0), 0),
            files: visionFiles.map((f) => f.path),
          },
        ],
      });
    }

    return {
      family: 'splash',
      compatible,
      warning,
      reason: '检测到旧版 Splash 预打包仓库（内含 target / draft 权重与分词器）。',
      groups,
      required_files: requiredFiles,
      recommended_files: files.map((f) => f.path),
      companion_repo: mlxTarget
        ? {
            repo_id: mlxTarget,
            kind: 'replacement',
            label: '推荐改用上游 MLX 仓库（新版 Splash 原生支持）',
            desc: '新版 Splash 已弃用预打包格式，点击可直接切换到官方推荐的 MLX 仓库。',
          }
        : null,
      cli_mode: null,
    };
  }

  const draftCompanion =
    family && family.draftRepo
      ? {
          repo_id: family.draftRepo,
          kind: 'draft',
          label: 'DFlash2 投机解码草稿模型（Splash 运行必需）',
          desc: 'Splash 启动时会自动从 HF 缓存加载该草稿模型，建议一并下载以便离线直跑。',
        }
      : null;

  // 2) Splash GGUF target repo
  if (isSplashGguf) {
    const quantMap = new Map();
    for (const f of targetGgufs) {
      let quantId;
      if (f.path.includes('/')) {
        quantId = f.path.split('/', 1)[0];
      } else {
        const stem = path.posix
          .basename(f.path, path.posix.extname(f.path))
          .replace(GGUF_SHARD_RE, '');
        const qm = stem.match(
          /(?:^|[._-])((?:(?:UD|RCO)[-_])?(?:(?:IQ|Q)\d(?:_[A-Z0-9_]+)?|(?:BF|F)16|F32|NVFP4|MXFP4|PQ2_0))(?:$|[._-])/i
        );
        quantId = qm ? qm[1] : stem;
      }
      if (!quantMap.has(quantId)) quantMap.set(quantId, []);
      quantMap.get(quantId).push(f);
    }

    const quantOptions = [...quantMap.entries()]
      .map(([id, items]) => ({
        id,
        label: id,
        desc: items.length > 1 ? `${items.length} 个分片 GGUF` : 'GGUF 权重文件',
        size: items.reduce((acc, f) => acc + Number(f.size || 0), 0),
        files: items.map((f) => f.path),
      }))
      .sort((a, b) => a.size - b.size);

    const isFloatHeavy = (id) => /^(?:BF|F)16$|^F32$/i.test(id);
    let chosenQuant = quantOptions[0] || null;
    if (quantOptions.length) {
      if (hardware.is_apple_silicon) {
        const maxWeightGb = ramGb >= 48 ? ramGb * 0.75 : ramGb * 0.72;
        const candidates = quantOptions.filter(
          (o) => !isFloatHeavy(o.id) && o.size / 1e9 <= maxWeightGb
        );
        if (candidates.length) {
          chosenQuant = candidates[candidates.length - 1];
        } else {
          chosenQuant = quantOptions[0];
          const minGb = (chosenQuant.size / 1e9).toFixed(1);
          const memWarn = `当前设备统一内存 ${ramGb} GB，最小量化版本约 ${minGb} GB，运行可能内存吃紧或需配合 --max-memory。`;
          warning = warning ? `${warning} ${memWarn}` : memWarn;
        }
      } else {
        const preferred = ['UD-Q4_K_M', 'Q4_K_M', 'UD-Q4_K_S', 'Q4_K_S', 'UD-IQ4_NL', 'Q4_0'];
        const hit = preferred
          .map((pid) => quantOptions.find((o) => o.id.toUpperCase() === pid))
          .find(Boolean);
        chosenQuant = hit || quantOptions[Math.floor(quantOptions.length / 2)];
      }
    }

    const requiredSupportFiles = files
      .filter((f) => {
        if (f.path.includes('/')) return false;
        const lower = f.path.toLowerCase();
        return (
          META_FILENAMES.has(lower) ||
          lower === 'manifest.tsv' ||
          lower === 'splash-prep.json' ||
          lower === 'chat_template.jinja' ||
          lower === 'preprocessor_config.json' ||
          lower === 'processor_config.json' ||
          lower === 'video_preprocessor_config.json' ||
          lower.startsWith('tokenizer')
        );
      })
      .map((f) => f.path);

    let chosenMmproj = null;
    const mmprojFiles = files.filter((f) =>
      f.path.toLowerCase().endsWith('.gguf') && /mmproj/i.test(path.posix.basename(f.path))
    );
    if ((!family || family.vision) && mmprojFiles.length) {
      const order = family && family.projectors.length ? family.projectors : ['BF16', 'F32', 'F16', 'Q8_0'];
      for (const ptype of order) {
        const hit = mmprojFiles.find((f) =>
          new RegExp(`(?:^|[-_.])${ptype}(?:[-_.]|$)`, 'i').test(path.posix.basename(f.path, '.gguf'))
        );
        if (hit) {
          chosenMmproj = { file: hit, ptype };
          break;
        }
      }
      if (!chosenMmproj) {
        const hit = mmprojFiles[0];
        const m = path.posix.basename(hit.path, '.gguf').match(/(BF16|F32|F16|Q8_0)/i);
        chosenMmproj = { file: hit, ptype: m ? m[1].toUpperCase() : '视觉投影' };
      }
    }

    const groups = [];
    if (quantOptions.length) {
      groups.push({
        id: 'main',
        title: `Splash 目标量化版本（${family ? family.name : 'GGUF'} · 必选其一）`,
        mode: 'single',
        recommendedId: chosenQuant ? chosenQuant.id : quantOptions[0].id,
        options: quantOptions,
      });
    }
    if (chosenMmproj) {
      groups.push({
        id: 'extras',
        title: '可选扩展组件',
        mode: 'multi',
        recommendedIds: ['vision'],
        options: [
          {
            id: 'vision',
            label: `Vision 视觉投影 (${chosenMmproj.ptype})`,
            desc: '推荐 · 取消勾选对应 --language-only 纯文本模式',
            size: Number(chosenMmproj.file.size || 0),
            files: [chosenMmproj.file.path],
          },
        ],
      });
    }

    const recommendedFiles = [...requiredSupportFiles];
    if (chosenQuant) recommendedFiles.push(...chosenQuant.files);
    if (chosenMmproj) recommendedFiles.push(chosenMmproj.file.path);

    const reason = hardware.is_apple_silicon
      ? `检测到 ${hardware.summary}，已按 Splash 内存策略推荐 ${chosenQuant ? chosenQuant.label : '默认版本'}${
          chosenMmproj ? ` + ${chosenMmproj.ptype} 视觉投影` : ''
        }（自动排除 MTP/Engram/imatrix 冗余文件）。`
      : `已为 Mac Splash 预选常见量化 ${chosenQuant ? chosenQuant.label : '默认版本'}${
          chosenMmproj ? ` + ${chosenMmproj.ptype} 视觉投影` : ''
        }，可按需切换。`;

    return {
      family: 'splash',
      compatible,
      warning,
      reason,
      groups,
      required_files: requiredSupportFiles,
      recommended_files: [...new Set(recommendedFiles)],
      companion_repo: draftCompanion,
      cli_mode: 'gguf',
    };
  }

  // 3) Splash MLX / splash-prep.json repo
  const weightBytes = files
    .filter((f) => /\.(safetensors|bin)$/i.test(f.path))
    .reduce((acc, f) => acc + Number(f.size || 0), 0);
  if (hardware.is_apple_silicon && weightBytes / 1e9 > ramGb * 0.78) {
    const memWarn = `当前模型权重约 ${(weightBytes / 1e9).toFixed(1)} GB，接近或超出本机 ${ramGb} GB 统一内存安全上限，Splash 运行可能内存吃紧。`;
    warning = warning ? `${warning} ${memWarn}` : memWarn;
  }
  const allPaths = files.map((f) => f.path);
  return {
    family: 'splash',
    compatible,
    warning,
    reason: `检测到 Splash 兼容的 ${family ? family.name : 'MLX'} 仓库，已选中完整模型与分词器文件。`,
    groups: [],
    required_files: allPaths,
    recommended_files: allPaths,
    companion_repo: draftCompanion,
    cli_mode: 'mlx',
  };
}

function analyzeModelAdaptation(repoId, files, hardware) {
  if (!Array.isArray(files) || !files.length || !hardware) return null;
  const hasStrata = files.some((f) => f.path.toLowerCase().endsWith('.strata'));
  const hasBasalt = files.some((f) => f.path.toLowerCase().endsWith('.basalt'));
  if (!hasStrata && !hasBasalt) {
    return analyzeSplashAdaptation(repoId, files, hardware);
  }

  const ramGb = Number(hardware.ram_gb || 16);

  if (hasStrata) {
    const isMtp = (p) => /(?:^|[-_.\/])(mtp|draft(?:er)?|dflash|dspark)(?:[-_.]|$)/i.test(p);
    const isVision = (p) => /(?:^|[-_.\/])(vision|mmproj)(?:[-_.]|$)/i.test(p);
    const isPle = (p) => /(?:^|[-_.\/])ple(?:[-_.]|$)/i.test(p);

    const mtpFiles = files.filter((f) => isMtp(f.path));
    const visionFiles = files.filter((f) => isVision(f.path));
    const pleRaw = files.filter(
      (f) => isPle(f.path) && !f.path.toLowerCase().endsWith('.strata')
    );
    const mainRaw = files.filter(
      (f) =>
        f.path.toLowerCase().endsWith('.strata') &&
        !isMtp(f.path) &&
        !isVision(f.path)
    );

    const mainOptions = mainRaw
      .map((f) => {
        const lower = f.path.toLowerCase();
        const stem = path.posix.basename(f.path, '.strata');
        if (lower.includes('compact')) {
          return {
            id: 'compact',
            label: 'Compact 精简版',
            desc: '适合 6–12 GB 显存或 16 GB+ Mac',
            size: Number(f.size || 0),
            files: [f.path],
          };
        }
        if (lower.includes('balanced')) {
          return {
            id: 'balanced',
            label: 'Balanced 均衡版',
            desc: '适合 24 GB 显存或 32 GB Mac',
            size: Number(f.size || 0),
            files: [f.path],
          };
        }
        if (lower.includes('ultra')) {
          return {
            id: 'ultra',
            label: 'Ultra 高精度版',
            desc: '适合 32 GB+ 显存或 48 GB+ Mac',
            size: Number(f.size || 0),
            files: [f.path],
          };
        }
        return {
          id: stem.toLowerCase(),
          label: stem,
          desc: 'Strata 主模型包',
          size: Number(f.size || 0),
          files: [f.path],
        };
      })
      .sort((a, b) => a.size - b.size);

    const pleOptions = pleRaw
      .map((f) => {
        const lower = f.path.toLowerCase();
        const stem = path.posix.basename(f.path, path.posix.extname(f.path));
        if (lower.includes('q8')) {
          return {
            id: 'q8',
            label: 'PLE Q8_0 高精度',
            desc: '建议 48–64 GB+ 系统内存',
            size: Number(f.size || 0),
            files: [f.path],
          };
        }
        if (lower.includes('q4')) {
          return {
            id: 'q4',
            label: 'PLE Q4 紧凑版',
            desc: '适合 16–32 GB 系统内存',
            size: Number(f.size || 0),
            files: [f.path],
          };
        }
        return {
          id: stem.toLowerCase(),
          label: stem,
          desc: 'PLE 查表文件',
          size: Number(f.size || 0),
          files: [f.path],
        };
      })
      .sort((a, b) => a.size - b.size);

    const requiredSupportFiles = files
      .filter((f) => {
        const lower = f.path.toLowerCase();
        const base = path.posix.basename(lower);
        return (
          lower.startsWith('tokenizer/') ||
          [
            'tokenizer.json',
            'tokenizer_config.json',
            'chat_template.jinja',
            'generation_config.json',
            'config.json',
            'tiktoken.model',
            'tokenizer.model',
            'sha256sums.txt',
          ].includes(base)
        );
      })
      .map((f) => f.path);

    const pickByIds = (opts, preferredIds) => {
      for (const pid of preferredIds) {
        const hit = opts.find((o) => o.id === pid);
        if (hit) return hit;
      }
      return opts[0] || null;
    };

    let chosenMain = mainOptions[0] || null;
    let chosenPle = pleOptions[0] || null;
    let warning = null;
    let reason = '';

    if (mainOptions.length) {
      if (hardware.is_apple_silicon) {
        const preferredTier =
          ramGb >= 48 ? ['ultra', 'balanced', 'compact'] : ramGb >= 32 ? ['balanced', 'compact'] : ['compact'];
        chosenMain = pickByIds(mainOptions, preferredTier);
        if (chosenMain && chosenMain.size / 1e9 > ramGb * 0.72) {
          const fit = [...mainOptions].reverse().find((o) => o.size / 1e9 <= ramGb * 0.65);
          if (fit) chosenMain = fit;
        }
        if (pleOptions.length) {
          const q8Opt = pleOptions.find((o) => o.id === 'q8');
          const packGb = chosenMain ? chosenMain.size / 1e9 : 0;
          const q8Gb = q8Opt ? q8Opt.size / 1e9 : 0;
          if (q8Opt && ramGb >= 64 && packGb + q8Gb <= ramGb * 0.85) {
            chosenPle = q8Opt;
          } else {
            chosenPle = pickByIds(pleOptions, ['q4']);
          }
        }
        if (ramGb < 16) {
          warning = `当前设备统一内存为 ${ramGb} GB，低于 Strata 最低推荐内存（16 GB），运行可能内存不足。`;
        }
        reason = `检测到 ${hardware.summary}，已自动匹配 ${chosenMain.label}${
          chosenPle ? ` + ${chosenPle.label}` : ''
        } 及必需的分词器配置。`;
      } else if (hardware.vram_gb && hardware.vram_gb > 0) {
        const vramGb = Number(hardware.vram_gb);
        const preferredTier =
          vramGb >= 32 ? ['ultra', 'balanced', 'compact'] : vramGb >= 20 ? ['balanced', 'compact'] : ['compact'];
        chosenMain = pickByIds(mainOptions, preferredTier);
        if (chosenMain && chosenMain.size / 1e9 > vramGb * 0.96) {
          const fit = [...mainOptions].reverse().find((o) => o.size / 1e9 <= vramGb * 0.92);
          if (fit) chosenMain = fit;
        }
        if (pleOptions.length) {
          chosenPle = ramGb >= 48 ? pickByIds(pleOptions, ['q8', 'q4']) : pickByIds(pleOptions, ['q4']);
        }
        reason = `检测到 ${hardware.summary}，按 ${vramGb} GB 显存匹配 ${chosenMain.label}${
          chosenPle ? `，按 ${ramGb} GB 系统内存匹配 ${chosenPle.label}` : ''
        }。`;
      } else {
        chosenMain = pickByIds(mainOptions, ['compact', 'balanced', 'ultra']);
        chosenPle = pickByIds(pleOptions, ['q4']);
        warning = '未检测到独立显卡显存信息，已按安全规格默认选择精简版；如设备有大显存 GPU，可手动切换更高档位。';
        reason = `检测到 ${hardware.summary}，默认选择轻量组合，可按需手动调整。`;
      }
    }

    const groups = [];
    if (mainOptions.length) {
      groups.push({
        id: 'main',
        title: '主模型档位（必选其一）',
        mode: 'single',
        recommendedId: chosenMain ? chosenMain.id : mainOptions[0].id,
        options: mainOptions,
      });
    }
    if (pleOptions.length) {
      groups.push({
        id: 'ple',
        title: 'PLE 查表文件（必需 · 驻留内存）',
        mode: 'single',
        recommendedId: chosenPle ? chosenPle.id : pleOptions[0].id,
        options: pleOptions,
      });
    }

    const extraOptions = [];
    if (mtpFiles.length) {
      extraOptions.push({
        id: 'mtp',
        label: 'MTP 投机解码加速包',
        desc: '推荐 · 提升单路生成速度',
        size: mtpFiles.reduce((acc, f) => acc + Number(f.size || 0), 0),
        files: mtpFiles.map((f) => f.path),
      });
    }
    if (visionFiles.length) {
      extraOptions.push({
        id: 'vision',
        label: 'Vision 多模态视觉组件',
        desc: '可选 · 仅图片/视频理解时需要',
        size: visionFiles.reduce((acc, f) => acc + Number(f.size || 0), 0),
        files: visionFiles.map((f) => f.path),
      });
    }
    if (extraOptions.length) {
      groups.push({
        id: 'extras',
        title: '可选扩展组件',
        mode: 'multi',
        recommendedIds: mtpFiles.length ? ['mtp'] : [],
        options: extraOptions,
      });
    }

    const recommendedFiles = [...requiredSupportFiles];
    if (chosenMain) recommendedFiles.push(...chosenMain.files);
    if (chosenPle) recommendedFiles.push(...chosenPle.files);
    if (mtpFiles.length) recommendedFiles.push(...mtpFiles.map((f) => f.path));

    return {
      family: 'strata',
      compatible: true,
      warning,
      reason,
      groups,
      required_files: requiredSupportFiles,
      recommended_files: [...new Set(recommendedFiles)],
    };
  }

  // Basalt (.basalt)
  const basaltOptions = files
    .filter((f) => f.path.toLowerCase().endsWith('.basalt'))
    .map((f) => {
      const lower = f.path.toLowerCase();
      const stem = path.posix.basename(f.path, '.basalt');
      if (/ple[-_.]?q8|q8_0|fp8|f16/i.test(lower)) {
        return {
          id: 'q8',
          label: 'NVFP4 + PLE Q8_0 高精度',
          desc: '单文件自包含 · 建议 24 GB+ 显存且 64 GB+ 内存',
          size: Number(f.size || 0),
          files: [f.path],
        };
      }
      return {
        id: 'iq4',
        label: stem.includes('NVFP4') ? 'NVFP4 (IQ4_NL PLE) 紧凑版' : stem,
        desc: '单文件自包含 · 适合 16–32 GB Blackwell 显卡',
        size: Number(f.size || 0),
        files: [f.path],
      };
    })
    .sort((a, b) => a.size - b.size);

  const requiredSupportFiles = files
    .filter((f) => path.posix.basename(f.path.toLowerCase()) === 'sha256sums.txt')
    .map((f) => f.path);

  let compatible = Boolean(hardware.is_blackwell);
  let warning = null;
  if (!compatible) {
    if (hardware.is_apple_silicon) {
      warning =
        '当前设备为 Apple Silicon（非 NVIDIA Blackwell），Basalt 仅支持 NVIDIA Blackwell (sm_120) 显卡。本机运行建议改用 Strata 或 MLX 版本；若为其他 Blackwell 设备代下载可继续。';
    } else if (hardware.gpu_vendor === 'nvidia') {
      warning = `检测到 ${hardware.gpu_name}（非 Blackwell sm_120 架构），Basalt 需要 NVIDIA Blackwell 显卡。本机运行建议改用 Strata 或 GGUF 版本；若为代下载可继续。`;
    } else {
      warning =
        '未检测到 NVIDIA Blackwell (sm_120) 显卡，Basalt 需要 Blackwell GPU 运行；若为其他设备代下载可继续。';
    }
  }

  const q8Option = basaltOptions.find((o) => o.id === 'q8');
  const chosenBasalt =
    q8Option && ramGb >= 64 && (!hardware.vram_gb || hardware.vram_gb >= 24)
      ? q8Option
      : basaltOptions[0] || null;

  const reason = compatible
    ? `检测到 Blackwell 架构显卡 (${hardware.summary})，已推荐 ${chosenBasalt ? chosenBasalt.label : '默认版本'}。`
    : `已默认选中体积更小的 ${chosenBasalt ? chosenBasalt.label : '紧凑版本'}（可手动切换版本）。`;

  const groups = basaltOptions.length
    ? [
        {
          id: 'main',
          title: 'Basalt 打包版本（单文件自包含 · 必选其一）',
          mode: 'single',
          recommendedId: chosenBasalt ? chosenBasalt.id : basaltOptions[0].id,
          options: basaltOptions,
        },
      ]
    : [];

  const recommendedFiles = [
    ...requiredSupportFiles,
    ...(chosenBasalt ? chosenBasalt.files : []),
  ];

  return {
    family: 'basalt',
    compatible,
    warning,
    reason,
    groups,
    required_files: requiredSupportFiles,
    recommended_files: [...new Set(recommendedFiles)],
  };
}

const GITHUB_REPO = 'heventure/hf-model-downloader';

function compareSemver(a, b) {
  const parse = (v) => {
    const core = String(v || '').trim().replace(/^v/i, '').split(/[-+]/)[0];
    const parts = core.split('.').map((n) => Number.parseInt(n, 10) || 0);
    return [parts[0] || 0, parts[1] || 0, parts[2] || 0];
  };
  const pa = parse(a);
  const pb = parse(b);
  for (let i = 0; i < 3; i++) {
    if (pa[i] > pb[i]) return 1;
    if (pa[i] < pb[i]) return -1;
  }
  return 0;
}

function parseSha256Sums(text) {
  const map = new Map();
  for (const line of String(text || '').split(/\r?\n/)) {
    const m = line.trim().match(/^([a-f0-9]{64})\s+\*?(.+)$/i);
    if (m) {
      map.set(path.posix.basename(m[2].trim()), m[1].toLowerCase());
    }
  }
  return map;
}

function isAllowedUpdateUrl(urlStr) {
  if (typeof urlStr !== 'string') return false;
  return (
    urlStr.startsWith('https://') ||
    urlStr.startsWith('http://127.0.0.1') ||
    urlStr.startsWith('http://localhost')
  );
}

function selectReleaseAsset(assets, platform = process.platform, arch = process.arch) {
  if (!Array.isArray(assets)) return null;
  const valid = assets.filter(
    (a) => a && typeof a.name === 'string' && isAllowedUpdateUrl(a.browser_download_url)
  );
  const targetArch = arch === 'arm64' ? 'arm64' : 'x64';
  if (platform === 'darwin') {
    return (
      valid.find((a) => {
        const lower = a.name.toLowerCase();
        return lower.endsWith('.dmg') && lower.includes(targetArch);
      }) || null
    );
  }
  if (platform === 'win32') {
    return (
      valid.find((a) => {
        const lower = a.name.toLowerCase();
        return lower.endsWith('.exe') && lower.includes(targetArch);
      }) || null
    );
  }
  return null;
}

async function checkForUpdates({
  currentVersion,
  platform = process.platform,
  arch = process.arch,
  apiBase = 'https://api.github.com',
  repo = GITHUB_REPO,
} = {}) {
  const base = apiBase.replace(/\/+$/, '');
  const { data: rel } = await httpJson(`${base}/repos/${repo}/releases/latest`, {
    headers: { Accept: 'application/vnd.github+json' },
    timeout: 10000,
  });
  if (!rel || typeof rel !== 'object') {
    throw new HttpRequestError(502, 'GitHub Release 接口返回格式无效');
  }

  const latestVersion = String(rel.tag_name || rel.name || '')
    .trim()
    .replace(/^v/i, '');
  const cleanCurrent = String(currentVersion || '').trim().replace(/^v/i, '');
  const hasUpdate = Boolean(latestVersion) && compareSemver(latestVersion, cleanCurrent) > 0;

  const matched = selectReleaseAsset(rel.assets, platform, arch);
  let sha256 = '';
  if (matched && Array.isArray(rel.assets)) {
    const sumAsset = rel.assets.find(
      (a) =>
        a &&
        String(a.name || '').toLowerCase() === 'sha256sums.txt' &&
        isAllowedUpdateUrl(a.browser_download_url)
    );
    if (sumAsset) {
      try {
        const sumText = await httpText(sumAsset.browser_download_url, { timeout: 8000 });
        sha256 = parseSha256Sums(sumText).get(matched.name) || '';
      } catch {
        // Best-effort checksum lookup
      }
    }
  }

  return {
    current_version: cleanCurrent,
    latest_version: latestVersion,
    has_update: hasUpdate,
    release_url: rel.html_url || `https://github.com/${repo}/releases/latest`,
    release_notes: String(rel.body || ''),
    published_at: rel.published_at || '',
    asset: matched
      ? {
          name: matched.name,
          size: Number(matched.size || 0),
          url: matched.browser_download_url,
          sha256,
        }
      : null,
  };
}

async function downloadUpdateAsset({
  url,
  destPath,
  expectedSize = 0,
  expectedSha256 = '',
  onProgress = null,
  signal = null,
}) {
  if (!isAllowedUpdateUrl(url)) {
    throw new Error('非法的更新下载地址');
  }
  const absDest = path.resolve(destPath);
  const partPath = `${absDest}.part`;
  await fs.promises.mkdir(path.dirname(absDest), { recursive: true });
  await fs.promises.rm(partPath, { force: true });

  const resp = await requestStream(url, {
    headers: { 'Accept-Encoding': 'identity' },
    timeout: 30000,
    signal,
  });

  const total = expectedSize || Number(resp.headers['content-length'] || 0) || 0;
  let downloaded = 0;
  let lastEmit = 0;
  const emitProgress = (force = false) => {
    if (typeof onProgress !== 'function') return;
    const now = Date.now();
    if (!force && now - lastEmit < 120) return;
    lastEmit = now;
    const percent = total > 0 ? Math.min(100, Math.round((downloaded / total) * 1000) / 10) : 0;
    onProgress({ downloaded, total, percent });
  };

  const fh = await fs.promises.open(partPath, 'w+');
  try {
    for await (const buf of resp.stream) {
      let written = 0;
      while (written < buf.length) {
        const res = await fh.write(buf, written, buf.length - written, downloaded + written);
        written += res.bytesWritten;
      }
      downloaded += buf.length;
      emitProgress(false);
    }
  } catch (err) {
    await fh.close().catch(() => {});
    await fs.promises.rm(partPath, { force: true }).catch(() => {});
    throw err;
  }
  await fh.close();

  if (!resp.stream.complete) {
    await fs.promises.rm(partPath, { force: true });
    throw new Error('更新包下载流意外中断');
  }
  if (expectedSize > 0 && downloaded !== expectedSize) {
    await fs.promises.rm(partPath, { force: true });
    throw new Error(`更新包大小校验失败 (${downloaded}/${expectedSize})`);
  }

  emitProgress(true);

  const normSha = normalizeSha256(expectedSha256);
  if (normSha) {
    const actual = await computeFileSha256(partPath);
    if (actual !== normSha) {
      await fs.promises.rm(partPath, { force: true });
      throw new Error(
        `更新包 SHA-256 校验失败 (预期 ${normSha.slice(0, 12)}...，实际 ${actual.slice(0, 12)}...)`
      );
    }
  }

  await fs.promises.rename(partPath, absDest);
  return absDest;
}

module.exports = {
  DEFAULT_HF_ENDPOINT,
  DEFAULT_HF_MIRROR,
  DEFAULT_MODELSCOPE_BASE,
  GITHUB_REPO,
  HttpRequestError,
  ConfigStore,
  parseHfInput,
  extractCardVersions,
  buildVariantPresets,
  detectHardware,
  analyzeModelAdaptation,
  inspectHfModel,
  checkModelscopeMirror,
  fetchModelscopeFiles,
  safeTargetPath,
  sanitizeRepoDirname,
  getDefaultHfCacheDir,
  hfRepoFolderName,
  computeFileSha256,
  compareSemver,
  parseSha256Sums,
  selectReleaseAsset,
  checkForUpdates,
  downloadUpdateAsset,
  DownloadManager,
};

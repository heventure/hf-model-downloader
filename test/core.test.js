'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');

const {
  ConfigStore,
  DownloadManager,
  analyzeModelAdaptation,
  buildVariantPresets,
  checkForUpdates,
  checkModelscopeMirror,
  compareSemver,
  computeFileSha256,
  detectHardware,
  downloadUpdateAsset,
  extractCardVersions,
  fetchModelscopeFiles,
  getDefaultHfCacheDir,
  hfRepoFolderName,
  inspectHfModel,
  parseHfInput,
  parseSha256Sums,
  safeTargetPath,
  selectReleaseAsset,
} = require('../src/core');

function startMockServers() {
  const weightsBlob = Buffer.from('0123456789ABCDEF'.repeat(4096));
  const msBlob = Buffer.from('MODELSCOPE_DATA_'.repeat(200));
  const commitSha = 'a1b2c3d4e5f60718293a4b5c6d7e8f9012345678';
  const v1CommitSha = 'b2c3d4e5f60718293a4b5c6d7e8f901234567890';
  const cfgOid = '1111111111111111111111111111111111111111';
  const vocabOid = '2222222222222222222222222222222222222222';
  const dupOid = '3333333333333333333333333333333333333333';
  const state = {
    cdnBase: '',
    commitSha,
    v1CommitSha,
    cfgOid,
    vocabOid,
    dupOid,
    receivedAuthOnHf: [],
    receivedAuthOnCdn: [],
    rangeRequests: [],
    hfHits: new Map(),
    inFlight: 0,
    peakInFlight: 0,
    flakyDropped: false,
    singleTruncated: false,
    multiDrops: 0,
    shrunkHits: 0,
    weightsBlob,
    weightsSha256: crypto.createHash('sha256').update(weightsBlob).digest('hex'),
    msBlob,
    msSha256: crypto.createHash('sha256').update(msBlob).digest('hex'),
  };

  const cdnSrv = http.createServer((req, res) => {
    state.receivedAuthOnCdn.push(req.headers.authorization || null);
    if (req.headers.authorization) {
      res.writeHead(400);
      res.end('Authorization header must be stripped on cross-host redirect');
      return;
    }
    const parsedCdn = new URL(req.url, 'http://127.0.0.1');
    const data =
      parsedCdn.pathname === '/lfs/shrunk'
        ? state.weightsBlob.subarray(0, state.weightsBlob.length - 676)
        : state.weightsBlob;
    const rangeHdr = req.headers.range;

    const sendResponse = () => {
      if (parsedCdn.pathname === '/lfs/shrunk') {
        state.shrunkHits += 1;
      }

      if (parsedCdn.pathname === '/lfs/truncated-single') {
        if (!state.singleTruncated && !rangeHdr) {
          state.singleTruncated = true;
          res.writeHead(200, { 'Content-Length': String(data.length) });
          res.write(data.subarray(0, 16384));
          setTimeout(() => res.socket.destroy(), 15);
          return;
        }
      }

      if (rangeHdr && rangeHdr.startsWith('bytes=')) {
        const [startStr, endStr] = rangeHdr.slice(6).split('-');
        const start = Number(startStr);
        if (start >= data.length) {
          res.writeHead(416, { 'Content-Range': `bytes */${data.length}` });
          res.end();
          return;
        }
        const end = endStr ? Math.min(data.length - 1, Number(endStr)) : data.length - 1;
        state.rangeRequests.push({ path: parsedCdn.pathname, start, end });
        const chunk = data.subarray(start, end + 1);

        if (parsedCdn.pathname === '/lfs/bad-range' && start > 0) {
          res.writeHead(206, {
            'Content-Range': `bytes 0-${end}/${data.length}`,
            'Content-Length': String(chunk.length),
          });
          res.end(chunk);
          return;
        }

        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${data.length}`,
          'Content-Length': String(chunk.length),
        });

        if (parsedCdn.pathname === '/lfs/multi-drop' && state.multiDrops < 6) {
          state.multiDrops += 1;
          res.write(chunk.subarray(0, Math.min(8192, chunk.length)));
          setTimeout(() => res.socket.destroy(), 10);
          return;
        }

        if (parsedCdn.pathname === '/lfs/flaky-chunk' && start > 0 && !state.flakyDropped) {
          state.flakyDropped = true;
          res.write(chunk.subarray(0, Math.min(2048, chunk.length)));
          setTimeout(() => res.socket.destroy(), 15);
          return;
        }

        if (parsedCdn.pathname.startsWith('/lfs/slow') && chunk.length > 2048) {
          let cursor = 0;
          const timer = setInterval(() => {
            if (res.destroyed) {
              clearInterval(timer);
              return;
            }
            const next = chunk.subarray(cursor, cursor + 2048);
            cursor += next.length;
            if (next.length) res.write(next);
            if (cursor >= chunk.length) {
              clearInterval(timer);
              res.end();
            }
          }, 25);
          res.on('close', () => clearInterval(timer));
          return;
        }
        res.end(chunk);
        return;
      }

      if (parsedCdn.pathname === '/lfs/multi-drop' && state.multiDrops < 6) {
        state.multiDrops += 1;
        res.writeHead(200, { 'Content-Length': String(data.length) });
        res.write(data.subarray(0, 8192));
        setTimeout(() => res.socket.destroy(), 10);
        return;
      }

      res.writeHead(200, { 'Content-Length': String(data.length) });
      res.end(data);
    };

    if (parsedCdn.pathname.startsWith('/lfs/delay/')) {
      state.inFlight += 1;
      if (state.inFlight > state.peakInFlight) state.peakInFlight = state.inFlight;
      setTimeout(() => {
        state.inFlight -= 1;
        sendResponse();
      }, 60);
      return;
    }

    sendResponse();
  });

  const hubSrv = http.createServer((req, res) => {
    const parsed = new URL(req.url, 'http://127.0.0.1');
    const p = parsed.pathname;
    state.receivedAuthOnHf.push(req.headers.authorization || null);
    state.hfHits.set(p, (state.hfHits.get(p) || 0) + 1);

    const sendJson = (code, obj) => {
      const buf = Buffer.from(JSON.stringify(obj), 'utf8');
      res.writeHead(code, {
        'Content-Type': 'application/json',
        'Content-Length': String(buf.length),
      });
      res.end(buf);
    };

    if (req.method === 'GET' && p === '/api/models/Qwen/Qwen2.5-7B') {
      sendJson(200, {
        id: 'Qwen/Qwen2.5-7B',
        author: 'Qwen',
        sha: commitSha,
        downloads: 12345,
        likes: 678,
        pipeline_tag: 'text-generation',
        gated: true,
        private: false,
      });
      return;
    }

    if (req.method === 'GET' && p === '/api/models/Qwen/Qwen2.5-7B/refs') {
      sendJson(200, {
        branches: [{ name: 'main', targetCommit: commitSha }],
        tags: [{ name: 'v1.0', targetCommit: v1CommitSha }],
      });
      return;
    }

    if (req.method === 'GET' && p === '/api/models/Qwen/Qwen2.5-7B/tree/main') {
      sendJson(200, [
        { type: 'file', path: 'config.json', size: 21, oid: cfgOid },
        {
          type: 'file',
          path: 'model-Q4_K_M.gguf',
          oid: 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef',
          lfs: { size: state.weightsBlob.length, oid: state.weightsSha256 },
        },
        { type: 'directory', path: 'tokenizer' },
      ]);
      return;
    }

    if (req.method === 'GET' && p === '/api/models/Qwen/Qwen2.5-7B/tree/main/tokenizer') {
      sendJson(200, [{ type: 'file', path: 'tokenizer/vocab.txt', size: 11, oid: vocabOid }]);
      return;
    }

    if (req.method === 'GET' && p === '/Qwen/Qwen2.5-7B/raw/main/README.md') {
      const md = Buffer.from(
        '---\nlicense: apache-2.0\n---\n# Qwen2.5-7B\n' +
          'See [Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and ' +
          'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF and ' +
          'https://huggingface.co/datasets/foo/bar.\n',
        'utf8'
      );
      res.writeHead(200, { 'Content-Length': String(md.length) });
      res.end(md);
      return;
    }

    if (
      req.method === 'GET' &&
      /^\/Qwen\/Qwen2\.5-7B\/resolve\/[^/]+\/config\.json$/.test(p)
    ) {
      const buf = Buffer.from('{"model_type":"qwen"}');
      res.writeHead(200, { 'Content-Length': String(buf.length) });
      res.end(buf);
      return;
    }

    if (
      req.method === 'GET' &&
      /^\/Qwen\/Qwen2\.5-7B\/resolve\/[^/]+\/tokenizer\/vocab\.txt$/.test(p)
    ) {
      const buf = Buffer.from('hello\nworld');
      res.writeHead(200, { 'Content-Length': String(buf.length) });
      res.end(buf);
      return;
    }

    if (
      req.method === 'GET' &&
      /^\/Qwen\/Qwen2\.5-7B\/resolve\/[^/]+\/model-Q4_K_M\.gguf$/.test(p)
    ) {
      res.writeHead(302, { Location: `${state.cdnBase}/lfs/model.gguf` });
      res.end();
      return;
    }

    if (req.method === 'GET' && /^\/Qwen\/Parallel\/resolve\/[^/]+\/dup1\.txt$/.test(p)) {
      const buf = Buffer.from('DUPLICATE_CONTENT');
      res.writeHead(200, { 'Content-Length': String(buf.length) });
      setTimeout(() => res.end(buf), 30);
      return;
    }

    if (req.method === 'GET' && /^\/Qwen\/Parallel\/resolve\/[^/]+\/dup2\.txt$/.test(p)) {
      const buf = Buffer.from('DUPLICATE_CONTENT');
      res.writeHead(200, { 'Content-Length': String(buf.length) });
      res.end(buf);
      return;
    }

    if (req.method === 'GET' && /^\/Qwen\/Parallel\/resolve\/[^/]+\//.test(p)) {
      const fname = p.split('/').pop();
      if (fname === 'slow.bin') {
        res.writeHead(302, { Location: `${state.cdnBase}/lfs/slow/slow.bin` });
      } else {
        res.writeHead(302, { Location: `${state.cdnBase}/lfs/delay/${fname}` });
      }
      res.end();
      return;
    }

    if (req.method === 'GET' && /^\/Qwen\/Drift\/resolve\/([^/]+)\/model\.bin$/.test(p)) {
      const rev = p.split('/')[4];
      const dest = rev === commitSha ? '/lfs/drift-pinned' : '/lfs/shrunk';
      res.writeHead(302, { Location: `${state.cdnBase}${dest}` });
      res.end();
      return;
    }

    if (req.method === 'GET' && p === '/Qwen/MultiDrop/resolve/main/drop.bin') {
      res.writeHead(302, { Location: `${state.cdnBase}/lfs/multi-drop` });
      res.end();
      return;
    }

    if (req.method === 'GET' && p.startsWith('/Qwen/Edge/resolve/main/')) {
      const fname = p.split('/').pop();
      res.writeHead(302, { Location: `${state.cdnBase}/lfs/${fname}` });
      res.end();
      return;
    }

    if (req.method === 'GET' && p === '/api/v1/models/Qwen/Qwen2.5-7B') {
      sendJson(200, { Code: 200, Data: { DefaultBranch: 'master' } });
      return;
    }

    if (req.method === 'GET' && p === '/api/v1/models/LLM-Research/OnlyCandidate') {
      sendJson(200, { Code: 200, Data: { DefaultBranch: 'master' } });
      return;
    }

    if (req.method === 'GET' && p === '/api/v1/models/Qwen/Qwen2.5-7B/repo/files') {
      sendJson(200, {
        Code: 200,
        Data: {
          Files: [
            { Path: 'README.md', Type: 'blob', Size: 10 },
            { Path: 'weights.bin', Type: 'blob', Size: state.msBlob.length, Sha256: state.msSha256 },
            { Path: 'sub', Type: 'tree', Size: 0 },
          ],
        },
      });
      return;
    }

    if (req.method === 'GET' && p === '/api/v1/models/Qwen/Qwen2.5-7B/repo') {
      const fp = parsed.searchParams.get('FilePath') || '';
      const buf = fp === 'README.md' ? Buffer.from('ms-readme!') : state.msBlob;
      res.writeHead(200, { 'Content-Length': String(buf.length) });
      res.end(buf);
      return;
    }

    if (req.method === 'PUT' && p === '/api/v1/dolphin/models') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (body.Name === 'SearchOnly') {
          sendJson(200, {
            Code: 200,
            Data: { Model: { Models: [{ Path: 'mirror_org', Name: 'SearchOnly' }] } },
          });
          return;
        }
        sendJson(200, { Code: 200, Data: { Model: { Models: [] } } });
      });
      return;
    }

    sendJson(404, { error: 'not found' });
  });

  return new Promise((resolve) => {
    cdnSrv.listen(0, '127.0.0.1', () => {
      state.cdnBase = `http://127.0.0.1:${cdnSrv.address().port}`;
      hubSrv.listen(0, '127.0.0.1', () => {
        const hubBase = `http://127.0.0.1:${hubSrv.address().port}`;
        resolve({ state, hubBase, cdnSrv, hubSrv });
      });
    });
  });
}

test('parseHfInput parses URLs, revisions, and rejects invalid repos', () => {
  assert.deepEqual(
    parseHfInput('https://huggingface.co/Qwen/Qwen2.5-7B-Instruct'),
    { repoId: 'Qwen/Qwen2.5-7B-Instruct', revision: null }
  );
  assert.deepEqual(
    parseHfInput('https://hf-mirror.com/Qwen/Qwen2.5-7B/tree/fp16?foo=1'),
    { repoId: 'Qwen/Qwen2.5-7B', revision: 'fp16' }
  );
  assert.deepEqual(
    parseHfInput('https://huggingface.co/bert-base-uncased/blob/v1.0/config.json'),
    { repoId: 'bert-base-uncased', revision: 'v1.0' }
  );
  assert.deepEqual(parseHfInput('gpt2'), { repoId: 'gpt2', revision: null });
  assert.throws(() => parseHfInput('https://huggingface.co/datasets/squad'));
  assert.throws(() => parseHfInput(''));
});

test('extractCardVersions and buildVariantPresets', () => {
  const md =
    '[Base Model](https://huggingface.co/org/model-base) ' +
    '[Self](https://huggingface.co/org/model-chat) ' +
    '[DS](https://huggingface.co/datasets/org/ds) ' +
    'https://huggingface.co/org/model-base';
  assert.deepEqual(extractCardVersions(md, 'org/model-chat'), [
    { repo_id: 'org/model-base', label: 'Base Model' },
  ]);

  const mdVariants =
    '[`nokeepai/Qwen4-35B-A3B-Unbound-FP8`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-FP8) ' +
    '[`4bit`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit) ' +
    '[Base Model](https://huggingface.co/org/model-base)';
  assert.deepEqual(
    extractCardVersions(mdVariants, 'nokeepai/Qwen4-35B-A3B-Unbound'),
    [
      { repo_id: 'nokeepai/Qwen4-35B-A3B-Unbound-FP8', label: 'FP8' },
      { repo_id: 'nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit', label: 'MLX-4bit' },
      { repo_id: 'org/model-base', label: 'Base Model' },
    ]
  );

  assert.deepEqual(
    extractCardVersions(
      '[`4bit`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit)',
      'nokeepai/Qwen4-35B-A3B-Unbound-Strata'
    ),
    [{ repo_id: 'nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit', label: 'MLX-4bit' }]
  );

  const files = [
    { path: 'config.json', size: 100 },
    { path: 'm-Q4_K_M-00001-of-00002.gguf', size: 1000 },
    { path: 'm-Q4_K_M-00002-of-00002.gguf', size: 1000 },
    { path: 'm-Q8_0.gguf', size: 4000 },
  ];
  const presets = buildVariantPresets(files);
  assert.deepEqual(
    presets.map((p) => p.name),
    ['GGUF Q4_K_M', 'GGUF Q8_0']
  );
  assert.equal(presets[0].size, 2100);
});

test('safeTargetPath blocks traversal and absolute paths', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-safe-'));
  try {
    const base = path.join(tmp, 'model');
    fs.mkdirSync(base);
    const ok = safeTargetPath(base, 'sub/file.bin');
    assert.ok(ok.startsWith(path.resolve(base) + path.sep));
    for (const bad of ['../evil', '/etc/passwd', 'C:\\win\\bad', '..', '']) {
      assert.throws(() => safeTargetPath(base, bad));
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('ConfigStore masks token and preserves/clears properly', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-cfg-'));
  try {
    const store = new ConfigStore(path.join(tmp, 'config.json'), path.join(tmp, 'dl'));
    const pub1 = store.update({ hf_token: 'hf_secret_123456', use_hf_mirror: true });
    assert.equal(pub1.has_token, true);
    assert.equal(pub1.token_preview, 'hf_****3456');
    assert.equal(pub1.hf_token, undefined);

    const pub2 = store.update({ use_hf_mirror: false });
    assert.equal(pub2.has_token, true);
    assert.equal(store.getInternal().hf_token, 'hf_secret_123456');

    const pub3 = store.update({ clear_token: true });
    assert.equal(pub3.has_token, false);

    const pub4 = store.update({ max_concurrent_files: 99, threads_per_file: 0 });
    assert.equal(pub4.max_concurrent_files, 8);
    assert.equal(pub4.threads_per_file, 1);

    const pub5 = store.update({ max_concurrent_files: 4, threads_per_file: 6 });
    assert.equal(pub5.max_concurrent_files, 4);
    assert.equal(pub5.threads_per_file, 6);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('inspect, cross-host redirect auth strip, ModelScope, and resumable download', async () => {
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-dl-'));
  try {
    const info = await inspectHfModel({
      repoId: 'Qwen/Qwen2.5-7B',
      endpoint: hubBase,
      token: 'hf_test_token',
    });
    assert.equal(info.repo_id, 'Qwen/Qwen2.5-7B');
    assert.ok(state.receivedAuthOnHf.includes('Bearer hf_test_token'));
    assert.deepEqual(
      info.files.map((f) => f.path),
      ['config.json', 'model-Q4_K_M.gguf', 'tokenizer/vocab.txt']
    );
    assert.equal(info.files[1].sha256, state.weightsSha256);
    assert.equal(info.card_versions.length, 2);
    assert.ok(info.card_excerpt.startsWith('# Qwen2.5-7B'));

    const msExact = await checkModelscopeMirror('Qwen/Qwen2.5-7B', hubBase);
    assert.equal(msExact.found, true);
    assert.equal(msExact.match_type, 'exact');

    const msCand = await checkModelscopeMirror('OtherOrg/OnlyCandidate', hubBase);
    assert.equal(msCand.found, true);
    assert.equal(msCand.repo_id, 'LLM-Research/OnlyCandidate');

    const msSearch = await checkModelscopeMirror('Someone/SearchOnly', hubBase);
    assert.equal(msSearch.found, true);
    assert.equal(msSearch.repo_id, 'mirror_org/SearchOnly');

    const msNone = await checkModelscopeMirror('Nobody/Missing', hubBase);
    assert.equal(msNone.found, false);

    const msFiles = await fetchModelscopeFiles('Qwen/Qwen2.5-7B', null, hubBase);
    assert.equal(msFiles.files.length, 2);
    assert.equal(msFiles.files[1].sha256, state.msSha256);

    // Pre-seed .part to test Range resume + cross-host auth stripping
    const mgr = new DownloadManager();
    const targetRoot = path.join(tmp, 'Qwen--Qwen2.5-7B');
    fs.mkdirSync(targetRoot, { recursive: true });
    const partPath = path.join(targetRoot, 'model-Q4_K_M.gguf.part');
    fs.writeFileSync(partPath, state.weightsBlob.subarray(0, 10000));

    const task = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: info.files,
      downloadDir: tmp,
      token: 'hf_test_token',
    });

    const waitTask = async (id) => {
      const deadline = Date.now() + 10000;
      while (Date.now() < deadline) {
        const cur = mgr.listTasks().find((t) => t.id === id);
        if (cur && ['completed', 'error', 'cancelled'].includes(cur.status)) {
          return cur;
        }
        await new Promise((r) => setTimeout(r, 40));
      }
      throw new Error('Download timed out');
    };

    const done = await waitTask(task.id);
    assert.equal(done.status, 'completed', done.error);
    assert.deepEqual(
      fs.readFileSync(path.join(targetRoot, 'model-Q4_K_M.gguf')),
      state.weightsBlob
    );
    assert.equal(fs.existsSync(partPath), false);
    assert.ok(state.receivedAuthOnCdn.every((h) => h === null));

    const msTask = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'modelscope',
      endpoint: hubBase,
      revision: 'master',
      files: msFiles.files,
      downloadDir: path.join(tmp, 'ms'),
    });
    const doneMs = await waitTask(msTask.id);
    assert.equal(doneMs.status, 'completed', doneMs.error);
    assert.deepEqual(
      fs.readFileSync(path.join(tmp, 'ms', 'Qwen--Qwen2.5-7B', 'weights.bin')),
      state.msBlob
    );
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Strata and Basalt hardware-aware adaptation', async () => {
  const strataFiles = [
    { path: '.gitattributes', size: 2057 },
    { path: 'README.md', size: 24441 },
    { path: 'SHA256SUMS.txt', size: 687 },
    { path: 'Qwen4-35B-A3B-PLE-Q4.gguf', size: 11520226288 },
    { path: 'Qwen4-35B-A3B-PLE-Q8_0.gguf', size: 21760423792 },
    { path: 'Qwen4-35B-A3B-Unbound-Compact.strata', size: 11489329152 },
    { path: 'Qwen4-35B-A3B-Unbound-Balanced.strata', size: 22636199936 },
    { path: 'Qwen4-35B-A3B-Unbound-Ultra.strata', size: 28078309376 },
    { path: 'Qwen4-35B-A3B-Unbound-MTP.strata', size: 375226368 },
    { path: 'Qwen4-35B-A3B-Vision.strata', size: 893190144 },
    { path: 'tokenizer/tokenizer.json', size: 13305274 },
    { path: 'tokenizer/tokenizer_config.json', size: 8645 },
  ];
  const basaltFiles = [
    { path: 'README.md', size: 23912 },
    { path: 'SHA256SUMS.txt', size: 211 },
    { path: 'Qwen4-35B-A3B-Unbound-NVFP4.basalt', size: 36852687089 },
    { path: 'Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt', size: 47093080271 },
  ];

  // Strata repos must not show generic GGUF presets
  assert.deepEqual(buildVariantPresets(strataFiles), []);
  assert.deepEqual(buildVariantPresets(basaltFiles), []);

  const mac16 = {
    is_apple_silicon: true,
    unified_memory: true,
    ram_gb: 16,
    vram_gb: 16,
    is_blackwell: false,
    gpu_vendor: 'apple',
    summary: 'Apple M2 · 16 GB 统一内存',
  };
  const s16 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, mac16);
  assert.equal(s16.family, 'strata');
  assert.equal(s16.compatible, true);
  assert.equal(s16.groups.find((g) => g.id === 'main').recommendedId, 'compact');
  assert.equal(s16.groups.find((g) => g.id === 'ple').recommendedId, 'q4');
  assert.ok(s16.recommended_files.includes('Qwen4-35B-A3B-Unbound-Compact.strata'));
  assert.ok(s16.recommended_files.includes('Qwen4-35B-A3B-PLE-Q4.gguf'));
  assert.ok(s16.recommended_files.includes('Qwen4-35B-A3B-Unbound-MTP.strata'));
  assert.ok(s16.recommended_files.includes('tokenizer/tokenizer.json'));
  assert.ok(!s16.recommended_files.includes('Qwen4-35B-A3B-Vision.strata'));

  const mac32 = { ...mac16, ram_gb: 32, vram_gb: 32, summary: 'Apple M3 Pro · 32 GB 统一内存' };
  const s32 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, mac32);
  assert.equal(s32.groups.find((g) => g.id === 'main').recommendedId, 'balanced');
  assert.equal(s32.groups.find((g) => g.id === 'ple').recommendedId, 'q4');

  // 48 GB Mac should pick Ultra + PLE-Q4 (~39.6 GB), NOT PLE-Q8_0 (~49.8 GB OOM!)
  const mac48 = { ...mac16, ram_gb: 48, vram_gb: 48, summary: 'Apple M4 Pro · 48 GB 统一内存' };
  const s48 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, mac48);
  assert.equal(s48.groups.find((g) => g.id === 'main').recommendedId, 'ultra');
  assert.equal(s48.groups.find((g) => g.id === 'ple').recommendedId, 'q4');

  const mac64 = { ...mac16, ram_gb: 64, vram_gb: 64, summary: 'Apple M4 Max · 64 GB 统一内存' };
  const s64 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, mac64);
  assert.equal(s64.groups.find((g) => g.id === 'main').recommendedId, 'ultra');
  assert.equal(s64.groups.find((g) => g.id === 'ple').recommendedId, 'q8');

  const win4090 = {
    is_apple_silicon: false,
    unified_memory: false,
    ram_gb: 32,
    vram_gb: 24,
    is_blackwell: false,
    gpu_vendor: 'nvidia',
    gpu_name: 'NVIDIA GeForce RTX 4090',
    summary: 'NVIDIA GeForce RTX 4090 (24 GB VRAM) · 32 GB 内存',
  };
  const s4090 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, win4090);
  assert.equal(s4090.groups.find((g) => g.id === 'main').recommendedId, 'balanced');
  assert.equal(s4090.groups.find((g) => g.id === 'ple').recommendedId, 'q4');

  const win5090 = {
    ...win4090,
    ram_gb: 64,
    vram_gb: 32,
    is_blackwell: true,
    gpu_name: 'NVIDIA GeForce RTX 5090',
    summary: 'NVIDIA GeForce RTX 5090 (32 GB VRAM) · 64 GB 内存',
  };
  const s5090 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Strata', strataFiles, win5090);
  assert.equal(s5090.groups.find((g) => g.id === 'main').recommendedId, 'ultra');
  assert.equal(s5090.groups.find((g) => g.id === 'ple').recommendedId, 'q8');

  // Basalt checks
  const b5090 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Basalt', basaltFiles, win5090);
  assert.equal(b5090.family, 'basalt');
  assert.equal(b5090.compatible, true);
  assert.equal(b5090.warning, null);
  assert.equal(b5090.groups[0].recommendedId, 'q8');

  const win5070Ti = {
    ...win4090,
    ram_gb: 32,
    vram_gb: 16,
    is_blackwell: true,
    gpu_name: 'NVIDIA GeForce RTX 5070 Ti',
    summary: 'NVIDIA GeForce RTX 5070 Ti (16 GB VRAM) · 32 GB 内存',
  };
  const b5070 = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Basalt', basaltFiles, win5070Ti);
  assert.equal(b5070.compatible, true);
  assert.equal(b5070.groups[0].recommendedId, 'iq4');

  const bMac = analyzeModelAdaptation('nokeepai/Qwen4-35B-A3B-Unbound-Basalt', basaltFiles, mac48);
  assert.equal(bMac.compatible, false);
  assert.ok(bMac.warning.includes('Blackwell'));
  assert.equal(bMac.groups[0].recommendedId, 'iq4');

  const hw = await detectHardware();
  assert.ok(hw.ram_gb > 0);
  assert.ok(typeof hw.summary === 'string' && hw.summary.length > 0);
});

test('multi-threaded chunked download, parallel files, and pause/resume', async () => {
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-mp-'));
  try {
    const mgr = new DownloadManager({ multipartMinBytes: 4096 });
    const size = state.weightsBlob.length;

    const waitStatus = async (id, targets) => {
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        const cur = mgr.listTasks().find((t) => t.id === id);
        if (cur && targets.includes(cur.status)) return cur;
        await new Promise((r) => setTimeout(r, 25));
      }
      throw new Error(`Timed out waiting for ${targets.join('/')}`);
    };

    // 1) Multi-threaded single-file download + cross-host auth stripping
    const t1 = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'model-Q4_K_M.gguf', size }],
      downloadDir: path.join(tmp, 'single-mp'),
      token: 'hf_secret',
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    const d1 = await waitStatus(t1.id, ['completed', 'error']);
    assert.equal(d1.status, 'completed', d1.error);
    const out1 = path.join(tmp, 'single-mp', 'Qwen--Qwen2.5-7B', 'model-Q4_K_M.gguf');
    assert.deepEqual(fs.readFileSync(out1), state.weightsBlob);
    assert.equal(fs.existsSync(`${out1}.part`), false);
    assert.equal(fs.existsSync(`${out1}.part.meta.json`), false);
    const boundedRanges = state.rangeRequests.filter(
      (r) => r.path === '/lfs/model.gguf' && !(r.start === 0 && r.end === 0)
    );
    assert.ok(boundedRanges.length >= 4, `Expected >=4 chunk ranges, got ${boundedRanges.length}`);
    assert.ok(state.receivedAuthOnCdn.every((h) => h === null));

    // 2) Multi-file parallel download (3 concurrent workers on 4 delayed files)
    state.peakInFlight = 0;
    const parallelFiles = [
      { path: 'f1.bin', size },
      { path: 'f2.bin', size },
      { path: 'f3.bin', size },
      { path: 'f4.bin', size },
    ];
    const t2 = mgr.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: parallelFiles,
      downloadDir: path.join(tmp, 'par'),
      maxConcurrentFiles: 3,
      threadsPerFile: 2,
    });
    const d2 = await waitStatus(t2.id, ['completed', 'error']);
    assert.equal(d2.status, 'completed', d2.error);
    assert.ok(state.peakInFlight >= 2, `Expected peakInFlight >= 2, got ${state.peakInFlight}`);
    for (const f of parallelFiles) {
      assert.deepEqual(
        fs.readFileSync(path.join(tmp, 'par', 'Qwen--Parallel', f.path)),
        state.weightsBlob
      );
    }

    // 3) Multi-threaded pause & resume with .mpart / .mpart.json
    const t3 = mgr.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'slow.bin', size }],
      downloadDir: path.join(tmp, 'pause-mp'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    await new Promise((r) => setTimeout(r, 90));
    mgr.pause(t3.id);
    const p3 = await waitStatus(t3.id, ['paused', 'completed', 'error']);
    assert.equal(p3.status, 'paused', p3.error);
    const slowOut = path.join(tmp, 'pause-mp', 'Qwen--Parallel', 'slow.bin');
    assert.ok(fs.existsSync(`${slowOut}.mpart`));
    assert.ok(fs.existsSync(`${slowOut}.mpart.json`));

    mgr.resume(t3.id);
    const d3 = await waitStatus(t3.id, ['completed', 'error']);
    assert.equal(d3.status, 'completed', d3.error);
    assert.deepEqual(fs.readFileSync(slowOut), state.weightsBlob);
    assert.equal(fs.existsSync(`${slowOut}.mpart`), false);
    assert.equal(fs.existsSync(`${slowOut}.mpart.json`), false);
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('task history persists across app restart and resumes safely without leaking token', async () => {
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-persist-'));
  const storePath = path.join(tmp, 'tasks.json');
  try {
    const size = state.weightsBlob.length;
    const mgr1 = new DownloadManager({ storePath, multipartMinBytes: 4096 });
    const t1 = mgr1.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'slow.bin', size }],
      downloadDir: path.join(tmp, 'dl'),
      token: 'hf_super_secret_token',
      maxConcurrentFiles: 2,
      threadsPerFile: 4,
    });

    await new Promise((r) => setTimeout(r, 90));
    mgr1.shutdown();
    // Wait briefly for aborted chunk handles to close before restarting
    await new Promise((r) => setTimeout(r, 60));

    const savedText = fs.readFileSync(storePath, 'utf8');
    assert.equal(savedText.includes('hf_super_secret_token'), false);

    // Simulate brand-new app launch loading tasks.json
    const mgr2 = new DownloadManager({ storePath, multipartMinBytes: 4096 });
    const loaded = mgr2.listTasks();
    assert.equal(loaded.length, 1);
    assert.equal(loaded[0].id, t1.id);
    assert.equal(loaded[0].status, 'paused');
    assert.ok(loaded[0].downloaded_bytes > 0);

    mgr2.resume(t1.id, { token: 'hf_super_secret_token' });
    const deadline = Date.now() + 15000;
    let done = null;
    while (Date.now() < deadline) {
      const cur = mgr2.listTasks().find((t) => t.id === t1.id);
      if (cur && ['completed', 'error'].includes(cur.status)) {
        done = cur;
        break;
      }
      await new Promise((r) => setTimeout(r, 25));
    }
    assert.ok(done);
    assert.equal(done.status, 'completed', done.error);
    const outFile = path.join(tmp, 'dl', 'Qwen--Parallel', 'slow.bin');
    assert.deepEqual(fs.readFileSync(outFile), state.weightsBlob);

    const savedAfter = JSON.parse(fs.readFileSync(storePath, 'utf8'));
    assert.equal(savedAfter[0].status, 'completed');

    // Removing history entry leaves downloaded model intact
    mgr2.remove(t1.id);
    assert.equal(mgr2.listTasks().length, 0);
    assert.equal(JSON.parse(fs.readFileSync(storePath, 'utf8')).length, 0);
    assert.equal(fs.existsSync(outFile), true);
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('integrity protection: mid-chunk retry, bad Content-Range, truncated single stream, and SHA-256 verification', async () => {
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-sha-'));
  try {
    const mgr = new DownloadManager({ multipartMinBytes: 4096 });
    const size = state.weightsBlob.length;

    const waitStatus = async (id, targets) => {
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        const cur = mgr.listTasks().find((t) => t.id === id);
        if (cur && targets.includes(cur.status)) return cur;
        await new Promise((r) => setTimeout(r, 25));
      }
      throw new Error(`Timed out waiting for ${targets.join('/')}`);
    };

    // 1) Mid-chunk TCP drop recovers cleanly and matches SHA-256
    const tFlaky = mgr.startDownload({
      repoId: 'Qwen/Edge',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'flaky-chunk', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'flaky'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    const dFlaky = await waitStatus(tFlaky.id, ['completed', 'error']);
    assert.equal(dFlaky.status, 'completed', dFlaky.error);
    assert.equal(state.flakyDropped, true);
    const flakyOut = path.join(tmp, 'flaky', 'Qwen--Edge', 'flaky-chunk');
    assert.equal(await computeFileSha256(flakyOut), state.weightsSha256);

    // 2) Bad Content-Range fails fast rather than writing to wrong offset
    const tBadRange = mgr.startDownload({
      repoId: 'Qwen/Edge',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'bad-range', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'bad-range'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    const dBadRange = await waitStatus(tBadRange.id, ['completed', 'error']);
    assert.equal(dBadRange.status, 'error');
    assert.ok(dBadRange.error.includes('Content-Range'));
    assert.equal(fs.existsSync(path.join(tmp, 'bad-range', 'Qwen--Edge', 'bad-range')), false);

    // 3) Truncated single-stream HTTP response resumes automatically and matches SHA-256
    const tTrunc = mgr.startDownload({
      repoId: 'Qwen/Edge',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'truncated-single', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'trunc'),
      maxConcurrentFiles: 1,
      threadsPerFile: 1,
    });
    const dTrunc = await waitStatus(tTrunc.id, ['completed', 'error']);
    assert.equal(dTrunc.status, 'completed', dTrunc.error);
    assert.equal(state.singleTruncated, true);
    assert.equal(
      await computeFileSha256(path.join(tmp, 'trunc', 'Qwen--Edge', 'truncated-single')),
      state.weightsSha256
    );

    // 4) SHA-256 mismatch rejects corrupt file & removes temp artifacts
    const badHash = '0'.repeat(64);
    const tMismatch = mgr.startDownload({
      repoId: 'Qwen/Edge',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'model.gguf', size, sha256: badHash }],
      downloadDir: path.join(tmp, 'mismatch'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    const dMismatch = await waitStatus(tMismatch.id, ['completed', 'error']);
    assert.equal(dMismatch.status, 'error');
    assert.ok(dMismatch.error.includes('SHA-256'));
    const mismatchTarget = path.join(tmp, 'mismatch', 'Qwen--Edge', 'model.gguf');
    assert.equal(fs.existsSync(mismatchTarget), false);
    assert.equal(fs.existsSync(`${mismatchTarget}.mpart`), false);

    // 5) Corrupted same-size final file already on disk is detected and cleanly re-downloaded
    const corruptRoot = path.join(tmp, 'repair', 'Qwen--Edge');
    fs.mkdirSync(corruptRoot, { recursive: true });
    const repairTarget = path.join(corruptRoot, 'model.gguf');
    fs.writeFileSync(repairTarget, Buffer.alloc(size, 0));
    const tRepair = mgr.startDownload({
      repoId: 'Qwen/Edge',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'model.gguf', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'repair'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    const dRepair = await waitStatus(tRepair.id, ['completed', 'error']);
    assert.equal(dRepair.status, 'completed', dRepair.error);
    assert.equal(await computeFileSha256(repairTarget), state.weightsSha256);
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('updater: compareSemver, parseSha256Sums, selectReleaseAsset, checkForUpdates, downloadUpdateAsset', async () => {
  assert.equal(compareSemver('1.0.2', '1.0.1'), 1);
  assert.equal(compareSemver('v1.2.0', '1.1.9'), 1);
  assert.equal(compareSemver('v1.0.2', '1.0.2'), 0);
  assert.equal(compareSemver('1.0.1', '1.0.2'), -1);

  const dmgPayload = Buffer.from('FAKE_DMG_BINARY_DATA_'.repeat(300));
  const dmgSha = crypto.createHash('sha256').update(dmgPayload).digest('hex');
  const sumsText =
    `${dmgSha}  HF-Model-Downloader-1.0.2-mac-arm64.dmg\n` +
    `${'a'.repeat(64)}  HF-Model-Downloader-1.0.2-win-x64-Setup.exe\n`;
  const parsedSums = parseSha256Sums(sumsText);
  assert.equal(parsedSums.get('HF-Model-Downloader-1.0.2-mac-arm64.dmg'), dmgSha);

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-upd-'));
  let srv;
  try {
    let base = '';
    srv = http.createServer((req, res) => {
      if (req.url === '/repos/heventure/hf-model-downloader/releases/latest') {
        const body = JSON.stringify({
          tag_name: 'v1.0.2',
          html_url: 'https://github.com/heventure/hf-model-downloader/releases/tag/v1.0.2',
          body: '## Highlights\n- Ad-hoc sign\n- Auto update',
          published_at: '2026-12-11T04:00:00Z',
          assets: [
            {
              name: 'HF-Model-Downloader-1.0.2-mac-arm64.dmg',
              size: dmgPayload.length,
              browser_download_url: `${base}/dl/mac-arm64.dmg`,
            },
            {
              name: 'HF-Model-Downloader-1.0.2-win-x64-Setup.exe',
              size: 1234,
              browser_download_url: `${base}/dl/win-x64.exe`,
            },
            {
              name: 'SHA256SUMS.txt',
              size: sumsText.length,
              browser_download_url: `${base}/dl/SHA256SUMS.txt`,
            },
          ],
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(body);
        return;
      }
      if (req.url === '/dl/SHA256SUMS.txt') {
        res.writeHead(200, { 'Content-Type': 'text/plain' });
        res.end(sumsText);
        return;
      }
      if (req.url === '/dl/mac-arm64.dmg') {
        res.writeHead(200, { 'Content-Length': String(dmgPayload.length) });
        res.end(dmgPayload);
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise((resolve) => {
      srv.listen(0, '127.0.0.1', () => {
        base = `http://127.0.0.1:${srv.address().port}`;
        resolve();
      });
    });

    assert.equal(
      selectReleaseAsset(
        [
          { name: 'HF-Model-Downloader-1.0.2-mac-arm64.dmg', browser_download_url: 'https://x/a.dmg' },
          { name: 'HF-Model-Downloader-1.0.2-win-x64-Setup.exe', browser_download_url: 'https://x/b.exe' },
        ],
        'win32',
        'x64'
      ).name,
      'HF-Model-Downloader-1.0.2-win-x64-Setup.exe'
    );

    const up = await checkForUpdates({
      currentVersion: '1.0.1',
      platform: 'darwin',
      arch: 'arm64',
      apiBase: base,
    });
    assert.equal(up.has_update, true);
    assert.equal(up.latest_version, '1.0.2');
    assert.equal(up.asset.name, 'HF-Model-Downloader-1.0.2-mac-arm64.dmg');
    assert.equal(up.asset.sha256, dmgSha);

    const same = await checkForUpdates({
      currentVersion: '1.0.2',
      platform: 'darwin',
      arch: 'arm64',
      apiBase: base,
    });
    assert.equal(same.has_update, false);

    const progressEvents = [];
    const dest = path.join(tmp, 'update.dmg');
    await downloadUpdateAsset({
      url: up.asset.url,
      destPath: dest,
      expectedSize: up.asset.size,
      expectedSha256: up.asset.sha256,
      onProgress: (p) => progressEvents.push(p),
    });
    assert.deepEqual(fs.readFileSync(dest), dmgPayload);
    assert.ok(progressEvents.some((p) => p.percent === 100));

    // Reject SHA-256 mismatch
    const badDest = path.join(tmp, 'bad.dmg');
    await assert.rejects(
      () =>
        downloadUpdateAsset({
          url: up.asset.url,
          destPath: badDest,
          expectedSize: up.asset.size,
          expectedSha256: '0'.repeat(64),
        }),
      /SHA-256/
    );
    assert.equal(fs.existsSync(badDest), false);
    assert.equal(fs.existsSync(`${badDest}.part`), false);
  } finally {
    if (srv) srv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('hf CLI default cache dir, ConfigStore migration, and hf_cache layout', async () => {
  const fakeHome = path.join(os.tmpdir(), 'hf-fake-home');
  assert.equal(
    getDefaultHfCacheDir({}, fakeHome),
    path.resolve(fakeHome, '.cache', 'huggingface', 'hub')
  );
  assert.equal(
    getDefaultHfCacheDir({ XDG_CACHE_HOME: '/tmp/xdg' }, fakeHome),
    path.resolve('/tmp/xdg', 'huggingface', 'hub')
  );
  assert.equal(
    getDefaultHfCacheDir({ XDG_CACHE_HOME: '/tmp/xdg', HF_HOME: '/tmp/hfhome' }, fakeHome),
    path.resolve('/tmp/hfhome', 'hub')
  );
  assert.equal(
    getDefaultHfCacheDir(
      { HF_HOME: '/tmp/hfhome', HUGGINGFACE_HUB_CACHE: '/tmp/legacy-hub' },
      fakeHome
    ),
    path.resolve('/tmp/legacy-hub')
  );
  assert.equal(
    getDefaultHfCacheDir(
      { HUGGINGFACE_HUB_CACHE: '/tmp/legacy-hub', HF_HUB_CACHE: '/tmp/direct-hub' },
      fakeHome
    ),
    path.resolve('/tmp/direct-hub')
  );

  assert.equal(hfRepoFolderName('Qwen/Qwen2.5-7B'), 'models--Qwen--Qwen2.5-7B');
  assert.equal(hfRepoFolderName('gpt2'), 'models--gpt2');

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-cache-'));
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  try {
    // ConfigStore migration from legacy Downloads/hf_models vs custom dir preservation
    const legacyDir = path.join(tmp, 'Downloads', 'hf_models');
    const newDefaultDir = path.join(tmp, '.cache', 'huggingface', 'hub');
    const cfgLegacyPath = path.join(tmp, 'cfg-legacy.json');
    fs.writeFileSync(
      cfgLegacyPath,
      JSON.stringify({ download_dir: legacyDir, hf_token: 'hf_keep' }),
      'utf8'
    );
    const migratedStore = new ConfigStore(cfgLegacyPath, newDefaultDir, [legacyDir]);
    assert.equal(migratedStore.publicDict().download_dir, path.resolve(newDefaultDir));
    assert.equal(migratedStore.publicDict().default_download_dir, path.resolve(newDefaultDir));
    assert.equal(migratedStore.getInternal().hf_token, 'hf_keep');
    const savedMigrated = JSON.parse(fs.readFileSync(cfgLegacyPath, 'utf8'));
    assert.equal(savedMigrated.config_version, 2);
    assert.equal(savedMigrated.download_dir, path.resolve(newDefaultDir));

    const customDir = path.join(tmp, 'my-custom-models');
    const cfgCustomPath = path.join(tmp, 'cfg-custom.json');
    fs.writeFileSync(cfgCustomPath, JSON.stringify({ download_dir: customDir }), 'utf8');
    const preservedStore = new ConfigStore(cfgCustomPath, newDefaultDir, [legacyDir]);
    assert.equal(preservedStore.publicDict().download_dir, path.resolve(customDir));

    // inspectHfModel returns commit_sha and per-file etag
    const info = await inspectHfModel({
      repoId: 'Qwen/Qwen2.5-7B',
      endpoint: hubBase,
    });
    assert.equal(info.commit_sha, state.commitSha);
    const byPath = new Map(info.files.map((f) => [f.path, f]));
    assert.equal(byPath.get('config.json').etag, state.cfgOid);
    assert.equal(byPath.get('tokenizer/vocab.txt').etag, state.vocabOid);
    assert.equal(byPath.get('model-Q4_K_M.gguf').etag, state.weightsSha256);

    const waitStatus = async (mgr, id, targets) => {
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        const cur = mgr.listTasks().find((t) => t.id === id);
        if (cur && targets.includes(cur.status)) return cur;
        await new Promise((r) => setTimeout(r, 25));
      }
      throw new Error(`Timed out waiting for ${targets.join('/')}`);
    };

    // Full hf_cache download: models--Qwen--Qwen2.5-7B/{blobs,refs,snapshots/<commitSha>}
    const cacheRoot = path.join(tmp, 'hf-hub');
    const storePath = path.join(tmp, 'tasks.json');
    const mgr = new DownloadManager({ storePath, multipartMinBytes: 4096 });
    const t1 = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      commitSha: info.commit_sha,
      files: info.files,
      downloadDir: cacheRoot,
    });
    const d1 = await waitStatus(mgr, t1.id, ['completed', 'error']);
    assert.equal(d1.status, 'completed', d1.error);

    const repoDir = path.join(cacheRoot, 'models--Qwen--Qwen2.5-7B');
    const snapDir = path.join(repoDir, 'snapshots', state.commitSha);
    assert.equal(fs.readFileSync(path.join(repoDir, 'refs', 'main'), 'utf8'), state.commitSha);

    const cfgPtr = path.join(snapDir, 'config.json');
    const vocabPtr = path.join(snapDir, 'tokenizer', 'vocab.txt');
    const ggufPtr = path.join(snapDir, 'model-Q4_K_M.gguf');
    assert.equal(fs.readFileSync(cfgPtr, 'utf8'), '{"model_type":"qwen"}');
    assert.equal(fs.readFileSync(vocabPtr, 'utf8'), 'hello\nworld');
    assert.deepEqual(fs.readFileSync(ggufPtr), state.weightsBlob);

    if (process.platform !== 'win32') {
      assert.equal(fs.lstatSync(cfgPtr).isSymbolicLink(), true);
      assert.equal(fs.readlinkSync(cfgPtr), path.join('..', '..', 'blobs', state.cfgOid));
      assert.equal(
        fs.readlinkSync(vocabPtr),
        path.join('..', '..', '..', 'blobs', state.vocabOid)
      );
      assert.equal(fs.readlinkSync(ggufPtr), path.join('..', '..', 'blobs', state.weightsSha256));
    }

    // Second revision reusing identical blob hits cache without re-downloading
    const t2 = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'v1.0',
      commitSha: state.v1CommitSha,
      cacheRevision: 'v1.0',
      files: [byPath.get('config.json')],
      downloadDir: cacheRoot,
    });
    const d2 = await waitStatus(mgr, t2.id, ['completed', 'error']);
    assert.equal(d2.status, 'completed', d2.error);
    assert.equal(
      state.hfHits.get(`/Qwen/Qwen2.5-7B/resolve/${state.v1CommitSha}/config.json`) || 0,
      0
    );
    assert.equal(fs.readFileSync(path.join(repoDir, 'refs', 'v1.0'), 'utf8'), state.v1CommitSha);
    assert.equal(
      fs.readFileSync(path.join(repoDir, 'snapshots', state.v1CommitSha, 'config.json'), 'utf8'),
      '{"model_type":"qwen"}'
    );

    // Corrupted blob is detected via SHA-256 and repaired cleanly
    const ggufBlob = path.join(repoDir, 'blobs', state.weightsSha256);
    if (fs.existsSync(ggufBlob)) {
      fs.writeFileSync(ggufBlob, Buffer.alloc(state.weightsBlob.length, 0));
    } else {
      fs.writeFileSync(ggufPtr, Buffer.alloc(state.weightsBlob.length, 0));
    }
    const tRepair = mgr.startDownload({
      repoId: 'Qwen/Qwen2.5-7B',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      commitSha: state.commitSha,
      files: [byPath.get('model-Q4_K_M.gguf')],
      downloadDir: cacheRoot,
    });
    const dRepair = await waitStatus(mgr, tRepair.id, ['completed', 'error']);
    assert.equal(dRepair.status, 'completed', dRepair.error);
    assert.equal(await computeFileSha256(ggufPtr), state.weightsSha256);

    // Concurrent duplicate etag files in same task do not collide
    const tDup = mgr.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      commitSha: state.commitSha,
      files: [
        { path: 'dup1.txt', size: 17, etag: state.dupOid },
        { path: 'dup2.txt', size: 17, etag: state.dupOid },
      ],
      downloadDir: cacheRoot,
      maxConcurrentFiles: 2,
      threadsPerFile: 1,
    });
    const dDup = await waitStatus(mgr, tDup.id, ['completed', 'error']);
    assert.equal(dDup.status, 'completed', dDup.error);
    const dupSnap = path.join(cacheRoot, 'models--Qwen--Parallel', 'snapshots', state.commitSha);
    assert.equal(fs.readFileSync(path.join(dupSnap, 'dup1.txt'), 'utf8'), 'DUPLICATE_CONTENT');
    assert.equal(fs.readFileSync(path.join(dupSnap, 'dup2.txt'), 'utf8'), 'DUPLICATE_CONTENT');

    // Pause / resume across DownloadManager restart preserves hf_cache paths
    const slowSize = state.weightsBlob.length;
    const tSlow = mgr.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      commitSha: state.commitSha,
      files: [{ path: 'slow.bin', size: slowSize, sha256: state.weightsSha256, etag: state.weightsSha256 }],
      downloadDir: cacheRoot,
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    await new Promise((r) => setTimeout(r, 90));
    mgr.shutdown();
    await new Promise((r) => setTimeout(r, 60));

    const mgr2 = new DownloadManager({ storePath, multipartMinBytes: 4096 });
    const reloaded = mgr2.listTasks().find((t) => t.id === tSlow.id);
    assert.ok(reloaded);
    assert.equal(reloaded.status, 'paused');
    mgr2.resume(tSlow.id);
    const dSlow = await waitStatus(mgr2, tSlow.id, ['completed', 'error']);
    assert.equal(dSlow.status, 'completed', dSlow.error);
    assert.equal(
      await computeFileSha256(
        path.join(cacheRoot, 'models--Qwen--Parallel', 'snapshots', state.commitSha, 'slow.bin')
      ),
      state.weightsSha256
    );
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Splash (macOS) hardware-aware adaptation, card suffixes, and DFlash2 companion', () => {
  // Card suffix handling for -Splash / -Splash-4bit
  assert.deepEqual(
    extractCardVersions(
      '[`4bit`](https://huggingface.co/Duckets/Qwen4-35B-A3B-Splash-4bit) ' +
        '[`Splash`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-Splash)',
      'nokeepai/Qwen4-35B-A3B-Unbound'
    ),
    [
      { repo_id: 'Duckets/Qwen4-35B-A3B-Splash-4bit', label: '4bit' },
      { repo_id: 'incoai/Qwen3.6-35B-A3B-Splash', label: 'Splash' },
    ]
  );

  const splashGgufFiles = [
    { path: '.gitattributes', size: 2000 },
    { path: 'README.md', size: 12000 },
    { path: 'LICENSE', size: 11544 },
    { path: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', size: 11e9 },
    { path: 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf', size: 8e9 },
    { path: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', size: 20e9 },
    { path: 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', size: 11e9 },
    { path: 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf', size: 40e9 },
    { path: 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf', size: 22e9 },
    { path: 'BF16/Qwen4-35B-A3B-BF16-00001-of-00001.gguf', size: 70e9 },
    { path: 'MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf', size: 431e6 },
    { path: 'engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file', size: 11e9 },
    { path: 'imatrix_unsloth.gguf_file', size: 389e6 },
    { path: 'mmproj-F16.gguf', size: 899e6 },
    { path: 'mmproj-BF16.gguf', size: 902e6 },
  ];

  const m4Max48 = {
    is_apple_silicon: true,
    apple_silicon_gen: 4,
    unified_memory: true,
    ram_gb: 48,
    gpu_vendor: 'apple',
    gpu_name: 'Apple M4 Max',
    summary: 'Apple M4 Max · 48 GB 统一内存',
  };
  const sp48 = analyzeModelAdaptation('unsloth/Qwen4-35B-A3B-GGUF', splashGgufFiles, m4Max48);
  assert.equal(sp48.family, 'splash');
  assert.equal(sp48.compatible, true);
  assert.equal(sp48.warning, null);
  assert.equal(sp48.cli_mode, 'gguf');
  assert.equal(sp48.groups.find((g) => g.id === 'main').recommendedId, 'UD-Q4_K_M');
  assert.ok(sp48.recommended_files.includes('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'));
  assert.ok(sp48.recommended_files.includes('mmproj-BF16.gguf'));
  assert.ok(!sp48.recommended_files.includes('mmproj-F16.gguf'));
  assert.ok(!sp48.recommended_files.includes('MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf'));
  assert.ok(!sp48.recommended_files.includes('engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file'));
  assert.ok(!sp48.recommended_files.includes('imatrix_unsloth.gguf_file'));
  assert.equal(sp48.companion_repo.kind, 'draft');
  assert.equal(sp48.companion_repo.repo_id, 'incoai/Qwen4-35B-A3B-DFlash2');

  const m4_24 = { ...m4Max48, ram_gb: 24, gpu_name: 'Apple M4', summary: 'Apple M4 · 24 GB 统一内存' };
  const sp24 = analyzeModelAdaptation('unsloth/Qwen4-35B-A3B-GGUF', splashGgufFiles, m4_24);
  assert.equal(sp24.compatible, true);
  assert.equal(sp24.groups.find((g) => g.id === 'main').recommendedId, 'UD-IQ2_XXS');

  const m2_32 = {
    ...m4Max48,
    apple_silicon_gen: 2,
    ram_gb: 32,
    gpu_name: 'Apple M2 Max',
    summary: 'Apple M2 Max · 32 GB 统一内存',
  };
  const spM2 = analyzeModelAdaptation('unsloth/Qwen4-35B-A3B-GGUF', splashGgufFiles, m2_32);
  assert.equal(spM2.compatible, false);
  assert.ok(spM2.warning.includes('M3'));

  const win4090 = {
    is_apple_silicon: false,
    apple_silicon_gen: null,
    unified_memory: false,
    ram_gb: 32,
    vram_gb: 24,
    gpu_vendor: 'nvidia',
    gpu_name: 'NVIDIA GeForce RTX 4090',
    summary: 'NVIDIA GeForce RTX 4090 (24 GB VRAM) · 32 GB 内存',
  };
  const spWin = analyzeModelAdaptation('unsloth/Qwen4-35B-A3B-GGUF', splashGgufFiles, win4090);
  assert.equal(spWin.compatible, false);
  assert.ok(spWin.warning.includes('Apple Silicon'));
  assert.equal(spWin.groups.find((g) => g.id === 'main').recommendedId, 'UD-Q4_K_M');

  // Splash MLX & splash-prep.json repos
  const mlxFiles = [
    { path: 'config.json', size: 4000 },
    { path: 'model-00001-of-00007.safetensors', size: 22e9 },
    { path: 'tokenizer.json', size: 13e6 },
  ];
  const spMlx = analyzeModelAdaptation('mlx-community/Qwen4-35B-A3B-4bit', mlxFiles, m4Max48);
  assert.equal(spMlx.family, 'splash');
  assert.equal(spMlx.compatible, true);
  assert.equal(spMlx.cli_mode, 'mlx');
  assert.equal(spMlx.companion_repo.repo_id, 'incoai/Qwen4-35B-A3B-DFlash2');

  const prepFiles = [...mlxFiles, { path: 'splash-prep.json', size: 2336 }];
  const spPrep = analyzeModelAdaptation('Duckets/Qwen4-35B-A3B-Splash-4bit', prepFiles, m4Max48);
  assert.equal(spPrep.family, 'splash');
  assert.equal(spPrep.cli_mode, 'mlx');
  assert.equal(spPrep.companion_repo.repo_id, 'incoai/Qwen4-35B-A3B-DFlash2');

  // Legacy Splash manifest.json prebuilt package
  const legacyPkgFiles = [
    { path: 'manifest.json', size: 11914 },
    { path: 'layout.json', size: 255855 },
    { path: 'target/layer-0.bin', size: 475e6 },
    { path: 'draft/model.bin', size: 273e6 },
    { path: 'vision/model.bin', size: 900e6 },
    { path: 'tokenizer/tokenizer.json', size: 19e6 },
  ];
  const spLegacy = analyzeModelAdaptation('incoai/Qwen3.6-35B-A3B-Splash', legacyPkgFiles, m4Max48);
  assert.equal(spLegacy.family, 'splash');
  assert.ok(spLegacy.warning.includes('弃用'));
  assert.equal(spLegacy.companion_repo.kind, 'replacement');
  assert.equal(spLegacy.companion_repo.repo_id, 'mlx-community/Qwen3.6-35B-A3B-4bit');

  // Non-Splash repo & DFlash2 draft-only repo return null
  assert.equal(
    analyzeModelAdaptation(
      'Qwen/Qwen2.5-7B',
      [{ path: 'model-Q4_K_M.gguf', size: 4e9 }],
      m4Max48
    ),
    null
  );
  assert.equal(
    analyzeModelAdaptation(
      'incoai/Qwen4-35B-A3B-DFlash2',
      [
        { path: 'config.json', size: 2072 },
        { path: 'model.safetensors', size: 790e6 },
      ],
      m4Max48
    ),
    null
  );
});

test('progress stability: pinned commit_sha resists mutable main updates, fails fast on size shrink, resumes .mpart at threads=1, and tolerates >5 drops with progress', async () => {
  const { state, hubBase, cdnSrv, hubSrv } = await startMockServers();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-prog-'));
  try {
    const snapshots = [];
    const mgr = new DownloadManager({
      multipartMinBytes: 4096,
      onChange: (tasks) => {
        for (const t of tasks) {
          snapshots.push({ id: t.id, status: t.status, downloaded: t.downloaded_bytes });
        }
      },
    });
    const size = state.weightsBlob.length;
    const waitStatus = async (id, targets) => {
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        const cur = mgr.listTasks().find((t) => t.id === id);
        if (cur && targets.includes(cur.status)) return cur;
        await new Promise((r) => setTimeout(r, 25));
      }
      throw new Error(`Timed out waiting for ${targets.join('/')}`);
    };

    // Scenario 1: Pinned commit_sha downloads exact file even when mutable `main` mutated size
    const tPinned = mgr.startDownload({
      repoId: 'Qwen/Drift',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      commitSha: state.commitSha,
      files: [{ path: 'model.bin', size, sha256: state.weightsSha256, etag: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'pinned'),
      maxConcurrentFiles: 1,
      threadsPerFile: 1,
    });
    const dPinned = await waitStatus(tPinned.id, ['completed', 'error']);
    assert.equal(dPinned.status, 'completed', dPinned.error);
    assert.equal(state.hfHits.get('/Qwen/Drift/resolve/main/model.bin') || 0, 0);
    assert.equal(
      await computeFileSha256(
        path.join(tmp, 'pinned', 'models--Qwen--Drift', 'snapshots', state.commitSha, 'model.bin')
      ),
      state.weightsSha256
    );

    // Scenario 2: Flat / unpinned download fails fast on remote size shrink without looping or wiping .part
    state.shrunkHits = 0;
    const partSeed = path.join(tmp, 'shrink', 'Qwen--Drift', 'model.bin.part');
    fs.mkdirSync(path.dirname(partSeed), { recursive: true });
    fs.writeFileSync(partSeed, state.weightsBlob.subarray(0, 1024));
    const tShrink = mgr.startDownload({
      repoId: 'Qwen/Drift',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'model.bin', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'shrink'),
      maxConcurrentFiles: 1,
      threadsPerFile: 1,
    });
    const dShrink = await waitStatus(tShrink.id, ['completed', 'error']);
    assert.equal(dShrink.status, 'error');
    assert.ok(dShrink.error.includes('远端文件大小已变更'), dShrink.error);
    assert.equal(state.shrunkHits, 1);
    assert.equal(fs.existsSync(partSeed), true);

    // Scenario 3: 4-thread .mpart download paused and resumed at threadsPerFile=1 never regresses progress
    const tMpart = mgr.startDownload({
      repoId: 'Qwen/Parallel',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'slow.bin', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'mpart-1'),
      maxConcurrentFiles: 1,
      threadsPerFile: 4,
    });
    await new Promise((r) => setTimeout(r, 90));
    mgr.pause(tMpart.id);
    const pMpart = await waitStatus(tMpart.id, ['paused', 'completed', 'error']);
    assert.equal(pMpart.status, 'paused', pMpart.error);
    const pausedBytes = pMpart.downloaded_bytes;
    assert.ok(pausedBytes > 0);

    snapshots.length = 0;
    mgr.resume(tMpart.id, { threadsPerFile: 1 });
    const dMpart = await waitStatus(tMpart.id, ['completed', 'error']);
    assert.equal(dMpart.status, 'completed', dMpart.error);
    const resumedSnaps = snapshots.filter((s) => s.id === tMpart.id);
    assert.ok(resumedSnaps.length > 0);
    assert.ok(resumedSnaps.every((s) => s.downloaded >= pausedBytes));
    assert.equal(
      await computeFileSha256(path.join(tmp, 'mpart-1', 'Qwen--Parallel', 'slow.bin')),
      state.weightsSha256
    );

    // Scenario 4: Single-stream tolerates >5 TCP drops while forward progress is made
    state.multiDrops = 0;
    const tDrop = mgr.startDownload({
      repoId: 'Qwen/MultiDrop',
      source: 'huggingface',
      endpoint: hubBase,
      revision: 'main',
      files: [{ path: 'drop.bin', size, sha256: state.weightsSha256 }],
      downloadDir: path.join(tmp, 'drop'),
      maxConcurrentFiles: 1,
      threadsPerFile: 1,
    });
    const dDrop = await waitStatus(tDrop.id, ['completed', 'error']);
    assert.equal(dDrop.status, 'completed', dDrop.error);
    assert.equal(state.multiDrops, 6);
    assert.equal(
      await computeFileSha256(path.join(tmp, 'drop', 'Qwen--MultiDrop', 'drop.bin')),
      state.weightsSha256
    );
  } finally {
    cdnSrv.close();
    hubSrv.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

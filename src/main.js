'use strict';

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFile, spawn } = require('node:child_process');
const { app, BrowserWindow, dialog, ipcMain, shell } = require('electron');
const {
  DEFAULT_HF_ENDPOINT,
  DEFAULT_MODELSCOPE_BASE,
  GITHUB_REPO,
  HttpRequestError,
  ConfigStore,
  DownloadManager,
  analyzeModelAdaptation,
  checkForUpdates,
  checkModelscopeMirror,
  detectHardware,
  downloadUpdateAsset,
  fetchModelscopeFiles,
  getDefaultHfCacheDir,
  inspectHfModel,
  parseHfInput,
} = require('./core');

let mainWindow = null;
let configStore = null;
let downloadManager = null;
let cachedHardware = null;
let cachedUpdateInfo = null;
let updateInFlight = false;

function sendUpdateStatus(payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('update:status', payload);
  }
}

function execFilePromise(cmd, args) {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, (err, stdout, stderr) => {
      if (err) reject(new Error(stderr?.trim() || err.message));
      else resolve(stdout);
    });
  });
}

function resolveMacAppBundle() {
  const m = process.execPath.match(/^(.*?\.app)(?:\/Contents\/|$)/);
  return m ? m[1] : null;
}

function canSelfReplaceMacApp(dstApp) {
  if (!app.isPackaged || !dstApp || !dstApp.endsWith('.app')) return false;
  if (dstApp.startsWith('/Volumes/')) return false;
  try {
    fs.accessSync(path.dirname(dstApp), fs.constants.W_OK);
    return fs.existsSync(dstApp);
  } catch {
    return false;
  }
}

async function getHardwareInfo(forceRefresh = false) {
  if (!cachedHardware || forceRefresh) {
    cachedHardware = await detectHardware();
  }
  return cachedHardware;
}

function formatError(err) {
  if (err instanceof HttpRequestError) {
    if (err.status === 401 || err.status === 403) {
      return `访问受限 (HTTP ${err.status})，若是私有或 Gated 模型请在设置中配置 HF Token 并确认已在官网同意协议。`;
    }
    if (err.status === 404) {
      return '未找到该模型或指定分支，请检查链接、版本号或仓库权限。';
    }
  }
  return err?.message || String(err);
}

function createWindow() {
  const isMac = process.platform === 'darwin';
  mainWindow = new BrowserWindow({
    width: 960,
    height: 740,
    minWidth: 720,
    minHeight: 560,
    title: 'HF Model Downloader',
    titleBarStyle: isMac ? 'hiddenInset' : 'default',
    trafficLightPosition: isMac ? { x: 16, y: 18 } : undefined,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) {
      shell.openExternal(url);
    }
    return { action: 'deny' };
  });

  mainWindow.webContents.on('will-navigate', (event, url) => {
    if (/^https?:\/\//i.test(url)) {
      event.preventDefault();
      shell.openExternal(url);
    }
  });

  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'));
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

function registerIpc() {
  ipcMain.handle('config:get', () => configStore.publicDict());
  ipcMain.handle('config:update', (_event, patch) => configStore.update(patch));

  ipcMain.handle('dialog:pickDir', async () => {
    const cfg = configStore.getInternal();
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择默认下载目录',
      defaultPath: fs.existsSync(cfg.download_dir) ? cfg.download_dir : os.homedir(),
      properties: ['openDirectory', 'createDirectory'],
    });
    if (res.canceled || !res.filePaths.length) {
      return { ok: false, cancelled: true };
    }
    return { ok: true, path: res.filePaths[0] };
  });

  ipcMain.handle('shell:openDir', async (_event, targetPath) => {
    const cfg = configStore.getInternal();
    const root = path.resolve(cfg.download_dir);
    const dest = path.resolve(targetPath || root);
    const allowedRoots = [root];
    if (downloadManager) {
      for (const t of downloadManager.listTasks()) {
        if (t && t.target_dir) allowedRoots.push(path.resolve(t.target_dir));
      }
    }
    const isAllowed = allowedRoots.some((base) => {
      const rel = path.relative(base, dest);
      return dest === base || (rel && !rel.startsWith('..') && !path.isAbsolute(rel));
    });
    if (!isAllowed) {
      throw new Error('只能打开配置的下载目录或历史任务目录');
    }
    if (!targetPath) {
      fs.mkdirSync(dest, { recursive: true });
    }
    const errMsg = await shell.openPath(dest);
    if (errMsg) throw new Error(errMsg);
    return { ok: true };
  });

  ipcMain.handle('hardware:get', (_event, forceRefresh = false) =>
    getHardwareInfo(Boolean(forceRefresh))
  );

  ipcMain.handle('model:inspect', async (_event, { input, revision = null }) => {
    try {
      const { repoId, revision: urlRev } = parseHfInput(input);
      const cfg = configStore.getInternal();
      const endpoint = configStore.activeHfEndpoint();
      const [result, hardware] = await Promise.all([
        inspectHfModel({
          repoId,
          endpoint,
          token: cfg.hf_token,
          revision: revision || urlRev,
        }),
        getHardwareInfo(),
      ]);
      result.source = cfg.use_hf_mirror ? 'hf-mirror' : 'huggingface';
      result.hardware = hardware;
      result.adaptation = analyzeModelAdaptation(result.repo_id, result.files, hardware);
      return result;
    } catch (err) {
      throw new Error(formatError(err));
    }
  });

  ipcMain.handle('model:checkModelscope', async (_event, { repoId }) => {
    return checkModelscopeMirror(repoId, DEFAULT_MODELSCOPE_BASE);
  });

  ipcMain.handle('model:modelscopeFiles', async (_event, { repoId, revision = null }) => {
    try {
      const [res, hardware] = await Promise.all([
        fetchModelscopeFiles(repoId, revision, DEFAULT_MODELSCOPE_BASE),
        getHardwareInfo(),
      ]);
      res.hardware = hardware;
      res.adaptation = analyzeModelAdaptation(res.repo_id, res.files, hardware);
      return res;
    } catch (err) {
      throw new Error(formatError(err));
    }
  });

  ipcMain.handle(
    'download:start',
    (_event, { repoId, source, revision, commitSha = '', cacheRepoId = '', cacheRevision = '', files }) => {
      const cfg = configStore.getInternal();
      let endpoint = DEFAULT_HF_ENDPOINT;
      if (source === 'modelscope') {
        endpoint = DEFAULT_MODELSCOPE_BASE;
      } else if (source === 'hf-mirror') {
        endpoint = cfg.hf_mirror_url;
      }
      return downloadManager.startDownload({
        repoId,
        source,
        endpoint,
        revision,
        commitSha,
        cacheRepoId,
        cacheRevision,
        files,
        downloadDir: cfg.download_dir,
        token: cfg.hf_token,
        maxConcurrentFiles: cfg.max_concurrent_files,
        threadsPerFile: cfg.threads_per_file,
      });
    }
  );

  ipcMain.handle('download:list', () => downloadManager.listTasks());
  ipcMain.handle('download:pause', (_event, taskId) => downloadManager.pause(taskId));
  ipcMain.handle('download:resume', (_event, taskId) => {
    const cfg = configStore.getInternal();
    return downloadManager.resume(taskId, {
      token: cfg.hf_token,
      maxConcurrentFiles: cfg.max_concurrent_files,
      threadsPerFile: cfg.threads_per_file,
    });
  });
  ipcMain.handle('download:cancel', (_event, taskId) => downloadManager.cancel(taskId));
  ipcMain.handle('download:remove', (_event, taskId) => downloadManager.remove(taskId));

  ipcMain.handle('app:version', () => app.getVersion());

  ipcMain.handle('update:check', async () => {
    const info = await checkForUpdates({ currentVersion: app.getVersion() });
    cachedUpdateInfo = info;
    return info;
  });

  ipcMain.handle('update:openRelease', async (_event, url) => {
    const target = String(url || '');
    if (target.startsWith(`https://github.com/${GITHUB_REPO}`)) {
      await shell.openExternal(target);
      return { ok: true };
    }
    throw new Error('无效的 Release 地址');
  });

  ipcMain.handle('update:install', async () => {
    if (updateInFlight) {
      throw new Error('正在下载更新，请稍候');
    }
    if (!cachedUpdateInfo || !cachedUpdateInfo.has_update) {
      cachedUpdateInfo = await checkForUpdates({ currentVersion: app.getVersion() });
    }
    if (!cachedUpdateInfo.has_update || !cachedUpdateInfo.asset) {
      throw new Error('当前已是最新版本或未找到适配当前系统的安装包');
    }

    const asset = cachedUpdateInfo.asset;
    const updateDir = path.join(os.tmpdir(), 'hf-model-downloader-update');
    const destPath = path.join(updateDir, path.basename(asset.name));

    updateInFlight = true;
    try {
      sendUpdateStatus({
        stage: 'downloading',
        percent: 0,
        downloaded: 0,
        total: asset.size || 0,
      });

      await downloadUpdateAsset({
        url: asset.url,
        destPath,
        expectedSize: asset.size || 0,
        expectedSha256: asset.sha256 || '',
        onProgress: (p) => {
          sendUpdateStatus({ stage: 'downloading', ...p });
        },
      });

      sendUpdateStatus({ stage: 'verifying', percent: 100 });

      if (process.platform === 'darwin') {
        const dstApp = resolveMacAppBundle();
        if (canSelfReplaceMacApp(dstApp)) {
          sendUpdateStatus({ stage: 'installing' });
          const mntDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hf-upd-mnt-'));
          try {
            await execFilePromise('hdiutil', [
              'attach',
              '-nobrowse',
              '-readonly',
              '-mountpoint',
              mntDir,
              destPath,
            ]);
            const appEntry = fs.readdirSync(mntDir).find((n) => n.endsWith('.app'));
            if (!appEntry) {
              throw new Error('更新镜像中未找到 .app 程序');
            }
            const srcApp = path.join(mntDir, appEntry);
            const script = [
              'PID="$1"; MNT="$2"; SRC="$3"; DST="$4"; DMG="$5"',
              'while kill -0 "$PID" 2>/dev/null; do sleep 0.3; done',
              'TMP="${DST}.new.$$"',
              'OLD="${DST}.old.$$"',
              'rm -rf "$TMP" "$OLD"',
              'ditto "$SRC" "$TMP" && mv "$DST" "$OLD" && mv "$TMP" "$DST"',
              'RC=$?',
              'if [ $RC -eq 0 ]; then rm -rf "$OLD"; xattr -cr "$DST" 2>/dev/null || true; open -n "$DST"; else [ -d "$OLD" ] && mv "$OLD" "$DST"; fi',
              'hdiutil detach "$MNT" -force >/dev/null 2>&1 || true',
              'rmdir "$MNT" >/dev/null 2>&1 || true',
              'rm -f "$DMG" >/dev/null 2>&1 || true',
            ].join('; ');
            const child = spawn(
              '/bin/sh',
              ['-c', script, 'updater', String(process.pid), mntDir, srcApp, dstApp, destPath],
              { detached: true, stdio: 'ignore' }
            );
            child.unref();
            setTimeout(() => app.quit(), 150);
            return { ok: true, mode: 'self_replace' };
          } catch (err) {
            await execFilePromise('hdiutil', ['detach', mntDir, '-force']).catch(() => {});
            fs.rmSync(mntDir, { recursive: true, force: true });
            throw err;
          }
        }
        await shell.openPath(destPath);
        sendUpdateStatus({ stage: 'opened', path: destPath });
        return { ok: true, mode: 'opened_installer', path: destPath };
      }

      if (process.platform === 'win32') {
        sendUpdateStatus({ stage: 'installing' });
        const child = spawn(destPath, [], { detached: true, stdio: 'ignore' });
        child.unref();
        setTimeout(() => app.quit(), 250);
        return { ok: true, mode: 'launched_installer', path: destPath };
      }

      await shell.openPath(destPath);
      sendUpdateStatus({ stage: 'opened', path: destPath });
      return { ok: true, mode: 'opened_installer', path: destPath };
    } catch (err) {
      sendUpdateStatus({ stage: 'error', error: err.message || String(err) });
      throw err;
    } finally {
      updateInFlight = false;
    }
  });
}

app.whenReady().then(() => {
  const cfgPath = path.join(app.getPath('userData'), 'config.json');
  const tasksPath = path.join(app.getPath('userData'), 'tasks.json');
  const defaultDlDir = getDefaultHfCacheDir();
  const legacyDlDir = path.join(app.getPath('downloads'), 'hf_models');
  configStore = new ConfigStore(cfgPath, defaultDlDir, [legacyDlDir]);
  downloadManager = new DownloadManager({
    storePath: tasksPath,
    onChange: (tasks) => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send('tasks:update', tasks);
      }
    },
  });

  registerIpc();
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('before-quit', () => {
  if (downloadManager) downloadManager.shutdown();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

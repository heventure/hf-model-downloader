'use strict';

const path = require('node:path');
const { app, BrowserWindow, dialog, ipcMain, shell } = require('electron');
const {
  DEFAULT_HF_ENDPOINT,
  DEFAULT_MODELSCOPE_BASE,
  HttpRequestError,
  ConfigStore,
  DownloadManager,
  analyzeModelAdaptation,
  checkModelscopeMirror,
  detectHardware,
  fetchModelscopeFiles,
  inspectHfModel,
  parseHfInput,
} = require('./core');

let mainWindow = null;
let configStore = null;
let downloadManager = null;
let cachedHardware = null;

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
      defaultPath: cfg.download_dir,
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
    const rel = path.relative(root, dest);
    if (dest !== root && (rel.startsWith('..') || path.isAbsolute(rel))) {
      throw new Error('只能打开配置的下载目录及其子目录');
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

  ipcMain.handle('download:start', (_event, { repoId, source, revision, files }) => {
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
      files,
      downloadDir: cfg.download_dir,
      token: cfg.hf_token,
      maxConcurrentFiles: cfg.max_concurrent_files,
      threadsPerFile: cfg.threads_per_file,
    });
  });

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
}

app.whenReady().then(() => {
  const cfgPath = path.join(app.getPath('userData'), 'config.json');
  const tasksPath = path.join(app.getPath('userData'), 'tasks.json');
  const defaultDlDir = path.join(app.getPath('downloads'), 'hf_models');
  configStore = new ConfigStore(cfgPath, defaultDlDir);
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

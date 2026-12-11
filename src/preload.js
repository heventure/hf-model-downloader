'use strict';

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('hfApi', {
  platform: process.platform,
  getConfig: () => ipcRenderer.invoke('config:get'),
  updateConfig: (patch) => ipcRenderer.invoke('config:update', patch),
  pickDir: () => ipcRenderer.invoke('dialog:pickDir'),
  openDir: (targetPath) => ipcRenderer.invoke('shell:openDir', targetPath),
  getHardware: (forceRefresh = false) => ipcRenderer.invoke('hardware:get', forceRefresh),
  inspectModel: (payload) => ipcRenderer.invoke('model:inspect', payload),
  checkModelscope: (payload) => ipcRenderer.invoke('model:checkModelscope', payload),
  fetchModelscopeFiles: (payload) => ipcRenderer.invoke('model:modelscopeFiles', payload),
  startDownload: (payload) => ipcRenderer.invoke('download:start', payload),
  listTasks: () => ipcRenderer.invoke('download:list'),
  pauseTask: (id) => ipcRenderer.invoke('download:pause', id),
  resumeTask: (id) => ipcRenderer.invoke('download:resume', id),
  cancelTask: (id) => ipcRenderer.invoke('download:cancel', id),
  removeTask: (id) => ipcRenderer.invoke('download:remove', id),
  getVersion: () => ipcRenderer.invoke('app:version'),
  checkUpdate: () => ipcRenderer.invoke('update:check'),
  installUpdate: () => ipcRenderer.invoke('update:install'),
  openReleaseUrl: (url) => ipcRenderer.invoke('update:openRelease', url),
  onUpdateStatus: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on('update:status', handler);
    return () => ipcRenderer.removeListener('update:status', handler);
  },
  onTasksUpdate: (callback) => {
    const handler = (_event, tasks) => callback(tasks);
    ipcRenderer.on('tasks:update', handler);
    return () => ipcRenderer.removeListener('tasks:update', handler);
  },
});

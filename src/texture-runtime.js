import * as webglBackend from './strategies/webgl-backend.js';

/** @type {import('./texture-backend-contract.js').TextureBackend} */
let activeBackend = webglBackend;

/** @type {Promise<typeof import('./strategies/webgpu-backend.js')> | null} */
let webgpuBackendPromise = null;

async function loadWebGpuBackend() {
  if (!webgpuBackendPromise) {
    webgpuBackendPromise = import('./strategies/webgpu-backend.js').catch((err) => {
      webgpuBackendPromise = null;
      throw err;
    });
  }
  return webgpuBackendPromise;
}

/**
 * @param {import('./texture-backend-contract.js').TextureBackend} backend
 */
export function useTextureBackend(backend) {
  activeBackend = backend;
}

export function getTextureBackend() {
  return activeBackend;
}

export class Canvas {
  constructor(w, h, clearColor) {
    if (typeof activeBackend.acquireCanvas === 'function') {
      return activeBackend.acquireCanvas(w, h, clearColor);
    }
    const Impl = activeBackend.Canvas;
    return new Impl(w, h, clearColor);
  }
}

export function releaseCanvas(canvas) {
  if (typeof activeBackend.releaseCanvas === 'function') {
    activeBackend.releaseCanvas(canvas);
  }
}

export async function init(api = 'webgl2', params = {}) {
  if (api === 'webgpu') {
    const webgpu = await loadWebGpuBackend();
    if (
      activeBackend === webgpu &&
      typeof webgpu.getWebGPUDevice === 'function' &&
      webgpu.getWebGPUDevice()
    ) {
      return activeBackend.getApi();
    }
    if (activeBackend === webglBackend && typeof webglBackend.shutdown === 'function') {
      webglBackend.shutdown();
    } else if (activeBackend !== webglBackend && typeof activeBackend.shutdownWebGPU === 'function') {
      await activeBackend.shutdownWebGPU();
    }
    await webgpu.initWebGPU();
    activeBackend = webgpu;
    return activeBackend.getApi();
  }
  if (activeBackend !== webglBackend && typeof activeBackend.shutdownWebGPU === 'function') {
    await activeBackend.shutdownWebGPU();
  }
  activeBackend = webglBackend;
  const ctx = api === 'webgl2' ? 'webgl2' : 'webgl';
  activeBackend.initGL(ctx, params);
  return activeBackend.getApi();
}

export function initGL(contextName, params) {
  if (activeBackend !== webglBackend && typeof activeBackend.shutdownWebGPU === 'function') {
    void activeBackend.shutdownWebGPU();
  }
  activeBackend = webglBackend;
  return activeBackend.initGL(contextName, params);
}

export function isTexture(texture) {
  return activeBackend.isTexture(texture);
}

export function getApi() {
  return activeBackend.getApi();
}

/** @returns {import('./gpu-types.js').GpuBackendKind} */
export function getBackendKind() {
  return activeBackend.getApi();
}

export { isGpuTextureHandle, classifyBlendOperand } from './gpu-types.js';

export function getGL() {
  return activeBackend.getGL();
}

export function getWebGPUDevice() {
  if (typeof activeBackend.getWebGPUDevice === 'function') {
    return activeBackend.getWebGPUDevice();
  }
  return null;
}

/** @param {import('./gpu-types.js').GpuTextureHandle} texture */
export function unwrapWebGPUTexture(texture) {
  if (typeof activeBackend.unwrapWebGPUTexture === 'function') {
    return activeBackend.unwrapWebGPUTexture(texture);
  }
  throw new Error('unwrapWebGPUTexture requires the WebGPU backend');
}

/** @param {import('./gpu-types.js').GpuTextureHandle} texture */
export function readWebGPUTextureSize(texture) {
  if (typeof activeBackend.readWebGPUTextureSize === 'function') {
    return activeBackend.readWebGPUTextureSize(texture);
  }
  throw new Error('readWebGPUTextureSize requires the WebGPU backend');
}

export function clearCache() {
  return activeBackend.clearCache();
}

export function disposeTextures() {
  return activeBackend.disposeTextures();
}

export function disposeTexture(texture) {
  return activeBackend.disposeTexture(texture);
}

export function hasActiveResources() {
  return typeof activeBackend.hasActiveResources === 'function'
    ? activeBackend.hasActiveResources()
    : false;
}

export function createEmptyTexture(type) {
  return activeBackend.createEmptyTexture(type);
}

export function textureToCanvas(texture, w, h, targetCanvas) {
  return activeBackend.textureToCanvas(texture, w, h, targetCanvas);
}

export async function texturesToCanvases(textures, w, h, options) {
  const batch = activeBackend.texturesToCanvases;
  if (batch) return batch(textures, w, h, options);
  const out = [];
  for (const texture of textures) {
    out.push(await activeBackend.textureToCanvas(texture, w, h));
  }
  return out;
}

export function texturesToDisplayCanvases(textures, w, h, reuseCanvases, options) {
  const batch = activeBackend.texturesToDisplayCanvases;
  if (batch) return batch(textures, w, h, reuseCanvases, options);
  return Promise.all(textures.map((texture) => activeBackend.textureToCanvas(texture, w, h)));
}

export function presentRepeatedTexture(texture, htmlCanvas, w, h, panX = 0, panY = 0, scale = 1) {
  if (typeof activeBackend.presentRepeatedTexture === 'function') {
    activeBackend.presentRepeatedTexture(texture, htmlCanvas, w, h, panX, panY, scale);
    return true;
  }
  return false;
}

export function waitForGpuPresentation() {
  const fn = activeBackend.waitForGpuPresentation;
  return fn ? fn() : Promise.resolve();
}

export function beginGpuBatch() {
  if (typeof activeBackend.beginGpuBatch === 'function') {
    activeBackend.beginGpuBatch();
  }
}

export function flushGpuBatch() {
  if (typeof activeBackend.flushGpuBatch === 'function') {
    activeBackend.flushGpuBatch();
  }
}

export function endGpuBatch() {
  if (typeof activeBackend.endGpuBatch === 'function') {
    activeBackend.endGpuBatch();
  }
}

export function flushPendingGpuDestroys() {
  if (typeof activeBackend.flushPendingGpuDestroys === 'function') {
    activeBackend.flushPendingGpuDestroys();
  }
}

export function unconfigureDisplayCanvas(htmlCanvas) {
  if (typeof activeBackend.unconfigureDisplayCanvas === 'function') {
    activeBackend.unconfigureDisplayCanvas(htmlCanvas);
  }
}

export function onDeviceLost(listener) {
  if (typeof activeBackend.onDeviceLost === 'function') {
    return activeBackend.onDeviceLost(listener);
  }
  return () => {};
}

export function createShader(vertex, fragment) {
  return activeBackend.createShader(vertex, fragment);
}

export function createBuffer() {
  return activeBackend.createBuffer();
}

export function resize(w, h) {
  return activeBackend.resize(w, h);
}

export function loadTexture(img) {
  return activeBackend.loadTexture(img);
}

export function useProgram(program) {
  return activeBackend.useProgram(program);
}

export async function shutdown() {
  const fn = activeBackend.shutdown;
  return fn ? fn() : undefined;
}

export async function shutdownWebGPU() {
  if (typeof activeBackend.shutdownWebGPU === 'function') {
    return activeBackend.shutdownWebGPU();
  }
  return shutdown();
}
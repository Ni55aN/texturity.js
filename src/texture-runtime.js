import * as webglBackend from './strategies/webgl-backend.js';

/** @type {import('./texture-backend-contract.js').TextureBackend} */
let activeBackend = webglBackend;

/** @type {Promise<typeof import('./strategies/webgpu-backend.js')> | null} */
let webgpuBackendPromise = null;

async function loadWebGpuBackend() {
  if (!webgpuBackendPromise) {
    webgpuBackendPromise = import('./strategies/webgpu-backend.js');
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
    if (activeBackend !== webglBackend && typeof activeBackend.shutdownWebGPU === 'function') {
      await activeBackend.shutdownWebGPU();
    }
    const webgpu = await loadWebGpuBackend();
    await webgpu.initWebGPU();
    activeBackend = webgpu;
    return activeBackend.getApi();
  }
  if (activeBackend !== webglBackend && typeof activeBackend.shutdownWebGPU === 'function') {
    await activeBackend.shutdownWebGPU();
  }
  activeBackend = webglBackend;
  const ctx = api === 'webgl2' ? 'webgl2' : 'webgl';
  return activeBackend.initGL(ctx, params);
}

export function initGL(contextName, params) {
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

export function clearCache() {
  return activeBackend.clearCache();
}

export function disposeTextures() {
  return activeBackend.disposeTextures();
}

export function disposeTexture(texture) {
  return activeBackend.disposeTexture(texture);
}

export function createEmptyTexture(type) {
  return activeBackend.createEmptyTexture(type);
}

export function textureToCanvas(texture, w, h) {
  return activeBackend.textureToCanvas(texture, w, h);
}

export function texturesToCanvases(textures, w, h) {
  const batch = activeBackend.texturesToCanvases;
  if (batch) return batch(textures, w, h);
  return Promise.all(textures.map((texture) => activeBackend.textureToCanvas(texture, w, h)));
}

export function texturesToDisplayCanvases(textures, w, h, reuseCanvases, options) {
  const batch = activeBackend.texturesToDisplayCanvases;
  if (batch) return batch(textures, w, h, reuseCanvases, options);
  return Promise.all(textures.map((texture) => activeBackend.textureToCanvas(texture, w, h)));
}

export function waitForGpuPresentation() {
  const fn = activeBackend.waitForGpuPresentation;
  return fn ? fn() : Promise.resolve();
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
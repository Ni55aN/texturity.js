import { createWebGlBackend } from '../backends/webgl/index.js';

/** @typedef {import('./backend-contract.js').TextureBackend} TextureBackend */
/** @typedef {import('./gpu-types.js').GpuBackendKind} GpuBackendKind */

const webglBackend = createWebGlBackend();

/** @type {Map<string, () => Promise<TextureBackend> | TextureBackend>} */
const strategyFactories = new Map([
  ['webgl', () => webglBackend],
  ['webgl2', () => webglBackend],
  ['webgpu', loadWebGpuBackend]
]);

/** @type {Promise<TextureBackend> | null} */
let webgpuBackendPromise = null;

async function loadWebGpuBackend() {
  if (!webgpuBackendPromise) {
    webgpuBackendPromise = import('../backends/webgpu/index.js')
      .then((mod) => mod.createWebGpuBackend())
      .catch((err) => {
        webgpuBackendPromise = null;
        throw err;
      });
  }
  return webgpuBackendPromise;
}

/** @type {TextureBackend} */
let activeBackend = webglBackend;

/**
 * Register a custom backend strategy (primarily for tests or custom adapters).
 * @param {string} kind
 * @param {() => Promise<TextureBackend> | TextureBackend} factory
 */
export function registerBackendStrategy(kind, factory) {
  strategyFactories.set(kind, factory);
}

/**
 * Swap the active backend strategy directly (primarily for unit tests).
 * @param {TextureBackend} backend
 */
export function useTextureBackend(backend) {
  activeBackend = backend;
}

/** @returns {TextureBackend} */
export function getTextureBackend() {
  return activeBackend;
}

/**
 * Backend-agnostic drawing surface.
 * Note: delegates instantiation to the active backend strategy.
 */
export class Canvas {
  constructor(w, h, clearColor) {
    return activeBackend.acquireCanvas(w, h, clearColor);
  }
}

/**
 * Release a pooled Canvas surface back to the active backend.
 * @param {import('./backend-contract.js').CanvasPort} canvas
 */
export function releaseCanvas(canvas) {
  activeBackend.releaseCanvas(canvas);
}

/**
 * Backend-agnostic runtime lifecycle and command batching controls.
 */
export const runtime = {
  /**
   * Initialize and activate a rendering backend.
   * @param {GpuBackendKind} [api='webgl2']
   * @param {object} [params={}]
   * @returns {Promise<GpuBackendKind>}
   */
  async init(api = 'webgl2', params = {}) {
    const factory = strategyFactories.get(api);
    if (!factory) {
      throw new Error(`Unsupported texturity backend: ${api}`);
    }
    const nextBackend = await factory();
    await nextBackend.lifecycle.init(api, params);
    if (activeBackend !== nextBackend) {
      await activeBackend.lifecycle.shutdown();
      activeBackend = nextBackend;
    }
    return activeBackend.lifecycle.getApi();
  },

  /** @returns {Promise<void>} */
  async shutdown() {
    await activeBackend.lifecycle.shutdown();
  },

  /** @returns {GpuBackendKind} */
  getBackendKind() {
    return activeBackend.lifecycle.getApi();
  },

  clearCache() {
    activeBackend.lifecycle.clearCache();
  },

  beginBatch() {
    activeBackend.lifecycle.beginBatch();
  },

  flushBatch() {
    activeBackend.lifecycle.flushBatch();
  },

  endBatch() {
    activeBackend.lifecycle.endBatch();
  },

  waitForPresentation() {
    return activeBackend.lifecycle.waitForPresentation();
  },

  releaseCanvas(canvas) {
    activeBackend.releaseCanvas(canvas);
  }
};

/**
 * Backend-agnostic GPU texture registry and lifetime helpers.
 */
export const textures = {
  isTexture(value) {
    return activeBackend.textures.isTexture(value);
  },

  createEmpty(preset) {
    return activeBackend.textures.createEmpty(preset);
  },

  dispose(texture) {
    activeBackend.textures.dispose(texture);
  },

  disposeAll() {
    activeBackend.textures.disposeAll();
  },

  hasActive() {
    return activeBackend.textures.hasActive();
  }
};

/**
 * GPU → CPU canvas readback helpers.
 */
export const readback = {
  toCanvas(texture, w, h, targetCanvas) {
    return activeBackend.readback.toCanvas(texture, w, h, targetCanvas);
  },

  toCanvases(texturesList, w, h, options) {
    return activeBackend.readback.toCanvases(texturesList, w, h, options);
  }
};

/**
 * GPU → DOM display canvas presentation helpers.
 */
export const present = {
  toDisplayCanvases(texturesList, w, h, reuseCanvases, options) {
    return activeBackend.present.toDisplayCanvases(texturesList, w, h, reuseCanvases, options);
  },

  repeated(texture, htmlCanvas, w, h, panX = 0, panY = 0, scale = 1) {
    return activeBackend.present.repeated(texture, htmlCanvas, w, h, panX, panY, scale);
  }
};

import { createWebGlContext } from './gl-context.js';
import { createWebGlCanvasClass } from './canvas.js';
import { createWebGlReadback } from './readback.js';

const noop = () => {};
const resolved = () => Promise.resolve();

/**
 * Composition root for the WebGL/WebGL2 backend strategy.
 * Includes explicit no-op methods for batch/present so runtime stays 100% polymorphic.
 * @returns {import('../../runtime/backend-contract.js').TextureBackend}
 */
export function createWebGlBackend() {
  const ctx = createWebGlContext();
  const Canvas = createWebGlCanvasClass(ctx);
  const readback = createWebGlReadback({ Canvas });

  return {
    Canvas,
    acquireCanvas: (w, h, clearColor) => new Canvas(w, h, clearColor),
    releaseCanvas: noop,
    lifecycle: {
      getApi: () => ctx.getApi(),
      init: (kind, params) => {
        const contextName = kind === 'webgl2' ? 'webgl2' : 'webgl';
        ctx.init(contextName, params);
      },
      shutdown: () => ctx.shutdown(),
      clearCache: () => ctx.clearCache(),
      beginBatch: noop,
      flushBatch: noop,
      endBatch: noop,
      waitForPresentation: resolved
    },
    textures: {
      isTexture: (tex) => ctx.isTexture(tex),
      createEmpty: (type) => ctx.createEmpty(type),
      dispose: (tex) => ctx.disposeTexture(tex),
      disposeAll: () => ctx.disposeTextures(),
      hasActive: () => ctx.hasActive()
    },
    readback: {
      toCanvas: readback.toCanvas,
      toCanvases: readback.toCanvases
    },
    present: {
      toDisplayCanvases: readback.toDisplayCanvases,
      repeated: () => false
    },
    webgpuInterop: null
  };
}

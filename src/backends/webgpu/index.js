import { createDeviceLifecycle } from './device-lifecycle.js';
import { createUniformAllocator } from './uniform-allocator.js';
import { createCommandBatcher } from './command-batcher.js';
import { createPipelineLibrary } from './pipeline-library.js';
import { createResourcePools } from './resource-pools.js';
import { createWebGpuReadback } from './readback.js';
import { createWebGpuPresenter } from './presenter.js';
import { createWebGpuCanvasClass } from './canvas.js';

/**
 * Composition root for the WebGPU backend strategy.
 * @returns {import('../../runtime/backend-contract.js').TextureBackend}
 */
export function createWebGpuBackend() {
  /** @type {any} */
  const ctx = {};

  ctx.pipelines = createPipelineLibrary({
    getDevice: () => ctx.lifecycle.getDevice()
  });

  ctx.uniforms = createUniformAllocator({
    getDevice: () => ctx.lifecycle.getDevice(),
    getQueue: () => ctx.lifecycle.getQueue(),
    onOverflow: () => ctx.batcher.flush()
  });

  ctx.batcher = createCommandBatcher({
    getDevice: () => ctx.lifecycle.getDevice(),
    getQueue: () => ctx.lifecycle.getQueue(),
    uploadUniforms: (q) => ctx.uniforms.uploadPending(q)
  });

  ctx.pools = createResourcePools({
    getDevice: () => ctx.lifecycle.getDevice(),
    getQueue: () => ctx.lifecycle.getQueue(),
    assertDevice: () => ctx.lifecycle.assertDevice(),
    flushBatch: () => ctx.batcher.flush()
  });

  ctx.lifecycle = createDeviceLifecycle({
    onPrewarm: (targetDevice) => ctx.pipelines.prewarm(targetDevice),
    onResetAll: (destroyResources) => {
      if (destroyResources) ctx.batcher.flush();
      ctx.pools.reset(destroyResources);
      ctx.uniforms.reset(destroyResources);
      ctx.batcher.reset();
      ctx.pipelines.reset();
      ctx.readback.reset(destroyResources);
    }
  });

  const acquireCanvas = (w, h, clearColor = [0, 0, 0, 1]) => new ctx.Canvas(w, h, clearColor);
  const releaseCanvas = (canvas) => {
    if (!canvas?.surface) return;
    ctx.pools.releaseSurface(canvas.surface, canvas.surfaceW, canvas.surfaceH);
    canvas.surface = null;
  };

  ctx.readback = createWebGpuReadback({
    lifecycle: ctx.lifecycle,
    batcher: ctx.batcher,
    pools: ctx.pools,
    acquireCanvas,
    releaseCanvas
  });

  ctx.Canvas = createWebGpuCanvasClass(ctx);

  ctx.presenter = createWebGpuPresenter({
    lifecycle: ctx.lifecycle,
    uniforms: ctx.uniforms,
    batcher: ctx.batcher,
    pipelines: ctx.pipelines,
    pools: ctx.pools
  });

  return {
    Canvas: ctx.Canvas,
    acquireCanvas,
    releaseCanvas,
    lifecycle: {
      getApi: () => 'webgpu',
      init: () => ctx.lifecycle.init(),
      shutdown: () => ctx.lifecycle.shutdown(),
      clearCache: () => ctx.pipelines.clearCache(),
      beginBatch: () => ctx.batcher.begin(),
      flushBatch: () => ctx.batcher.flush(),
      endBatch: () => ctx.batcher.end(),
      waitForPresentation: async () => {
        ctx.batcher.flush();
        const q = ctx.lifecycle.getQueue();
        if (q) await q.onSubmittedWorkDone();
      }
    },
    textures: {
      isTexture: (tex) => ctx.pools.isTexture(tex),
      createEmpty: (type) => ctx.pools.createEmpty(type),
      dispose: (tex) => ctx.pools.dispose(tex),
      disposeAll: () => ctx.pools.disposeAll(),
      hasActive: () => ctx.pools.hasActive()
    },
    readback: {
      toCanvas: (tex, w, h, targetCanvas) => ctx.readback.toCanvas(tex, w, h, targetCanvas),
      toCanvases: (list, w, h, options) => ctx.readback.toCanvases(list, w, h, options)
    },
    present: {
      toDisplayCanvases: (list, w, h, reuseCanvases, options) =>
        ctx.presenter.toDisplayCanvases(list, w, h, reuseCanvases, options),
      repeated: (tex, htmlCanvas, w, h, panX = 0, panY = 0, scale = 1) =>
        ctx.presenter.repeated(tex, htmlCanvas, w, h, panX, panY, scale)
    },
    webgpuInterop: {
      getDevice: () => ctx.lifecycle.getDevice(),
      unwrapTexture: (tex) => ctx.pools.unwrap(tex),
      readTextureSize: (tex) => ctx.pools.readSize(tex),
      unconfigureCanvas: (htmlCanvas) => ctx.presenter.unconfigureCanvas(htmlCanvas),
      flushPendingDestroys: () => ctx.pools.flushPendingDestroys(),
      onDeviceLost: (listener) => ctx.lifecycle.onDeviceLost(listener)
    }
  };
}

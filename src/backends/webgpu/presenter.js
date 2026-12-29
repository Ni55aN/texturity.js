import { encodeFullscreenPass } from './pipeline-library.js';

/**
 * Direct GPU → DOM display canvas presentation with cached GPUCanvasContext configuration.
 */
export function createWebGpuPresenter({ lifecycle, uniforms, batcher, pipelines, pools }) {
  const configuredCanvases = new WeakMap();

  function ensureDisplayCanvas(existing, w, h) {
    const device = lifecycle.getDevice();
    const htmlCanvas = existing ?? document.createElement('canvas');
    const format = navigator.gpu.getPreferredCanvasFormat();
    const cached = configuredCanvases.get(htmlCanvas);
    if (
      cached &&
      cached.device === device &&
      cached.format === format &&
      cached.w === w &&
      cached.h === h
    ) {
      return { htmlCanvas, context: cached.context, format, w, h };
    }
    if (htmlCanvas.width !== w) htmlCanvas.width = w;
    if (htmlCanvas.height !== h) htmlCanvas.height = h;
    const context = cached?.context ?? htmlCanvas.getContext('webgpu');
    if (!context) {
      throw new Error('Could not acquire WebGPU context (canvas may already use 2d/webgl)');
    }
    context.configure({ device, format, alphaMode: 'premultiplied' });
    configuredCanvases.set(htmlCanvas, { context, device, format, w, h });
    return { htmlCanvas, context, format, w, h };
  }

  function encodePresentBlit(encoder, targetView, srcGpuTexture, w, h, targetFormat) {
    const device = lifecycle.getDevice();
    const pipeline = pipelines.getSpec('present_fullscreen', targetFormat);
    const globals = uniforms.globalsForSize(w, h);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: globals } },
        { binding: 1, resource: pipelines.sampler() },
        { binding: 2, resource: srcGpuTexture.createView() }
      ]
    });
    encodeFullscreenPass(encoder, targetView, pipeline, bindGroup, 'clear');
  }

  return {
    unconfigureCanvas(htmlCanvas) {
      if (!htmlCanvas) return;
      const cached = configuredCanvases.get(htmlCanvas);
      if (cached) {
        try {
          cached.context.unconfigure();
        } catch {
          /* ignore if device lost */
        }
        configuredCanvases.delete(htmlCanvas);
      }
    },

    /** Native WebGPU seamless repeat/pan/zoom blit — zero CPU mapAsync. */
    repeated(texture, htmlCanvas, viewW, viewH, panX = 0, panY = 0, scale = 1) {
      const device = lifecycle.getDevice();
      const queue = lifecycle.getQueue();
      if (!device || !queue || !texture || !htmlCanvas || !pools.isTexture(texture)) return false;

      batcher.flush();
      const srcGpu = pools.unwrap(texture);
      const w = Math.max(1, Math.round(viewW));
      const h = Math.max(1, Math.round(viewH));
      const display = ensureDisplayCanvas(htmlCanvas, w, h);
      const pipeline = pipelines.getSpec('present_repeat', display.format);
      const [paramsBuf, scaleBuf] = uniforms.allocSlices([
        new Float32Array([texture.width, texture.height, panX, panY]),
        new Float32Array([scale, 0, 0, 0])
      ]);
      const globals = uniforms.globalsForSize(w, h);
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: globals } },
          { binding: 1, resource: pipelines.repeatSampler() },
          { binding: 2, resource: srcGpu.createView() },
          { binding: 3, resource: paramsBuf },
          { binding: 4, resource: scaleBuf }
        ]
      });
      const encoder = device.createCommandEncoder();
      encodeFullscreenPass(encoder, display.context.getCurrentTexture().createView(), pipeline, bindGroup, 'clear');
      uniforms.uploadPending(queue);
      queue.submit([encoder.finish()]);
      return true;
    },

    async toDisplayCanvases(texturesList, w, h, reuseCanvases, options = {}) {
      lifecycle.assertDevice();
      batcher.flush();
      const device = lifecycle.getDevice();
      const queue = lifecycle.getQueue();
      const encoder = device.createCommandEncoder();
      const scratchTextures = [];
      const results = new Array(texturesList.length);

      for (let index = 0; index < texturesList.length; index++) {
        const texture = texturesList[index];
        let srcGpu;
        if (texture.width === w && texture.height === h) {
          srcGpu = pools.unwrap(texture);
        } else {
          const scaled = pools.createSurfaceTexture(w, h);
          scratchTextures.push(scaled);
          const pipeline = pipelines.getSpec('blit');
          const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uniforms.globalsForSize(w, h) } },
              { binding: 1, resource: pipelines.sampler() },
              { binding: 2, resource: pools.unwrap(texture).createView() }
            ]
          });
          encodeFullscreenPass(encoder, scaled.createView(), pipeline, bindGroup, 'clear');
          srcGpu = scaled;
        }
        const display = ensureDisplayCanvas(reuseCanvases?.[index] ?? null, w, h);
        const targetView = display.context.getCurrentTexture().createView();
        encodePresentBlit(encoder, targetView, srcGpu, w, h, display.format);
        results[index] = display.htmlCanvas;
      }

      queue.submit([encoder.finish()]);
      if (options.wait !== false) {
        await queue.onSubmittedWorkDone();
      }
      for (const tex of scratchTextures) {
        pools.scheduleDestroy(tex);
      }
      return results;
    }
  };
}

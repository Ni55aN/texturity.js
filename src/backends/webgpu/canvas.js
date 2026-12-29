import { BOX_KERNEL_3X3, MAX_BLUR_ITERATIONS } from '../../shared/constants.js';
import { encodeFullscreenPass } from './pipeline-library.js';
import { buildBlendWgsl } from './wgsl-shaders.js';

function toClearColorObj(color) {
  if (!color) return { r: 0, g: 0, b: 0, a: 1 };
  return { r: color[0] ?? 0, g: color[1] ?? 0, b: color[2] ?? 0, a: color[3] ?? 1 };
}

/**
 * Creates the WebGPU Canvas class bound to a single monomorphic backend context.
 */
export function createWebGpuCanvasClass(ctx) {
  const { lifecycle, uniforms, batcher, pipelines, pools, readback } = ctx;

  function drawToTarget(targetTex, w, h, pipeline, extraEntries, loadOp = 'clear', clearValue) {
    const device = lifecycle.getDevice();
    const globals = uniforms.globalsForSize(w, h);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: globals } }, ...extraEntries]
    });
    encodeFullscreenPass(batcher.getEncoder(), targetTex.createView(), pipeline, bindGroup, loadOp, clearValue);
    batcher.recordPass(Math.max(w, h));
  }

  function drawSpec(canvas, key, extraEntries, loadOp = 'load') {
    canvas._ensureSurfaceAllocated();
    drawToTarget(
      canvas.surface,
      canvas.surfaceW,
      canvas.surfaceH,
      pipelines.getSpec(key),
      extraEntries,
      loadOp,
      toClearColorObj(canvas._clearColor)
    );
  }

  function blitRect(canvas, texture, x, y, w, h) {
    const src = pools.unwrap(texture);
    const rectBuf = uniforms.allocSlice(new Float32Array([x, y, w, h]));
    const isFull = x === 0 && y === 0 && w === canvas.surfaceW && h === canvas.surfaceH;
    const loadOp = canvas._needsClear || isFull ? 'clear' : 'load';
    drawSpec(
      canvas,
      'blit_rect',
      [
        { binding: 1, resource: rectBuf },
        { binding: 2, resource: pipelines.sampler() },
        { binding: 3, resource: src.createView() }
      ],
      loadOp
    );
    canvas._needsClear = false;
  }

  return class WebGpuCanvas {
    constructor(w, h, clearColor = [0, 0, 0, 1]) {
      lifecycle.assertDevice();
      if (w <= 0 || h <= 0) {
        throw new Error(`Invalid Canvas dimensions: ${w}x${h}`);
      }
      this.w = w;
      this.h = h;
      this.surfaceW = w;
      this.surfaceH = h;
      this.surface = null;
      this.backup = null;
      this._fill = clearColor;
      this._needsClear = true;
      this._clearColor = clearColor;
    }

    _ensureSurfaceAllocated() {
      if (!this.surface) {
        this.surface = pools.acquireSurface(this.surfaceW, this.surfaceH);
      }
    }

    _ensureSurface(w, h) {
      if (this.surface && this.surfaceW === w && this.surfaceH === h) return;
      if (this.surface) {
        pools.scheduleDestroy(this.surface);
        this.surface = null;
      }
      this.surfaceW = w;
      this.surfaceH = h;
      this.surface = pools.acquireSurface(w, h);
    }

    _copySurfaceToGpuTexture() {
      this._ensureSurfaceAllocated();
      const tex = pools.createSurfaceTexture(this.surfaceW, this.surfaceH);
      batcher.getEncoder().copyTextureToTexture(
        { texture: this.surface },
        { texture: tex },
        [this.surfaceW, this.surfaceH]
      );
      batcher.recordPass(Math.max(this.surfaceW, this.surfaceH));
      return pools.wrap(tex, this.surfaceW, this.surfaceH);
    }

    async _readSurfacePixels() {
      this._ensureSurfaceAllocated();
      const [pixels] = await readback.readPixels([
        { texture: this.surface, width: this.surfaceW, height: this.surfaceH }
      ]);
      return pixels;
    }

    clearSurface(color = [0, 0, 0, 1]) {
      this._clearColor = color;
      this._needsClear = false;
      const buf = uniforms.allocSlice(new Float32Array([color[0], color[1], color[2], color[3]]));
      drawSpec(this, 'clear', [{ binding: 1, resource: buf }], 'clear');
      return this;
    }

    async toCanvas(w, h, targetCanvas) {
      const pixels = await this._readSurfacePixels();
      return readback.pixelsToCanvas(pixels, this.surfaceW, this.surfaceH, w, h, targetCanvas);
    }

    save() {
      if (this.backup?.texture) {
        pools.dispose(this.backup.texture);
      }
      this.backup = {
        texture: this._copySurfaceToGpuTexture(),
        width: this.surfaceW,
        height: this.surfaceH
      };
      return this;
    }

    restore() {
      if (!this.backup) throw new Error('nothing to restore');
      const prevBackup = this.backup;
      this.backup = null;
      this._ensureSurface(prevBackup.width, prevBackup.height);
      this.drawTexture(prevBackup.texture, 0, 0, prevBackup.width, prevBackup.height);
      pools.dispose(prevBackup.texture);
      return this;
    }

    transform(texture, tx, ty, repeat) {
      this._needsClear = false;
      const src = pools.unwrap(texture);
      const params = uniforms.allocSlice(new Float32Array([tx, ty, repeat, 0]));
      drawSpec(
        this,
        'transform_tiles',
        [
          { binding: 1, resource: params },
          { binding: 2, resource: pipelines.sampler() },
          { binding: 3, resource: src.createView() }
        ],
        'clear'
      );
      return this;
    }

    drawBricks(count, margin) {
      this._needsClear = false;
      this._fill = [1, 1, 1, 1];
      const ly = Math.max(1, count * 2);
      const m = margin / ly;
      const mw = Math.round(m * this.w);
      const mh = Math.round(m * this.h);
      const params = uniforms.allocSlice(new Float32Array([ly, mw, mh, 0]));
      drawSpec(this, 'bricks_procedural', [{ binding: 1, resource: params }], 'clear');
      return this;
    }

    drawRect(x, y, w, h) {
      const [rectBuf, colorBuf] = uniforms.allocSlices([
        new Float32Array([x, y, w, h]),
        new Float32Array(this._fill)
      ]);
      drawSpec(
        this,
        'solid_rect',
        [
          { binding: 1, resource: rectBuf },
          { binding: 2, resource: colorBuf }
        ],
        this._needsClear ? 'clear' : 'load'
      );
      this._needsClear = false;
      return this;
    }

    drawSolidRect(x, y, w, h) {
      return this.drawRect(x, y, w, h);
    }

    drawCircle(r) {
      this._needsClear = false;
      const buf = uniforms.allocSlice(new Float32Array([r]));
      drawSpec(this, 'circle', [{ binding: 1, resource: buf }], 'clear');
      return this;
    }

    drawTexture(texture, x, y, w, h) {
      if (x instanceof Array) {
        for (const rect of x) {
          blitRect(this, texture, rect[0], rect[1], rect[2], rect[3]);
        }
      } else {
        blitRect(this, texture, x, y, w, h);
      }
      this._needsClear = false;
      return this;
    }

    fillStyle(color) {
      this._fill = color;
      return this;
    }

    noise() {
      this._needsClear = false;
      const buf = uniforms.allocSlice(new Float32Array([Math.random()]));
      drawSpec(this, 'noise', [{ binding: 1, resource: buf }], 'clear');
      return this;
    }

    blur(texture, iterations) {
      this._needsClear = false;
      const clamped = Math.min(iterations, MAX_BLUR_ITERATIONS);
      if (clamped <= 0) {
        blitRect(this, texture, 0, 0, this.surfaceW, this.surfaceH);
        return this;
      }
      this._ensureSurfaceAllocated();
      const srcGpu = pools.unwrap(texture);

      if (clamped === 1) {
        this._convolutionPassTo(this.surface, srcGpu, BOX_KERNEL_3X3, 'clear');
        return this;
      }

      const scratch = pools.getBlurScratch(this.surfaceW, this.surfaceH);
      if (clamped === 2) {
        this._convolutionPassTo(scratch, srcGpu, BOX_KERNEL_3X3, 'clear');
        this._convolutionPassTo(this.surface, scratch, BOX_KERNEL_3X3, 'clear');
        return this;
      }

      // Separable 2-pass 1D blur with bilinear tap pairing: O(1) passes for any radius >= 3.
      const radius = Math.min(12, Math.ceil(Math.sqrt(clamped * 2) / 2));
      this._blur1DPassTo(scratch, srcGpu, 1 / this.surfaceW, 0, radius);
      this._blur1DPassTo(this.surface, scratch, 0, 1 / this.surfaceH, radius);
      return this;
    }

    _blur1DPassTo(targetTex, srcGpu, dx, dy, radius) {
      const params = uniforms.allocSlice(new Float32Array([dx, dy, radius, 0]));
      drawToTarget(
        targetTex,
        this.surfaceW,
        this.surfaceH,
        pipelines.getSpec('blur_1d'),
        [
          { binding: 1, resource: pipelines.sampler() },
          { binding: 2, resource: srcGpu.createView() },
          { binding: 3, resource: params }
        ],
        'clear'
      );
    }

    _convolutionPassTo(targetTex, srcGpu, matrix, loadOp = 'clear') {
      const packed = new Float32Array(12);
      for (let i = 0; i < 9; i++) {
        const row = Math.floor(i / 3);
        const col = i % 3;
        packed[row * 4 + col] = matrix[i];
      }
      const matBuf = uniforms.allocSlice(packed);
      drawToTarget(
        targetTex,
        this.surfaceW,
        this.surfaceH,
        pipelines.getSpec('convolution_v2'),
        [
          { binding: 1, resource: pipelines.sampler() },
          { binding: 2, resource: srcGpu.createView() },
          { binding: 3, resource: matBuf }
        ],
        loadOp
      );
    }

    convolution(texture, matrix) {
      this._needsClear = false;
      this._ensureSurfaceAllocated();
      this._convolutionPassTo(this.surface, pools.unwrap(texture), matrix, 'clear');
      return this;
    }

    blend(texture, b, expression, preExpressions = '') {
      this._needsClear = false;
      const src = pools.unwrap(texture);
      const isTex = pools.isTexture(b);
      const wgsl = buildBlendWgsl(isTex, b, expression, preExpressions);
      const entries = [
        { binding: 1, resource: pipelines.sampler() },
        { binding: 2, resource: src.createView() }
      ];
      if (wgsl.kind === 'texture') {
        entries.push({ binding: 3, resource: pools.unwrap(b).createView() });
      } else if (wgsl.kind === 'color') {
        entries.push({
          binding: 3,
          resource: uniforms.allocSlice(new Float32Array([Number(b[0]), Number(b[1]), Number(b[2]), 1]))
        });
      } else {
        const numeric = Number(b);
        entries.push({
          binding: 3,
          resource: uniforms.allocSlice(new Float32Array([Number.isFinite(numeric) ? numeric : 0]))
        });
      }
      const pipeline = pipelines.get(wgsl.key, wgsl.body, wgsl.bindings, undefined, true);
      this._ensureSurfaceAllocated();
      drawToTarget(
        this.surface,
        this.surfaceW,
        this.surfaceH,
        pipeline,
        entries,
        'clear',
        toClearColorObj(this._clearColor)
      );
      return this;
    }

    normalMap(texture, scale) {
      this._needsClear = false;
      const src = pools.unwrap(texture);
      const scaleBuf = uniforms.allocSlice(new Float32Array([scale]));
      drawSpec(
        this,
        'normal',
        [
          { binding: 1, resource: pipelines.sampler() },
          { binding: 2, resource: src.createView() },
          { binding: 3, resource: scaleBuf }
        ],
        'clear'
      );
      return this;
    }

    /** Ownership transfer — zero copyTextureToTexture on hot path. */
    toTexture() {
      this._ensureSurfaceAllocated();
      if (this._needsClear) {
        this.clearSurface(this._clearColor);
      }
      const owned = this.surface;
      this.surface = null;
      this._needsClear = true;
      return pools.wrap(owned, this.surfaceW, this.surfaceH);
    }

    toSrc() {
      throw new Error('Use toCanvas() — WebGPU readback is async');
    }
  };
}

import BrickGenerator from '../generators/brick';
import TransformGenerator from '../generators/transform';
import { isGpuTextureHandle } from '../gpu-types.js';
import { createFullscreenPipeline, renderToTarget } from '../render-webgpu';

let device = null;
let queue = null;
const textures = [];
const pipelineCache = new Map();
let linearSampler = null;

function unwrap(tex) {
  if (tex && tex.__texturityGpu) return tex.gpu;
  throw new Error('Expected WebGPU texture handle');
}

function wrap(gpuTexture) {
  const handle = { __texturityGpu: true, gpu: gpuTexture };
  textures.push(handle);
  return handle;
}

export function isTexture(texture) {
  return isGpuTextureHandle(texture);
}

export function getApi() {
  return 'webgpu';
}

export function getGL() {
  return null;
}

export function clearCache() {
  pipelineCache.clear();
}

function createSurfaceTexture(w, h) {
  return device.createTexture({
    size: [w, h],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST
  });
}

export async function shutdownWebGPU() {
  disposeTextures();
  clearCache();
  linearSampler = null;
  device = null;
  queue = null;
}

export async function initWebGPU() {
  await shutdownWebGPU();
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  device = await adapter.requestDevice();
  queue = device.queue;
}

function getPipeline(key, fragmentCode, bindingsWgsl) {
  if (pipelineCache.has(key)) return pipelineCache.get(key);
  const pipeline = createFullscreenPipeline(device, fragmentCode, bindingsWgsl);
  pipelineCache.set(key, pipeline);
  return pipeline;
}

function globalsBuffer(canvas) {
  const buffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  queue.writeBuffer(buffer, 0, new Float32Array([canvas.surfaceW, canvas.surfaceH, 0, 0]));
  return buffer;
}

function sampler() {
  if (!linearSampler) {
    linearSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  }
  return linearSampler;
}

function drawWithPipeline(canvas, key, fragment, bindings, extraEntries, loadOp = 'load') {
  const pipeline = getPipeline(key, fragment, bindings);
  const globals = globalsBuffer(canvas);
  const ephemeralBuffers = [globals];
  const entries = extraEntries.map((entry) => {
    const resource = entry.resource;
    if (resource && resource.buffer) ephemeralBuffers.push(resource.buffer);
    return entry;
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: globals } }, ...entries]
  });
  return renderToTarget(device, queue, canvas.surface.createView(), pipeline, bindGroup, loadOp).then(
    () => {
      for (const buffer of ephemeralBuffers) buffer.destroy();
    }
  );
}

function blitRect(canvas, texture, x, y, w, h) {
  const src = unwrap(texture);
  const rectBuf = writeUniform(new Float32Array([x, y, w, h]));
  return drawWithPipeline(
    canvas,
    'blit_rect',
    `
    let inside = pos.x >= rect.x && pos.x < rect.x + rect.z && pos.y >= rect.y && pos.y < rect.y + rect.w;
    if (!inside) {
      discard;
    }
    let uv = vec2f(
      (pos.x - rect.x) / max(rect.z, 1.0),
      1.0 - (pos.y - rect.y) / max(rect.w, 1.0)
    );
    let sampled = textureSample(tex, samp, clamp(uv, vec2f(0.0), vec2f(1.0)));
    return vec4f(sampled);
    `,
    `
    @group(0) @binding(1) var<uniform> rect: vec4f;
    @group(0) @binding(2) var samp: sampler;
    @group(0) @binding(3) var tex: texture_2d<f32>;
    `,
    [
      { binding: 1, resource: { buffer: rectBuf } },
      { binding: 2, resource: sampler() },
      { binding: 3, resource: src.createView() }
    ]
  );
}

export class Canvas {
  constructor(w, h, clearColor = [0, 0, 0, 1]) {
    this.w = w;
    this.h = h;
    this.surfaceW = w;
    this.surfaceH = h;
    this.surface = createSurfaceTexture(w, h);
    this.backup = null;
    this._fill = clearColor;
    this._gpuQueue = Promise.resolve();
    this.clearSurface(clearColor);
  }

  _ensureSurface(w, h) {
    if (this.surfaceW === w && this.surfaceH === h) return;
    if (this.surface) this.surface.destroy();
    this.surfaceW = w;
    this.surfaceH = h;
    this.surface = createSurfaceTexture(w, h);
  }

  _copySurfaceToGpuTexture() {
    const tex = device.createTexture({
      size: [this.surfaceW, this.surfaceH],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture(
      { texture: this.surface },
      { texture: tex },
      [this.surfaceW, this.surfaceH]
    );
    queue.submit([encoder.finish()]);
    return queue.onSubmittedWorkDone().then(() => wrap(tex));
  }

  async _readSurfacePixels() {
    const bytesPerRow = Math.ceil((this.surfaceW * 4) / 256) * 256;
    const buffer = device.createBuffer({
      size: bytesPerRow * this.surfaceH,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture: this.surface },
      { buffer, bytesPerRow },
      [this.surfaceW, this.surfaceH]
    );
    queue.submit([encoder.finish()]);
    await queue.onSubmittedWorkDone();
    await buffer.mapAsync(GPUMapMode.READ);
    const range = buffer.getMappedRange();
    const data = new Uint8Array(range);
    const out = new Uint8Array(this.surfaceW * this.surfaceH * 4);
    for (let y = 0; y < this.surfaceH; y++) {
      const srcY = this.surfaceH - 1 - y;
      out.set(
        data.subarray(srcY * bytesPerRow, srcY * bytesPerRow + this.surfaceW * 4),
        y * this.surfaceW * 4
      );
    }
    buffer.unmap();
    buffer.destroy();
    return out;
  }

  _enqueue(fn) {
    this._gpuQueue = this._gpuQueue.then(fn).catch((err) => {
      console.error('[texturity.js webgpu]', err);
    });
    return this;
  }

  clearSurface(color = [0, 0, 0, 1]) {
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'clear',
        `return vec4f(${color[0]}, ${color[1]}, ${color[2]}, ${color[3]});`,
        '',
        [],
        'clear'
      )
    );
  }

  async toCanvas(w, h) {
    await this._gpuQueue;
    await queue.onSubmittedWorkDone();
    const pixels = await this._readSurfacePixels();
    const destinationCanvas = document.createElement('canvas');
    destinationCanvas.width = w;
    destinationCanvas.height = h;
    const tmp = document.createElement('canvas');
    tmp.width = this.surfaceW;
    tmp.height = this.surfaceH;
    const imageData = new ImageData(new Uint8ClampedArray(pixels), this.surfaceW, this.surfaceH);
    tmp.getContext('2d').putImageData(imageData, 0, 0);
    destinationCanvas.getContext('2d').drawImage(tmp, 0, 0, w, h);
    return destinationCanvas;
  }

  save() {
    this.backup = { texture: this.toTexture(), width: this.surfaceW, height: this.surfaceH };
    return this;
  }

  restore() {
    if (!this.backup) throw new Error('nothing to restore');
    this._ensureSurface(this.backup.width, this.backup.height);
    this.drawTexture(this.backup.texture, 0, 0, this.backup.width, this.backup.height);
    this.backup = null;
    return this;
  }

  transform(texture, tx, ty, repeat) {
    this.clearSurface([0, 0, 0, 1]);
    const generator = new TransformGenerator(tx, ty, repeat);
    this.drawTexture(texture, generator.getRects(this.w, this.h));
    return this;
  }

  drawBricks(count, margin) {
    this.clearSurface([0, 0, 0, 1]);
    this._fill = [1, 1, 1, 1];
    const generator = new BrickGenerator(count, margin);
    generator.getBricks(this.w, this.h).forEach(([x, y, w, h]) => this.drawSolidRect(x, y, w, h));
    return this;
  }

  drawSolidRect(x, y, w, h) {
    const rectBuf = writeUniform(new Float32Array([x, y, w, h]));
    const colorBuf = writeUniform(new Float32Array(this._fill));
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'solid_rect',
        `
      let inside = pos.x >= rect.x && pos.x < rect.x + rect.z && pos.y >= rect.y && pos.y < rect.y + rect.w;
      if (!inside) {
        discard;
      }
      return vec4f(color);
      `,
        `
      @group(0) @binding(1) var<uniform> rect: vec4f;
      @group(0) @binding(2) var<uniform> color: vec4f;
      `,
        [
          { binding: 1, resource: { buffer: rectBuf } },
          { binding: 2, resource: { buffer: colorBuf } }
        ]
      )
    );
  }

  drawCircle(r) {
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'circle',
        `
      let c = texcoord * 2.0 - vec2f(1.0);
      return vec4f(vec3f(select(0.0, 1.0, distance(c, vec2f(0.0)) < radius)), 1.0);
      `,
        `@group(0) @binding(1) var<uniform> radius: f32;`,
        [{ binding: 1, resource: { buffer: writeUniform(new Float32Array([r])) } }],
        'clear'
      )
    );
  }

  drawTexture(texture, x, y, w, h, _params, uvs) {
    if (x instanceof Array) {
      const rects = x;
      this._enqueue(async () => {
        for (const rect of rects) {
          await blitRect(this, texture, rect[0], rect[1], rect[2], rect[3]);
        }
      });
    } else {
      this._enqueue(() => blitRect(this, texture, x, y, w, h));
    }
    return this;
  }

  fillStyle(color) {
    this._fill = color;
    return this;
  }

  noise() {
    const seed = Math.random();
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'noise',
        `
      let n = fract(sin(dot(texcoord * 10.0, vec2f(12.9898, 78.233) + vec2f(seed))) * 43758.5453);
      return vec4f(vec3f(n), 1.0);
      `,
        `@group(0) @binding(1) var<uniform> seed: f32;`,
        [{ binding: 1, resource: { buffer: writeUniform(new Float32Array([seed])) } }],
        'clear'
      )
    );
  }

  blur(texture, iterations) {
    this._enqueue(async () => {
      iterations = Math.min(iterations, 100);
      const kernel = new Array(9).fill(1 / 9);
      let current = texture;
      for (let i = 0; i < iterations; i++) {
        await this._convolutionPass(current, kernel, 'clear');
        if (i > 0) disposeTexture(current);
        if (i + 1 < iterations) {
          current = await this._copySurfaceToGpuTexture();
        }
      }
    });
    return this;
  }

  _convolutionPass(texture, matrix, loadOp = 'load') {
    const src = unwrap(texture);
    return drawWithPipeline(
      this,
      'convolution',
      `
      var sum = vec3f(0.0);
      var i = 0;
      for (var ox = -1; ox <= 1; ox++) {
        for (var oy = -1; oy <= 1; oy++) {
          let offset = vec2f(f32(ox), f32(oy)) / globals.resolution;
          sum += textureSample(tex, samp, texcoord + offset).rgb * matrix[i];
          i++;
        }
      }
      return vec4f(sum, 1.0);
      `,
      `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> matrix: array<f32, 9>;
      `,
      [
        { binding: 1, resource: sampler() },
        { binding: 2, resource: src.createView() },
        { binding: 3, resource: { buffer: writeUniform(new Float32Array(matrix)) } }
      ],
      loadOp
    );
  }

  convolution(texture, matrix) {
    return this._enqueue(() => this._convolutionPass(texture, matrix, 'clear'));
  }

  blend(texture, b, expression) {
    const src = unwrap(texture);
    let body = 'let a = textureSample(tex1, samp, texcoord).rgb;\n';
    const entries = [
      { binding: 1, resource: sampler() },
      { binding: 2, resource: src.createView() }
    ];
    let bindings = `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex1: texture_2d<f32>;
    `;
    let blendKind = 'scalar';
    if (b && b.__texturityGpu) {
      blendKind = 'texture';
      body += 'let b = textureSample(tex2, samp, texcoord).rgb;\n';
      bindings += '@group(0) @binding(3) var tex2: texture_2d<f32>;';
      entries.push({ binding: 3, resource: unwrap(b).createView() });
    } else if (b instanceof Array) {
      blendKind = 'color';
      body += `let b = vec3f(${b[0]}, ${b[1]}, ${b[2]});\n`;
    } else {
      bindings += '@group(0) @binding(3) var<uniform> scalar: f32;';
      entries.push({
        binding: 3,
        resource: { buffer: writeUniform(new Float32Array([Number(b)])) }
      });
      body += 'let b = vec3f(scalar);\n';
    }
    body += `return vec4f(clamp(${expression}, vec3f(0.0), vec3f(1.0)), 1.0);`;
    const key = `blend_${blendKind}_${expression}`;
    return this._enqueue(() => drawWithPipeline(this, key, body, bindings, entries, 'clear'));
  }

  normalMap(texture, scale) {
    const src = unwrap(texture);
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'normal',
        `
      let px = vec2f(1.0 / globals.resolution.x, 1.0 / globals.resolution.y);
      let c = grey(textureSample(tex, samp, texcoord).rgb);
      let cx = grey(textureSample(tex, samp, texcoord + vec2f(px.x, 0.0)).rgb);
      let cy = grey(textureSample(tex, samp, texcoord + vec2f(0.0, px.y)).rgb);
      var dx = (c - cx) * scale;
      var dy = (c - cy) * scale;
      var nz = 1.0;
      let len = sqrt(dx * dx + dy * dy + nz * nz);
      return vec4f(vec3f(dx / len, -dy / len, nz / len) * 0.5 + 0.5, 1.0);
      `,
        `
      fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> scale: f32;
      `,
        [
          { binding: 1, resource: sampler() },
          { binding: 2, resource: src.createView() },
          { binding: 3, resource: { buffer: writeUniform(new Float32Array([scale])) } }
        ],
        'clear'
      )
    );
  }

  toTexture() {
    return this._gpuQueue.then(async () => {
      await queue.onSubmittedWorkDone();
      return this._copySurfaceToGpuTexture();
    });
  }

  toSrc() {
    throw new Error('Use toCanvas() — WebGPU readback is async');
  }
}

function writeUniform(data) {
  const buffer = device.createBuffer({
    size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  queue.writeBuffer(buffer, 0, data);
  return buffer;
}

export function disposeTexture(texture) {
  const idx = textures.indexOf(texture);
  if (idx !== -1) textures.splice(idx, 1);
  if (texture && texture.gpu) texture.gpu.destroy();
}

export function disposeTextures() {
  [...textures].forEach(disposeTexture);
}

export function createEmptyTexture(type) {
  const data =
    type === 'normal'
      ? [128, 255, 128, 255]
      : type === 'white'
        ? [255, 255, 255, 255]
        : [0, 0, 0, 255];
  const tex = device.createTexture({
    size: [1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
  });
  queue.writeTexture({ texture: tex }, new Uint8Array(data), { bytesPerRow: 4 }, [1, 1]);
  return wrap(tex);
}

export function resize(_w, _h) {
  /* each Canvas owns its render target */
}

export function createShader() {
  throw new Error('createShader is WebGL only');
}

export async function textureToCanvas(texture, w, h) {
  const canvas = new Canvas(w, h);
  canvas.drawTexture(texture, 0, 0, w, h);
  return canvas.toCanvas(w, h);
}
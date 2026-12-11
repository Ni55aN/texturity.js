import BrickGenerator from '../generators/brick';
import { isGpuTextureHandle } from '../gpu-types.js';
import { createFullscreenPipeline, flushCommandBuffers, renderToTarget } from '../render-webgpu';

let device = null;
let queue = null;
const textures = [];
const pipelineCache = new Map();
let linearSampler = null;
const uniformBufferPool = [];
const UNIFORM_POOL_CAP = 96;
const stagingReadbackPool = [];
const STAGING_READBACK_POOL_CAP = 12;

function stagingBufferByteSize(bytesPerRow, width, height) {
  return bytesPerRow * (height - 1) + width * 4;
}

function acquireStagingReadbackBuffer(bytesPerRow, width, height) {
  const size = stagingBufferByteSize(bytesPerRow, width, height);
  const idx = stagingReadbackPool.findIndex((candidate) => candidate.size >= size);
  let buffer;
  if (idx !== -1) {
    buffer = stagingReadbackPool.splice(idx, 1)[0];
  } else {
    buffer = device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
  }
  return { buffer, bytesPerRow, size };
}

function releaseStagingReadbackBuffer(buffer) {
  if (stagingReadbackPool.length < STAGING_READBACK_POOL_CAP) {
    stagingReadbackPool.push(buffer);
    return;
  }
  buffer.destroy();
}

function unwrap(tex) {
  if (tex && tex.__texturityGpu) return tex.gpu;
  throw new Error('Expected WebGPU texture handle');
}

function wrap(gpuTexture, width, height) {
  const handle = { __texturityGpu: true, gpu: gpuTexture, width, height };
  textures.push(handle);
  return handle;
}

export function isTexture(texture) {
  return isGpuTextureHandle(texture);
}

export function getApi() {
  return 'webgpu';
}

export function getWebGPUDevice() {
  return device;
}

/** @param {import('../gpu-types.js').GpuTextureHandle} tex */
export function unwrapWebGPUTexture(tex) {
  return unwrap(tex);
}

/** @param {import('../gpu-types.js').GpuTextureHandle} tex */
export function readWebGPUTextureSize(tex) {
  if (tex && tex.__texturityGpu) {
    return { width: tex.width, height: tex.height };
  }
  throw new Error('Expected WebGPU texture handle');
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
  for (const buffer of uniformBufferPool.splice(0)) buffer.destroy();
  for (const buffer of stagingReadbackPool.splice(0)) buffer.destroy();
  if (presentGlobalsUniform) {
    presentGlobalsUniform.destroy();
    presentGlobalsUniform = null;
  }
  for (const canvas of canvasPool.splice(0)) canvas.surface?.destroy();
  device = null;
  queue = null;
}

export async function initWebGPU() {
  if (device) {
    return;
  }
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  device = await adapter.requestDevice();
  queue = device.queue;
}

function getPipeline(key, fragmentCode, bindingsWgsl, colorFormat) {
  const cacheKey = colorFormat ? `${key}|${colorFormat}` : key;
  if (pipelineCache.has(cacheKey)) return pipelineCache.get(cacheKey);
  const pipeline = createFullscreenPipeline(device, fragmentCode, bindingsWgsl, colorFormat);
  pipelineCache.set(cacheKey, pipeline);
  return pipeline;
}

function globalsBuffer(canvas) {
  if (!canvas._globalsUniform) {
    canvas._globalsUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
  }
  queue.writeBuffer(
    canvas._globalsUniform,
    0,
    new Float32Array([canvas.surfaceW, canvas.surfaceH, 0, 0])
  );
  return canvas._globalsUniform;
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
  const ephemeralBuffers = [];
  const entries = extraEntries.map((entry) => {
    const resource = entry.resource;
    if (resource && resource.buffer && resource.buffer !== globals) {
      ephemeralBuffers.push(resource.buffer);
    }
    return entry;
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: globals } }, ...entries]
  });
  if (!canvas._pendingCommandBuffers) canvas._pendingCommandBuffers = [];
  return renderToTarget(
    device,
    queue,
    canvas.surface.createView(),
    pipeline,
    bindGroup,
    loadOp,
    canvas._pendingCommandBuffers
  ).then(() => {
    deferBufferDestroy(canvas, ephemeralBuffers);
  });
}

function recycleUniformBuffer(buffer) {
  if (buffer.size <= 256 && uniformBufferPool.length < UNIFORM_POOL_CAP) {
    uniformBufferPool.push(buffer);
    return;
  }
  buffer.destroy();
}

function deferBufferDestroy(canvas, buffers) {
  if (!buffers.length) return;
  if (!canvas._buffersToDestroyAfterFlush) canvas._buffersToDestroyAfterFlush = [];
  canvas._buffersToDestroyAfterFlush.push(...buffers);
}

async function flushCanvasGpu(canvas, options = {}) {
  if (!canvas._pendingCommandBuffers?.length) return;
  await flushCommandBuffers(queue, canvas._pendingCommandBuffers, options);
  const pending = canvas._buffersToDestroyAfterFlush;
  if (pending?.length) {
    for (const buffer of pending) {
      recycleUniformBuffer(buffer);
    }
    pending.length = 0;
  }
}

function copyMappedTextureToRgba8(data, bytesPerRow, width, height, flipY) {
  const out = new Uint8Array(width * height * 4);
  if (!flipY) {
    for (let y = 0; y < height; y++) {
      out.set(data.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    }
    return out;
  }
  for (let y = 0; y < height; y++) {
    const srcY = height - 1 - y;
    out.set(data.subarray(srcY * bytesPerRow, srcY * bytesPerRow + width * 4), y * width * 4);
  }
  return out;
}

async function readGpuTextureToPixels(gpuTexture, width, height) {
  const [pixels] = await readGpuTexturesToPixels([{ texture: gpuTexture, width, height }]);
  return pixels;
}

async function readGpuTexturesToPixels(entries) {
  if (!entries.length) return [];

  const rows = entries.map(({ texture, width, height }) => {
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const { buffer } = acquireStagingReadbackBuffer(bytesPerRow, width, height);
    return { texture, width, height, bytesPerRow, buffer };
  });

  const encoder = device.createCommandEncoder();
  for (const row of rows) {
    encoder.copyTextureToBuffer(
      { texture: row.texture },
      { buffer: row.buffer, bytesPerRow: row.bytesPerRow },
      [row.width, row.height]
    );
  }
  queue.submit([encoder.finish()]);

  const pixelsList = [];
  try {
    await Promise.all(rows.map((row) => row.buffer.mapAsync(GPUMapMode.READ)));
    for (const row of rows) {
      const data = new Uint8Array(row.buffer.getMappedRange());
      pixelsList.push(copyMappedTextureToRgba8(data, row.bytesPerRow, row.width, row.height, false));
      row.buffer.unmap();
    }
  } finally {
    for (const row of rows) releaseStagingReadbackBuffer(row.buffer);
  }
  return pixelsList;
}

function pixelsToCanvas(pixels, srcW, srcH, destW, destH) {
  const destinationCanvas = document.createElement('canvas');
  destinationCanvas.width = destW;
  destinationCanvas.height = destH;
  const ctx = destinationCanvas.getContext('2d');
  const imageData = new ImageData(new Uint8ClampedArray(pixels), srcW, srcH);
  if (destW === srcW && destH === srcH) {
    ctx.putImageData(imageData, 0, 0);
    return destinationCanvas;
  }
  const tmp = document.createElement('canvas');
  tmp.width = srcW;
  tmp.height = srcH;
  tmp.getContext('2d').putImageData(imageData, 0, 0);
  ctx.drawImage(tmp, 0, 0, destW, destH);
  return destinationCanvas;
}

let presentGlobalsUniform = null;

function presentGlobalsBuffer(w, h) {
  if (!presentGlobalsUniform) {
    presentGlobalsUniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
  }
  queue.writeBuffer(presentGlobalsUniform, 0, new Float32Array([w, h, 0, 0]));
  return presentGlobalsUniform;
}

function ensureDisplayCanvas(existing, w, h) {
  const htmlCanvas = existing ?? document.createElement('canvas');
  htmlCanvas.width = w;
  htmlCanvas.height = h;
  const context = htmlCanvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'premultiplied' });
  return { htmlCanvas, context, format, w, h };
}

function encodePresentBlit(encoder, targetView, srcGpuTexture, w, h, targetFormat) {
  const pipeline = getPipeline(
    'present_fullscreen',
    `return textureSample(tex, samp, texcoord);`,
    `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
    `,
    targetFormat
  );
  const globals = presentGlobalsBuffer(w, h);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: globals } },
      { binding: 1, resource: sampler() },
      { binding: 2, resource: srcGpuTexture.createView() }
    ]
  });
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: targetView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 }
      }
    ]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(6);
  pass.end();
}

async function gpuSourceForPresent(texture, w, h, scratchCanvases) {
  if (texture.width === w && texture.height === h) {
    return unwrap(texture);
  }
  const canvas = acquireCanvas(w, h);
  canvas.drawTexture(texture, 0, 0, w, h);
  await canvas._gpuQueue;
  await flushCanvasGpu(canvas, { wait: true });
  scratchCanvases.push(canvas);
  return canvas.surface;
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

const canvasPool = [];
const CANVAS_POOL_MAX = 16;

export function acquireCanvas(w, h, clearColor = [0, 0, 0, 1]) {
  for (let i = 0; i < canvasPool.length; i++) {
    const cached = canvasPool[i];
    if (cached.w === w && cached.h === h) {
      canvasPool.splice(i, 1);
      cached._fill = clearColor;
      cached.clearSurface(clearColor);
      return cached;
    }
  }
  return new Canvas(w, h, clearColor);
}

export function releaseCanvas(canvas) {
  if (!canvas?.surface) return;
  if (canvasPool.length >= CANVAS_POOL_MAX) {
    canvas.surface.destroy();
    return;
  }
  canvas.backup = null;
  canvas._gpuQueue = Promise.resolve();
  canvas._pendingCommandBuffers.length = 0;
  canvas._buffersToDestroyAfterFlush.length = 0;
  canvasPool.push(canvas);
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
    this._pendingCommandBuffers = [];
    this._buffersToDestroyAfterFlush = [];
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
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture(
      { texture: this.surface },
      { texture: tex },
      [this.surfaceW, this.surfaceH]
    );
    if (!this._pendingCommandBuffers) this._pendingCommandBuffers = [];
    this._pendingCommandBuffers.push(encoder.finish());
    return flushCanvasGpu(this, { wait: true }).then(() => wrap(tex, this.surfaceW, this.surfaceH));
  }

  async _readSurfacePixels() {
    await flushCanvasGpu(this, { wait: false });
    return readGpuTextureToPixels(this.surface, this.surfaceW, this.surfaceH);
  }

  _enqueue(fn) {
    this._gpuQueue = this._gpuQueue
      .then(async () => {
        await fn();
      })
      .catch((err) => {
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
    const pixels = await this._readSurfacePixels();
    return pixelsToCanvas(pixels, this.surfaceW, this.surfaceH, w, h);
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
    const src = unwrap(texture);
    const params = writeUniform(new Float32Array([tx, ty, repeat, 0]));
    return this._enqueue(() =>
      drawWithPipeline(
        this,
        'transform_tiles',
        `
      let txf = fract(params.x);
      let tyf = fract(params.y);
      let rep = params.z;
      let dw = globals.resolution.x / (rep + 1.0);
      let dh = globals.resolution.y / (rep + 1.0);
      let fx = (pos.x / dw) - txf;
      let fy = (pos.y / dh) - tyf;
      let xi = i32(floor(fx));
      let yi = i32(floor(fy));
      if (xi < -1 || xi > i32(rep) || yi < -1 || yi > i32(rep)) {
        discard;
      }
      let ux = fract(fx);
      let uy = 1.0 - fract(fy);
      return textureSample(tex, samp, clamp(vec2f(ux, uy), vec2f(0.0), vec2f(1.0)));
      `,
        `
      @group(0) @binding(1) var<uniform> params: vec4f;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var tex: texture_2d<f32>;
      `,
        [
          { binding: 1, resource: { buffer: params } },
          { binding: 2, resource: sampler() },
          { binding: 3, resource: src.createView() }
        ],
        'clear'
      )
    );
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
        await flushCanvasGpu(this, { wait: true });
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
      await flushCanvasGpu(this, { wait: true });
      return this._copySurfaceToGpuTexture();
    });
  }

  toSrc() {
    throw new Error('Use toCanvas() — WebGPU readback is async');
  }
}

function writeUniform(data) {
  const size = Math.max(16, data.byteLength);
  let buffer = uniformBufferPool.find((candidate) => candidate.size >= size);
  if (buffer) {
    uniformBufferPool.splice(uniformBufferPool.indexOf(buffer), 1);
  } else {
    buffer = device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
  }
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
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.COPY_SRC
  });
  queue.writeTexture({ texture: tex }, new Uint8Array(data), { bytesPerRow: 4 }, [1, 1]);
  return wrap(tex, 1, 1);
}

export function resize(_w, _h) {
  /* each Canvas owns its render target */
}

export function createShader() {
  throw new Error('createShader is WebGL only');
}

/**
 * Blit GPU textures into WebGPU HTML canvases (no CPU mapAsync). Optional `reuseCanvases`
 * are updated in place for stable DOM nodes.
 * @param {(HTMLCanvasElement | null | undefined)[]} [reuseCanvases]
 */
export async function waitForGpuPresentation() {
  await queue.onSubmittedWorkDone();
}

/**
 * @param {(HTMLCanvasElement | null | undefined)[]} [reuseCanvases]
 * @param {{ wait?: boolean }} [options] wait=false — pair with `waitForGpuPresentation()` for one fence per frame.
 */
export async function texturesToDisplayCanvases(textures, w, h, reuseCanvases, options = {}) {
  const encoder = device.createCommandEncoder();
  const scratchCanvases = [];
  const results = new Array(textures.length);

  for (let index = 0; index < textures.length; index++) {
    const texture = textures[index];
    const srcGpu = await gpuSourceForPresent(texture, w, h, scratchCanvases);
    const display = ensureDisplayCanvas(reuseCanvases?.[index] ?? null, w, h);
    const targetView = display.context.getCurrentTexture().createView();
    encodePresentBlit(encoder, targetView, srcGpu, w, h, display.format);
    results[index] = display.htmlCanvas;
  }

  queue.submit([encoder.finish()]);
  if (options.wait !== false) {
    await queue.onSubmittedWorkDone();
  }

  for (const canvas of scratchCanvases) {
    releaseCanvas(canvas);
  }

  return results;
}

export async function textureToCanvas(texture, w, h) {
  const [canvas] = await texturesToCanvases([texture], w, h);
  return canvas;
}

export async function texturesToCanvases(textures, w, h, options = {}) {
  const forceDraw = options.forceDraw === true;
  const scaled = [];
  const direct = [];

  textures.forEach((texture, index) => {
    const tw = texture.width;
    const th = texture.height;
    if (!forceDraw && tw === w && th === h) {
      direct.push({ index, gpu: unwrap(texture), texture });
    } else {
      scaled.push({ index, texture });
    }
  });

  const results = new Array(textures.length);

  if (direct.length) {
    const pixelsList = await readGpuTexturesToPixels(
      direct.map((row) => ({ texture: row.gpu, width: w, height: h }))
    );
    direct.forEach((row, i) => {
      results[row.index] = pixelsToCanvas(pixelsList[i], w, h, w, h);
    });
  }

  await Promise.all(
    scaled.map(async ({ index, texture }) => {
      const canvas = acquireCanvas(w, h);
      canvas.drawTexture(texture, 0, 0, w, h);
      results[index] = await canvas.toCanvas(w, h);
      releaseCanvas(canvas);
    })
  );

  return results;
}
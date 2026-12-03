import BrickGenerator from '../generators/brick';
import TransformGenerator from '../generators/transform';
import { isGpuTextureHandle } from '../gpu-types.js';
import { createFullscreenPipeline, renderToTarget } from '../render-webgpu';

let device = null;
let queue = null;
let surface = null;
let surfaceW = 0;
let surfaceH = 0;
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

function ensureSurface(w, h) {
  if (surface && surfaceW === w && surfaceH === h) return;
  if (surface) surface.destroy();
  surfaceW = w;
  surfaceH = h;
  surface = device.createTexture({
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
  if (surface) {
    surface.destroy();
    surface = null;
  }
  device = null;
  queue = null;
  surfaceW = 0;
  surfaceH = 0;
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

function globalsBuffer() {
  const buffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  queue.writeBuffer(buffer, 0, new Float32Array([surfaceW, surfaceH, 0, 0]));
  return buffer;
}

function sampler() {
  if (!linearSampler) {
    linearSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  }
  return linearSampler;
}

function drawWithPipeline(key, fragment, bindings, extraEntries, loadOp = 'load') {
  const pipeline = getPipeline(key, fragment, bindings);
  const globals = globalsBuffer();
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
  return renderToTarget(device, queue, surface.createView(), pipeline, bindGroup, loadOp).then(
    () => {
      for (const buffer of ephemeralBuffers) buffer.destroy();
    }
  );
}

function wgslExpr(expression) {
  return expression.replace(/\ba\b/g, 'a').replace(/\+/g, '+');
}

export class Canvas {
  constructor(w, h, clearColor = [0, 0, 0, 1]) {
    this.w = w;
    this.h = h;
    this.backup = null;
    this._fill = clearColor;
    ensureSurface(w, h);
    this.clearSurface(clearColor);
  }

  clearSurface(color = [0, 0, 0, 1]) {
    drawWithPipeline(
      'clear',
      `return vec4f(${color[0]}, ${color[1]}, ${color[2]}, ${color[3]});`,
      '',
      [],
      'clear'
    );
  }

  async toCanvas(w, h) {
    await queue.onSubmittedWorkDone();
    const pixels = await readSurfacePixels();
    const destinationCanvas = document.createElement('canvas');
    destinationCanvas.width = w;
    destinationCanvas.height = h;
    const tmp = document.createElement('canvas');
    tmp.width = surfaceW;
    tmp.height = surfaceH;
    const imageData = new ImageData(new Uint8ClampedArray(pixels), surfaceW, surfaceH);
    tmp.getContext('2d').putImageData(imageData, 0, 0);
    destinationCanvas.getContext('2d').drawImage(tmp, 0, 0, w, h);
    return destinationCanvas;
  }

  save() {
    this.backup = { texture: this.toTexture(), width: surfaceW, height: surfaceH };
    return this;
  }

  restore() {
    if (!this.backup) throw new Error('nothing to restore');
    ensureSurface(this.backup.width, this.backup.height);
    this.drawTexture(this.backup.texture, 0, 0, this.backup.width, this.backup.height);
    this.backup = null;
    return this;
  }

  transform(texture, tx, ty, repeat) {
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
    drawWithPipeline(
      'solid_rect',
      `
      let px = pos.xy;
      let inside = px.x >= rect.x && px.x < rect.x + rect.z && px.y >= rect.y && px.y < rect.y + rect.w;
      return select(vec4f(0.0), color, inside);
      `,
      `
      @group(0) @binding(1) var<uniform> rect: vec4f;
      @group(0) @binding(2) var<uniform> color: vec4f;
      `,
      [
        { binding: 1, resource: { buffer: rectBuf } },
        { binding: 2, resource: { buffer: colorBuf } }
      ]
    );
    return this;
  }

  drawCircle(r) {
    drawWithPipeline(
      'circle',
      `
      let c = texcoord * 2.0 - vec2f(1.0);
      return vec4f(vec3f(select(0.0, 1.0, distance(c, vec2f(0.0)) < radius)), 1.0);
      `,
      `@group(0) @binding(1) var<uniform> radius: f32;`,
      [{ binding: 1, resource: { buffer: writeUniform(new Float32Array([r])) } }]
    );
    return this;
  }

  async drawTexture(texture, x, y, w, h, _params, uvs) {
    const src = unwrap(texture);
    const blit = () =>
      drawWithPipeline(
        'blit',
        `return textureSample(tex, samp, texcoord);`,
        `
        @group(0) @binding(1) var samp: sampler;
        @group(0) @binding(2) var tex: texture_2d<f32>;
        `,
        [
          { binding: 1, resource: sampler() },
          { binding: 2, resource: src.createView() }
        ]
      );
    if (x instanceof Array) {
      for (const _rect of x) {
        await blit();
      }
    } else {
      await blit();
    }
    return this;
  }

  fillStyle(color) {
    this._fill = color;
    return this;
  }

  noise() {
    const seed = Math.random();
    drawWithPipeline(
      'noise',
      `
      let n = fract(sin(dot(texcoord * 10.0, vec2f(12.9898, 78.233) + vec2f(seed))) * 43758.5453);
      return vec4f(vec3f(n), 1.0);
      `,
      `@group(0) @binding(1) var<uniform> seed: f32;`,
      [{ binding: 1, resource: { buffer: writeUniform(new Float32Array([seed])) } }],
      'clear'
    );
    return this;
  }

  blur(texture, iterations) {
    iterations = Math.min(iterations, 100);
    const kernel = new Array(9).fill(1 / 9);
    let current = texture;
    for (let i = 0; i < iterations; i++) {
      this.convolution(current, kernel);
      if (i > 0) disposeTexture(current);
      if (i + 1 < iterations) current = this.toTexture();
    }
    return this;
  }

  convolution(texture, matrix) {
    const src = unwrap(texture);
    drawWithPipeline(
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
      ]
    );
    return this;
  }

  blend(texture, b, expression) {
    const src = unwrap(texture);
    const expr = wgslExpr(expression);
    let body = 'let a = textureSample(tex1, samp, texcoord).rgb;\n';
    const entries = [
      { binding: 1, resource: sampler() },
      { binding: 2, resource: src.createView() }
    ];
    let bindings = `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex1: texture_2d<f32>;
    `;
    if (b && b.__texturityGpu) {
      body += 'let b = textureSample(tex2, samp, texcoord).rgb;\n';
      bindings += '@group(0) @binding(3) var tex2: texture_2d<f32>;';
      entries.push({ binding: 3, resource: unwrap(b).createView() });
    } else if (b instanceof Array) {
      body += `let b = vec3f(${b[0]}, ${b[1]}, ${b[2]});\n`;
    } else {
      body += `let b = vec3f(${b});\n`;
    }
    body += `return vec4f(${expr}, 1.0);`;
    drawWithPipeline(`blend_${expression}`, body, bindings, entries);
    return this;
  }

  normalMap(texture, scale) {
    const src = unwrap(texture);
    drawWithPipeline(
      'normal',
      `
      fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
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
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> scale: f32;
      `,
      [
        { binding: 1, resource: sampler() },
        { binding: 2, resource: src.createView() },
        { binding: 3, resource: { buffer: writeUniform(new Float32Array([scale])) } }
      ]
    );
    return this;
  }

  toTexture() {
    const tex = device.createTexture({
      size: [surfaceW, surfaceH],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture({ texture: surface }, { texture: tex }, [surfaceW, surfaceH]);
    queue.submit([encoder.finish()]);
    return wrap(tex);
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

async function readSurfacePixels() {
  const bytesPerRow = Math.ceil((surfaceW * 4) / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * surfaceH,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: surface }, { buffer, bytesPerRow }, [surfaceW, surfaceH]);
  queue.submit([encoder.finish()]);
  await queue.onSubmittedWorkDone();
  await buffer.mapAsync(GPUMapMode.READ);
  const range = buffer.getMappedRange();
  const data = new Uint8Array(range);
  const out = new Uint8Array(surfaceW * surfaceH * 4);
  for (let y = 0; y < surfaceH; y++) {
    out.set(data.subarray(y * bytesPerRow, y * bytesPerRow + surfaceW * 4), y * surfaceW * 4);
  }
  buffer.unmap();
  buffer.destroy();
  return out;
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

export function resize(w, h) {
  ensureSurface(w, h);
}

export function createShader() {
  throw new Error('createShader is WebGL only');
}

export async function textureToCanvas(texture, w, h) {
  const canvas = new Canvas(w, h);
  await canvas.drawTexture(texture, 0, 0, w, h);
  return canvas.toCanvas(w, h);
}
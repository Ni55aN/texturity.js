import {
  createFullscreenPipeline,
  createFullscreenPipelineAsync,
  encodeFullscreenPass
} from '../render-webgpu.js';

let device = null;
let queue = null;
let inFlightInitPromise = null;
let initGeneration = 0;
const textures = new Set();
const emptyTextureCache = new Map();
const deviceLostListeners = new Set();

const pendingGpuDestroys = [];
let destroyTimer = null;

function assertDevice() {
  if (!device || !queue) {
    throw new Error('WebGPU backend is not initialized (call init("webgpu") first)');
  }
}

function scheduleGpuDestroy(gpuTexture) {
  if (!gpuTexture) return;
  pendingGpuDestroys.push(gpuTexture);
  if (destroyTimer !== null) return;
  destroyTimer = setTimeout(() => {
    destroyTimer = null;
    flushGpuBatch();
    const batch = pendingGpuDestroys.splice(0, pendingGpuDestroys.length);
    for (const tex of batch) {
      tex.destroy();
    }
  }, 0);
}

/** Immediately flushes active batch and destroys any queued GPU textures. */
export function flushPendingGpuDestroys() {
  if (destroyTimer !== null) {
    clearTimeout(destroyTimer);
    destroyTimer = null;
  }
  if (pendingGpuDestroys.length === 0) return;
  flushGpuBatch();
  const batch = pendingGpuDestroys.splice(0, pendingGpuDestroys.length);
  for (const tex of batch) {
    tex.destroy();
  }
}

export function onDeviceLost(listener) {
  deviceLostListeners.add(listener);
  return () => deviceLostListeners.delete(listener);
}

const pipelineCache = new Map();
const dynamicBlendKeys = [];
const MAX_DYNAMIC_BLEND_PIPELINES = 128;
let linearSampler = null;
let repeatLinearSampler = null;

// --- A2: Cached globals uniform buffer per resolution ---
const globalsBySize = new Map();

function globalsBufferForSize(w, h) {
  const key = `${w}x${h}`;
  const cached = globalsBySize.get(key);
  if (cached) return cached;
  const buf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  queue.writeBuffer(buf, 0, new Float32Array([w, h, 0, 0]));
  globalsBySize.set(key, buf);
  return buf;
}

// --- A2: Uniform Ring Buffer (64 KB, 256-byte aligned slices, 1 writeBuffer per submit) ---
const RING_SIZE = 65536;
const RING_ALIGN = 256;
let ringBuffer = null;
const ringStaging = new Uint8Array(RING_SIZE);
let ringCursor = 0;

function ensureRingBuffer() {
  if (!ringBuffer) {
    ringBuffer = device.createBuffer({
      size: RING_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
  }
  return ringBuffer;
}

function alignedSliceSize(data) {
  return Math.ceil(Math.max(16, data.byteLength) / RING_ALIGN) * RING_ALIGN;
}

function allocUniformSlices(dataList) {
  let totalAligned = 0;
  const sizes = dataList.map((data) => {
    const sz = alignedSliceSize(data);
    totalAligned += sz;
    return sz;
  });
  if (totalAligned > RING_SIZE) {
    throw new Error(`Uniform allocation (${totalAligned} bytes) exceeds ring buffer size (${RING_SIZE})`);
  }
  if (ringCursor + totalAligned > RING_SIZE) {
    flushGpuBatch();
  }
  const buffer = ensureRingBuffer();
  return dataList.map((data, i) => {
    const size = sizes[i];
    const offset = ringCursor;
    const srcBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    ringStaging.set(srcBytes, offset);
    ringCursor += size;
    return { buffer, offset, size };
  });
}

function allocUniformSlice(data) {
  return allocUniformSlices([data])[0];
}

// --- A1 + D13: Shared GPUCommandEncoder batching with TDR-safe pass chunking ---
let batchDepth = 0;
let batchEncoder = null;
let batchPassCount = 0;
let batchMaxSize = 512;

function maxPassesPerSubmit(size) {
  if (size >= 4096) return 6;
  if (size >= 2048) return 16;
  return 256;
}

function getOrCreateBatchEncoder() {
  if (!batchEncoder) {
    batchEncoder = device.createCommandEncoder();
  }
  return batchEncoder;
}

export function beginGpuBatch() {
  batchDepth += 1;
}

export function flushGpuBatch() {
  if (ringCursor > 0 && ringBuffer && queue) {
    queue.writeBuffer(ringBuffer, 0, ringStaging, 0, ringCursor);
    ringCursor = 0;
  }
  if (batchEncoder) {
    const encoder = batchEncoder;
    batchEncoder = null;
    batchPassCount = 0;
    if (queue) {
      queue.submit([encoder.finish()]);
    }
  }
}

export function endGpuBatch() {
  if (batchDepth > 0) batchDepth -= 1;
  if (batchDepth === 0) {
    flushGpuBatch();
  }
}

function recordBatchPass(size) {
  batchMaxSize = Math.max(batchMaxSize, size);
  batchPassCount += 1;
  if (batchDepth === 0 || batchPassCount >= maxPassesPerSubmit(batchMaxSize)) {
    flushGpuBatch();
    batchMaxSize = 0;
  }
}

// --- D11: Byte-budgeted surfaceTexturePool ---
const SURFACE_POOL_MAX_BYTES = 128 * 1024 * 1024;
const surfaceTexturePool = new Map();
let surfacePoolBytes = 0;
let lastPoolSizeKey = null;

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

function clearSurfaceTexturePool() {
  if (surfaceTexturePool.size === 0) return;
  flushGpuBatch();
  for (const list of surfaceTexturePool.values()) {
    for (const tex of list) tex.destroy();
  }
  surfaceTexturePool.clear();
  surfacePoolBytes = 0;
}

function acquireSurfaceTexture(w, h) {
  const key = `${w}x${h}`;
  if (lastPoolSizeKey && lastPoolSizeKey !== key) {
    clearSurfaceTexturePool();
  }
  lastPoolSizeKey = key;
  const list = surfaceTexturePool.get(key);
  if (list && list.length > 0) {
    const tex = list.pop();
    surfacePoolBytes = Math.max(0, surfacePoolBytes - w * h * 4);
    return tex;
  }
  return createSurfaceTexture(w, h);
}

// --- A4: Shared ping-pong scratch texture for blur() ---
let blurScratch = null;
let blurScratchW = 0;
let blurScratchH = 0;

function getBlurScratch(w, h) {
  if (blurScratch && blurScratchW === w && blurScratchH === h) {
    return blurScratch;
  }
  if (blurScratch) {
    scheduleGpuDestroy(blurScratch);
  }
  blurScratch = createSurfaceTexture(w, h);
  blurScratchW = w;
  blurScratchH = h;
  return blurScratch;
}

// --- Staging readback pool (CPU export only) ---
const stagingReadbackPool = [];
const STAGING_READBACK_POOL_CAP = 12;

function stagingBufferByteSize(bytesPerRow, width, height) {
  if (width <= 0 || height <= 0) {
    throw new Error(`Invalid texture dimensions for readback: ${width}x${height}`);
  }
  return bytesPerRow * (height - 1) + width * 4;
}

function acquireStagingReadbackBuffer(bytesPerRow, width, height) {
  const size = stagingBufferByteSize(bytesPerRow, width, height);
  for (let i = stagingReadbackPool.length - 1; i >= 0; i--) {
    if (stagingReadbackPool[i].size > size * 4) {
      stagingReadbackPool[i].destroy();
      stagingReadbackPool.splice(i, 1);
    }
  }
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
  if (tex && tex.__texturityGpu && tex.gpu) return tex.gpu;
  throw new Error('Expected WebGPU texture handle');
}

function wrap(gpuTexture, width, height) {
  const handle = { __texturityGpu: true, gpu: gpuTexture, width, height, device };
  textures.add(handle);
  return handle;
}

export function isTexture(texture) {
  return Boolean(texture && texture.__texturityGpu && texture.gpu && texture.device === device);
}

export function getApi() {
  return 'webgpu';
}

export function getWebGPUDevice() {
  return device;
}

export function unwrapWebGPUTexture(tex) {
  return unwrap(tex);
}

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
  dynamicBlendKeys.length = 0;
}

export function hasActiveResources() {
  return textures.size > 0;
}

function resetDeviceState() {
  batchDepth = 0;
  batchEncoder = null;
  batchPassCount = 0;
  ringCursor = 0;
  ringBuffer = null;
  globalsBySize.clear();
  pipelineCache.clear();
  dynamicBlendKeys.length = 0;
  linearSampler = null;
  repeatLinearSampler = null;
  blurScratch = null;
  blurScratchW = 0;
  blurScratchH = 0;
  stagingReadbackPool.length = 0;
  surfaceTexturePool.clear();
  surfacePoolBytes = 0;
  lastPoolSizeKey = null;
  textures.clear();
  emptyTextureCache.clear();
}

export async function shutdownWebGPU() {
  initGeneration += 1;
  inFlightInitPromise = null;
  const oldDevice = device;
  flushGpuBatch();
  disposeTextures();
  flushPendingGpuDestroys();
  for (const handle of emptyTextureCache.values()) {
    handle.gpu?.destroy();
  }
  emptyTextureCache.clear();
  clearCache();
  clearSurfaceTexturePool();
  if (blurScratch) {
    blurScratch.destroy();
    blurScratch = null;
    blurScratchW = 0;
    blurScratchH = 0;
  }
  for (const buf of globalsBySize.values()) buf.destroy();
  globalsBySize.clear();
  if (ringBuffer) {
    ringBuffer.destroy();
    ringBuffer = null;
  }
  ringCursor = 0;
  for (const buffer of stagingReadbackPool.splice(0)) buffer.destroy();
  linearSampler = null;
  repeatLinearSampler = null;
  device = null;
  queue = null;
  if (oldDevice) {
    try {
      oldDevice.destroy();
    } catch {
      /* ignore if already destroyed */
    }
  }
}

// --- Single source of truth for built-in WGSL shaders (top-down texcoord; glTexcoord for GL procedural parity) ---
const WGSL_SPECS = {
  clear: [
    `return clearColor;`,
    `@group(0) @binding(1) var<uniform> clearColor: vec4f;`
  ],
  blit: [
    `return textureSample(tex, samp, texcoord);`,
    `@group(0) @binding(1) var samp: sampler;\n@group(0) @binding(2) var tex: texture_2d<f32>;`
  ],
  blit_rect: [
    `
      let u = (pos.x - rect.x) / rect.z;
      let v = (pos.y - rect.y) / rect.w;
      if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        discard;
      }
      return textureSample(tex, samp, vec2f(u, v));
    `,
    `
      @group(0) @binding(1) var<uniform> rect: vec4f;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var tex: texture_2d<f32>;
    `
  ],
  present_fullscreen: [
    `return textureSample(tex, samp, texcoord);`,
    `@group(0) @binding(1) var samp: sampler;\n@group(0) @binding(2) var tex: texture_2d<f32>;`
  ],
  circle: [
    `
      let c = glTexcoord * 2.0 - vec2f(1.0);
      return vec4f(vec3f(select(0.0, 1.0, distance(c, vec2f(0.0)) < radius)), 1.0);
    `,
    `@group(0) @binding(1) var<uniform> radius: f32;`
  ],
  bricks_procedural: [
    `
      let ly = max(1.0, params.x);
      let mw = params.y;
      let mh = params.z;
      let hd = globals.resolution.y / ly;
      let wd = globals.resolution.x / ly * 2.0;
      let row = floor(pos.y / hd);
      let rowOdd = row - floor(row / 2.0) * 2.0;
      let ox = pos.x + rowOdd * (wd * 0.5);
      let lx = ox - floor(ox / wd) * wd;
      let lyPos = pos.y - row * hd;
      let insideX = lx >= mw && lx < (wd - mw);
      let insideY = lyPos >= mh && lyPos < (hd - mh);
      return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), insideX && insideY);
    `,
    `@group(0) @binding(1) var<uniform> params: vec4f;`
  ],
  noise: [
    `
      let n = cnoise((glTexcoord * 2.0 - vec2f(1.0)) * 10.0);
      return vec4f(vec3f(n), 1.0);
    `,
    `
      @group(0) @binding(1) var<uniform> seed: f32;
      fn mod289v4(x: vec4f) -> vec4f { return x - floor(x * (1.0 / 289.0)) * 289.0; }
      fn permute(x: vec4f) -> vec4f { return mod289v4(((x * 34.0) + 2.0) * x); }
      fn taylorInvSqrt(r: vec4f) -> vec4f { return 1.79284291400159 - 0.85373472095314 * r; }
      fn fade(t: vec2f) -> vec2f { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
      fn cnoise(P: vec2f) -> f32 {
        var Pi = floor(P.xyxy) + vec4f(0.0, 0.0, 1.0, 1.0);
        let Pf = fract(P.xyxy) - vec4f(0.0, 0.0, 1.0, 1.0);
        Pi = mod289v4(Pi);
        let ix = Pi.xzxz;
        let iy = Pi.yyww;
        let fx = Pf.xzxz;
        let fy = Pf.yyww;
        let i = permute(permute(ix) + iy);
        var gx = fract((seed / 4.0 + 0.4) * i * (1.0 / 41.0)) * 2.0 - 1.0;
        let gy = abs(gx) - 0.5;
        let tx = floor(gx + 0.5);
        gx = gx - tx;
        var g00 = vec2f(gx.x, gy.x);
        var g10 = vec2f(gx.y, gy.y);
        var g01 = vec2f(gx.z, gy.z);
        var g11 = vec2f(gx.w, gy.w);
        let norm = taylorInvSqrt(vec4f(dot(g00, g00), dot(g01, g01), dot(g10, g10), dot(g11, g11)));
        g00 *= norm.x;
        g01 *= norm.y;
        g10 *= norm.z;
        g11 *= norm.w;
        let n00 = dot(g00, vec2f(fx.x, fy.x));
        let n10 = dot(g10, vec2f(fx.y, fy.y));
        let n01 = dot(g01, vec2f(fx.z, fy.z));
        let n11 = dot(g11, vec2f(fx.w, fy.w));
        let fade_xy = fade(Pf.xy);
        let n_x = mix(vec2f(n00, n01), vec2f(n10, n11), fade_xy.x);
        let n_xy = mix(n_x.x, n_x.y, fade_xy.y);
        return 2.3 * n_xy;
      }
    `
  ],
  normal: [
    `
      let px = vec2f(1.0 / globals.resolution.x, 1.0 / globals.resolution.y);
      let c = grey(textureSample(tex, samp, texcoord).rgb);
      let cx = grey(textureSample(tex, samp, texcoord + vec2f(px.x, 0.0)).rgb);
      let cy = grey(textureSample(tex, samp, texcoord - vec2f(0.0, px.y)).rgb);
      let dx = (c - cx) * scale;
      let dy = (c - cy) * scale;
      let nz = 1.0;
      let len = sqrt(dx * dx + dy * dy + nz * nz);
      return vec4f(vec3f(dx / len, -dy / len, nz / len) * 0.5 + 0.5, 1.0);
    `,
    `
      fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> scale: f32;
    `
  ],
  convolution_v2: [
    `
      var sum = vec3f(0.0);
      var i = 0;
      for (var ox = -1; ox <= 1; ox++) {
        for (var oy = -1; oy <= 1; oy++) {
          let offset = vec2f(f32(ox), f32(oy)) / globals.resolution;
          let row = i / 3;
          let col = i - row * 3;
          sum += textureSample(tex, samp, texcoord + offset).rgb * matrix[row][col];
          i++;
        }
      }
      return vec4f(sum, 1.0);
    `,
    `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> matrix: array<vec4f, 3>;
    `
  ],
  blur_1d: [
    `
      let dir = params.xy;
      let radius = i32(params.z);
      var sum = textureSample(tex, samp, texcoord).rgb;
      var weightSum = 1.0;
      let maxPairs = min(radius, 12);
      for (var i = 1; i <= maxPairs; i++) {
        let off = dir * (f32(i) * 2.0 - 0.5);
        sum += textureSample(tex, samp, texcoord + off).rgb * 2.0;
        sum += textureSample(tex, samp, texcoord - off).rgb * 2.0;
        weightSum += 4.0;
      }
      return vec4f(sum / weightSum, 1.0);
    `,
    `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> params: vec4f;
    `
  ],
  transform_tiles: [
    `
      let rep = max(0.0, params.z);
      let count = rep + 1.0;
      let uv = fract((texcoord * count) - params.xy);
      return textureSample(tex, samp, uv);
    `,
    `
      @group(0) @binding(1) var<uniform> params: vec4f;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var tex: texture_2d<f32>;
    `
  ],
  solid_rect: [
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
    `
  ]
};

const PREWARM_KEYS = ['clear', 'blit', 'circle', 'bricks_procedural', 'noise', 'normal', 'blur_1d', 'convolution_v2'];

function prewarmPipelines(targetDevice) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  const tasks = PREWARM_KEYS.map((key) => {
    if (pipelineCache.has(key)) return Promise.resolve();
    const [frag, bindings] = WGSL_SPECS[key];
    return createFullscreenPipelineAsync(targetDevice, frag, bindings)
      .then((pipeline) => {
        if (device === targetDevice && !pipelineCache.has(key)) {
          pipelineCache.set(key, pipeline);
        }
      })
      .catch(() => {});
  });
  const presentKey = `present_fullscreen|${format}`;
  if (!pipelineCache.has(presentKey)) {
    const [frag, bindings] = WGSL_SPECS.present_fullscreen;
    tasks.push(
      createFullscreenPipelineAsync(targetDevice, frag, bindings, format)
        .then((pipeline) => {
          if (device === targetDevice && !pipelineCache.has(presentKey)) {
            pipelineCache.set(presentKey, pipeline);
          }
        })
        .catch(() => {})
    );
  }
  return Promise.all(tasks);
}

export async function initWebGPU() {
  if (device) {
    return;
  }
  if (inFlightInitPromise) {
    return inFlightInitPromise;
  }
  const gen = ++initGeneration;
  inFlightInitPromise = (async () => {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    if (gen !== initGeneration) return;
    const createdDevice = await adapter.requestDevice();
    if (gen !== initGeneration) {
      try {
        createdDevice.destroy();
      } catch {
        /* ignore */
      }
      return;
    }
    createdDevice.lost.then((info) => {
      console.warn('[texturity.js webgpu] device lost:', info.reason, info.message);
      if (device === createdDevice) {
        initGeneration += 1;
        device = null;
        queue = null;
        resetDeviceState();
        for (const listener of deviceLostListeners) {
          try {
            listener(info);
          } catch (err) {
            console.error('[texturity.js webgpu] deviceLost listener error:', err);
          }
        }
      }
    });
    device = createdDevice;
    queue = createdDevice.queue;
    void prewarmPipelines(createdDevice);
  })().finally(() => {
    inFlightInitPromise = null;
  });
  return inFlightInitPromise;
}

function getPipeline(key, fragmentCode, bindingsWgsl, colorFormat, isDynamicBlend = false) {
  const cacheKey = colorFormat ? `${key}|${colorFormat}` : key;
  if (pipelineCache.has(cacheKey)) return pipelineCache.get(cacheKey);
  const pipeline = createFullscreenPipeline(device, fragmentCode, bindingsWgsl, colorFormat);
  if (isDynamicBlend) {
    if (dynamicBlendKeys.length >= MAX_DYNAMIC_BLEND_PIPELINES) {
      const oldest = dynamicBlendKeys.shift();
      pipelineCache.delete(oldest);
    }
    dynamicBlendKeys.push(cacheKey);
  }
  pipelineCache.set(cacheKey, pipeline);
  return pipeline;
}

function getSpecPipeline(key, colorFormat) {
  const [frag, bindings] = WGSL_SPECS[key];
  return getPipeline(key, frag, bindings, colorFormat);
}

function sampler() {
  if (!linearSampler) {
    linearSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge'
    });
  }
  return linearSampler;
}

function repeatSampler() {
  if (!repeatLinearSampler) {
    repeatLinearSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat'
    });
  }
  return repeatLinearSampler;
}

function drawToTarget(targetTex, w, h, key, fragment, bindings, extraEntries, loadOp = 'clear', clearValue, isDynamicBlend = false) {
  const pipeline = getPipeline(key, fragment, bindings, undefined, isDynamicBlend);
  const globals = globalsBufferForSize(w, h);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: globals } }, ...extraEntries]
  });
  const encoder = getOrCreateBatchEncoder();
  encodeFullscreenPass(encoder, targetTex.createView(), pipeline, bindGroup, loadOp, clearValue);
  recordBatchPass(Math.max(w, h));
}

function drawWithSpec(canvas, key, extraEntries, loadOp = 'load') {
  const [frag, bindings] = WGSL_SPECS[key];
  canvas._ensureSurfaceAllocated();
  drawToTarget(
    canvas.surface,
    canvas.surfaceW,
    canvas.surfaceH,
    key,
    frag,
    bindings,
    extraEntries,
    loadOp,
    toClearColorObj(canvas._clearColor)
  );
}

function drawWithPipeline(canvas, key, fragment, bindings, extraEntries, loadOp = 'load', isDynamicBlend = false) {
  canvas._ensureSurfaceAllocated();
  drawToTarget(
    canvas.surface,
    canvas.surfaceW,
    canvas.surfaceH,
    key,
    fragment,
    bindings,
    extraEntries,
    loadOp,
    toClearColorObj(canvas._clearColor),
    isDynamicBlend
  );
}

function toClearColorObj(color) {
  if (!color) return { r: 0, g: 0, b: 0, a: 1 };
  return { r: color[0] ?? 0, g: color[1] ?? 0, b: color[2] ?? 0, a: color[3] ?? 1 };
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
    const srcRow = (height - 1 - y) * bytesPerRow;
    out.set(data.subarray(srcRow, srcRow + width * 4), y * width * 4);
  }
  return out;
}

async function readGpuTexturesToPixels(entries) {
  if (!entries.length) return [];
  assertDevice();
  flushGpuBatch();
  const ownerDevice = device;

  const rows = entries.map(({ texture, width, height }) => {
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const { buffer } = acquireStagingReadbackBuffer(bytesPerRow, width, height);
    return { texture, width, height, bytesPerRow, buffer };
  });

  const encoder = ownerDevice.createCommandEncoder();
  for (const row of rows) {
    encoder.copyTextureToBuffer(
      { texture: row.texture },
      { buffer: row.buffer, bytesPerRow: row.bytesPerRow },
      [row.width, row.height]
    );
  }
  ownerDevice.queue.submit([encoder.finish()]);

  const pixelsList = [];
  const safeToRecycle = new Set();
  try {
    await Promise.all(rows.map((row) => row.buffer.mapAsync(GPUMapMode.READ)));
    for (const row of rows) {
      const data = new Uint8Array(row.buffer.getMappedRange());
      pixelsList.push(copyMappedTextureToRgba8(data, row.bytesPerRow, row.width, row.height, false));
      row.buffer.unmap();
      safeToRecycle.add(row.buffer);
    }
  } finally {
    for (const row of rows) {
      if (device === ownerDevice && safeToRecycle.has(row.buffer)) {
        releaseStagingReadbackBuffer(row.buffer);
      } else {
        row.buffer.destroy();
      }
    }
  }
  return pixelsList;
}

function pixelsToCanvas(pixels, srcW, srcH, destW, destH, targetCanvas) {
  const destinationCanvas = targetCanvas ?? document.createElement('canvas');
  if (destinationCanvas.width !== destW) destinationCanvas.width = destW;
  if (destinationCanvas.height !== destH) destinationCanvas.height = destH;
  const ctx = destinationCanvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire 2D context for readback target canvas');
  }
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

// --- A6: Cached GPUCanvasContext configuration ---
const configuredCanvases = new WeakMap();

function ensureDisplayCanvas(existing, w, h) {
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

export function unconfigureDisplayCanvas(htmlCanvas) {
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
}

function encodePresentBlit(encoder, targetView, srcGpuTexture, w, h, targetFormat) {
  const pipeline = getSpecPipeline('present_fullscreen', targetFormat);
  const globals = globalsBufferForSize(w, h);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: globals } },
      { binding: 1, resource: sampler() },
      { binding: 2, resource: srcGpuTexture.createView() }
    ]
  });
  encodeFullscreenPass(encoder, targetView, pipeline, bindGroup, 'clear');
}

function blitRect(canvas, texture, x, y, w, h) {
  const src = unwrap(texture);
  const rectBuf = allocUniformSlice(new Float32Array([x, y, w, h]));
  const isFull = x === 0 && y === 0 && w === canvas.surfaceW && h === canvas.surfaceH;
  const loadOp = canvas._needsClear || isFull ? 'clear' : 'load';
  drawWithSpec(
    canvas,
    'blit_rect',
    [
      { binding: 1, resource: rectBuf },
      { binding: 2, resource: sampler() },
      { binding: 3, resource: src.createView() }
    ],
    loadOp
  );
  canvas._needsClear = false;
}

export function acquireCanvas(w, h, clearColor = [0, 0, 0, 1]) {
  return new Canvas(w, h, clearColor);
}

export function releaseCanvas(canvas) {
  if (!canvas?.surface) return;
  const bytes = canvas.surfaceW * canvas.surfaceH * 4;
  if (surfacePoolBytes + bytes <= SURFACE_POOL_MAX_BYTES) {
    const key = `${canvas.surfaceW}x${canvas.surfaceH}`;
    let list = surfaceTexturePool.get(key);
    if (!list) {
      list = [];
      surfaceTexturePool.set(key, list);
    }
    list.push(canvas.surface);
    surfacePoolBytes += bytes;
  } else {
    scheduleGpuDestroy(canvas.surface);
  }
  canvas.surface = null;
}

export class Canvas {
  constructor(w, h, clearColor = [0, 0, 0, 1]) {
    assertDevice();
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
      this.surface = acquireSurfaceTexture(this.surfaceW, this.surfaceH);
    }
  }

  _ensureSurface(w, h) {
    if (this.surface && this.surfaceW === w && this.surfaceH === h) return;
    if (this.surface) {
      scheduleGpuDestroy(this.surface);
      this.surface = null;
    }
    this.surfaceW = w;
    this.surfaceH = h;
    this.surface = acquireSurfaceTexture(w, h);
  }

  _copySurfaceToGpuTexture() {
    this._ensureSurfaceAllocated();
    const tex = createSurfaceTexture(this.surfaceW, this.surfaceH);
    const encoder = getOrCreateBatchEncoder();
    encoder.copyTextureToTexture(
      { texture: this.surface },
      { texture: tex },
      [this.surfaceW, this.surfaceH]
    );
    recordBatchPass(Math.max(this.surfaceW, this.surfaceH));
    return wrap(tex, this.surfaceW, this.surfaceH);
  }

  async _readSurfacePixels() {
    this._ensureSurfaceAllocated();
    const [pixels] = await readGpuTexturesToPixels([
      { texture: this.surface, width: this.surfaceW, height: this.surfaceH }
    ]);
    return pixels;
  }

  clearSurface(color = [0, 0, 0, 1]) {
    this._clearColor = color;
    this._needsClear = false;
    const buf = allocUniformSlice(new Float32Array([color[0], color[1], color[2], color[3]]));
    drawWithSpec(this, 'clear', [{ binding: 1, resource: buf }], 'clear');
    return this;
  }

  async toCanvas(w, h, targetCanvas) {
    const pixels = await this._readSurfacePixels();
    return pixelsToCanvas(pixels, this.surfaceW, this.surfaceH, w, h, targetCanvas);
  }

  save() {
    if (this.backup?.texture) {
      disposeTexture(this.backup.texture);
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
    disposeTexture(prevBackup.texture);
    return this;
  }

  transform(texture, tx, ty, repeat) {
    this._needsClear = false;
    const src = unwrap(texture);
    const params = allocUniformSlice(new Float32Array([tx, ty, repeat, 0]));
    drawWithSpec(
      this,
      'transform_tiles',
      [
        { binding: 1, resource: params },
        { binding: 2, resource: sampler() },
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
    const params = allocUniformSlice(new Float32Array([ly, mw, mh, 0]));
    drawWithSpec(this, 'bricks_procedural', [{ binding: 1, resource: params }], 'clear');
    return this;
  }

  drawRect(x, y, w, h) {
    return this.drawSolidRect(x, y, w, h);
  }

  drawSolidRect(x, y, w, h) {
    const [rectBuf, colorBuf] = allocUniformSlices([
      new Float32Array([x, y, w, h]),
      new Float32Array(this._fill)
    ]);
    drawWithSpec(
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

  drawCircle(r) {
    this._needsClear = false;
    const buf = allocUniformSlice(new Float32Array([r]));
    drawWithSpec(this, 'circle', [{ binding: 1, resource: buf }], 'clear');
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
    const buf = allocUniformSlice(new Float32Array([Math.random()]));
    drawWithSpec(this, 'noise', [{ binding: 1, resource: buf }], 'clear');
    return this;
  }

  blur(texture, iterations) {
    this._needsClear = false;
    const clamped = Math.min(iterations, 100);
    if (clamped <= 0) {
      blitRect(this, texture, 0, 0, this.surfaceW, this.surfaceH);
      return this;
    }
    this._ensureSurfaceAllocated();
    const srcGpu = unwrap(texture);
    const kernel = new Array(9).fill(1 / 9);

    if (clamped === 1) {
      this._convolutionPassTo(this.surface, srcGpu, kernel, 'clear');
      return this;
    }

    const scratch = getBlurScratch(this.surfaceW, this.surfaceH);
    if (clamped === 2) {
      this._convolutionPassTo(scratch, srcGpu, kernel, 'clear');
      this._convolutionPassTo(this.surface, scratch, kernel, 'clear');
      return this;
    }

    // Separable 2-pass 1D blur with bilinear tap pairing: O(1) passes for any radius >= 3.
    const radius = Math.min(12, Math.ceil(Math.sqrt(clamped * 2) / 2));
    this._blur1DPassTo(scratch, srcGpu, 1 / this.surfaceW, 0, radius);
    this._blur1DPassTo(this.surface, scratch, 0, 1 / this.surfaceH, radius);
    return this;
  }

  _blur1DPassTo(targetTex, srcGpu, dx, dy, radius) {
    const params = allocUniformSlice(new Float32Array([dx, dy, radius, 0]));
    const [frag, bindings] = WGSL_SPECS.blur_1d;
    drawToTarget(
      targetTex,
      this.surfaceW,
      this.surfaceH,
      'blur_1d',
      frag,
      bindings,
      [
        { binding: 1, resource: sampler() },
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
    const matBuf = allocUniformSlice(packed);
    const [frag, bindings] = WGSL_SPECS.convolution_v2;
    drawToTarget(
      targetTex,
      this.surfaceW,
      this.surfaceH,
      'convolution_v2',
      frag,
      bindings,
      [
        { binding: 1, resource: sampler() },
        { binding: 2, resource: srcGpu.createView() },
        { binding: 3, resource: matBuf }
      ],
      loadOp
    );
  }

  convolution(texture, matrix) {
    this._needsClear = false;
    this._ensureSurfaceAllocated();
    this._convolutionPassTo(this.surface, unwrap(texture), matrix, 'clear');
    return this;
  }

  blend(texture, b, expression, preExpressions = '') {
    this._needsClear = false;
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
    if (isTexture(b)) {
      blendKind = 'texture';
      body += 'let b = textureSample(tex2, samp, texcoord).rgb;\n';
      bindings += '@group(0) @binding(3) var tex2: texture_2d<f32>;';
      entries.push({ binding: 3, resource: unwrap(b).createView() });
    } else if (b instanceof Array) {
      blendKind = 'color';
      bindings += '@group(0) @binding(3) var<uniform> colorB: vec4f;';
      entries.push({
        binding: 3,
        resource: allocUniformSlice(new Float32Array([Number(b[0]), Number(b[1]), Number(b[2]), 1]))
      });
      body += 'let b = colorB.rgb;\n';
    } else {
      const numeric = Number(b);
      const safeVal = Number.isFinite(numeric) ? numeric : 0;
      bindings += '@group(0) @binding(3) var<uniform> scalar: f32;';
      entries.push({
        binding: 3,
        resource: allocUniformSlice(new Float32Array([safeVal]))
      });
      body += 'let b = vec3f(scalar);\n';
    }
    if (preExpressions) {
      body += `${preExpressions}\n`;
    }
    body += `return vec4f(clamp(${expression}, vec3f(0.0), vec3f(1.0)), 1.0);`;
    const key = `blend_${blendKind}_${preExpressions}_${expression}`;
    drawWithPipeline(this, key, body, bindings, entries, 'clear', true);
    return this;
  }

  normalMap(texture, scale) {
    this._needsClear = false;
    const src = unwrap(texture);
    const scaleBuf = allocUniformSlice(new Float32Array([scale]));
    drawWithSpec(
      this,
      'normal',
      [
        { binding: 1, resource: sampler() },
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
    return wrap(owned, this.surfaceW, this.surfaceH);
  }

  toSrc() {
    throw new Error('Use toCanvas() — WebGPU readback is async');
  }
}

export function disposeTexture(texture) {
  if (!texture || texture.__cachedEmpty) return;
  textures.delete(texture);
  if (texture.__texturityGpu && texture.gpu && texture.device === device) {
    scheduleGpuDestroy(texture.gpu);
  }
}

export function disposeTextures() {
  for (const texture of textures) {
    if (texture && !texture.__cachedEmpty && texture.gpu && texture.device === device) {
      scheduleGpuDestroy(texture.gpu);
    }
  }
  textures.clear();
}

export function createEmptyTexture(type) {
  assertDevice();
  const key = type || '';
  const cached = emptyTextureCache.get(key);
  if (cached && cached.device === device) return cached;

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
  const handle = { __texturityGpu: true, __cachedEmpty: true, gpu: tex, width: 1, height: 1, device };
  emptyTextureCache.set(key, handle);
  return handle;
}

export function resize(_w, _h) {
  /* each Canvas owns its render target */
}

export function createShader() {
  throw new Error('createShader is WebGL only');
}

/** Native WebGPU seamless repeat/pan/zoom blit — zero CPU mapAsync, repeatSampler avoids tile seam. */
export function presentRepeatedTexture(texture, htmlCanvas, viewW, viewH, panX = 0, panY = 0, scale = 1) {
  if (!device || !queue || !texture || !htmlCanvas) return;
  flushGpuBatch();
  const srcGpu = unwrap(texture);
  const w = Math.max(1, Math.round(viewW));
  const h = Math.max(1, Math.round(viewH));
  const display = ensureDisplayCanvas(htmlCanvas, w, h);
  const pipeline = getPipeline(
    'present_repeat',
    `
      let srcSize = params.xy;
      let pan = params.zw;
      let baseScale = select(globals.resolution.x / max(1.0, srcSize.x), globals.resolution.y / max(1.0, srcSize.y), globals.resolution.x > globals.resolution.y);
      let eff = max(0.01, baseScale * scaleInfo.x);
      let uv = vec2f(
        (pos.x - pan.x) / (srcSize.x * eff),
        (pos.y - pan.y) / (srcSize.y * eff)
      );
      return textureSample(tex, sampRepeat, uv);
    `,
    `
      @group(0) @binding(1) var sampRepeat: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> params: vec4f;
      @group(0) @binding(4) var<uniform> scaleInfo: vec4f;
    `,
    display.format
  );
  const [paramsBuf, scaleBuf] = allocUniformSlices([
    new Float32Array([texture.width, texture.height, panX, panY]),
    new Float32Array([scale, 0, 0, 0])
  ]);
  const globals = globalsBufferForSize(w, h);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: globals } },
      { binding: 1, resource: repeatSampler() },
      { binding: 2, resource: srcGpu.createView() },
      { binding: 3, resource: paramsBuf },
      { binding: 4, resource: scaleBuf }
    ]
  });
  const encoder = device.createCommandEncoder();
  encodeFullscreenPass(encoder, display.context.getCurrentTexture().createView(), pipeline, bindGroup, 'clear');
  if (ringCursor > 0 && ringBuffer) {
    queue.writeBuffer(ringBuffer, 0, ringStaging, 0, ringCursor);
    ringCursor = 0;
  }
  queue.submit([encoder.finish()]);
}

export async function waitForGpuPresentation() {
  flushGpuBatch();
  if (!queue) return;
  await queue.onSubmittedWorkDone();
}

export async function texturesToDisplayCanvases(texturesList, w, h, reuseCanvases, options = {}) {
  assertDevice();
  flushGpuBatch();
  const encoder = device.createCommandEncoder();
  const scratchTextures = [];
  const results = new Array(texturesList.length);

  for (let index = 0; index < texturesList.length; index++) {
    const texture = texturesList[index];
    let srcGpu;
    if (texture.width === w && texture.height === h) {
      srcGpu = unwrap(texture);
    } else {
      const scaled = createSurfaceTexture(w, h);
      scratchTextures.push(scaled);
      const pipeline = getSpecPipeline('blit');
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: globalsBufferForSize(w, h) } },
          { binding: 1, resource: sampler() },
          { binding: 2, resource: unwrap(texture).createView() }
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
    scheduleGpuDestroy(tex);
  }
  return results;
}

export async function textureToCanvas(texture, w, h, targetCanvas) {
  const [canvas] = await texturesToCanvases([texture], w, h, { targetCanvases: targetCanvas ? [targetCanvas] : undefined });
  return canvas;
}

export async function texturesToCanvases(texturesList, w, h, options = {}) {
  assertDevice();
  flushGpuBatch();
  const forceDraw = options.forceDraw === true;
  const targetCanvases = options.targetCanvases;
  const scaled = [];
  const direct = [];

  texturesList.forEach((texture, index) => {
    const tw = texture.width;
    const th = texture.height;
    if (!forceDraw && tw === w && th === h) {
      direct.push({ index, gpu: unwrap(texture), texture });
    } else {
      scaled.push({ index, texture });
    }
  });

  const results = new Array(texturesList.length);

  if (direct.length) {
    const pixelsList = await readGpuTexturesToPixels(
      direct.map((row) => ({ texture: row.gpu, width: w, height: h }))
    );
    direct.forEach((row, i) => {
      results[row.index] = pixelsToCanvas(pixelsList[i], w, h, w, h, targetCanvases?.[row.index]);
    });
  }

  if (scaled.length) {
    const canvas = acquireCanvas(w, h);
    for (const { index, texture } of scaled) {
      canvas.drawTexture(texture, 0, 0, w, h);
      results[index] = await canvas.toCanvas(w, h, targetCanvases?.[index]);
    }
    releaseCanvas(canvas);
  }

  return results;
}

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  runtime,
  textures,
  present,
  registerBackendStrategy,
  useTextureBackend,
  getTextureBackend,
  classifyBlendOperand,
  isGpuTextureHandle
} from '../src/index.js';
import { webgpu } from '../src/webgpu.js';
import { createUniformAllocator } from '../src/backends/webgpu/uniform-allocator.js';
import { createCommandBatcher } from '../src/backends/webgpu/command-batcher.js';
import { createWebGpuBackend } from '../src/backends/webgpu/index.js';
import { emptyColor } from '../src/shared/constants.js';

function createMockBackend(kind, calls) {
  return {
    Canvas: class MockCanvas {
      constructor(w, h) {
        this.w = w;
        this.h = h;
      }
    },
    acquireCanvas(w, h) {
      return new this.Canvas(w, h);
    },
    releaseCanvas() {
      calls.push(`${kind}:releaseCanvas`);
    },
    lifecycle: {
      getApi: () => kind,
      init: async () => { calls.push(`${kind}:init`); },
      shutdown: async () => { calls.push(`${kind}:shutdown`); },
      clearCache: () => { calls.push(`${kind}:clearCache`); },
      beginBatch: () => { calls.push(`${kind}:beginBatch`); },
      flushBatch: () => { calls.push(`${kind}:flushBatch`); },
      endBatch: () => { calls.push(`${kind}:endBatch`); },
      waitForPresentation: async () => { calls.push(`${kind}:wait`); }
    },
    textures: {
      isTexture: (v) => Boolean(v?.mockKind === kind),
      createEmpty: (t) => ({ mockKind: kind, type: t }),
      dispose: () => { calls.push(`${kind}:dispose`); },
      disposeAll: () => { calls.push(`${kind}:disposeAll`); },
      hasActive: () => false
    },
    readback: {
      toCanvas: async () => ({ mock: kind }),
      toCanvases: async (list) => list.map(() => ({ mock: kind }))
    },
    present: {
      toDisplayCanvases: async (list) => list.map(() => ({ mock: kind })),
      repeated: () => kind === 'webgpu'
    },
    webgpuInterop:
      kind === 'webgpu'
        ? {
            getDevice: () => ({ id: 'mock-device' }),
            unwrapTexture: (t) => t,
            readTextureSize: () => ({ width: 4, height: 4 }),
            unconfigureCanvas: () => {},
            flushPendingDestroys: () => {},
            onDeviceLost: () => () => {}
          }
        : null
  };
}

test('classifyBlendOperand and isGpuTextureHandle stay backend-agnostic', () => {
  assert.equal(classifyBlendOperand([1, 0, 0]), 'color');
  assert.equal(classifyBlendOperand(0.5), 'scalar');
  assert.equal(classifyBlendOperand({ __texturityGpu: true }), 'texture');
  assert.equal(isGpuTextureHandle(null), false);
  assert.equal(isGpuTextureHandle([1, 2, 3]), false);
  assert.equal(isGpuTextureHandle({ __texturityGpu: true }), true);
});

test('emptyColor returns expected RGBA values', () => {
  assert.deepEqual(emptyColor('normal'), [128, 255, 128, 255]);
  assert.deepEqual(emptyColor('white'), [255, 255, 255, 255]);
  assert.deepEqual(emptyColor(''), [0, 0, 0, 255]);
});

test('runtime switches backends polymorphically and shuts down previous backend', async () => {
  const previous = getTextureBackend();
  try {
    const calls = [];
    const mockA = createMockBackend('webgl2', calls);
    const mockB = createMockBackend('webgpu', calls);
    registerBackendStrategy('mock-a', () => mockA);
    registerBackendStrategy('mock-b', () => mockB);
    useTextureBackend(mockA);

    assert.equal(runtime.getBackendKind(), 'webgl2');
    assert.equal(webgpu.getDevice(), null);
    assert.equal(present.repeated(null, null, 1, 1), false);

    const kind = await runtime.init('mock-b');
    assert.equal(kind, 'webgpu');
    assert.deepEqual(calls, ['webgpu:init', 'webgl2:shutdown']);
    assert.equal(present.repeated(null, null, 1, 1), true);
    assert.deepEqual(webgpu.getDevice(), { id: 'mock-device' });

    await runtime.shutdown();
    assert.equal(calls.at(-1), 'webgpu:shutdown');
    assert.equal(textures.hasActive(), false);
  } finally {
    useTextureBackend(previous);
  }
});

test('runtime.init failure keeps previous backend active without shutting it down', async () => {
  const previous = getTextureBackend();
  try {
    const calls = [];
    const mockA = createMockBackend('webgl2', calls);
    const failing = createMockBackend('webgpu', calls);
    failing.lifecycle.init = async () => {
      throw new Error('no adapter');
    };
    registerBackendStrategy('mock-fail', () => failing);
    useTextureBackend(mockA);

    await assert.rejects(() => runtime.init('mock-fail'), /no adapter/);
    assert.equal(runtime.getBackendKind(), 'webgl2');
    assert.deepEqual(calls, []);
  } finally {
    useTextureBackend(previous);
  }
});

test('createWebGpuBackend throws clear error when uninitialized and wires readback before Canvas', async () => {
  globalThis.GPUTextureUsage ??= {
    RENDER_ATTACHMENT: 0x10,
    TEXTURE_BINDING: 0x04,
    COPY_SRC: 0x01,
    COPY_DST: 0x02
  };
  globalThis.GPUBufferUsage ??= { UNIFORM: 0x40, COPY_DST: 0x08, MAP_READ: 0x01 };
  globalThis.GPUMapMode ??= { READ: 0x01 };

  const backend = createWebGpuBackend();
  assert.throws(() => backend.textures.createEmpty('normal'), /not initialized/i);
  assert.equal(backend.textures.isTexture({ __texturityGpu: true, gpu: {}, device: null }), false);

  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const mappedBytes = new Uint8Array(256);
  const fakeDevice = {
    lost: new Promise(() => {}),
    createShaderModule: () => ({}),
    createRenderPipelineAsync: async () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createBuffer: ({ size }) => ({
      size,
      mapAsync: async () => {},
      getMappedRange: () => mappedBytes.buffer,
      unmap: () => {},
      destroy() {}
    }),
    createCommandEncoder: () => ({
      copyTextureToBuffer: () => {},
      finish: () => ({})
    }),
    queue: { submit: () => {}, writeBuffer: () => {}, writeTexture: () => {}, onSubmittedWorkDone: async () => {} },
    destroy: () => {}
  };
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      gpu: {
        getPreferredCanvasFormat: () => 'bgra8unorm',
        requestAdapter: async () => ({ requestDevice: async () => fakeDevice })
      }
    }
  });
  const prevDoc = globalThis.document;
  const prevImgData = globalThis.ImageData;
  globalThis.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({ putImageData: () => {}, drawImage: () => {} })
    })
  };
  globalThis.ImageData = class {
    constructor(data, w, h) {
      this.data = data;
      this.width = w;
      this.height = h;
    }
  };
  try {
    await backend.lifecycle.init();
    const canvas = new backend.Canvas(1, 1);
    const out = await canvas.toCanvas(1, 1);
    assert.equal(out.width, 1);
    assert.equal(out.height, 1);
    await backend.lifecycle.shutdown();
  } finally {
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    globalThis.document = prevDoc;
    globalThis.ImageData = prevImgData;
  }
});

test('uniform allocator flushes atomically before multi-slice wrap overflow', () => {
  globalThis.GPUBufferUsage ??= { UNIFORM: 0x40, COPY_DST: 0x08 };
  let flushes = 0;
  const writes = [];
  const fakeDevice = {
    createBuffer: ({ size }) => ({ size, destroy() {} })
  };
  const fakeQueue = {
    writeBuffer: (_buf, _off, _data, _srcOff, len) => writes.push(len)
  };
  const allocator = createUniformAllocator({
    getDevice: () => fakeDevice,
    getQueue: () => fakeQueue,
    onOverflow: () => {
      flushes += 1;
      allocator.uploadPending(fakeQueue);
    },
    ringSize: 512,
    ringAlign: 256
  });

  const first = allocator.allocSlice(new Float32Array([1, 2, 3, 4]));
  assert.equal(first.offset, 0);
  assert.equal(flushes, 0);

  // Request two slices totaling 512 bytes: must flush BEFORE assigning either slice.
  const [a, b] = allocator.allocSlices([
    new Float32Array([5, 6, 7, 8]),
    new Float32Array([9, 10, 11, 12])
  ]);
  assert.equal(flushes, 1);
  assert.deepEqual(writes, [256]);
  assert.equal(a.offset, 0);
  assert.equal(b.offset, 256);
});

test('command batcher always uploads pending uniforms before queue.submit', () => {
  const order = [];
  const batcher = createCommandBatcher({
    getDevice: () => ({
      createCommandEncoder: () => ({
        finish: () => 'cmd-buf'
      })
    }),
    getQueue: () => ({
      submit: () => order.push('submit')
    }),
    uploadUniforms: () => order.push('upload')
  });

  batcher.begin();
  batcher.getEncoder();
  batcher.recordPass(512);
  assert.deepEqual(order, []);

  batcher.end();
  assert.deepEqual(order, ['upload', 'submit']);
});

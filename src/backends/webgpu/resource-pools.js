import { emptyColor } from '../../shared/constants.js';

const SURFACE_POOL_MAX_BYTES = 128 * 1024 * 1024;

/**
 * Manages GPU surface pool, blur scratch texture, texture handles,
 * cached 1×1 empty placeholders, and deferred GPU texture destruction.
 */
export function createResourcePools({ getDevice, getQueue, assertDevice, flushBatch }) {
  const textures = new Set();
  const emptyTextureCache = new Map();
  const pendingDestroys = [];
  let destroyTimer = null;

  const surfaceTexturePool = new Map();
  let surfacePoolBytes = 0;
  let lastPoolSizeKey = null;

  let blurScratch = null;
  let blurScratchW = 0;
  let blurScratchH = 0;

  function createSurfaceTexture(w, h) {
    return getDevice().createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST
    });
  }

  function clearSurfacePool(destroyResources) {
    if (destroyResources && surfaceTexturePool.size > 0) {
      flushBatch();
      for (const list of surfaceTexturePool.values()) {
        for (const tex of list) tex.destroy();
      }
    }
    surfaceTexturePool.clear();
    surfacePoolBytes = 0;
    lastPoolSizeKey = null;
  }

  function scheduleDestroy(gpuTexture) {
    if (!gpuTexture) return;
    pendingDestroys.push(gpuTexture);
    if (destroyTimer !== null) return;
    destroyTimer = setTimeout(() => {
      destroyTimer = null;
      if (pendingDestroys.length === 0) return;
      flushBatch();
      const batch = pendingDestroys.splice(0, pendingDestroys.length);
      for (const tex of batch) tex.destroy();
    }, 0);
  }

  function flushPendingDestroys() {
    if (destroyTimer !== null) {
      clearTimeout(destroyTimer);
      destroyTimer = null;
    }
    if (pendingDestroys.length === 0) return;
    flushBatch();
    const batch = pendingDestroys.splice(0, pendingDestroys.length);
    for (const tex of batch) tex.destroy();
  }

  return {
    createSurfaceTexture,

    acquireSurface(w, h) {
      const key = `${w}x${h}`;
      if (lastPoolSizeKey && lastPoolSizeKey !== key) {
        clearSurfacePool(true);
      }
      lastPoolSizeKey = key;
      const list = surfaceTexturePool.get(key);
      if (list && list.length > 0) {
        const tex = list.pop();
        surfacePoolBytes = Math.max(0, surfacePoolBytes - w * h * 4);
        return tex;
      }
      return createSurfaceTexture(w, h);
    },

    releaseSurface(tex, w, h) {
      if (!tex) return;
      const bytes = w * h * 4;
      if (surfacePoolBytes + bytes <= SURFACE_POOL_MAX_BYTES) {
        const key = `${w}x${h}`;
        let list = surfaceTexturePool.get(key);
        if (!list) {
          list = [];
          surfaceTexturePool.set(key, list);
        }
        list.push(tex);
        surfacePoolBytes += bytes;
      } else {
        scheduleDestroy(tex);
      }
    },

    getBlurScratch(w, h) {
      if (blurScratch && blurScratchW === w && blurScratchH === h) {
        return blurScratch;
      }
      if (blurScratch) {
        scheduleDestroy(blurScratch);
      }
      blurScratch = createSurfaceTexture(w, h);
      blurScratchW = w;
      blurScratchH = h;
      return blurScratch;
    },

    wrap(gpuTexture, width, height) {
      const handle = { __texturityGpu: true, gpu: gpuTexture, width, height, device: getDevice() };
      textures.add(handle);
      return handle;
    },

    unwrap(tex) {
      if (tex && tex.__texturityGpu && tex.gpu) return tex.gpu;
      throw new Error('Expected WebGPU texture handle');
    },

    readSize(tex) {
      if (tex && tex.__texturityGpu) {
        return { width: tex.width, height: tex.height };
      }
      throw new Error('Expected WebGPU texture handle');
    },

    isTexture(tex) {
      const activeDevice = getDevice();
      return Boolean(activeDevice && tex && tex.__texturityGpu && tex.gpu && tex.device === activeDevice);
    },

    scheduleDestroy,
    flushPendingDestroys,

    dispose(texture) {
      if (!texture || texture.__cachedEmpty) return;
      textures.delete(texture);
      if (texture.__texturityGpu && texture.gpu && texture.device === getDevice()) {
        scheduleDestroy(texture.gpu);
      }
    },

    disposeAll() {
      const activeDevice = getDevice();
      for (const texture of textures) {
        if (texture && !texture.__cachedEmpty && texture.gpu && texture.device === activeDevice) {
          scheduleDestroy(texture.gpu);
        }
      }
      textures.clear();
    },

    hasActive() {
      return textures.size > 0;
    },

    createEmpty(type) {
      assertDevice();
      const device = getDevice();
      const queue = getQueue();
      const key = type || '';
      const cached = emptyTextureCache.get(key);
      if (cached && cached.device === device) return cached;

      const data = new Uint8Array(emptyColor(type));
      const tex = device.createTexture({
        size: [1, 1],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.COPY_SRC
      });
      queue.writeTexture({ texture: tex }, data, { bytesPerRow: 4 }, [1, 1]);
      const handle = { __texturityGpu: true, __cachedEmpty: true, gpu: tex, width: 1, height: 1, device };
      emptyTextureCache.set(key, handle);
      return handle;
    },

    reset(destroyResources) {
      if (destroyTimer !== null) {
        clearTimeout(destroyTimer);
        destroyTimer = null;
      }
      if (destroyResources) {
        this.disposeAll();
        flushPendingDestroys();
        for (const handle of emptyTextureCache.values()) {
          handle.gpu?.destroy();
        }
        if (blurScratch) blurScratch.destroy();
      } else {
        pendingDestroys.length = 0;
      }
      clearSurfacePool(destroyResources);
      textures.clear();
      emptyTextureCache.clear();
      blurScratch = null;
      blurScratchW = 0;
      blurScratchH = 0;
    }
  };
}

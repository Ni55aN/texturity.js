import { getTextureBackend } from './runtime/texture-runtime.js';

function requireWebGpuInterop() {
  const interop = getTextureBackend().webgpuInterop;
  if (!interop) {
    throw new Error('This operation requires the WebGPU backend (call runtime.init("webgpu") first)');
  }
  return interop;
}

/**
 * WebGPU-specific interop and lifecycle extensions.
 * Kept separate from the backend-agnostic `texturity.js` core entry point.
 */
export const webgpu = {
  getDevice() {
    const interop = getTextureBackend().webgpuInterop;
    return interop ? interop.getDevice() : null;
  },

  unwrapTexture(texture) {
    return requireWebGpuInterop().unwrapTexture(texture);
  },

  readTextureSize(texture) {
    return requireWebGpuInterop().readTextureSize(texture);
  },

  unconfigureCanvas(htmlCanvas) {
    const interop = getTextureBackend().webgpuInterop;
    if (interop) interop.unconfigureCanvas(htmlCanvas);
  },

  flushPendingDestroys() {
    const interop = getTextureBackend().webgpuInterop;
    if (interop) interop.flushPendingDestroys();
  },

  onDeviceLost(listener) {
    const interop = getTextureBackend().webgpuInterop;
    return interop ? interop.onDeviceLost(listener) : () => {};
  }
};

/**
 * Backend-agnostic public entry point for texturity.js.
 * For WebGPU-specific interop, import `{ webgpu } from 'texturity.js/webgpu'`.
 */
export {
  Canvas,
  releaseCanvas,
  runtime,
  textures,
  readback,
  present,
  registerBackendStrategy,
  useTextureBackend,
  getTextureBackend
} from './runtime/texture-runtime.js';

export { isGpuTextureHandle, classifyBlendOperand } from './runtime/gpu-types.js';

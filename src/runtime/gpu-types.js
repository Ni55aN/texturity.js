/**
 * Backend-agnostic public types and classifiers for texturity consumers.
 */

/**
 * Opaque GPU texture handle (WebGL texture object or WebGPU wrapper).
 * @typedef {unknown} GpuTextureHandle
 */

/**
 * Active rendering backend identifier.
 * @typedef {'webgl' | 'webgl2' | 'webgpu'} GpuBackendKind
 */

/**
 * @param {unknown} value
 * @returns {value is GpuTextureHandle}
 */
export function isGpuTextureHandle(value) {
  if (value == null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return false;
  if (typeof Image !== 'undefined' && value instanceof Image) return false;
  if (typeof WebGLTexture !== 'undefined' && value instanceof WebGLTexture) return true;
  if (/** @type {any} */ (value).__texturityGpu) return true;
  return false;
}

/**
 * Classify second operand for blend shaders without referencing backend-specific types.
 * @param {unknown} b
 * @returns {'texture' | 'color' | 'scalar'}
 */
export function classifyBlendOperand(b) {
  if (Array.isArray(b)) return 'color';
  if (typeof b === 'number') return 'scalar';
  if (isGpuTextureHandle(b)) return 'texture';
  return 'scalar';
}

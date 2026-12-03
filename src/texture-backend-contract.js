/**
 * Strategy contract — implementation detail, swapped by texture-runtime.
 *
 * @typedef {import('./gpu-types.js').GpuTextureHandle} GpuTextureHandle
 * @typedef {import('./gpu-types.js').GpuBackendKind} GpuBackendKind
 */

/**
 * @typedef {object} TextureCanvasLike
 * @property {(w: number, h: number) => unknown} [toCanvas]
 * @property {() => GpuTextureHandle} [toTexture]
 */

/**
 * @typedef {new (w: number, h: number, clearColor?: number[]) => TextureCanvasLike} TextureCanvasConstructor
 */

/**
 * @typedef {object} TextureBackend
 * @property {TextureCanvasConstructor} Canvas
 * @property {(texture: unknown) => boolean} isTexture
 * @property {() => GpuBackendKind} getApi
 * @property {(contextName?: string, params?: object) => unknown} [initGL]
 * @property {() => unknown | null} [getGL] — WebGL strategy only; not part of TextureGpuPort
 * @property {() => void} clearCache
 * @property {() => void} disposeTextures
 * @property {(texture: GpuTextureHandle) => void} disposeTexture
 * @property {(type: string) => GpuTextureHandle} createEmptyTexture
 * @property {(texture: GpuTextureHandle, w: number, h: number) => unknown} textureToCanvas
 * @property {() => void | Promise<void>} [shutdown]
 * @property {() => void | Promise<void>} [shutdownWebGPU]
 * @property {() => Promise<void>} [initWebGPU]
 */

/**
 * Public port — what host apps should depend on (not WebGL/WebGPU specifics).
 *
 * @typedef {object} TextureGpuPort
 * @property {TextureCanvasConstructor} Canvas
 * @property {(kind?: GpuBackendKind, params?: object) => Promise<GpuBackendKind> | GpuBackendKind} init
 * @property {() => GpuBackendKind} getBackendKind
 * @property {(texture: unknown) => texture is GpuTextureHandle} isTexture
 * @property {(type: string) => GpuTextureHandle} createEmptyTexture
 * @property {(texture: GpuTextureHandle, w: number, h: number) => HTMLCanvasElement | Promise<HTMLCanvasElement>} textureToCanvas
 * @property {() => void} clearCache
 * @property {() => void} disposeTextures
 * @property {(texture: GpuTextureHandle) => void} disposeTexture
 * @property {() => void | Promise<void>} shutdown
 */

export {};
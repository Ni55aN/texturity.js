/**
 * Strategy contract — implementation detail, swapped by texture-runtime.
 *
 * @typedef {import('./gpu-types.js').GpuTextureHandle} GpuTextureHandle
 * @typedef {import('./gpu-types.js').GpuBackendKind} GpuBackendKind
 */

/**
 * @typedef {object} TextureCanvasLike
 * @property {(w: number, h: number, targetCanvas?: HTMLCanvasElement) => unknown} [toCanvas]
 * @property {() => GpuTextureHandle} [toTexture]
 * @property {(x: number, y: number, w: number, h: number) => TextureCanvasLike} [drawRect]
 */

/**
 * @typedef {new (w: number, h: number, clearColor?: number[]) => TextureCanvasLike} TextureCanvasConstructor
 */

/**
 * @typedef {object} TextureBackend
 * @property {TextureCanvasConstructor} Canvas
 * @property {(w: number, h: number, clearColor?: number[]) => TextureCanvasLike} [acquireCanvas]
 * @property {(canvas: TextureCanvasLike) => void} [releaseCanvas]
 * @property {(texture: unknown) => boolean} isTexture
 * @property {() => GpuBackendKind} getApi
 * @property {(contextName?: string, params?: object) => unknown} [initGL]
 * @property {() => unknown | null} [getGL] — WebGL strategy only; not part of TextureGpuPort
 * @property {() => unknown | null} [getWebGPUDevice] — WebGPU strategy only
 * @property {(texture: GpuTextureHandle) => unknown} [unwrapWebGPUTexture] — WebGPU strategy only
 * @property {(texture: GpuTextureHandle) => { width: number, height: number }} [readWebGPUTextureSize] — WebGPU strategy only
 * @property {() => void} clearCache
 * @property {() => void} disposeTextures
 * @property {(texture: GpuTextureHandle) => void} disposeTexture
 * @property {() => boolean} [hasActiveResources]
 * @property {(type: string) => GpuTextureHandle} createEmptyTexture
 * @property {(texture: GpuTextureHandle, w: number, h: number, targetCanvas?: HTMLCanvasElement) => unknown} textureToCanvas
 * @property {(textures: GpuTextureHandle[], w: number, h: number, options?: object) => Promise<HTMLCanvasElement[]>} [texturesToCanvases]
 * @property {(textures: GpuTextureHandle[], w: number, h: number, reuseCanvases?: HTMLCanvasElement[], options?: object) => Promise<HTMLCanvasElement[]>} [texturesToDisplayCanvases]
 * @property {(texture: GpuTextureHandle, htmlCanvas: HTMLCanvasElement, w: number, h: number, panX?: number, panY?: number, scale?: number) => void} [presentRepeatedTexture]
 * @property {() => Promise<void>} [waitForGpuPresentation]
 * @property {() => void} [beginGpuBatch]
 * @property {() => void} [flushGpuBatch]
 * @property {() => void} [endGpuBatch]
 * @property {() => void} [flushPendingGpuDestroys]
 * @property {(htmlCanvas: HTMLCanvasElement) => void} [unconfigureDisplayCanvas]
 * @property {(listener: (info: unknown) => void) => () => void} [onDeviceLost]
 * @property {(vertex: string, fragment: string) => unknown} [createShader]
 * @property {() => unknown} [createBuffer]
 * @property {(w: number, h: number) => void} [resize]
 * @property {(img: HTMLImageElement) => GpuTextureHandle} [loadTexture]
 * @property {(program: unknown) => void} [useProgram]
 * @property {() => void | Promise<void>} [shutdown]
 * @property {() => void | Promise<void>} [shutdownWebGPU]
 * @property {() => Promise<void>} [initWebGPU]
 */

/**
 * Public port — what host apps should depend on (not WebGL/WebGPU specifics).
 *
 * @typedef {object} TextureGpuPort
 * @property {TextureCanvasConstructor} Canvas
 * @property {(kind?: GpuBackendKind, params?: object) => Promise<GpuBackendKind>} init
 * @property {() => GpuBackendKind} getBackendKind
 * @property {(texture: unknown) => boolean} isTexture
 * @property {(type: string) => GpuTextureHandle} createEmptyTexture
 * @property {(texture: GpuTextureHandle, w: number, h: number, targetCanvas?: HTMLCanvasElement) => HTMLCanvasElement | Promise<HTMLCanvasElement>} textureToCanvas
 * @property {(textures: GpuTextureHandle[], w: number, h: number, options?: object) => Promise<HTMLCanvasElement[]>} texturesToCanvases
 * @property {(textures: GpuTextureHandle[], w: number, h: number, reuseCanvases?: HTMLCanvasElement[], options?: object) => Promise<HTMLCanvasElement[]>} texturesToDisplayCanvases
 * @property {(texture: GpuTextureHandle, htmlCanvas: HTMLCanvasElement, w: number, h: number, panX?: number, panY?: number, scale?: number) => boolean} presentRepeatedTexture
 * @property {() => void} clearCache
 * @property {() => void} disposeTextures
 * @property {(texture: GpuTextureHandle) => void} disposeTexture
 * @property {() => void | Promise<void>} shutdown
 */

export {};

/**
 * Segregated JSDoc contracts for texturity backends and public ports.
 *
 * @typedef {import('./gpu-types.js').GpuTextureHandle} GpuTextureHandle
 * @typedef {import('./gpu-types.js').GpuBackendKind} GpuBackendKind
 */

/**
 * @typedef {object} CanvasPort
 * @property {(w: number, h: number, targetCanvas?: HTMLCanvasElement) => HTMLCanvasElement | Promise<HTMLCanvasElement>} toCanvas
 * @property {() => GpuTextureHandle} toTexture
 * @property {() => CanvasPort} save
 * @property {() => CanvasPort} restore
 * @property {(x: number, y: number, w: number, h: number) => CanvasPort} drawRect
 * @property {(count: number, margin: number) => CanvasPort} drawBricks
 * @property {(r: number) => CanvasPort} drawCircle
 * @property {(texture: GpuTextureHandle, x: number | number[][], y?: number, w?: number, h?: number) => CanvasPort} drawTexture
 * @property {(texture: GpuTextureHandle, tx: number, ty: number, repeat: number) => CanvasPort} transform
 * @property {(color: number[]) => CanvasPort} fillStyle
 * @property {() => CanvasPort} noise
 * @property {(texture: GpuTextureHandle, iterations: number) => CanvasPort} blur
 * @property {(texture: GpuTextureHandle, matrix: number[]) => CanvasPort} convolution
 * @property {(texture: GpuTextureHandle, b: unknown, expression: string, preExpressions?: string) => CanvasPort} blend
 * @property {(texture: GpuTextureHandle, scale: number) => CanvasPort} normalMap
 */

/**
 * @typedef {new (w: number, h: number, clearColor?: number[]) => CanvasPort} CanvasConstructor
 */

/**
 * @typedef {object} BackendLifecycle
 * @property {() => GpuBackendKind} getApi
 * @property {(kind?: GpuBackendKind, params?: object) => Promise<void> | void} init
 * @property {() => Promise<void> | void} shutdown
 * @property {() => void} clearCache
 * @property {() => void} beginBatch
 * @property {() => void} flushBatch
 * @property {() => void} endBatch
 * @property {() => Promise<void>} waitForPresentation
 */

/**
 * @typedef {object} TextureRegistry
 * @property {(texture: unknown) => boolean} isTexture
 * @property {(type?: string) => GpuTextureHandle} createEmpty
 * @property {(texture: GpuTextureHandle) => void} dispose
 * @property {() => void} disposeAll
 * @property {() => boolean} hasActive
 */

/**
 * @typedef {object} ReadbackPort
 * @property {(texture: GpuTextureHandle, w: number, h: number, targetCanvas?: HTMLCanvasElement) => HTMLCanvasElement | Promise<HTMLCanvasElement>} toCanvas
 * @property {(textures: GpuTextureHandle[], w: number, h: number, options?: { forceDraw?: boolean, targetCanvases?: HTMLCanvasElement[] }) => Promise<HTMLCanvasElement[]>} toCanvases
 */

/**
 * @typedef {object} PresentPort
 * @property {(textures: GpuTextureHandle[], w: number, h: number, reuseCanvases?: HTMLCanvasElement[], options?: { wait?: boolean }) => Promise<HTMLCanvasElement[]>} toDisplayCanvases
 * @property {(texture: GpuTextureHandle, htmlCanvas: HTMLCanvasElement, w: number, h: number, panX?: number, panY?: number, scale?: number) => boolean} repeated
 */

/**
 * @typedef {object} WebGpuInterop
 * @property {() => unknown | null} getDevice
 * @property {(texture: GpuTextureHandle) => unknown} unwrapTexture
 * @property {(texture: GpuTextureHandle) => { width: number, height: number }} readTextureSize
 * @property {(htmlCanvas: HTMLCanvasElement) => void} unconfigureCanvas
 * @property {() => void} flushPendingDestroys
 * @property {(listener: (info: { reason?: string, message?: string }) => void) => () => void} onDeviceLost
 */

/**
 * Complete backend strategy contract used internally by texture-runtime.
 *
 * @typedef {object} TextureBackend
 * @property {CanvasConstructor} Canvas
 * @property {(w: number, h: number, clearColor?: number[]) => CanvasPort} acquireCanvas
 * @property {(canvas: CanvasPort) => void} releaseCanvas
 * @property {BackendLifecycle} lifecycle
 * @property {TextureRegistry} textures
 * @property {ReadbackPort} readback
 * @property {PresentPort} present
 * @property {WebGpuInterop | null} webgpuInterop
 */

export {};

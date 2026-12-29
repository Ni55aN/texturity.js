/**
 * Backend-agnostic public TypeScript declarations for texturity.js.
 * For WebGPU-specific interop, import `{ webgpu } from 'texturity.js/webgpu'`.
 */

export type GpuTextureHandle = unknown;

export type GpuBackendKind = 'webgl' | 'webgl2' | 'webgpu';

export type EmptyTexturePreset = '' | 'normal' | 'white' | (string & {});

export type TextureReadback = HTMLCanvasElement | Promise<HTMLCanvasElement>;

export interface CanvasPort {
  toCanvas(w: number, h: number, targetCanvas?: HTMLCanvasElement): TextureReadback;
  toTexture(): GpuTextureHandle;
  save(): this;
  restore(): this;
  drawRect(x: number, y: number, w: number, h: number): this;
  drawBricks(count?: number, margin?: number): this;
  drawCircle(r?: number): this;
  drawTexture(
    texture: GpuTextureHandle,
    x: number | number[] | number[][],
    y?: number,
    w?: number,
    h?: number
  ): this;
  transform(texture: GpuTextureHandle, tx?: number, ty?: number, repeat?: number): this;
  fillStyle(color: number[]): this;
  noise(): this;
  blur(texture: GpuTextureHandle, iterations?: number): this;
  convolution(texture: GpuTextureHandle, matrix: number[]): this;
  blend(texture: GpuTextureHandle, b: unknown, expression: string, preExpressions?: string): this;
  normalMap(texture: GpuTextureHandle, scale?: number): this;
}

export interface CanvasConstructor {
  new (w: number, h: number, clearColor?: number[]): CanvasPort;
}

export interface ReadbackOptions {
  forceDraw?: boolean;
  targetCanvases?: (HTMLCanvasElement | null | undefined)[];
}

export interface PresentOptions {
  wait?: boolean;
}

export interface TextureRuntimePort {
  init(api?: GpuBackendKind, params?: Record<string, unknown>): Promise<GpuBackendKind>;
  shutdown(): Promise<void>;
  getBackendKind(): GpuBackendKind;
  clearCache(): void;
  beginBatch(): void;
  flushBatch(): void;
  endBatch(): void;
  waitForPresentation(): Promise<void>;
  releaseCanvas(canvas: unknown): void;
}

export interface TextureRegistryPort {
  isTexture(value: unknown): value is GpuTextureHandle;
  createEmpty(preset?: EmptyTexturePreset): GpuTextureHandle;
  dispose(texture: GpuTextureHandle): void;
  disposeAll(): void;
  hasActive(): boolean;
}

export interface TextureReadbackPort {
  toCanvas(
    texture: GpuTextureHandle,
    w: number,
    h: number,
    targetCanvas?: HTMLCanvasElement
  ): TextureReadback;
  toCanvases(
    textures: GpuTextureHandle[],
    w: number,
    h: number,
    options?: ReadbackOptions
  ): Promise<HTMLCanvasElement[]>;
}

export interface TexturePresentPort {
  toDisplayCanvases(
    textures: GpuTextureHandle[],
    w: number,
    h: number,
    reuseCanvases?: (HTMLCanvasElement | null | undefined)[],
    options?: PresentOptions
  ): Promise<HTMLCanvasElement[]>;
  repeated(
    texture: GpuTextureHandle,
    htmlCanvas: HTMLCanvasElement,
    w: number,
    h: number,
    panX?: number,
    panY?: number,
    scale?: number
  ): boolean;
}

export const Canvas: CanvasConstructor;

export function releaseCanvas(canvas: unknown): void;

export const runtime: TextureRuntimePort;
export const textures: TextureRegistryPort;
export const readback: TextureReadbackPort;
export const present: TexturePresentPort;

export function isGpuTextureHandle(value: unknown): value is GpuTextureHandle;
export function classifyBlendOperand(b: unknown): 'texture' | 'color' | 'scalar';

export function registerBackendStrategy(kind: string, factory: () => unknown): void;
export function useTextureBackend(backend: unknown): void;
export function getTextureBackend(): unknown;

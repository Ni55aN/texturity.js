import type { GpuTextureHandle } from './index.js';

export interface DeviceLostInfo {
  reason?: string;
  message?: string;
}

export interface TextureSize {
  width: number;
  height: number;
}

export interface WebGpuInteropPort {
  getDevice(): GPUDevice | null;
  unwrapTexture(texture: GpuTextureHandle): GPUTexture;
  readTextureSize(texture: GpuTextureHandle): TextureSize;
  unconfigureCanvas(htmlCanvas: HTMLCanvasElement): void;
  flushPendingDestroys(): void;
  onDeviceLost(listener: (info: DeviceLostInfo) => void): () => void;
}

/**
 * WebGPU-specific interop and lifecycle extensions.
 */
export const webgpu: WebGpuInteropPort;

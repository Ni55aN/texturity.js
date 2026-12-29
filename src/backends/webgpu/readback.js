const STAGING_READBACK_POOL_CAP = 12;

function stagingBufferByteSize(bytesPerRow, width, height) {
  if (width <= 0 || height <= 0) {
    throw new Error(`Invalid texture dimensions for readback: ${width}x${height}`);
  }
  return bytesPerRow * (height - 1) + width * 4;
}

function copyMappedTextureToRgba8(data, bytesPerRow, width, height) {
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    out.set(data.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
  }
  return out;
}

function pixelsToCanvas(pixels, srcW, srcH, destW, destH, targetCanvas) {
  const destinationCanvas = targetCanvas ?? document.createElement('canvas');
  if (destinationCanvas.width !== destW) destinationCanvas.width = destW;
  if (destinationCanvas.height !== destH) destinationCanvas.height = destH;
  const ctx = destinationCanvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire 2D context for readback target canvas');
  }
  const imageData = new ImageData(new Uint8ClampedArray(pixels), srcW, srcH);
  if (destW === srcW && destH === srcH) {
    ctx.putImageData(imageData, 0, 0);
    return destinationCanvas;
  }
  const tmp = document.createElement('canvas');
  tmp.width = srcW;
  tmp.height = srcH;
  tmp.getContext('2d').putImageData(imageData, 0, 0);
  ctx.drawImage(tmp, 0, 0, destW, destH);
  return destinationCanvas;
}

/**
 * Pooled staging-buffer readback from WebGPU textures to HTMLCanvasElement.
 */
export function createWebGpuReadback({ lifecycle, batcher, pools, acquireCanvas, releaseCanvas }) {
  const stagingPool = [];

  function acquireBuffer(device, bytesPerRow, width, height) {
    const size = stagingBufferByteSize(bytesPerRow, width, height);
    for (let i = stagingPool.length - 1; i >= 0; i--) {
      if (stagingPool[i].size > size * 4) {
        stagingPool[i].destroy();
        stagingPool.splice(i, 1);
      }
    }
    const idx = stagingPool.findIndex((candidate) => candidate.size >= size);
    const buffer =
      idx !== -1
        ? stagingPool.splice(idx, 1)[0]
        : device.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
          });
    return { buffer, bytesPerRow, size };
  }

  function releaseBuffer(buffer) {
    if (stagingPool.length < STAGING_READBACK_POOL_CAP) {
      stagingPool.push(buffer);
      return;
    }
    buffer.destroy();
  }

  async function readPixels(entries) {
    if (!entries.length) return [];
    lifecycle.assertDevice();
    batcher.flush();
    const ownerDevice = lifecycle.getDevice();

    const rows = entries.map(({ texture, width, height }) => {
      const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
      const { buffer } = acquireBuffer(ownerDevice, bytesPerRow, width, height);
      return { texture, width, height, bytesPerRow, buffer };
    });

    const encoder = ownerDevice.createCommandEncoder();
    for (const row of rows) {
      encoder.copyTextureToBuffer(
        { texture: row.texture },
        { buffer: row.buffer, bytesPerRow: row.bytesPerRow },
        [row.width, row.height]
      );
    }
    ownerDevice.queue.submit([encoder.finish()]);

    const pixelsList = [];
    const safeToRecycle = new Set();
    try {
      await Promise.all(rows.map((row) => row.buffer.mapAsync(GPUMapMode.READ)));
      for (const row of rows) {
        const data = new Uint8Array(row.buffer.getMappedRange());
        pixelsList.push(copyMappedTextureToRgba8(data, row.bytesPerRow, row.width, row.height));
        row.buffer.unmap();
        safeToRecycle.add(row.buffer);
      }
    } finally {
      for (const row of rows) {
        if (lifecycle.getDevice() === ownerDevice && safeToRecycle.has(row.buffer)) {
          releaseBuffer(row.buffer);
        } else {
          row.buffer.destroy();
        }
      }
    }
    return pixelsList;
  }

  return {
    readPixels,
    pixelsToCanvas,

    async toCanvases(texturesList, w, h, options = {}) {
      lifecycle.assertDevice();
      batcher.flush();
      const forceDraw = options.forceDraw === true;
      const targetCanvases = options.targetCanvases;
      const scaled = [];
      const direct = [];

      texturesList.forEach((texture, index) => {
        if (!forceDraw && texture.width === w && texture.height === h) {
          direct.push({ index, gpu: pools.unwrap(texture), texture });
        } else {
          scaled.push({ index, texture });
        }
      });

      const results = new Array(texturesList.length);
      if (direct.length) {
        const pixelsList = await readPixels(
          direct.map((row) => ({ texture: row.gpu, width: w, height: h }))
        );
        direct.forEach((row, i) => {
          results[row.index] = pixelsToCanvas(pixelsList[i], w, h, w, h, targetCanvases?.[row.index]);
        });
      }

      if (scaled.length) {
        const canvas = acquireCanvas(w, h);
        for (const { index, texture } of scaled) {
          canvas.drawTexture(texture, 0, 0, w, h);
          results[index] = await canvas.toCanvas(w, h, targetCanvases?.[index]);
        }
        releaseCanvas(canvas);
      }

      return results;
    },

    async toCanvas(texture, w, h, targetCanvas) {
      const [canvas] = await this.toCanvases([texture], w, h, {
        targetCanvases: targetCanvas ? [targetCanvas] : undefined
      });
      return canvas;
    },

    reset(destroyResources) {
      if (destroyResources) {
        for (const buffer of stagingPool.splice(0)) buffer.destroy();
      } else {
        stagingPool.length = 0;
      }
    }
  };
}

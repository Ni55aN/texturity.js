const DEFAULT_RING_SIZE = 65536;
const DEFAULT_RING_ALIGN = 256;

/**
 * Resolution-keyed globals buffer cache + 256-byte-aligned uniform ring buffer.
 */
export function createUniformAllocator({
  getDevice,
  getQueue,
  onOverflow,
  ringSize = DEFAULT_RING_SIZE,
  ringAlign = DEFAULT_RING_ALIGN
}) {
  const globalsBySize = new Map();
  let ringBuffer = null;
  const ringStaging = new Uint8Array(ringSize);
  let ringCursor = 0;

  function alignedSliceSize(data) {
    return Math.ceil(Math.max(16, data.byteLength) / ringAlign) * ringAlign;
  }

  function ensureRingBuffer() {
    if (!ringBuffer) {
      ringBuffer = getDevice().createBuffer({
        size: ringSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
    }
    return ringBuffer;
  }

  return {
    globalsForSize(w, h) {
      const key = `${w}x${h}`;
      const cached = globalsBySize.get(key);
      if (cached) return cached;
      const buf = getDevice().createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
      getQueue().writeBuffer(buf, 0, new Float32Array([w, h, 0, 0]));
      globalsBySize.set(key, buf);
      return buf;
    },

    allocSlices(dataList) {
      let totalAligned = 0;
      const sizes = dataList.map((data) => {
        const sz = alignedSliceSize(data);
        totalAligned += sz;
        return sz;
      });
      if (totalAligned > ringSize) {
        throw new Error(`Uniform allocation (${totalAligned} bytes) exceeds ring buffer size (${ringSize})`);
      }
      if (ringCursor + totalAligned > ringSize) {
        onOverflow();
      }
      const buffer = ensureRingBuffer();
      return dataList.map((data, i) => {
        const size = sizes[i];
        const offset = ringCursor;
        const srcBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        ringStaging.set(srcBytes, offset);
        ringCursor += size;
        return { buffer, offset, size };
      });
    },

    allocSlice(data) {
      return this.allocSlices([data])[0];
    },

    uploadPending(queue) {
      if (ringCursor > 0 && ringBuffer && queue) {
        queue.writeBuffer(ringBuffer, 0, ringStaging, 0, ringCursor);
        ringCursor = 0;
      }
    },

    reset(destroyResources) {
      if (destroyResources) {
        for (const buf of globalsBySize.values()) buf.destroy();
        if (ringBuffer) ringBuffer.destroy();
      }
      globalsBySize.clear();
      ringBuffer = null;
      ringCursor = 0;
    }
  };
}

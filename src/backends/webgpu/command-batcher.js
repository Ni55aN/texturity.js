const MAX_PASSES_4K = 6;
const MAX_PASSES_2K = 16;
const MAX_PASSES_DEFAULT = 256;

function maxPassesPerSubmit(size) {
  if (size >= 4096) return MAX_PASSES_4K;
  if (size >= 2048) return MAX_PASSES_2K;
  return MAX_PASSES_DEFAULT;
}

/**
 * Shared GPUCommandEncoder batching with TDR-safe pass chunking.
 * Always flushes pending ring-buffer uniforms before submitting command buffers.
 */
export function createCommandBatcher({ getDevice, getQueue, uploadUniforms }) {
  let batchDepth = 0;
  let batchEncoder = null;
  let batchPassCount = 0;
  let batchMaxSize = 0;

  return {
    getEncoder() {
      if (!batchEncoder) {
        batchEncoder = getDevice().createCommandEncoder();
      }
      return batchEncoder;
    },

    begin() {
      batchDepth += 1;
    },

    flush() {
      const queue = getQueue();
      uploadUniforms(queue);
      if (batchEncoder) {
        const encoder = batchEncoder;
        batchEncoder = null;
        batchPassCount = 0;
        batchMaxSize = 0;
        if (queue) {
          queue.submit([encoder.finish()]);
        }
      }
    },

    end() {
      if (batchDepth > 0) batchDepth -= 1;
      if (batchDepth === 0) {
        this.flush();
      }
    },

    recordPass(size) {
      batchMaxSize = Math.max(batchMaxSize, size);
      batchPassCount += 1;
      if (batchDepth === 0 || batchPassCount >= maxPassesPerSubmit(batchMaxSize)) {
        this.flush();
        batchMaxSize = 0;
      }
    },

    reset() {
      batchDepth = 0;
      batchEncoder = null;
      batchPassCount = 0;
      batchMaxSize = 0;
    }
  };
}

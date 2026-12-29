/**
 * Owns GPUDevice/GPUQueue lifecycle, initGeneration race guard, device.lost notifications,
 * and invokes a single deterministic reset callback on both shutdown and device loss.
 */
export function createDeviceLifecycle({ onPrewarm, onResetAll }) {
  let device = null;
  let queue = null;
  let inFlightInitPromise = null;
  let initGeneration = 0;
  const deviceLostListeners = new Set();

  return {
    getDevice() {
      return device;
    },

    getQueue() {
      return queue;
    },

    assertDevice() {
      if (!device || !queue) {
        throw new Error('WebGPU backend is not initialized (call runtime.init("webgpu") first)');
      }
    },

    onDeviceLost(listener) {
      deviceLostListeners.add(listener);
      return () => deviceLostListeners.delete(listener);
    },

    async init() {
      if (device) return;
      if (inFlightInitPromise) return inFlightInitPromise;

      const gen = ++initGeneration;
      const promise = (async () => {
        if (!navigator.gpu) {
          throw new Error('WebGPU is not available in this browser');
        }
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('WebGPU adapter unavailable');
        if (gen !== initGeneration) return;

        const createdDevice = await adapter.requestDevice();
        if (gen !== initGeneration) {
          try {
            createdDevice.destroy();
          } catch {
            /* ignore */
          }
          return;
        }

        createdDevice.lost.then((info) => {
          console.warn('[texturity.js webgpu] device lost:', info.reason, info.message);
          if (device === createdDevice) {
            initGeneration += 1;
            onResetAll(false);
            device = null;
            queue = null;
            for (const listener of deviceLostListeners) {
              try {
                listener(info);
              } catch (err) {
                console.error('[texturity.js webgpu] deviceLost listener error:', err);
              }
            }
          }
        });

        device = createdDevice;
        queue = createdDevice.queue;
        void onPrewarm(createdDevice);
      })().finally(() => {
        if (inFlightInitPromise === promise) {
          inFlightInitPromise = null;
        }
      });
      inFlightInitPromise = promise;
      return promise;
    },

    async shutdown() {
      initGeneration += 1;
      inFlightInitPromise = null;
      const oldDevice = device;
      onResetAll(true);
      device = null;
      queue = null;
      if (oldDevice) {
        try {
          oldDevice.destroy();
        } catch {
          /* ignore if already destroyed */
        }
      }
    }
  };
}

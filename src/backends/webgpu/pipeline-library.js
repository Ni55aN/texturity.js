import { buildFullscreenShaderCode, PREWARM_KEYS, WGSL_SPECS } from './wgsl-shaders.js';

const MAX_DYNAMIC_BLEND_PIPELINES = 128;

export function encodeFullscreenPass(encoder, targetView, pipeline, bindGroup, loadOp = 'clear', clearValue) {
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: targetView,
        loadOp,
        storeOp: 'store',
        clearValue: clearValue ?? { r: 0, g: 0, b: 0, a: 1 }
      }
    ]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(6);
  pass.end();
}

function buildPipelineDescriptor(device, fragmentCode, bindingsWgsl, colorFormat = 'rgba8unorm') {
  const code = buildFullscreenShaderCode(fragmentCode, bindingsWgsl);
  const module = device.createShaderModule({ code });
  return {
    layout: 'auto',
    vertex: { module, entryPoint: 'vs_main' },
    fragment: { module, entryPoint: 'fs_main', targets: [{ format: colorFormat }] },
    primitive: { topology: 'triangle-list' }
  };
}

/**
 * Pipeline cache (with FIFO eviction for dynamic blend shaders), samplers, and async prewarming.
 */
export function createPipelineLibrary({ getDevice }) {
  const cache = new Map();
  const dynamicBlendKeys = [];
  let linearSampler = null;
  let repeatLinearSampler = null;

  return {
    get(key, fragmentCode, bindingsWgsl, colorFormat, isDynamicBlend = false) {
      const cacheKey = colorFormat ? `${key}|${colorFormat}` : key;
      const cached = cache.get(cacheKey);
      if (cached) return cached;
      const device = getDevice();
      const pipeline = device.createRenderPipeline(
        buildPipelineDescriptor(device, fragmentCode, bindingsWgsl, colorFormat)
      );
      if (isDynamicBlend) {
        if (dynamicBlendKeys.length >= MAX_DYNAMIC_BLEND_PIPELINES) {
          const oldest = dynamicBlendKeys.shift();
          cache.delete(oldest);
        }
        dynamicBlendKeys.push(cacheKey);
      }
      cache.set(cacheKey, pipeline);
      return pipeline;
    },

    getSpec(key, colorFormat) {
      const [frag, bindings] = WGSL_SPECS[key];
      return this.get(key, frag, bindings, colorFormat);
    },

    sampler() {
      if (!linearSampler) {
        linearSampler = getDevice().createSampler({
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge'
        });
      }
      return linearSampler;
    },

    repeatSampler() {
      if (!repeatLinearSampler) {
        repeatLinearSampler = getDevice().createSampler({
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'repeat',
          addressModeV: 'repeat'
        });
      }
      return repeatLinearSampler;
    },

    prewarm(targetDevice) {
      const format = navigator.gpu.getPreferredCanvasFormat();
      const tasks = PREWARM_KEYS.map((key) => {
        if (cache.has(key)) return Promise.resolve();
        const [frag, bindings] = WGSL_SPECS[key];
        return targetDevice
          .createRenderPipelineAsync(buildPipelineDescriptor(targetDevice, frag, bindings))
          .then((pipeline) => {
            if (getDevice() === targetDevice && !cache.has(key)) {
              cache.set(key, pipeline);
            }
          })
          .catch(() => {});
      });
      const presentKey = `present_fullscreen|${format}`;
      if (!cache.has(presentKey)) {
        const [frag, bindings] = WGSL_SPECS.present_fullscreen;
        tasks.push(
          targetDevice
            .createRenderPipelineAsync(buildPipelineDescriptor(targetDevice, frag, bindings, format))
            .then((pipeline) => {
              if (getDevice() === targetDevice && !cache.has(presentKey)) {
                cache.set(presentKey, pipeline);
              }
            })
            .catch(() => {})
        );
      }
      return Promise.all(tasks);
    },

    clearCache() {
      cache.clear();
      dynamicBlendKeys.length = 0;
    },

    reset() {
      cache.clear();
      dynamicBlendKeys.length = 0;
      linearSampler = null;
      repeatLinearSampler = null;
    }
  };
}

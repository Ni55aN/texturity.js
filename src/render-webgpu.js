function buildFullscreenShaderCode(fragmentCode, bindingsWgsl) {
  return `
struct Globals {
  resolution: vec2f,
  pad: vec2f,
}

@group(0) @binding(0) var<uniform> globals: Globals;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var pos = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0),
    vec2f(1.0, 1.0), vec2f(1.0, -1.0), vec2f(-1.0, -1.0)
  );
  return vec4f(pos[vi], 0.0, 1.0);
}

${bindingsWgsl}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let texcoord = pos.xy / globals.resolution;
  let glTexcoord = vec2f(texcoord.x, 1.0 - texcoord.y);
  ${fragmentCode}
}
`;
}

export function createFullscreenPipeline(device, fragmentCode, bindingsWgsl, colorFormat = 'rgba8unorm') {
  const code = buildFullscreenShaderCode(fragmentCode, bindingsWgsl);
  const module = device.createShaderModule({ code });
  return device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs_main' },
    fragment: { module, entryPoint: 'fs_main', targets: [{ format: colorFormat }] },
    primitive: { topology: 'triangle-list' }
  });
}

export async function createFullscreenPipelineAsync(device, fragmentCode, bindingsWgsl, colorFormat = 'rgba8unorm') {
  const code = buildFullscreenShaderCode(fragmentCode, bindingsWgsl);
  const module = device.createShaderModule({ code });
  return device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs_main' },
    fragment: { module, entryPoint: 'fs_main', targets: [{ format: colorFormat }] },
    primitive: { topology: 'triangle-list' }
  });
}

/**
 * @param {GPUQueue} queue
 * @param {GPUCommandBuffer[]} [deferTo] when set, batch command buffers for a later flush (A8)
 */
export function renderToTarget(device, queue, targetView, pipeline, bindGroup, loadOp = 'load', deferTo) {
  const encoder = device.createCommandEncoder();
  encodeFullscreenPass(encoder, targetView, pipeline, bindGroup, loadOp);
  const commandBuffer = encoder.finish();
  if (deferTo) {
    deferTo.push(commandBuffer);
    return Promise.resolve();
  }
  queue.submit([commandBuffer]);
  return queue.onSubmittedWorkDone();
}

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

/**
 * @param {{ wait?: boolean }} [options] wait=false: submit only (pipeline chains on one queue).
 */
export async function flushCommandBuffers(queue, buffers, options = {}) {
  if (!buffers.length) return;
  const batch = buffers.splice(0, buffers.length);
  queue.submit(batch);
  if (options.wait !== false) {
    await queue.onSubmittedWorkDone();
  }
}

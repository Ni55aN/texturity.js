export function createFullscreenPipeline(device, fragmentCode, bindingsWgsl, colorFormat = 'rgba8unorm') {
  const code = `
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
  let texcoord = vec2f(pos.x / globals.resolution.x, 1.0 - pos.y / globals.resolution.y);
  ${fragmentCode}
}
`;

  const module = device.createShaderModule({ code });
  return device.createRenderPipeline({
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
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: targetView,
        loadOp,
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 }
      }
    ]
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(6);
  pass.end();
  const commandBuffer = encoder.finish();
  if (deferTo) {
    deferTo.push(commandBuffer);
    return Promise.resolve();
  }
  queue.submit([commandBuffer]);
  return queue.onSubmittedWorkDone();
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
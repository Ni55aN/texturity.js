import { classifyBlendOperand } from '../../runtime/gpu-types.js';

export function buildFullscreenShaderCode(fragmentCode, bindingsWgsl) {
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

// Single source of truth for built-in WGSL shaders (top-down texcoord; glTexcoord for GL procedural parity).
export const WGSL_SPECS = {
  clear: [
    `return clearColor;`,
    `@group(0) @binding(1) var<uniform> clearColor: vec4f;`
  ],
  blit: [
    `return textureSample(tex, samp, texcoord);`,
    `@group(0) @binding(1) var samp: sampler;\n@group(0) @binding(2) var tex: texture_2d<f32>;`
  ],
  blit_rect: [
    `
      let u = (pos.x - rect.x) / rect.z;
      let v = (pos.y - rect.y) / rect.w;
      if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        discard;
      }
      return textureSample(tex, samp, vec2f(u, v));
    `,
    `
      @group(0) @binding(1) var<uniform> rect: vec4f;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var tex: texture_2d<f32>;
    `
  ],
  present_fullscreen: [
    `return textureSample(tex, samp, texcoord);`,
    `@group(0) @binding(1) var samp: sampler;\n@group(0) @binding(2) var tex: texture_2d<f32>;`
  ],
  present_repeat: [
    `
      let srcSize = params.xy;
      let pan = params.zw;
      let baseScale = select(
        globals.resolution.x / max(1.0, srcSize.x),
        globals.resolution.y / max(1.0, srcSize.y),
        globals.resolution.x > globals.resolution.y
      );
      let eff = max(0.01, baseScale * scaleInfo.x);
      let uv = vec2f(
        (pos.x - pan.x) / (srcSize.x * eff),
        (pos.y - pan.y) / (srcSize.y * eff)
      );
      return textureSample(tex, sampRepeat, uv);
    `,
    `
      @group(0) @binding(1) var sampRepeat: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> params: vec4f;
      @group(0) @binding(4) var<uniform> scaleInfo: vec4f;
    `
  ],
  circle: [
    `
      let c = glTexcoord * 2.0 - vec2f(1.0);
      return vec4f(vec3f(select(0.0, 1.0, distance(c, vec2f(0.0)) < radius)), 1.0);
    `,
    `@group(0) @binding(1) var<uniform> radius: f32;`
  ],
  bricks_procedural: [
    `
      let ly = max(1.0, params.x);
      let mw = params.y;
      let mh = params.z;
      let hd = globals.resolution.y / ly;
      let wd = globals.resolution.x / ly * 2.0;
      let row = floor(pos.y / hd);
      let rowOdd = row - floor(row / 2.0) * 2.0;
      let ox = pos.x + rowOdd * (wd * 0.5);
      let lx = ox - floor(ox / wd) * wd;
      let lyPos = pos.y - row * hd;
      let insideX = lx >= mw && lx < (wd - mw);
      let insideY = lyPos >= mh && lyPos < (hd - mh);
      return select(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), insideX && insideY);
    `,
    `@group(0) @binding(1) var<uniform> params: vec4f;`
  ],
  noise: [
    `
      let n = cnoise((glTexcoord * 2.0 - vec2f(1.0)) * 10.0);
      return vec4f(vec3f(n), 1.0);
    `,
    `
      @group(0) @binding(1) var<uniform> seed: f32;
      fn mod289v4(x: vec4f) -> vec4f { return x - floor(x * (1.0 / 289.0)) * 289.0; }
      fn permute(x: vec4f) -> vec4f { return mod289v4(((x * 34.0) + 2.0) * x); }
      fn taylorInvSqrt(r: vec4f) -> vec4f { return 1.79284291400159 - 0.85373472095314 * r; }
      fn fade(t: vec2f) -> vec2f { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
      fn cnoise(P: vec2f) -> f32 {
        var Pi = floor(P.xyxy) + vec4f(0.0, 0.0, 1.0, 1.0);
        let Pf = fract(P.xyxy) - vec4f(0.0, 0.0, 1.0, 1.0);
        Pi = mod289v4(Pi);
        let ix = Pi.xzxz;
        let iy = Pi.yyww;
        let fx = Pf.xzxz;
        let fy = Pf.yyww;
        let i = permute(permute(ix) + iy);
        var gx = fract((seed / 4.0 + 0.4) * i * (1.0 / 41.0)) * 2.0 - 1.0;
        let gy = abs(gx) - 0.5;
        let tx = floor(gx + 0.5);
        gx = gx - tx;
        var g00 = vec2f(gx.x, gy.x);
        var g10 = vec2f(gx.y, gy.y);
        var g01 = vec2f(gx.z, gy.z);
        var g11 = vec2f(gx.w, gy.w);
        let norm = taylorInvSqrt(vec4f(dot(g00, g00), dot(g01, g01), dot(g10, g10), dot(g11, g11)));
        g00 *= norm.x;
        g01 *= norm.y;
        g10 *= norm.z;
        g11 *= norm.w;
        let n00 = dot(g00, vec2f(fx.x, fy.x));
        let n10 = dot(g10, vec2f(fx.y, fy.y));
        let n01 = dot(g01, vec2f(fx.z, fy.z));
        let n11 = dot(g11, vec2f(fx.w, fy.w));
        let fade_xy = fade(Pf.xy);
        let n_x = mix(vec2f(n00, n01), vec2f(n10, n11), fade_xy.x);
        let n_xy = mix(n_x.x, n_x.y, fade_xy.y);
        return 2.3 * n_xy;
      }
    `
  ],
  normal: [
    `
      let px = vec2f(1.0 / globals.resolution.x, 1.0 / globals.resolution.y);
      let c = grey(textureSample(tex, samp, texcoord).rgb);
      let cx = grey(textureSample(tex, samp, texcoord + vec2f(px.x, 0.0)).rgb);
      let cy = grey(textureSample(tex, samp, texcoord - vec2f(0.0, px.y)).rgb);
      let dx = (c - cx) * scale;
      let dy = (c - cy) * scale;
      let nz = 1.0;
      let len = sqrt(dx * dx + dy * dy + nz * nz);
      return vec4f(vec3f(dx / len, -dy / len, nz / len) * 0.5 + 0.5, 1.0);
    `,
    `
      fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> scale: f32;
    `
  ],
  convolution_v2: [
    `
      var sum = vec3f(0.0);
      var i = 0;
      for (var ox = -1; ox <= 1; ox++) {
        for (var oy = -1; oy <= 1; oy++) {
          let offset = vec2f(f32(ox), f32(oy)) / globals.resolution;
          let row = i / 3;
          let col = i - row * 3;
          sum += textureSample(tex, samp, texcoord + offset).rgb * matrix[row][col];
          i++;
        }
      }
      return vec4f(sum, 1.0);
    `,
    `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> matrix: array<vec4f, 3>;
    `
  ],
  blur_1d: [
    `
      let dir = params.xy;
      let radius = i32(params.z);
      var sum = textureSample(tex, samp, texcoord).rgb;
      var weightSum = 1.0;
      let maxPairs = min(radius, 12);
      for (var i = 1; i <= maxPairs; i++) {
        let off = dir * (f32(i) * 2.0 - 0.5);
        sum += textureSample(tex, samp, texcoord + off).rgb * 2.0;
        sum += textureSample(tex, samp, texcoord - off).rgb * 2.0;
        weightSum += 4.0;
      }
      return vec4f(sum / weightSum, 1.0);
    `,
    `
      @group(0) @binding(1) var samp: sampler;
      @group(0) @binding(2) var tex: texture_2d<f32>;
      @group(0) @binding(3) var<uniform> params: vec4f;
    `
  ],
  transform_tiles: [
    `
      let rep = max(0.0, params.z);
      let count = rep + 1.0;
      let uv = fract((texcoord * count) - params.xy);
      return textureSample(tex, samp, uv);
    `,
    `
      @group(0) @binding(1) var<uniform> params: vec4f;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var tex: texture_2d<f32>;
    `
  ],
  solid_rect: [
    `
      let inside = pos.x >= rect.x && pos.x < rect.x + rect.z && pos.y >= rect.y && pos.y < rect.y + rect.w;
      if (!inside) {
        discard;
      }
      return vec4f(color);
    `,
    `
      @group(0) @binding(1) var<uniform> rect: vec4f;
      @group(0) @binding(2) var<uniform> color: vec4f;
    `
  ]
};

export const PREWARM_KEYS = [
  'clear',
  'blit',
  'circle',
  'bricks_procedural',
  'noise',
  'normal',
  'blur_1d',
  'convolution_v2'
];

/**
 * Build WGSL code and cache key for a blend shader pass.
 * @param {boolean} isTexOperand
 * @param {unknown} b
 * @param {string} expression
 * @param {string} [preExpressions='']
 */
export function buildBlendWgsl(isTexOperand, b, expression, preExpressions = '') {
  const kind = isTexOperand ? 'texture' : classifyBlendOperand(b) === 'color' ? 'color' : 'scalar';
  let body = 'let a = textureSample(tex1, samp, texcoord).rgb;\n';
  let bindings = `
    @group(0) @binding(1) var samp: sampler;
    @group(0) @binding(2) var tex1: texture_2d<f32>;
  `;
  if (kind === 'texture') {
    body += 'let b = textureSample(tex2, samp, texcoord).rgb;\n';
    bindings += '@group(0) @binding(3) var tex2: texture_2d<f32>;';
  } else if (kind === 'color') {
    body += 'let b = colorB.rgb;\n';
    bindings += '@group(0) @binding(3) var<uniform> colorB: vec4f;';
  } else {
    body += 'let b = vec3f(scalar);\n';
    bindings += '@group(0) @binding(3) var<uniform> scalar: f32;';
  }
  if (preExpressions) {
    body += `${preExpressions}\n`;
  }
  body += `return vec4f(clamp(${expression}, vec3f(0.0), vec3f(1.0)), 1.0);`;
  return {
    kind,
    key: `blend_${kind}_${preExpressions}_${expression}`,
    body,
    bindings
  };
}

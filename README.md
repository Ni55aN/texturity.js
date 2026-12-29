# Texturity.js

Fast procedural texture generation library with **WebGPU** and **WebGL / WebGL2** backends behind a clean, backend-agnostic API.

## Capabilities

- Normal map
- Blur (box / separable 1D on WebGPU)
- Noise (Classic Perlin `cnoise`)
- Transform / Repeat
- Circle
- Brick wall
- Blending
- Image drawing
- Convolution
- WebGL-only: Radial gradient, crop, neighbors, Fourier transform / filter / spectrum

## Installing

```bash
npm install texturity.js
```

This package is **ESM** (`"type": "module"`) and ships with TypeScript declarations (`types/*.d.ts`).

- Core (backend-agnostic): `import { Canvas, runtime, textures, readback, present } from 'texturity.js';`
- WebGPU interop (optional): `import { webgpu } from 'texturity.js/webgpu';`

### Using from CDN (no bundler / no npm)

As ES module:

```html
<script type="module">
  import { Canvas, runtime, textures, readback, present } from 'https://cdn.jsdelivr.net/npm/texturity.js@latest/build/index.js';
  // Optional WebGPU interop:
  // import { webgpu } from 'https://cdn.jsdelivr.net/npm/texturity.js@latest/build/webgpu.js';

  await runtime.init('webgpu'); // or 'webgl2'
</script>
```

As classic non-ESM script (`window.Texturity`):

```html
<script src="https://cdn.jsdelivr.net/npm/texturity.js@latest/build/texturity.js"></script>
<script>
  Texturity.runtime.init('webgl2').then(() => {
    const surface = new Texturity.Canvas(512, 512);
    surface.drawCircle(0.5);
  });
</script>
```

## Usage

### Initialize a backend

```js
import { Canvas, runtime, textures, readback, present } from 'texturity.js';

// Choose 'webgpu', 'webgl2', or 'webgl'
const activeBackend = await runtime.init('webgpu'); // or await runtime.init('webgl2', { alpha: true })
```

### Draw and process textures

```js
const surface = new Canvas(512, 512);

surface.drawCircle(0.5);
const circleTex = surface.toTexture();

surface.drawBricks(6, 0.05);
const bricksTex = surface.toTexture();

surface.blur(bricksTex, 3);
const blurredTex = surface.toTexture();

surface.normalMap(blurredTex, 0.5);
const normalTex = surface.toTexture();

// Read back to a 2D HTMLCanvasElement (sync on WebGL, async on WebGPU)
const outputCanvas = await readback.toCanvas(normalTex, 512, 512);

// Release pooled surface and dispose textures when done
runtime.releaseCanvas(surface);
textures.dispose(circleTex);
textures.dispose(bricksTex);
textures.dispose(blurredTex);
textures.dispose(normalTex);
```

### Batching & Presentation

```js
runtime.beginBatch();
// ...multiple Canvas passes...
runtime.endBatch();

// Present directly to DOM <canvas> elements (GPU-direct on WebGPU)
const displays = await present.toDisplayCanvases([normalTex], 512, 512, reuseCanvases, { wait: false });

// Seamless pan/zoom repeat preview (returns true if handled natively by WebGPU)
const handled = present.repeated(normalTex, viewerCanvas, viewW, viewH, panX, panY, scale);
```

### Public API Overview

- **`runtime`** — `init(kind, params)`, `shutdown()`, `getBackendKind()`, `clearCache()`, `beginBatch()`, `flushBatch()`, `endBatch()`, `waitForPresentation()`, `releaseCanvas(canvas)`
- **`textures`** — `isTexture(value)`, `createEmpty(preset)`, `dispose(texture)`, `disposeAll()`, `hasActive()`
- **`readback`** — `toCanvas(texture, w, h, targetCanvas?)`, `toCanvases(list, w, h, options?)`
- **`present`** — `toDisplayCanvases(list, w, h, reuseCanvases?, options?)`, `repeated(texture, canvas, w, h, panX?, panY?, scale?)`
- **`Canvas`** — `drawCircle`, `drawBricks`, `drawRect`, `drawTexture`, `transform`, `noise`, `blur`, `convolution`, `blend`, `normalMap`, `fillStyle`, `save`, `restore`, `toTexture`, `toCanvas`

### WebGPU Interop (`texturity.js/webgpu`)

```js
import { webgpu } from 'texturity.js/webgpu';

const device = webgpu.getDevice();
const rawTex = webgpu.unwrapTexture(normalTex);
const { width, height } = webgpu.readTextureSize(normalTex);
const off = webgpu.onDeviceLost((info) => console.warn('WebGPU lost:', info));

webgpu.unconfigureCanvas(displayCanvas);
webgpu.flushPendingDestroys();
```

## Backend Differences

- **WebGPU:** Each `Canvas` owns its pooled render target. `toTexture()` transfers ownership of the surface without copying. `toCanvas()` and `readback.toCanvas()` are async. `blend()` expects WGSL expressions.
- **WebGL / WebGL2:** All `Canvas` instances share a single GL context (use `save()` / `restore()` when needed). `toTexture()` copies the framebuffer. `blend()` expects GLSL expressions. Radial gradient, crop, neighbors, and Fourier methods are WebGL-only.
- **Cached empty textures:** `textures.createEmpty('' | 'normal' | 'white')` returns shared `1×1` placeholders; `textures.dispose()` safely ignores them (they are freed on `runtime.shutdown()`).

## Development

```bash
npm test    # run node --test suite
npm run build   # build build/index.js and build/webgpu.js via Rollup
```

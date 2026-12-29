/**
 * Sequential readback & display-canvas export for a single shared WebGL context.
 */
export function createWebGlReadback({ Canvas }) {
  function toCanvas(texture, w, h, targetCanvas) {
    const canvas = new Canvas(w, h);
    canvas.drawTexture(texture, 0, 0, w, h);
    return canvas.toCanvas(w, h, targetCanvas);
  }

  async function toCanvases(texturesList, w, h, options = {}) {
    const targetCanvases = options.targetCanvases;
    const out = [];
    for (let i = 0; i < texturesList.length; i++) {
      out.push(toCanvas(texturesList[i], w, h, targetCanvases?.[i]));
    }
    return out;
  }

  async function toDisplayCanvases(texturesList, w, h, reuseCanvases) {
    const out = [];
    for (let i = 0; i < texturesList.length; i++) {
      out.push(toCanvas(texturesList[i], w, h, reuseCanvases?.[i]));
    }
    return out;
  }

  return { toCanvas, toCanvases, toDisplayCanvases };
}

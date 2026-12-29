export const MAX_BLUR_ITERATIONS = 100;

export const BOX_KERNEL_3X3 = Object.freeze(new Array(9).fill(1 / 9));

export const FULLSCREEN_QUAD_NDC = Object.freeze([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

/**
 * RGBA byte values for 1×1 placeholder textures.
 * @param {string} [type]
 * @returns {[number, number, number, number]}
 */
export function emptyColor(type) {
  switch (type) {
    case 'normal':
      return [128, 255, 128, 255];
    case 'white':
      return [255, 255, 255, 255];
    default:
      return [0, 0, 0, 255];
  }
}

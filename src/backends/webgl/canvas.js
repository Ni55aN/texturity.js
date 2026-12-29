import { BOX_KERNEL_3X3, FULLSCREEN_QUAD_NDC, MAX_BLUR_ITERATIONS } from '../../shared/constants.js';
import { classifyBlendOperand } from '../../runtime/gpu-types.js';
import { FloatFrameBuffer } from '../../framebuffer.js';
import BrickGenerator from '../../generators/brick.js';

/**
 * Creates the WebGL/WebGL2 Canvas class bound to a single WebGL context controller.
 */
export function createWebGlCanvasClass(ctx) {
  return class WebGlCanvas {
    constructor(w, h, clearColor = [0.0, 0.0, 0.0, 1.0]) {
      this.w = w;
      this.h = h;
      this.backup = null;

      const gl = ctx.init(ctx.activeContextName);
      gl.clearColor(...clearColor);
      ctx.resize(w, h);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    toCanvas(w, h, targetCanvas) {
      const destinationCanvas = targetCanvas ?? document.createElement('canvas');
      if (destinationCanvas.width !== w) destinationCanvas.width = w;
      if (destinationCanvas.height !== h) destinationCanvas.height = h;
      const outCtx = destinationCanvas.getContext('2d');
      if (outCtx) outCtx.drawImage(ctx.element, 0, 0, w, h);
      return destinationCanvas;
    }

    save() {
      if (this.backup?.texture) {
        ctx.disposeTexture(this.backup.texture);
      }
      this.backup = {
        texture: this.toTexture(),
        width: ctx.element.width,
        height: ctx.element.height
      };
      return this;
    }

    restore() {
      if (!this.backup) throw new Error('nothing to restore');
      const { texture, width, height } = this.backup;
      this.backup = null;
      ctx.resize(width, height);
      this.drawTexture(texture, 0, 0, width, height);
      ctx.disposeTexture(texture);
      return this;
    }

    drawBuffer(vertices) {
      const gl = ctx.gl;
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
      gl.drawArrays(gl.TRIANGLES, 0, vertices.length / 2);
      return this;
    }

    transform(texture, tx, ty, repeat) {
      const gl = ctx.gl;
      const program = ctx.programs.transform;
      ctx.useProgram(program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(ctx.getUniformLoc(program, 'tex'), 0);
      gl.uniform3f(ctx.getUniformLoc(program, 'params'), tx, ty, repeat);
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    drawRect(x, y, w, h) {
      return this.drawBuffer([x, y, x + w, y, x + w, y + h, x + w, y + h, x, y + h, x, y]);
    }

    drawRadialGradient(color1, color2) {
      const gl = ctx.gl;
      const program = ctx.programs.radialGradient;
      ctx.useProgram(program);
      gl.uniform3fv(ctx.getUniformLoc(program, 'color1'), color1);
      gl.uniform3fv(ctx.getUniformLoc(program, 'color2'), color2);
      this.drawRect(0, 0, this.w, this.h);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    drawBricks(count, margin) {
      const gl = ctx.gl;
      this.fillStyle([0, 0, 0, 1]);
      this.drawRect(0, 0, this.w, this.h);
      this.fillStyle([1, 1, 1, 1]);

      const bricks = new BrickGenerator(count, margin).getBricks(this.w, this.h);
      if (bricks.length > 0) {
        const verts = new Float32Array(bricks.length * 12);
        let o = 0;
        for (let i = 0; i < bricks.length; i++) {
          const [x, y, w, h] = bricks[i];
          verts[o++] = x; verts[o++] = y;
          verts[o++] = x + w; verts[o++] = y;
          verts[o++] = x + w; verts[o++] = y + h;
          verts[o++] = x + w; verts[o++] = y + h;
          verts[o++] = x; verts[o++] = y + h;
          verts[o++] = x; verts[o++] = y;
        }
        gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, bricks.length * 6);
      }
      return this;
    }

    drawCircle(r) {
      const gl = ctx.gl;
      const program = ctx.programs.circle;
      ctx.useProgram(program);
      gl.uniform1f(ctx.getUniformLoc(program, 'r'), r);
      this.drawRect(0, 0, this.w, this.h);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    drawTexture(texture, x, y, w, h, params = [], uvs = null) {
      const gl = ctx.gl;
      const isDefaultUvs = !uvs;
      ctx.useProgram(ctx.programs.image);
      let uvBuffer;
      if (isDefaultUvs) {
        uvBuffer = ctx.ensureDefaultUvBuffer();
      } else {
        uvBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(uvs), gl.STATIC_DRAW);
      }
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, ctx.vertexBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      gl.bindTexture(gl.TEXTURE_2D, texture);
      for (const param of params) {
        gl.texParameteri(gl.TEXTURE_2D, param[0], param[1]);
      }

      if (Array.isArray(x)) {
        for (const r of x) this.drawRect(...r);
      } else {
        this.drawRect(x, y, w, h);
      }
      gl.disableVertexAttribArray(1);
      ctx.useProgram(ctx.programs.simple);
      gl.bindBuffer(gl.ARRAY_BUFFER, ctx.vertexBuffer);
      if (!isDefaultUvs) gl.deleteBuffer(uvBuffer);
      return this;
    }

    cropTexture(texture, [origw, origh], x, y, w, h) {
      ctx.resize(w, h);
      this.drawTexture(texture, -x, -y, origw, origh);
      return this;
    }

    fillStyle(color) {
      ctx.gl.uniform4fv(ctx.getUniformLoc(ctx.programs.simple, 'color'), color);
      return this;
    }

    noise() {
      const gl = ctx.gl;
      const program = ctx.programs.noise;
      ctx.useProgram(program);
      gl.uniform1f(ctx.getUniformLoc(program, 'seed'), Math.random());
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    blur(texture, iterations) {
      const gl = ctx.gl;
      const count = Math.min(iterations, MAX_BLUR_ITERATIONS);
      if (count <= 0) {
        this.drawTexture(texture, 0, 0, this.w, this.h);
        return this;
      }
      if (count === 1) {
        this.convolution(texture, BOX_KERNEL_3X3);
        return this;
      }

      const pp = ctx.ensurePingPongTargets(ctx.element.width, ctx.element.height);
      let src = texture;
      for (let i = 0; i < count; i++) {
        const isLast = i + 1 === count;
        if (isLast) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          this.convolution(src, BOX_KERNEL_3X3);
        } else {
          const targetTex = src === pp.texA ? pp.texB : pp.texA;
          gl.bindFramebuffer(gl.FRAMEBUFFER, pp.fbo);
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, targetTex, 0);
          if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            this.convolution(src, BOX_KERNEL_3X3);
            const fallbackTex = this.toTexture();
            if (src !== texture && src !== pp.texA && src !== pp.texB) ctx.disposeTexture(src);
            src = fallbackTex;
            continue;
          }
          this.convolution(src, BOX_KERNEL_3X3);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          src = targetTex;
        }
      }
      if (src !== texture && src !== pp.texA && src !== pp.texB) ctx.disposeTexture(src);
      return this;
    }

    convolution(texture, matrix) {
      const gl = ctx.gl;
      if (!(gl instanceof WebGL2RenderingContext)) {
        throw new Error('Supported only in WebGL 2');
      }
      const program = ctx.programs.convolution;
      ctx.useProgram(program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(ctx.getUniformLoc(program, 'tex'), 0);
      gl.uniform1fv(ctx.getUniformLoc(program, 'matrix'), new Float32Array(matrix));
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    blend(texture, b, expression, preExpressions = '') {
      const gl = ctx.gl;
      const isTex = ctx.isTexture(b);
      const blendOperand = isTex ? b : classifyBlendOperand(b) === 'texture' ? 0 : b;
      const blendProgram = ctx.shaderManager.createShaderRuntime('blend', blendOperand, expression, preExpressions);
      ctx.useProgram(blendProgram);

      if (isTex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, b);
        gl.uniform1i(ctx.getUniformLoc(blendProgram, 'texture1'), 0);
        gl.uniform1i(ctx.getUniformLoc(blendProgram, 'texture2'), 1);
      } else if (Array.isArray(b)) {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(ctx.getUniformLoc(blendProgram, 'texture1'), 0);
        gl.uniform3fv(ctx.getUniformLoc(blendProgram, 'color'), b);
      } else {
        const numeric = Number(blendOperand);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(ctx.getUniformLoc(blendProgram, 'texture1'), 0);
        gl.uniform1f(ctx.getUniformLoc(blendProgram, 'value'), Number.isFinite(numeric) ? numeric : 0);
      }
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      gl.activeTexture(gl.TEXTURE0);
      return this;
    }

    neighbors(texture, expression) {
      const gl = ctx.gl;
      const neighborsProgram = ctx.shaderManager.createShaderRuntime('neighbors', expression);
      ctx.useProgram(neighborsProgram);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(ctx.getUniformLoc(neighborsProgram, 'tex'), 0);
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    drawFourierSpectrum(texture) {
      const gl = ctx.gl;
      const w = ctx.element.width;
      const h = ctx.element.height;
      this.blend(texture, w * h, 'vec3(a.z/sqrt(b+a.z*a.z))');
      const uv = [-0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5];
      const params = [[gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_S, gl.REPEAT]];
      const spectrumTex = this.toTexture();
      this.drawTexture(spectrumTex, 0, 0, w, h, params, uv);
      ctx.disposeTexture(spectrumTex);
      return this;
    }

    fourierFilter(texture, mask) {
      const gl = ctx.gl;
      const w = ctx.element.width;
      const h = ctx.element.height;
      const fb = new FloatFrameBuffer(gl, w, h);
      let activeMask = mask;
      if (ctx.isTexture(mask)) {
        const uv = [-0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5];
        const params = [[gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_S, gl.REPEAT]];
        this.drawTexture(mask, 0, 0, w, h, params, uv);
        ctx.disposeTexture(mask);
        activeMask = this.toTexture();
      }
      this.blend(texture, activeMask, 'vec3(a.rg*b.r,a.b)');
      return fb.result();
    }

    fourierTransform(texture, inverse = false) {
      const gl = ctx.gl;
      const fb = new FloatFrameBuffer(gl, ctx.element.width, ctx.element.height);
      const fourier = ctx.shaderManager.createShaderRuntime('fourier', this.w, this.h, inverse);
      ctx.useProgram(fourier);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      this.drawRect(0, 0, this.w, this.h);
      return fb.result();
    }

    normalMap(texture, scale) {
      const gl = ctx.gl;
      const program = ctx.programs.normal;
      ctx.useProgram(program);
      gl.uniform1f(ctx.getUniformLoc(program, 'scale'), scale);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      this.drawBuffer(FULLSCREEN_QUAD_NDC);
      ctx.useProgram(ctx.programs.simple);
      return this;
    }

    toTexture() {
      const gl = ctx.gl;
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.copyTexImage2D(gl.TEXTURE_2D, 0, ctx.format, 0, 0, ctx.element.width, ctx.element.height, 0);
      ctx.trackTexture(texture);
      return texture;
    }

    toSrc() {
      return ctx.element.toDataURL('image/png');
    }

    async toSrcAsync() {
      return new Promise((resolve) => {
        ctx.element.toBlob((blob) => resolve(URL.createObjectURL(blob)), 'image/png');
      });
    }

    async toImage() {
      return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.src = this.toSrc();
      });
    }

    toImageSync() {
      const img = new Image();
      img.src = this.toSrc();
      return img;
    }
  };
}

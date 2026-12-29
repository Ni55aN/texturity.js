import ShaderManager from '../shader-manager';
import { FloatFrameBuffer } from '../framebuffer';
import BrickGenerator from '../generators/brick';
import { classifyBlendOperand, isGpuTextureHandle } from '../gpu-types.js';

var gl = null;
var element = null;
var programs = null;
var vertexBuffer = null;
var defaultUvBuffer = null;
var textures = new Set();
const emptyTextureCache = new Map();
var format = null
var shaderManager = null;
let activeContextName = 'webgl';
const DEFAULT_UVS = new Float32Array([0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1]);
let uniformLocCache = new WeakMap();
let pingPongFbo = null;
let pingPongTex = null;
let pingPongW = 0;
let pingPongH = 0;

function getUniformLoc(program, name) {
    let map = uniformLocCache.get(program);
    if (!map) {
        map = new Map();
        uniformLocCache.set(program, map);
    }
    if (map.has(name)) return map.get(name);
    const loc = gl.getUniformLocation(program, name);
    map.set(name, loc);
    return loc;
}

function ensurePingPongTarget(w, h) {
    if (!pingPongFbo) {
        pingPongFbo = gl.createFramebuffer();
    }
    if (!pingPongTex || pingPongW !== w || pingPongH !== h) {
        if (pingPongTex) gl.deleteTexture(pingPongTex);
        pingPongTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, pingPongTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, format, w, h, 0, format, gl.UNSIGNED_BYTE, null);
        pingPongW = w;
        pingPongH = h;
    }
    return { fbo: pingPongFbo, tex: pingPongTex };
}

export class Canvas {

    constructor(w, h, clearColor = [0.0, 0.0, 0.0, 1.0]) {
        this.w = w;
        this.h = h;
        this.backup = null;

        gl = initGL(activeContextName);
        gl.clearColor(...clearColor);

        resize(w, h);
        gl.clear(gl.COLOR_BUFFER_BIT);
    }

    toCanvas(w, h) {
        const destinationCanvas = document.createElement('canvas')
        destinationCanvas.width = w
        destinationCanvas.height = h
        const ctx = destinationCanvas.getContext('2d');

        ctx.drawImage(element, 0, 0, w, h);

        return destinationCanvas
    }

    save() {
        this.backup = {
            texture: this.toTexture(),
            width: element.width,
            height: element.height
        };
        return this;
    }

    restore() {
        if (!this.backup) throw 'nothing to restore';

        var w = this.backup.width;
        var h = this.backup.height;

        resize(w, h);
        this.drawTexture(this.backup.texture, 0, 0, w, h);

        this.backup = null;

        return this;
    }

    drawBuffer(vertices) {
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, vertices.length / 2);
        return this;
    }

    transform(texture, tx, ty, repeat) {
        // P1.1: Single procedural repeat pass instead of (repeat + 2)^2 separate quad draws.
        useProgram(programs.transform);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.uniform1i(getUniformLoc(programs.transform, 'tex'), 0);
        gl.uniform3f(getUniformLoc(programs.transform, 'params'), tx, ty, repeat);
        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);
        useProgram(programs.simple);
        return this;
    }

    drawRect(x, y, w, h) {
        this.drawBuffer([x, y,
            x + w, y,
            x + w, y + h,
            x + w, y + h,
            x, y + h,
            x, y]);
        return this;
    }

    drawRadialGradient(color1, color2) {
        useProgram(programs.radialGradient);
        gl.uniform3fv(gl.getUniformLocation(programs.radialGradient, 'color1'), color1);
        gl.uniform3fv(gl.getUniformLocation(programs.radialGradient, 'color2'), color2);
        this.drawRect(0, 0, this.w, this.h);
        useProgram(programs.simple);

        return this;
    }

    drawBricks(count, margin) {
        this.fillStyle([0, 0, 0, 1]);
        this.drawRect(0, 0, this.w, this.h);
        this.fillStyle([1, 1, 1, 1]);

        var generator = new BrickGenerator(count, margin);
        var bricks = generator.getBricks(this.w, this.h);
        if (bricks.length > 0) {
            // E17: Batch all brick quads into one bufferData + one drawArrays call.
            const verts = new Float32Array(bricks.length * 12);
            let o = 0;
            for (let i = 0; i < bricks.length; i++) {
                const [x, y, w, h] = bricks[i];
                verts[o++] = x;
                verts[o++] = y;
                verts[o++] = x + w;
                verts[o++] = y;
                verts[o++] = x + w;
                verts[o++] = y + h;
                verts[o++] = x + w;
                verts[o++] = y + h;
                verts[o++] = x;
                verts[o++] = y + h;
                verts[o++] = x;
                verts[o++] = y;
            }
            gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
            gl.drawArrays(gl.TRIANGLES, 0, bricks.length * 6);
        }

        return this;
    }

    drawCircle(r) {
        useProgram(programs.circle);
        gl.uniform1f(gl.getUniformLocation(programs.circle, 'r'), r);

        this.drawRect(0, 0, this.w, this.h);
        useProgram(programs.simple);

        return this;
    }

    drawTexture(texture, x, y, w, h, params = [], uvs = null) {
        /*  1__2
           6|\ |
            | \|3
            5  4
        */
        const isDefaultUvs = !uvs;
        useProgram(programs.image);
        var uvBuffer;
        if (isDefaultUvs) {
            if (!defaultUvBuffer) {
                defaultUvBuffer = gl.createBuffer();
                gl.bindBuffer(gl.ARRAY_BUFFER, defaultUvBuffer);
                gl.bufferData(gl.ARRAY_BUFFER, DEFAULT_UVS, gl.STATIC_DRAW);
            } else {
                gl.bindBuffer(gl.ARRAY_BUFFER, defaultUvBuffer);
            }
            uvBuffer = defaultUvBuffer;
        } else {
            uvBuffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(uvs), gl.STATIC_DRAW);
        }
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

        gl.bindTexture(gl.TEXTURE_2D, texture);
        params.forEach(param => {
            gl.texParameteri(gl.TEXTURE_2D, param[0], param[1]);
        });

        if (x instanceof Array)
            x.forEach(r => this.drawRect(...r));
        else
            this.drawRect(x, y, w, h);
        gl.disableVertexAttribArray(1);

        useProgram(programs.simple);
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        if (!isDefaultUvs) {
            gl.deleteBuffer(uvBuffer);
        }

        return this;
    }

    cropTexture(texture, [origw, origh], x, y, w, h) {
        resize(w, h);

        this.drawTexture(texture, -x, -y, origw, origh);
    }

    fillStyle(color) {
        gl.uniform4fv(getUniformLoc(programs.simple, 'color'), color);
        return this;
    }

    noise() {
        useProgram(programs.noise);
        gl.uniform1f(getUniformLoc(programs.noise, 'seed'), Math.random());

        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

        useProgram(programs.simple);

        return this;
    }

    blur(texture, iterations) {
        iterations = Math.min(iterations, 100);
        if (iterations <= 0) {
            this.drawTexture(texture, 0, 0, this.w, this.h);
            return this;
        }
        var kernel = new Array(9).fill(1 / 9);
        if (iterations === 1) {
            this.convolution(texture, kernel);
            return this;
        }
        // E16 + E18: Render intermediate passes directly to FBO without copyTexImage2D.
        const pp = ensurePingPongTarget(element.width, element.height);
        let src = texture;
        for (let i = 0; i < iterations; i++) {
            const isLast = i + 1 === iterations;
            if (isLast) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                this.convolution(src, kernel);
            } else {
                const targetTex = src === pp.tex ? this.toTexture() : pp.tex;
                gl.bindFramebuffer(gl.FRAMEBUFFER, pp.fbo);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, targetTex, 0);
                this.convolution(src, kernel);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                if (src !== texture && src !== pp.tex) {
                    disposeTexture(src);
                }
                src = targetTex;
            }
        }
        if (src !== texture && src !== pp.tex) {
            disposeTexture(src);
        }
        return this;
    }

    convolution(texture, matrix) {
        if (!(gl instanceof WebGL2RenderingContext)) throw new Error('Supported only in webgl 2');

        useProgram(programs.convolution);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.uniform1i(getUniformLoc(programs.convolution, 'tex'), 0);
        gl.uniform1fv(getUniformLoc(programs.convolution, 'matrix'),
            new Float32Array(matrix));

        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

        useProgram(programs.simple);
        return this;
    }

    blend(texture, b, expression, preExpressions = '') {
        var blendProgram = shaderManager.createShaderRuntime('blend', b, expression, preExpressions);

        useProgram(blendProgram);

        if (classifyBlendOperand(b) === 'texture') {
            var tex2 = b;

            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, tex2);
            gl.uniform1i(gl.getUniformLocation(blendProgram, 'texture1'), 0);
            gl.uniform1i(gl.getUniformLocation(blendProgram, 'texture2'), 1);
        } else if (b instanceof Array) {
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.uniform1i(gl.getUniformLocation(blendProgram, 'texture1'), 0);
            gl.uniform3fv(gl.getUniformLocation(blendProgram, 'color'), b);
        } else {
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.uniform1i(gl.getUniformLocation(blendProgram, 'texture1'), 0);
            gl.uniform1f(gl.getUniformLocation(blendProgram, 'value'), b);
        }
        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

        useProgram(programs.simple);
        gl.activeTexture(gl.TEXTURE0);

        return this;
    }

    neighbors(texture, expression) {
        var neighborsProgram = shaderManager.createShaderRuntime('neighbors', expression);

        useProgram(neighborsProgram);

        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform1i(gl.getUniformLocation(neighborsProgram, 'tex'), 0);

        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

        useProgram(programs.simple);
    }

    drawFourierSpectrum(texture) {

        this.blend(texture, element.width * element.height, 'vec3(a.z/sqrt(b+a.z*a.z))');
        var uv =
            [
                -0.5, 0.5,
                0.5, 0.5,
                0.5, -0.5,

                0.5, -0.5,
                -0.5, -0.5,
                -0.5, 0.5
            ]
        var params = [[gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_S, gl.REPEAT]];

        texture = this.toTexture();
        this.drawTexture(texture, 0, 0, element.width, element.height, params, uv)
        gl.deleteTexture(texture);

        return this;
    }

    fourierFilter(texture, mask) {
        var fb = new FloatFrameBuffer(gl, element.width, element.height);

        if (isTexture(mask)) { /// shift mask
            var uv =
                [
                    -0.5, 0.5,
                    0.5, 0.5,
                    0.5, -0.5,

                    0.5, -0.5,
                    -0.5, -0.5,
                    -0.5, 0.5
                ]
            var params = [[gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_S, gl.REPEAT]];

            this.drawTexture(mask, 0, 0, element.width, element.height, params, uv)
            gl.deleteTexture(mask);
            mask = this.toTexture();
        }

        this.blend(texture, mask, 'vec3(a.rg*b.r,a.b)');

        return fb.result();
    }

    fourierTransform(texture, inverse = false) {
        var fb = new FloatFrameBuffer(gl, element.width, element.height);

        var fourier = shaderManager.createShaderRuntime('fourier', this.w, this.h, inverse);

        useProgram(fourier);

        gl.bindTexture(gl.TEXTURE_2D, texture);
        this.drawRect(0, 0, this.w, this.h);

        return fb.result();
    }

    normalMap(texture, scale) {
        useProgram(programs.normal);
        gl.uniform1f(gl.getUniformLocation(programs.normal, 'scale'), scale);

        gl.bindTexture(gl.TEXTURE_2D, texture);

        this.drawBuffer([-1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1]);

        useProgram(programs.simple);

        return this;
    }

    toTexture() {
        var texture = gl.createTexture();

        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.copyTexImage2D(gl.TEXTURE_2D, 0, format, 0, 0, element.width, element.height, 0);

        textures.add(texture);
        return texture;
    }

    toSrc() {
        return element.toDataURL('image/png');
    }

    async toSrcAsync() {
        return new Promise(resolve => {
            element.toBlob((blob) => {
                resolve(URL.createObjectURL(blob))
            }, 'image/png');
        });
    }

    async toImage() {
        var canv = this;

        return new Promise(function (resolve) {
            var img = new Image();

            img.onload = () => {
                resolve(img);
            };
            img.src = canv.toSrc();
        });
    }

    toImageSync() {
        var img = new Image();

        img.src = this.toSrc();
        return img;
    }
}

export function disposeTexture(texture) {
    if (!texture) return;
    textures.delete(texture);
    if (gl && typeof WebGLTexture !== 'undefined' && texture instanceof WebGLTexture) {
        gl.deleteTexture(texture);
    }
}

export function disposeTextures() {
    if (gl) {
        for (const texture of textures) {
            gl.deleteTexture(texture);
        }
    }
    textures.clear();
}

export function hasActiveResources() {
    return textures.size > 0;
}

export function getGL() {
    return gl;
}

export function createShader(vertex, fragment) {
    return shaderManager.createShaderProgram({ vertex, fragment });
}

export function initGL(contextName, params = {}) {
    const ctx = contextName === undefined ? activeContextName : contextName;
    if (gl) return gl;
    activeContextName = ctx;

    params = Object.assign({
        alpha: false,
        antialias: false,
        depth: false
    }, params);

    element = document.createElement('canvas');
    element.addEventListener('webglcontextlost', (event) => {
        event.preventDefault();
        console.warn('[texturity.js webgl] context lost');
        textures.clear();
        emptyTextureCache.clear();
        vertexBuffer = null;
        defaultUvBuffer = null;
        programs = null;
        shaderManager = null;
        gl = null;
    });
    gl = element.getContext(ctx, params);
    format = params.alpha ? gl.RGBA : gl.RGB;

    shaderManager = new ShaderManager(gl);
    programs = shaderManager.createPrecompiledShaders();
    vertexBuffer = createBuffer();

    return gl;
}

export function createBuffer() {
    var buffer = gl.createBuffer();

    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);

    var posAttr = gl.getAttribLocation(programs.simple, 'position');

    gl.enableVertexAttribArray(posAttr);
    gl.vertexAttribPointer(posAttr, 2, gl.FLOAT, false, 0, 0);

    return buffer;
}

export function resize(w, h) {
    if (element.width !== w) element.width = w;
    if (element.height !== h) element.height = h;

    gl.viewport(0, 0, w, h);
    useProgram(programs.simple);
}

export function loadTexture(img) {
    if (!(img instanceof Image)) throw 'argument should be instance of Image';

    var tex = gl.createTexture();

    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, format, format, gl.UNSIGNED_BYTE, img);
    gl.bindTexture(gl.TEXTURE_2D, null);
    textures.add(tex);
    return tex;
}

export function useProgram(program) {
    gl.useProgram(program);
    gl.uniform2fv(getUniformLoc(program, 'resolution'), [element.width, element.height]);
}

export function clearCache() {
    if (shaderManager && gl) {
        if (vertexBuffer) {
            gl.deleteBuffer(vertexBuffer);
            vertexBuffer = null;
        }
        if (defaultUvBuffer) {
            gl.deleteBuffer(defaultUvBuffer);
            defaultUvBuffer = null;
        }
        if (pingPongFbo) {
            gl.deleteFramebuffer(pingPongFbo);
            pingPongFbo = null;
        }
        if (pingPongTex) {
            gl.deleteTexture(pingPongTex);
            pingPongTex = null;
            pingPongW = 0;
            pingPongH = 0;
        }
        uniformLocCache = new WeakMap();
        shaderManager.clear();
        programs = shaderManager.createPrecompiledShaders();
        vertexBuffer = createBuffer();
    }
}

export function isTexture(texture) {
    return isGpuTextureHandle(texture);
}

export function getApi() {
    return activeContextName === 'webgl2' ? 'webgl2' : 'webgl';
}

function emptyColor(type) {
    switch (type) {
        case 'normal':
            return [128, 255, 128, 255];
        case 'white':
            return [255, 255, 255, 255];
        default:
            return [0, 0, 0, 255];
    }
}

export function createEmptyTexture(type) {
    const gl = initGL(activeContextName);
    const key = type || '';
    const cached = emptyTextureCache.get(key);
    if (cached) return cached;

    const data = new Uint8Array(emptyColor(type));
    const emptyTexture = gl.createTexture();

    gl.bindTexture(gl.TEXTURE_2D, emptyTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D, null);
    emptyTextureCache.set(key, emptyTexture);
    return emptyTexture;
}

export function shutdown() {
    disposeTextures();
    if (gl) {
        for (const tex of emptyTextureCache.values()) {
            gl.deleteTexture(tex);
        }
    }
    emptyTextureCache.clear();
    clearCache();
    gl = null;
    element = null;
    programs = null;
    vertexBuffer = null;
    defaultUvBuffer = null;
    shaderManager = null;
}

export async function shutdownWebGPU() {
    shutdown();
}

export function textureToCanvas(texture, w, h, targetCanvas) {
    const canvas = new Canvas(w, h);
    canvas.drawTexture(texture, 0, 0, w, h);
    if (targetCanvas) {
        if (targetCanvas.width !== w) targetCanvas.width = w;
        if (targetCanvas.height !== h) targetCanvas.height = h;
        const ctx = targetCanvas.getContext('2d');
        if (ctx) ctx.drawImage(element, 0, 0, w, h);
        return targetCanvas;
    }
    return canvas.toCanvas(w, h);
}

/** One global GL context — parallel readbacks race and produce black/corrupt canvases. */
export async function texturesToCanvases(textures, w, h) {
    const out = [];
    for (const texture of textures) {
        out.push(textureToCanvas(texture, w, h));
    }
    return out;
}

export async function texturesToDisplayCanvases(textures, w, h) {
    return texturesToCanvases(textures, w, h);
}

export async function waitForGpuPresentation() {
    return undefined;
}

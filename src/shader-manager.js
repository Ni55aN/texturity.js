import blend from './shaders/runtime/blend.js';
import fourier from './shaders/runtime/fourier.js';
import neighbors from './shaders/runtime/neighbors.js';

import circle from './shaders/precompiled/circle.js';
import convolution from './shaders/precompiled/convolution.js';
import image from './shaders/precompiled/image.js';
import noise from './shaders/precompiled/noise.js';
import normal from './shaders/precompiled/normal.js';
import radialGradient from './shaders/precompiled/radial-gradient.js';
import simple from './shaders/precompiled/simple.js';
import transform from './shaders/precompiled/transform.js';

const RUNTIME_SHADERS = new Map([
    ['blend', blend],
    ['fourier', fourier],
    ['neighbors', neighbors]
]);

export default class {
    constructor(gl) {
        this.gl = gl;
        this.cache = new Map();
    }

    createPrecompiledShaders() {
        const precompiled = {
            simple,
            normal,
            convolution,
            circle,
            image,
            noise,
            radialGradient,
            transform
        };

        for (const key of Object.keys(precompiled)) {
            precompiled[key] = this.createShaderProgram(precompiled[key]);
        }
        return precompiled;
    }

    createShaderProgram(sources) {
        const hash = `${sources.vertex}_${sources.fragment}`;
        if (this.cache.has(hash)) return this.cache.get(hash);

        const gl = this.gl;
        const vertShader = this.createShader(sources.vertex, gl.VERTEX_SHADER);
        let fragShader;
        try {
            fragShader = this.createShader(sources.fragment, gl.FRAGMENT_SHADER);
        } catch (err) {
            gl.deleteShader(vertShader);
            throw err;
        }
        const shaderProgram = gl.createProgram();

        gl.attachShader(shaderProgram, vertShader);
        gl.attachShader(shaderProgram, fragShader);
        gl.linkProgram(shaderProgram);
        gl.deleteShader(vertShader);
        gl.deleteShader(fragShader);
        if (!gl.getProgramParameter(shaderProgram, gl.LINK_STATUS)) {
            const info = gl.getProgramInfoLog(shaderProgram);
            gl.deleteProgram(shaderProgram);
            throw new Error('Could not compile WebGL program.\n\n' + info);
        }
        this.cache.set(hash, shaderProgram);
        return shaderProgram;
    }

    createShader(source, type) {
        const gl = this.gl;
        const shader = gl.createShader(type);

        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const info = gl.getShaderInfoLog(shader);
            gl.deleteShader(shader);
            throw new Error(
                `Could not compile ${type === gl.VERTEX_SHADER ? 'vertex' : 'fragment'} shader: ${info}\n${source}`
            );
        }
        return shader;
    }

    createShaderRuntime(name, ...args) {
        const factory = RUNTIME_SHADERS.get(name);
        if (!factory) {
            throw new Error(`Shader program not registered: ${name}`);
        }
        return this.createShaderProgram(factory(...args));
    }

    clear() {
        var gl = this.gl;

        for (const shaderProgram of this.cache.values()) {
            gl.deleteProgram(shaderProgram);
        }
        this.cache.clear();
    }
}

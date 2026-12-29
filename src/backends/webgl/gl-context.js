import { emptyColor } from '../../shared/constants.js';
import ShaderManager from '../../shader-manager.js';

const DEFAULT_UVS = new Float32Array([0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1]);

/**
 * Owns WebGL/WebGL2 context state, shader/buffer caches, ping-pong RGBA FBOs,
 * texture registry, and 1×1 empty placeholder textures.
 */
export function createWebGlContext() {
  let gl = null;
  let element = null;
  let programs = null;
  let vertexBuffer = null;
  let defaultUvBuffer = null;
  let format = null;
  let shaderManager = null;
  let activeContextName = 'webgl2';
  let uniformLocCache = new WeakMap();

  const textures = new Set();
  const emptyTextureCache = new Map();
  const emptyTextureSet = new Set();

  let pingPongFbo = null;
  let pingPongTexA = null;
  let pingPongTexB = null;
  let pingPongW = 0;
  let pingPongH = 0;

  function resetPingPongFields() {
    pingPongFbo = null;
    pingPongTexA = null;
    pingPongTexB = null;
    pingPongW = 0;
    pingPongH = 0;
  }

  function createPingPongTexture(w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return tex;
  }

  function destroyCacheResources() {
    if (shaderManager && gl) {
      if (vertexBuffer) gl.deleteBuffer(vertexBuffer);
      if (defaultUvBuffer) gl.deleteBuffer(defaultUvBuffer);
      if (pingPongFbo) gl.deleteFramebuffer(pingPongFbo);
      if (pingPongTexA) gl.deleteTexture(pingPongTexA);
      if (pingPongTexB) gl.deleteTexture(pingPongTexB);
      shaderManager.clear();
    }
    vertexBuffer = null;
    defaultUvBuffer = null;
    resetPingPongFields();
    uniformLocCache = new WeakMap();
  }

  function resetAllState(destroyGlResources) {
    if (destroyGlResources && gl) {
      for (const tex of textures) gl.deleteTexture(tex);
      for (const tex of emptyTextureCache.values()) gl.deleteTexture(tex);
      destroyCacheResources();
    } else {
      vertexBuffer = null;
      defaultUvBuffer = null;
      resetPingPongFields();
      uniformLocCache = new WeakMap();
    }
    textures.clear();
    emptyTextureCache.clear();
    emptyTextureSet.clear();
    programs = null;
    shaderManager = null;
    format = null;
    gl = null;
    element = null;
  }

  function createBuffer() {
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    const posAttr = gl.getAttribLocation(programs.simple, 'position');
    gl.enableVertexAttribArray(posAttr);
    gl.vertexAttribPointer(posAttr, 2, gl.FLOAT, false, 0, 0);
    return buffer;
  }

  function init(contextName, params = {}) {
    const ctxName = contextName === undefined ? activeContextName : contextName;
    if (gl && activeContextName === ctxName) return gl;
    if (gl && activeContextName !== ctxName) {
      resetAllState(true);
    }
    activeContextName = ctxName;

    const mergedParams = {
      alpha: false,
      antialias: false,
      depth: false,
      ...params
    };

    const createdElement = document.createElement('canvas');
    element = createdElement;
    createdElement.addEventListener('webglcontextlost', (event) => {
      event.preventDefault();
      if (element !== createdElement) return;
      console.warn('[texturity.js webgl] context lost');
      resetAllState(false);
    });

    gl = element.getContext(ctxName, mergedParams);
    if (!gl) {
      throw new Error(`Could not initialize ${ctxName} context`);
    }
    format = mergedParams.alpha ? gl.RGBA : gl.RGB;
    shaderManager = new ShaderManager(gl);
    programs = shaderManager.createPrecompiledShaders();
    vertexBuffer = createBuffer();
    return gl;
  }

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

  function useProgram(program) {
    gl.useProgram(program);
    gl.uniform2fv(getUniformLoc(program, 'resolution'), [element.width, element.height]);
  }

  function resize(w, h) {
    if (element.width !== w) element.width = w;
    if (element.height !== h) element.height = h;
    gl.viewport(0, 0, w, h);
    useProgram(programs.simple);
  }

  function ensureDefaultUvBuffer() {
    if (!defaultUvBuffer) {
      defaultUvBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, defaultUvBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, DEFAULT_UVS, gl.STATIC_DRAW);
    } else {
      gl.bindBuffer(gl.ARRAY_BUFFER, defaultUvBuffer);
    }
    return defaultUvBuffer;
  }

  function ensurePingPongTargets(w, h) {
    if (!pingPongFbo) {
      pingPongFbo = gl.createFramebuffer();
    }
    if (!pingPongTexA || !pingPongTexB || pingPongW !== w || pingPongH !== h) {
      if (pingPongTexA) gl.deleteTexture(pingPongTexA);
      if (pingPongTexB) gl.deleteTexture(pingPongTexB);
      pingPongTexA = createPingPongTexture(w, h);
      pingPongTexB = createPingPongTexture(w, h);
      pingPongW = w;
      pingPongH = h;
    }
    return { fbo: pingPongFbo, texA: pingPongTexA, texB: pingPongTexB };
  }

  function isTexture(texture) {
    return Boolean(gl && typeof WebGLTexture !== 'undefined' && texture instanceof WebGLTexture);
  }

  function disposeTexture(texture) {
    if (!texture || emptyTextureSet.has(texture)) return;
    textures.delete(texture);
    if (gl && typeof WebGLTexture !== 'undefined' && texture instanceof WebGLTexture) {
      gl.deleteTexture(texture);
    }
  }

  function disposeTextures() {
    if (gl) {
      for (const tex of textures) gl.deleteTexture(tex);
    }
    textures.clear();
  }

  function createEmpty(type) {
    init(activeContextName);
    const key = type || '';
    const cached = emptyTextureCache.get(key);
    if (cached) return cached;

    const data = new Uint8Array(emptyColor(type));
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D, null);
    emptyTextureCache.set(key, tex);
    emptyTextureSet.add(tex);
    return tex;
  }

  function clearCache() {
    if (shaderManager && gl) {
      destroyCacheResources();
      programs = shaderManager.createPrecompiledShaders();
      vertexBuffer = createBuffer();
    }
  }

  return {
    get gl() { return gl; },
    get element() { return element; },
    get programs() { return programs; },
    get vertexBuffer() { return vertexBuffer; },
    get format() { return format; },
    get shaderManager() { return shaderManager; },
    get activeContextName() { return activeContextName; },
    trackTexture: (tex) => textures.add(tex),
    init,
    shutdown: () => resetAllState(true),
    clearCache,
    getApi: () => (activeContextName === 'webgl2' ? 'webgl2' : 'webgl'),
    getUniformLoc,
    useProgram,
    resize,
    ensureDefaultUvBuffer,
    ensurePingPongTargets,
    isTexture,
    disposeTexture,
    disposeTextures,
    hasActive: () => textures.size > 0,
    createEmpty
  };
}

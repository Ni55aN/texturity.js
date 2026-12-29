export default {
    vertex: `
        attribute vec2 position;
        uniform vec2 resolution;
        void main(void) {
            gl_Position = vec4(position, 0.0, 1.0);
        }`,
    fragment: `
        precision mediump float;
        uniform vec2 resolution;
        uniform vec3 params;
        uniform sampler2D tex;
        void main(void) {
            float txf = fract(params.x);
            float tyf = fract(params.y);
            float rep = params.z;
            float dw = resolution.x / (rep + 1.0);
            float dh = resolution.y / (rep + 1.0);
            float py = resolution.y - gl_FragCoord.y;
            float fx = (gl_FragCoord.x / dw) - txf;
            float fy = (py / dh) - tyf;
            float ux = fract(fx);
            float uy = 1.0 - fract(fy);
            gl_FragColor = texture2D(tex, clamp(vec2(ux, uy), 0.0, 1.0));
        }`
};

import colorModelsChunk from '../chunks/color-models.js';
import grayChunk from '../chunks/gray.js';
import { classifyBlendOperand } from '../../runtime/gpu-types.js';

export default function (b, expression, preExpressions = '') {
    const operand = classifyBlendOperand(b);
    return {
        vertex: `
        attribute vec2 position;
        varying mediump vec2 texcoord;
        void main(void) {
            texcoord = (position+1.0)/2.0;
            gl_Position = vec4(position, 0.0, 1.0);
        }
        `,
        fragment: `
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying mediump vec2 texcoord;
        uniform sampler2D texture1;
        ${operand === 'texture'
        ? 'uniform sampler2D texture2'
        : (operand === 'color'
            ? 'uniform mediump vec3 color'
            : 'uniform mediump float value')};
        
        ${colorModelsChunk()}
        ${grayChunk()}

        void main(void) {
            vec3 a = texture2D(texture1, texcoord).rgb;
            vec3 b = ${operand === 'texture'
        ? 'texture2D(texture2, texcoord).rgb'
        : (operand === 'color'
            ? 'color'
            : 'vec3(value)')};
            ${preExpressions}
            gl_FragColor = vec4(${expression}, 1.0);
        }`
    }
}
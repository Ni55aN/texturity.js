export default [
  {
    input: {
      index: 'src/index.js',
      webgpu: 'src/webgpu.js'
    },
    output: {
      dir: 'build',
      format: 'es',
      sourcemap: true
    },
    plugins: []
  },
  {
    input: 'src/browser-entry.js',
    output: {
      file: 'build/texturity.js',
      format: 'iife',
      name: 'Texturity',
      inlineDynamicImports: true,
      sourcemap: true
    },
    plugins: []
  }
];

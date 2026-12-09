import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  cacheDir: path.resolve(__dirname, "../cache/vite"),
  define: {
    global: 'globalThis',
    'process.env.NODE_ENV': JSON.stringify('production'),
    'process.env.NODE_DEBUG': 'undefined',
  },
  plugins: [react()],
  optimizeDeps: {
    exclude: ['ketcher-standalone/dist/binaryWasm'],
    include: [
      'lodash',
      'ketcher-core',
      '@babel/runtime/helpers/objectWithoutProperties',
      '@babel/runtime/helpers/slicedToArray',
      '@babel/runtime/helpers/asyncToGenerator',
      '@babel/runtime/helpers/classCallCheck',
      '@babel/runtime/helpers/createClass',
      '@babel/runtime/helpers/defineProperty',
      '@babel/runtime/regenerator',
    ],
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  preview: {
    port: 3000,
    proxy: {
      '/api': {
        target: process.env.VITE_API_PROXY_TARGET || 'http://localhost:8001',
        changeOrigin: true,
        rewrite: (url) => url.replace(/^\/api/, ''),
      },
    },
  },
  server: {
    fs: {
      allow: [__dirname, path.resolve(__dirname, '../environments/node_modules'), path.resolve(__dirname, '../cache/vite')],
    },
    port: 3000,
    proxy: {
      '/api': {
        target: process.env.VITE_API_PROXY_TARGET || 'http://localhost:8001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})

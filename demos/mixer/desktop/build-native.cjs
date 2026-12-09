// Build the monitor receiver addon. Linux receives a DMA-BUF fd; macOS receives an IOSurfaceRef
// (through the Mach right our iosurface_sink sends) and hands its pointer to Electron.
const { spawnSync } = require('node:child_process');
const path = require('node:path');

const include = require('node-api-headers').include_dir;
const repo = path.resolve(__dirname, '../../..');
const common = ['-std=c++17', '-O2', '-fPIC', '-I' + include,
  '-I' + path.join(repo, 'src'), '-I' + path.join(repo, 'deps/include')];
const args = process.platform === 'darwin'
  ? [...common, '-bundle', '-undefined', 'dynamic_lookup', 'receiver.cc', '-o', 'receiver.node',
     '-framework', 'IOSurface', '-framework', 'CoreFoundation']
  : [...common, '-shared', 'receiver.cc', '-o', 'receiver.node'];
const cc = spawnSync(process.env.CXX || 'c++', args, { cwd: __dirname, stdio: 'inherit' });
if (cc.error) console.error(cc.error.message);
process.exitCode = cc.status ?? 1;

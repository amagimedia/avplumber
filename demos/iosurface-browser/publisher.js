// Push a synthetic BGRA pattern into an iosurface_source. Runs under plain Node, so the addon can
// be checked without Electron. For a real page use main.js.
//
//   node publisher.js <socket> [seconds] [width] [height]
const addon = require('./build/Release/iosurface_browser.node');

const socket = process.argv[2];
const seconds = parseFloat(process.argv[3] || '3');
const width = parseInt(process.argv[4] || '640', 10);
const height = parseInt(process.argv[5] || '360', 10);
const fps = 30;
if (!socket) {
  console.error('usage: node publisher.js <socket> [seconds] [width] [height]');
  process.exit(2);
}

const publisher = addon.open(socket);
const frame = Buffer.alloc(width * height * 4);
let pushed = 0;
const start = process.hrtime.bigint();
const timer = setInterval(() => {
  const timestamp = Number(process.hrtime.bigint() - start);
  const shift = (pushed * 4) & 255;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 4;
      frame[offset] = (x + shift) & 255;
      frame[offset + 1] = y & 255;
      frame[offset + 2] = 64;
      frame[offset + 3] = 255;
    }
  }
  if (addon.push(publisher, frame, width, height, timestamp)) pushed++;
}, 1000 / fps);

setTimeout(() => {
  clearInterval(timer);
  const stats = addon.poll(publisher);
  addon.close(publisher);
  console.log(`PUSHED ${pushed} ${JSON.stringify(stats)}`);
  process.exit(0);
}, seconds * 1000);

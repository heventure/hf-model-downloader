'use strict';

const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');

const BUILD_DIR = path.resolve(__dirname, '..', 'build');

function crc32(buf) {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc ^= buf[i];
    for (let j = 0; j < 8; j++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePng(width, height, rgba) {
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (width * 4 + 1);
    raw[rowStart] = 0;
    rgba.copy(raw, rowStart + 1, y * width * 4, (y + 1) * width * 4);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const compressed = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function distToSegment(px, py, ax, ay, bx, by) {
  const vx = bx - ax;
  const vy = by - ay;
  const wx = px - ax;
  const wy = py - ay;
  const c1 = vx * wx + vy * wy;
  if (c1 <= 0) return Math.hypot(px - ax, py - ay);
  const c2 = vx * vx + vy * vy;
  if (c2 <= c1) return Math.hypot(px - bx, py - by);
  const b = c1 / c2;
  return Math.hypot(px - (ax + b * vx), py - (ay + b * vy));
}

function renderIconRgba(size) {
  const buf = Buffer.alloc(size * size * 4);
  const pad = size * 0.08;
  const rad = size * 0.22;
  const minC = pad + rad;
  const maxC = size - pad - rad;

  const segments = [
    // Arrow shaft
    [0.5, 0.24, 0.5, 0.62, 0.068],
    // Arrow wings
    [0.34, 0.48, 0.5, 0.64, 0.068],
    [0.66, 0.48, 0.5, 0.64, 0.068],
    // Tray base & sides
    [0.29, 0.64, 0.29, 0.75, 0.056],
    [0.29, 0.75, 0.71, 0.75, 0.056],
    [0.71, 0.75, 0.71, 0.64, 0.056],
  ];

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cx = Math.max(minC, Math.min(maxC, x + 0.5));
      const cy = Math.max(minC, Math.min(maxC, y + 0.5));
      const sd = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) - rad;
      const alpha = Math.max(0, Math.min(1, 0.5 - sd));
      const idx = (y * size + x) * 4;
      if (alpha <= 0) continue;

      const t = (x + y) / (2 * size);
      let r = 37 + t * 54;   // #2563eb -> #5b4df5
      let g = 99 - t * 18;
      let b = 235 + t * 14;

      const nx = (x + 0.5) / size;
      const ny = (y + 0.5) / size;
      let glyphAlpha = 0;
      for (const [ax, ay, bx, by, w] of segments) {
        const d = distToSegment(nx, ny, ax, ay, bx, by) - w / 2;
        const a = Math.max(0, Math.min(1, 0.5 - d * size));
        if (a > glyphAlpha) glyphAlpha = a;
      }

      r = r * (1 - glyphAlpha) + 255 * glyphAlpha;
      g = g * (1 - glyphAlpha) + 255 * glyphAlpha;
      b = b * (1 - glyphAlpha) + 255 * glyphAlpha;

      buf[idx] = Math.round(r);
      buf[idx + 1] = Math.round(g);
      buf[idx + 2] = Math.round(b);
      buf[idx + 3] = Math.round(alpha * 255);
    }
  }
  return buf;
}

function buildIco(pngEntries) {
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(pngEntries.length, 4);

  let offset = 6 + pngEntries.length * 16;
  const dirs = [];
  const bodies = [];
  for (const { size, png } of pngEntries) {
    const dir = Buffer.alloc(16);
    dir[0] = size >= 256 ? 0 : size;
    dir[1] = size >= 256 ? 0 : size;
    dir[2] = 0;
    dir[3] = 0;
    dir.writeUInt16LE(1, 4);
    dir.writeUInt16LE(32, 6);
    dir.writeUInt32LE(png.length, 8);
    dir.writeUInt32LE(offset, 12);
    dirs.push(dir);
    bodies.push(png);
    offset += png.length;
  }
  return Buffer.concat([header, ...dirs, ...bodies]);
}

function buildIcns(entries) {
  const chunks = [];
  let totalLen = 8;
  for (const [osType, png] of entries) {
    const hdr = Buffer.alloc(8);
    hdr.write(osType, 0, 4, 'ascii');
    hdr.writeUInt32BE(8 + png.length, 4);
    chunks.push(hdr, png);
    totalLen += 8 + png.length;
  }
  const top = Buffer.alloc(8);
  top.write('icns', 0, 4, 'ascii');
  top.writeUInt32BE(totalLen, 4);
  return Buffer.concat([top, ...chunks]);
}

function main() {
  fs.mkdirSync(BUILD_DIR, { recursive: true });
  const cache = new Map();
  const pngFor = (sz) => {
    if (!cache.has(sz)) cache.set(sz, encodePng(sz, sz, renderIconRgba(sz)));
    return cache.get(sz);
  };

  const png1024 = pngFor(1024);
  fs.writeFileSync(path.join(BUILD_DIR, 'icon.png'), png1024);

  const icoEntries = [16, 32, 48, 64, 128, 256].map((s) => ({
    size: s,
    png: pngFor(s),
  }));
  fs.writeFileSync(path.join(BUILD_DIR, 'icon.ico'), buildIco(icoEntries));

  const icnsEntries = [
    ['icp4', pngFor(16)],
    ['icp5', pngFor(32)],
    ['ic11', pngFor(32)],
    ['ic12', pngFor(64)],
    ['ic07', pngFor(128)],
    ['ic13', pngFor(256)],
    ['ic08', pngFor(256)],
    ['ic14', pngFor(512)],
    ['ic09', pngFor(512)],
    ['ic10', png1024],
  ];
  fs.writeFileSync(path.join(BUILD_DIR, 'icon.icns'), buildIcns(icnsEntries));
  fs.rmSync(path.join(BUILD_DIR, 'icon.iconset'), { recursive: true, force: true });
}

main();

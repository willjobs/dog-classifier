import { decode } from 'fast-png';

const MAX_PIXELS = 32_000_000;
const SCALE = 1 << 22; // Pillow's 8-bit resize coefficient precision.

export class ImageInputError extends Error {}

function exifOrientation(view, start, length, neutralize = false) {
  if (length < 8) return 1;
  const end = start + length;
  const order = view.getUint16(start);
  if (order !== 0x4949 && order !== 0x4d4d) return 1;
  const little = order === 0x4949;
  if (view.getUint16(start + 2, little) !== 42) return 1;
  const directory = start + view.getUint32(start + 4, little);
  if (directory + 2 > end) return 1;
  const count = view.getUint16(directory, little);
  for (let i = 0, entry = directory + 2; i < count && entry + 12 <= end; i++, entry += 12) {
    if (view.getUint16(entry, little) === 274 &&
        view.getUint16(entry + 2, little) === 3 && view.getUint32(entry + 4, little) === 1) {
      const orientation = view.getUint16(entry + 8, little);
      if (neutralize) view.setUint16(entry + 8, 1, little);
      return orientation;
    }
  }
  return 1;
}

function jpegMetadata(view) {
  let orientation = 1;
  for (let offset = 2; offset + 4 <= view.byteLength;) {
    if (view.getUint8(offset++) !== 0xff) break;
    while (offset < view.byteLength && view.getUint8(offset) === 0xff) offset++;
    if (offset >= view.byteLength) break;
    const marker = view.getUint8(offset++);
    if (marker === 0xda || marker === 0xd9 || offset + 2 > view.byteLength) break;
    const length = view.getUint16(offset);
    if (length < 2 || offset + length > view.byteLength) break;
    if (marker === 0xe1 && length >= 8 && view.getUint32(offset + 2) === 0x45786966 &&
        view.getUint16(offset + 6) === 0) {
      // Neutralize the tag before browser decode, then apply only the legacy rotations.
      orientation = exifOrientation(view, offset + 8, length - 8, true);
    }
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker) && length >= 7) {
      checkDimensions(view.getUint16(offset + 5), view.getUint16(offset + 3));
    }
    offset += length;
  }
  return orientation;
}

function pngOrientation(view) {
  for (let offset = 8; offset + 12 <= view.byteLength;) {
    const size = view.getUint32(offset);
    if (offset + 12 + size > view.byteLength) break;
    if (view.getUint32(offset + 4) === 0x65584966) {
      return exifOrientation(view, offset + 8, size);
    }
    offset += size + 12;
  }
  return 1;
}

function checkDimensions(width, height) {
  if (width < 1 || height < 1 || width * height > MAX_PIXELS || Math.max(width, height) > 16384) {
    throw new ImageInputError('Choose an image under 32 megapixels and 16,384 pixels per side.');
  }
}

function decodePng(buffer) {
  const view = new DataView(buffer);
  checkDimensions(view.getUint32(16), view.getUint32(20));
  const { width, height, data, depth, channels, palette } = decode(buffer);
  const rgb = new Uint8Array(width * height * 3);
  const mask = (1 << depth) - 1;
  const rowBytes = Math.ceil(width * depth / 8);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pixel = y * width + x;
      const input = pixel * channels;
      const packed = depth < 8
        ? (data[y * rowBytes + (x * depth >> 3)] >> (8 - depth - (x * depth & 7))) & mask
        : data[input];
      for (let channel = 0; channel < 3; channel++) {
        let value;
        if (palette) value = palette[packed][channel];
        else if (depth < 8) value = packed * 255 / mask;
        else if (channels < 3) value = Math.min(255, packed); // Pillow's 16-bit grayscale RGB conversion clips.
        else value = depth === 16 ? data[input + channel] >> 8 : data[input + channel];
        rgb[pixel * 3 + channel] = value;
      }
    }
  }
  return { pixels: rgb, width, height, stride: 3, orientation: pngOrientation(view) };
}

export async function decodeImage(blob) {
  if (blob.size > 24 * 1024 * 1024) throw new ImageInputError('Choose a JPEG or PNG under 24 MiB.');
  const buffer = await blob.arrayBuffer();
  const view = new DataView(buffer);
  if (buffer.byteLength >= 24 && view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a) {
    return decodePng(buffer);
  }
  if (buffer.byteLength < 4 || view.getUint16(0) !== 0xffd8) {
    throw new ImageInputError('Choose a valid JPEG or PNG image.');
  }
  const orientation = jpegMetadata(view);
  const bitmap = await createImageBitmap(new Blob([buffer], { type: 'image/jpeg' }), {
    imageOrientation: 'none',
    colorSpaceConversion: 'none',
  });
  try {
    const { width, height } = bitmap;
    checkDimensions(width, height);
    const canvas = typeof OffscreenCanvas === 'function'
      ? new OffscreenCanvas(width, height)
      : Object.assign(document.createElement('canvas'), { width, height });
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0);
    const pixels = context.getImageData(0, 0, width, height).data;
    return { pixels, width, height, stride: 4, orientation };
  } finally {
    bitmap.close();
  }
}

function coefficients(input, output, crop) {
  const ratio = input / output;
  const radius = Math.max(1, ratio);
  const inverseRadius = 1 / radius;
  const offset = Math.floor((output - crop) / 2);
  return Array.from({ length: crop }, (_, index) => {
    const center = (index + offset + 0.5) * ratio;
    const start = Math.max(0, Math.floor(center - radius + 0.5));
    const end = Math.min(input, Math.floor(center + radius + 0.5));
    const weights = Array.from({ length: end - start }, (_, i) =>
      Math.max(0, 1 - Math.abs((i + start - center + 0.5) * inverseRadius)));
    const sum = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map(weight => Math.trunc(0.5 + weight / sum * SCALE)) };
  });
}

export function preprocess(image, spec) {
  const { pixels, width, height, stride, orientation } = image;
  const quarterTurn = orientation === 6 || orientation === 8;
  const w = quarterTurn ? height : width;
  const h = quarterTurn ? width : height;
  const [cw, ch] = spec.crop;
  const xFilters = coefficients(w, spec.resize[0], cw);
  const yFilters = coefficients(h, spec.resize[1], ch);
  const rows = new Uint8Array(cw * h * 3);
  // Source index of the upper-left pixel and increments after the legacy EXIF rotation.
  let origin = 0;
  let dx = stride;
  let dy = width * stride;
  if (orientation === 3) [origin, dx, dy] = [(width * height - 1) * stride, -dx, -dy];
  if (orientation === 6) [origin, dx, dy] = [(height - 1) * dy, -dy, dx];
  if (orientation === 8) [origin, dx, dy] = [(width - 1) * dx, dy, -dx];

  for (let y = 0; y < h; y++) {
    const row = origin + y * dy;
    for (const [x, { start, weights }] of xFilters.entries()) {
      for (let channel = 0; channel < 3; channel++) {
        let sum = SCALE / 2;
        let i = row + start * dx + channel;
        for (const weight of weights) {
          sum += weight * pixels[i];
          i += dx;
        }
        rows[(y * cw + x) * 3 + channel] = Math.min(255, Math.floor(sum / SCALE));
      }
    }
  }

  const area = cw * ch;
  const tensor = new Float32Array(3 * area);
  for (const [y, { start, weights }] of yFilters.entries()) {
    for (let x = 0; x < cw; x++) {
      for (let channel = 0; channel < 3; channel++) {
        let sum = SCALE / 2;
        let i = (start * cw + x) * 3 + channel;
        for (const weight of weights) {
          sum += weight * rows[i];
          i += cw * 3;
        }
        const value = Math.min(255, Math.floor(sum / SCALE));
        tensor[channel * area + y * cw + x] = Math.fround(
          Math.fround(Math.fround(value / spec.divisor) - spec.mean[channel]) / spec.std[channel]
        );
      }
    }
  }
  return tensor;
}

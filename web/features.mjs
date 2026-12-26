// SenseVoiceSmall's 16 kHz Kaldi frontend. Use zero dither for repeatable inference.
const RATE = 16000;
const WINDOW = 400;
const HOP = 160;
const NFFT = 512;
const BINS = 80;
const STACK = 7;
const STRIDE = 6;
const WIDTH = STACK * BINS;

const hamming = Float32Array.from({ length: WINDOW }, (_, i) =>
  0.54 - 0.46 * Math.cos(2 * Math.PI * i / (WINDOW - 1))
);

// Permute the real input once per frame, then perform an in-place radix-2 FFT.
const reversed = new Uint16Array(NFFT);
const cos = new Float64Array(NFFT / 2);
const sin = new Float64Array(NFFT / 2);
for (let i = 0; i < NFFT; i++) {
  reversed[i] = (reversed[i >> 1] >> 1) | ((i & 1) * (NFFT / 2));
}
for (let i = 0; i < cos.length; i++) {
  const phase = -2 * Math.PI * i / NFFT;
  cos[i] = Math.cos(phase);
  sin[i] = Math.sin(phase);
}

function powerSpectrum(re, im) {
  for (let half = 1; half < NFFT; half *= 2) {
    const step = NFFT / (2 * half);
    for (let base = 0; base < NFFT; base += 2 * half) {
      for (let j = 0; j < half; j++) {
        const a = base + j;
        const b = a + half;
        const k = j * step;
        const r = re[b] * cos[k] - im[b] * sin[k];
        const s = re[b] * sin[k] + im[b] * cos[k];
        re[b] = re[a] - r;
        im[b] = im[a] - s;
        re[a] += r;
        im[a] += s;
      }
    }
  }
  for (let i = 0; i < NFFT / 2; i++) {
    re[i] = re[i] * re[i] + im[i] * im[i];
  }
}

// Triangles are linear in mel space, with endpoints at 20 Hz and Nyquist.
function melFilters() {
  const mel = hz => 1127 * Math.log1p(hz / 700);
  const low = mel(20);
  const spacing = (mel(RATE / 2) - low) / (BINS + 1);
  const filters = Array.from({ length: BINS }, () => ({ start: 0, weights: [] }));
  for (let i = 0; i < NFFT / 2; i++) {
    const position = (mel(i * RATE / NFFT) - low) / spacing;
    const right = Math.floor(position);
    for (let j = right - 1; j <= right; j++) {
      const band = filters[j];
      if (!band) continue;
      if (band.weights.length === 0) band.start = i;
      band.weights.push(1 - Math.abs(position - (j + 1)));
    }
  }
  return filters;
}

const filters = melFilters();

function logMel(pcm, count) {
  const re = new Float64Array(NFFT);
  const im = new Float64Array(NFFT);
  const out = new Float32Array(count * BINS);
  for (let frame = 0; frame < count; frame++) {
    const offset = frame * HOP;
    let sum = 0;
    for (let i = 0; i < WINDOW; i++) sum += pcm[offset + i];
    const dc = sum / WINDOW;
    re.fill(0);
    im.fill(0);
    let prev = pcm[offset] - dc;
    for (let i = 0; i < WINDOW; i++) {
      const value = pcm[offset + i] - dc;
      re[reversed[i]] = (value - 0.97 * prev) * 32768 * hamming[i];
      prev = value;
    }
    powerSpectrum(re, im);
    for (let i = 0; i < BINS; i++) {
      const { start, weights } = filters[i];
      let energy = 0;
      for (let j = 0; j < weights.length; j++) energy += re[start + j] * weights[j];
      out[frame * BINS + i] = Math.log(Math.max(energy, 2 ** -23));
    }
  }
  return out;
}

/**
 * Convert mono Float32 PCM at 16 kHz in [-1, 1] to row-major [frames, 560].
 * Pass the AddShift and Rescale vectors from am.mvn as mean and scale.
 * Audio shorter than one complete 25 ms frame produces zero rows.
 */
export function features(pcm, cmvn) {
  const { mean, scale } = cmvn;
  for (const vector of [mean, scale]) {
    if (vector?.length !== WIDTH || !vector.every(Number.isFinite)) {
      throw new Error("CMVN requires two vectors of 560 finite numbers.");
    }
  }
  if (pcm.length < WINDOW) return new Float32Array(0);
  const count = 1 + Math.floor((pcm.length - WINDOW) / HOP);
  const mel = logMel(pcm, count);
  const out = new Float32Array(Math.ceil(count / STRIDE) * WIDTH);
  let dest = 0;
  for (let center = 0; center < count; center += STRIDE) {
    // Stack the center and three neighbors on each side, repeating edge frames.
    for (let j = 0; j < STACK; j++) {
      const frame = Math.max(0, Math.min(count - 1, center + j - 3));
      for (let bin = 0; bin < BINS; bin++) {
        const col = j * BINS + bin;
        out[dest++] = (mel[frame * BINS + bin] + mean[col]) * scale[col];
      }
    }
  }
  return out;
}

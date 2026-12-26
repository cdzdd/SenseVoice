// Keep each inference below the 30-second training limit and cut in quieter gaps.
export const RATE = 16000;
export const MAX_SECONDS = 300;

function power(pcm, lo, hi) {
  let sum = 0;
  for (let i = lo; i < hi; i++) sum += pcm[i] * pcm[i];
  return sum / (hi - lo);
}

export function audible(pcm) {
  for (let i = 0; i < pcm.length; i += 1600) {
    if (power(pcm, i, Math.min(pcm.length, i + 1600)) > 1e-8) return true;
  }
  return false;
}

export function* chunks(pcm) {
  let start = 0;
  while (pcm.length - start > 25 * RATE) {
    let end = start + 21 * RATE;
    let lowest = Infinity;
    // Pick the quietest 240 ms near the end, keeping at least 3 s for the tail.
    for (let t = start + 22 * RATE; t >= start + 16 * RATE; t -= 640) {
      const level = power(pcm, t - 1920, t + 1920);
      if (level < lowest) {
        lowest = level;
        end = t;
      }
    }
    yield [start, end];
    start = end;
  }
  if (start < pcm.length) yield [start, pcm.length];
}

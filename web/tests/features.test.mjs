import assert from "node:assert/strict";
import test from "node:test";
import { features } from "../features.mjs";

const identity = { mean: Array(560).fill(0), scale: Array(560).fill(1) };

function near(actual, expected, tolerance = 0.0003) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
}

test("only full 25 ms frames count, with a 10 ms hop and stride six", () => {
  for (const [samples, rows] of [[0, 0], [399, 0], [400, 1], [1359, 1], [1360, 2], [16000, 17]]) {
    const out = features(new Float32Array(samples), identity);
    assert.ok(out instanceof Float32Array);
    assert.equal(out.length, rows * 560);
    for (const x of out) near(x, Math.log(2 ** -23), 0.000001);
  }
});

// Reference values from FunASR WavFrontend (kaldi-native-fbank 1.24, dither=0).
test("impulse matches low, middle and high mel bins after pre-emphasis", () => {
  const pcm = new Float32Array(400);
  pcm[193] = 0.5;
  const out = features(pcm, identity);
  const bins = [0, 1, 3, 9, 23, 45, 72, 79];
  const expected = [11.723461, 12.666778, 13.288462, 14.980461, 17.501738, 20.14462, 22.51826, 22.872118];
  for (let i = 0; i < 7; i++) {
    bins.forEach((bin, j) => near(out[80 * i + bin], expected[j]));
  }
});

test("LFR repeats edge frames and applies each column's shift before scaling", () => {
  const pcm = Float32Array.from({ length: 1360 }, (_, i) => ((i * 541 + 17) % 1021 - 500) / 4096);
  const original = pcm.slice();
  const mean = identity.mean.map((_, i) => -i / 100);
  const scale = identity.scale.map((_, i) => 0.1 + i / 1000);
  const out = features(pcm, { mean, scale });
  assert.deepEqual(pcm, original);
  const firstBins = [10.585076, 10.337439, 11.311089, 10.313391, 10.057281, 10.654713, 10.948410];
  [0, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 6, 6].forEach((frame, i) => {
    const col = (i % 7) * 80;
    near(out[i * 80], (firstBins[frame] + mean[col]) * scale[col]);
  });
  near(out[79], (25.213696 + mean[79]) * scale[79]);
});

test("reject incomplete or corrupt normalization data", () => {
  const pcm = new Float32Array(400);
  assert.throws(() => features(pcm, { ...identity, mean: Array(80).fill(0) }), /CMVN/);
  const scale = identity.scale.slice();
  scale[21] = NaN;
  assert.throws(() => features(pcm, { ...identity, scale }), /CMVN/);
});

import test from "node:test";
import assert from "node:assert/strict";

import {
  DEFAULT_FS,
  bandpassButterworth,
  estimateBpmFFT,
  estimateBpmPeaks,
  linearDetrend,
  processSignalPipeline,
  resampleUniform,
} from "../js/signal-processing.js";

import {
  buildPyramid,
  detectFeaturesInRoi,
  trackPointsLK,
} from "../js/tracker-classical.js";

/**
 * Buat sinyal napas sintetis dengan FPS tidak rata + drift linear + jitter frekuensi tinggi.
 */
function makeSyntheticBreathingSamples(bpm, durationSec = 30, withNoiseAndDrift = true) {
  const freqHz = bpm / 60;
  const samples = [];
  let t = 0;
  let step = 0;
  while (t <= durationSec) {
    // FPS jitter antara 18 - 32 FPS
    const dt = 0.032 + 0.015 * Math.sin(step * 1.7);
    const breath = 0.04 * Math.sin(2 * Math.PI * freqHz * t);
    const drift = withNoiseAndDrift ? 0.012 * t : 0;
    const jitter = withNoiseAndDrift ? 0.012 * Math.sin(2 * Math.PI * 3.8 * t) + 0.008 * Math.cos(2 * Math.PI * 6.2 * t) : 0;
    samples.push({ t, y: breath + drift + jitter });
    t += dt;
    step++;
  }
  return samples;
}

test("resampleUniform menghasilkan grid waktu seragam pada 15 Hz", () => {
  const samples = makeSyntheticBreathingSamples(15, 20, false);
  const res = resampleUniform(samples, DEFAULT_FS, 20);
  assert.ok(res.values.length > 250);
  for (let i = 1; i < res.times.length; i++) {
    const dt = res.times[i] - res.times[i - 1];
    assert.ok(Math.abs(dt - 1 / DEFAULT_FS) < 1e-6);
  }
});

test("processSignalPipeline optimal memulihkan 15 BPM di tengah drift & jitter", () => {
  const samples = makeSyntheticBreathingSamples(15, 30, true);
  const res = processSignalPipeline(samples, {
    preset: "optimal",
    estimator: "peaks",
  });

  assert.equal(res.ready, true);
  assert.ok(res.peakBpm !== null, "peakBpm tidak boleh null");
  assert.ok(res.fftBpm !== null, "fftBpm tidak boleh null");
  assert.ok(Math.abs(res.peakBpm - 15.0) <= 0.8, `peakBpm=${res.peakBpm} meleset dari 15 BPM`);
  assert.ok(Math.abs(res.fftBpm - 15.0) <= 1.0, `fftBpm=${res.fftBpm} meleset dari 15 BPM`);
  assert.ok(res.confidence > 0.6, `confidence=${res.confidence} terlalu rendah`);
  // Pastikan sinyal mentah sebelum preprocessing memang terganggu noise frekuensi tinggi
  assert.ok(res.rawBpm > 25, `rawBpm=${res.rawBpm} seharusnya tinggi karena jitter`);
});

test("processSignalPipeline akurat untuk napas lambat (10 BPM) dan cepat (24 BPM)", () => {
  const slow = processSignalPipeline(makeSyntheticBreathingSamples(10, 30, true), {
    preset: "optimal",
    estimator: "peaks",
  });
  const fast = processSignalPipeline(makeSyntheticBreathingSamples(24, 30, true), {
    preset: "optimal",
    estimator: "peaks",
  });

  assert.ok(Math.abs(slow.peakBpm - 10.0) <= 0.8, `slow peakBpm=${slow.peakBpm}`);
  assert.ok(Math.abs(fast.peakBpm - 24.0) <= 1.0, `fast peakBpm=${fast.peakBpm}`);
});

test("linearDetrend menghilangkan tren linear penuh", () => {
  const arr = Float64Array.from({ length: 100 }, (_, i) => 2.5 * i + 10);
  const det = linearDetrend(arr);
  for (let i = 0; i < det.length; i++) {
    assert.ok(Math.abs(det[i]) < 1e-9);
  }
});

test("bandpassButterworth meredam drift 0.03 Hz dan noise 3.5 Hz", () => {
  const fs = 15;
  const n = 450;
  const sig = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / fs;
    sig[i] = 1.0 * Math.sin(2 * Math.PI * 0.25 * t) + 2.0 * Math.sin(2 * Math.PI * 3.5 * t);
  }
  const filtered = bandpassButterworth(sig, fs, 0.12, 0.65);
  const fftRes = estimateBpmFFT(filtered, fs);
  assert.ok(Math.abs(fftRes.bpm - 15.0) <= 1.0, `filtered fftBpm=${fftRes.bpm}`);
});

test("trackPointsLK mendeteksi pergeseran vertikal patch bertekstur sebesar -2.0 piksel", () => {
  const w = 120;
  const h = 100;

  // Buat gambar bertekstur kontinu (kombinasi gelombang 2D agar dapat diinterpolasi halus)
  const makePattern = (shiftY) => {
    const img = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const yy = y - shiftY;
        img[y * w + x] =
          128 +
          50 * Math.sin(x * 0.28) * Math.cos(yy * 0.28) +
          35 * Math.cos((x + yy) * 0.41);
      }
    }
    return img;
  };

  const prevImg = makePattern(0);
  const currImg = makePattern(-2.0); // gambar bergerak ke ATAS sebesar 2 piksel (dy = -2.0)

  const prevPyr = buildPyramid(prevImg, w, h, 3);
  const currPyr = buildPyramid(currImg, w, h, 3);

  const roi = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 };
  const pts = detectFeaturesInRoi(prevImg, w, h, roi, "L", 12, 6);
  assert.ok(pts.length >= 6, `Titik fitur terdeteksi: ${pts.length}`);

  const tracked = trackPointsLK(prevPyr, currPyr, pts, 6, 6);
  assert.ok(tracked.length >= 4, `Titik berhasil dilacak: ${tracked.length}`);

  const dys = tracked.map((p) => p.dy).sort((a, b) => a - b);
  const medDy = dys[Math.floor(dys.length / 2)];
  assert.ok(Math.abs(medDy - -2.0) < 0.25, `Median dy=${medDy}, ekspektasi -2.0`);
});

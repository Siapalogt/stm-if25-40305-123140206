/**
 * signal-processing.js
 * Pengolahan sinyal pernapasan: resampling seragam, detrending,
 * zero-phase Butterworth band-pass (0.12 - 0.65 Hz), smoothing,
 * serta estimasi laju napas (Peak Detection & FFT Spectrum).
 */

export const DEFAULT_FS = 15.0; // Hz seragam setelah resampling
export const DEFAULT_WINDOW_SEC = 30.0;
export const MIN_READY_SEC = 12.0; // Minimal detik data sebelum BPM pertama tampil
export const RESP_LOW_HZ = 0.12;   // 7.2 BPM
export const RESP_HIGH_HZ = 0.65;  // 39.0 BPM

/**
 * Resample pasangan (t, y) ber-FPS fluktuatif menjadi grid waktu seragam.
 * @param {Array<{t: number, y: number}>} samples
 * @param {number} fs
 * @param {number} windowSec
 * @returns {{ times: Float64Array, values: Float64Array, duration: number }}
 */
export function resampleUniform(samples, fs = DEFAULT_FS, windowSec = DEFAULT_WINDOW_SEC) {
  if (!samples || samples.length < 2) {
    return { times: new Float64Array(0), values: new Float64Array(0), duration: 0 };
  }

  const tEnd = samples[samples.length - 1].t;
  const tStartLimit = tEnd - windowSec;

  // Ambil sampel di dalam jendela waktu terakhir
  let startIdx = 0;
  while (startIdx < samples.length - 1 && samples[startIdx + 1].t < tStartLimit) {
    startIdx++;
  }
  const win = samples.slice(startIdx);
  const t0 = Math.max(win[0].t, tStartLimit);
  const duration = tEnd - t0;

  if (duration <= 0.5 || win.length < 2) {
    return { times: new Float64Array(0), values: new Float64Array(0), duration: 0 };
  }

  const n = Math.floor(duration * fs) + 1;
  const times = new Float64Array(n);
  const values = new Float64Array(n);

  let j = 0;
  for (let i = 0; i < n; i++) {
    const ti = t0 + i / fs;
    times[i] = ti;
    while (j < win.length - 2 && win[j + 1].t < ti) {
      j++;
    }
    const s0 = win[j];
    const s1 = win[j + 1];
    const dt = s1.t - s0.t;
    if (dt <= 1e-9) {
      values[i] = s0.y;
    } else {
      const alpha = Math.min(1, Math.max(0, (ti - s0.t) / dt));
      values[i] = s0.y + alpha * (s1.y - s0.y);
    }
  }

  return { times, values, duration };
}

/**
 * Hilangkan drift linear (Ordinary Least Squares) dari sinyal.
 * @param {Float64Array | number[]} arr
 * @returns {Float64Array}
 */
export function linearDetrend(arr) {
  const n = arr.length;
  const out = new Float64Array(n);
  if (n < 2) {
    for (let i = 0; i < n; i++) out[i] = arr[i];
    return out;
  }

  const meanX = (n - 1) / 2;
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += arr[i];
  meanY /= n;

  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - meanX;
    num += dx * (arr[i] - meanY);
    den += dx * dx;
  }
  const slope = den > 1e-12 ? num / den : 0;
  const intercept = meanY - slope * meanX;

  for (let i = 0; i < n; i++) {
    out[i] = arr[i] - (slope * i + intercept);
  }
  return out;
}

/**
 * Desain koefisien Biquad Low-Pass Filter (Audio EQ Cookbook / bilinear transform).
 */
function designLowPassBiquad(fc, fs, q = Math.SQRT1_2) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);

  const b0 = (1 - cosW0) / 2;
  const b1 = 1 - cosW0;
  const b2 = (1 - cosW0) / 2;
  const a0 = 1 + alpha;
  const a1 = -2 * cosW0;
  const a2 = 1 - alpha;

  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}

/**
 * Desain koefisien Biquad High-Pass Filter.
 */
function designHighPassBiquad(fc, fs, q = Math.SQRT1_2) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);

  const b0 = (1 + cosW0) / 2;
  const b1 = -(1 + cosW0);
  const b2 = (1 + cosW0) / 2;
  const a0 = 1 + alpha;
  const a1 = -2 * cosW0;
  const a2 = 1 - alpha;

  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}

function filterBiquadForward(arr, c, initScale) {
  const n = arr.length;
  const out = new Float64Array(n);
  // Inisialisasi steady-state supaya tidak ada lonjakan di awal
  const x0 = arr[0];
  let z1 = initScale.z1 * x0;
  let z2 = initScale.z2 * x0;

  for (let i = 0; i < n; i++) {
    const x = arr[i];
    const y = c.b0 * x + z1;
    z1 = c.b1 * x - c.a1 * y + z2;
    z2 = c.b2 * x - c.a2 * y;
    out[i] = y;
  }
  return out;
}

/**
 * Zero-phase forward-backward filtering (mirip scipy.signal.filtfilt) dengan reflect padding.
 */
function filtfiltBiquad(arr, c) {
  const n = arr.length;
  if (n < 12) return new Float64Array(arr);

  const padLen = Math.min(18, n - 1);
  const padded = new Float64Array(n + 2 * padLen);

  // Odd-symmetric reflection padding agar gradien kontinu
  for (let i = 0; i < padLen; i++) {
    padded[i] = 2 * arr[0] - arr[padLen - i];
  }
  for (let i = 0; i < n; i++) {
    padded[padLen + i] = arr[i];
  }
  for (let i = 0; i < padLen; i++) {
    padded[padLen + n + i] = 2 * arr[n - 1] - arr[n - 2 - i];
  }

  // Steady-state initial conditions for Direct Form II Transposed
  const sumB = c.b0 + c.b1 + c.b2;
  const sumA = 1 + c.a1 + c.a2;
  const dcGain = Math.abs(sumA) > 1e-12 ? sumB / sumA : 0;
  const initScale = {
    z1: c.b1 - c.a1 * dcGain + (c.b2 - c.a2 * dcGain),
    z2: c.b2 - c.a2 * dcGain,
  };

  const fwd = filterBiquadForward(padded, c, initScale);
  const revIn = new Float64Array(fwd.length);
  for (let i = 0; i < fwd.length; i++) {
    revIn[i] = fwd[fwd.length - 1 - i];
  }
  const bwd = filterBiquadForward(revIn, c, initScale);

  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = bwd[fwd.length - 1 - (padLen + i)];
  }
  return out;
}

/**
 * Band-pass Butterworth zero-phase (orde 4 efektif: cascade HP + LP dengan filtfilt).
 */
export function bandpassButterworth(arr, fs = DEFAULT_FS, lowHz = RESP_LOW_HZ, highHz = RESP_HIGH_HZ) {
  if (arr.length < 16) return new Float64Array(arr);
  const hp = designHighPassBiquad(lowHz, fs);
  const lp = designLowPassBiquad(highHz, fs);
  const afterHp = filtfiltBiquad(arr, hp);
  return filtfiltBiquad(afterHp, lp);
}

/**
 * Moving average terpusat.
 */
export function movingAverage(arr, winSize = 7) {
  const n = arr.length;
  const out = new Float64Array(n);
  if (n === 0 || winSize <= 1) {
    out.set(arr);
    return out;
  }
  const half = Math.floor(winSize / 2);
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - half);
    const end = Math.min(n - 1, i + half);
    let sum = 0;
    for (let k = start; k <= end; k++) sum += arr[k];
    out[i] = sum / (end - start + 1);
  }
  return out;
}

/**
 * Savitzky-Golay 7-titik (polinomial orde 2/3) — menghaluskan tanpa meratakan puncak.
 */
export function savitzkyGolay7(arr) {
  const n = arr.length;
  const out = new Float64Array(n);
  if (n < 7) {
    out.set(arr);
    return out;
  }
  const weights = [-2, 3, 6, 7, 6, 3, -2];
  for (let i = 0; i < 3; i++) out[i] = arr[i];
  for (let i = 3; i < n - 3; i++) {
    let acc = 0;
    for (let k = -3; k <= 3; k++) {
      acc += arr[i + k] * weights[k + 3];
    }
    out[i] = acc / 21;
  }
  for (let i = n - 3; i < n; i++) out[i] = arr[i];
  return out;
}

export function stdDev(arr) {
  const n = arr.length;
  if (n < 2) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += arr[i];
  mean /= n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / n);
}

/**
 * Estimasi laju napas dengan Peak Detection (jarak min & prominence adaptif).
 */
export function estimateBpmPeaks(
  arr,
  fs = DEFAULT_FS,
  minDistanceSec = 1.5,
  clampRange = true
) {
  const n = arr.length;
  if (n < Math.floor(fs * 6)) {
    return { bpm: null, peaks: [] };
  }

  const sd = stdDev(arr);
  if (sd < 1e-6) {
    return { bpm: null, peaks: [] };
  }

  const minProminence = 0.35 * sd;
  const minDistSamples = Math.max(2, Math.round(minDistanceSec * fs));

  // 1. Cari semua local maxima
  const candidates = [];
  for (let i = 1; i < n - 1; i++) {
    if (arr[i] > arr[i - 1] && arr[i] >= arr[i + 1]) {
      // Hitung prominence sederhana terhadap lembah di kiri dan kanan dalam radius 1 siklus (~5 dtk)
      const searchRad = Math.min(n - 1, Math.round(5 * fs));
      let minLeft = arr[i];
      for (let l = i - 1; l >= Math.max(0, i - searchRad); l--) {
        if (arr[l] < minLeft) minLeft = arr[l];
        if (arr[l] > arr[i]) break;
      }
      let minRight = arr[i];
      for (let r = i + 1; r <= Math.min(n - 1, i + searchRad); r++) {
        if (arr[r] < minRight) minRight = arr[r];
        if (arr[r] > arr[i]) break;
      }
      const prominence = arr[i] - Math.max(minLeft, minRight);
      if (prominence >= minProminence) {
        candidates.push({ idx: i, val: arr[i], prominence });
      }
    }
  }

  // 2. Non-max suppression berdasarkan jarak minimum (prioritas puncak lebih tinggi)
  candidates.sort((a, b) => b.val - a.val);
  const selected = [];
  for (const c of candidates) {
    if (selected.every((s) => Math.abs(s.idx - c.idx) >= minDistSamples)) {
      selected.push(c);
    }
  }
  selected.sort((a, b) => a.idx - b.idx);

  const peaks = selected.map((s) => s.idx);
  if (peaks.length < 2) {
    return { bpm: null, peaks };
  }

  const intervals = [];
  for (let i = 1; i < peaks.length; i++) {
    intervals.push((peaks[i] - peaks[i - 1]) / fs);
  }
  // Gunakan median agar tidak terpengaruh satu jeda napas yang terlewat
  const sortedInt = [...intervals].sort((a, b) => a - b);
  const mid = Math.floor(sortedInt.length / 2);
  const medianInterval =
    sortedInt.length % 2 === 0 ? (sortedInt[mid - 1] + sortedInt[mid]) / 2 : sortedInt[mid];

  const bpm = medianInterval > 0 ? 60 / medianInterval : null;
  if (bpm === null || (clampRange && (bpm < 6 || bpm > 45))) {
    return { bpm: null, peaks };
  }
  return { bpm: Number(bpm.toFixed(1)), peaks };
}

/**
 * Radix-2 Cooley-Tukey FFT (in-place) untuk panjang pangkat 2.
 */
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
        const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

/**
 * Estimasi laju napas dengan FFT + Hann window + skor keyakinan spektral (pola Modul 13).
 */
export function estimateBpmFFT(
  arr,
  fs = DEFAULT_FS,
  minHz = RESP_LOW_HZ,
  maxHz = RESP_HIGH_HZ
) {
  const n = arr.length;
  if (n < Math.floor(fs * 8)) {
    return { bpm: null, confidence: 0, bins: [] };
  }

  // Zero-mean sebelum windowing
  let mean = 0;
  for (let i = 0; i < n; i++) mean += arr[i];
  mean /= n;

  const fftSize = 1024;
  const re = new Float64Array(fftSize);
  const im = new Float64Array(fftSize);
  const copyLen = Math.min(n, fftSize);
  const offset = n - copyLen;

  for (let i = 0; i < copyLen; i++) {
    const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (copyLen - 1)));
    re[i] = (arr[offset + i] - mean) * hann;
  }

  fftRadix2(re, im);

  const half = fftSize / 2;
  const df = fs / fftSize;
  let bestIdx = -1;
  let bestPower = -1;
  let totalBandPower = 0;
  const bins = [];

  for (let k = 1; k <= half; k++) {
    const freq = k * df;
    if (freq >= minHz && freq <= maxHz) {
      const power = re[k] * re[k] + im[k] * im[k];
      totalBandPower += power;
      bins.push({ freq, bpm: freq * 60, power });
      if (power > bestPower) {
        bestPower = power;
        bestIdx = k;
      }
    }
  }

  if (bestIdx < 0 || totalBandPower <= 1e-12) {
    return { bpm: null, confidence: 0, bins };
  }

  const peakFreq = bestIdx * df;
  // Hitung energi di sekitar puncak (±0.05 Hz) sebagai skor keyakinan
  let peakBandPower = 0;
  for (const b of bins) {
    if (Math.abs(b.freq - peakFreq) <= 0.05) {
      peakBandPower += b.power;
    }
  }
  const confidence = Math.min(1, peakBandPower / (totalBandPower + 1e-12));

  return {
    bpm: Number((peakFreq * 60).toFixed(1)),
    confidence: Number(confidence.toFixed(2)),
    bins,
  };
}

/**
 * Deteksi lonjakan gerakan mendadak (artifact / badan bergeser besar) pada sinyal mentah.
 */
export function detectMotionArtifact(uniformRaw, fs = DEFAULT_FS) {
  const n = uniformRaw.length;
  if (n < Math.floor(fs * 3)) return false;

  // Hitung turunan frame-to-frame (kecepatan vertikal)
  const diffs = [];
  for (let i = 1; i < n; i++) {
    diffs.push(Math.abs(uniformRaw[i] - uniformRaw[i - 1]));
  }
  const sorted = [...diffs].sort((a, b) => a - b);
  const medianDiff = sorted[Math.floor(sorted.length / 2)] || 1e-4;

  // Cek 2 detik terakhir apakah ada lonjakan > 8x kecepatan median dan signifikan secara absolut
  const recentCount = Math.min(diffs.length, Math.round(2 * fs));
  let spikeCount = 0;
  for (let i = diffs.length - recentCount; i < diffs.length; i++) {
    if (diffs[i] > Math.max(0.06, medianDiff * 8)) {
      spikeCount++;
    }
  }
  return spikeCount >= 3;
}

/**
 * Jalankan pipeline penuh pada buffer sampel { t, y }.
 * Mengembalikan sinyal mentah (ter-detrend untuk visual), sinyal bersih sesuai preset,
 * BPM mentah (sebelum preprocessing), BPM Peak, dan BPM FFT.
 */
export function processSignalPipeline(samples, options = {}) {
  const {
    fs = DEFAULT_FS,
    windowSec = DEFAULT_WINDOW_SEC,
    minReadySec = MIN_READY_SEC,
    preset = "optimal", // "raw" | "detrend_ma" | "optimal"
    estimator = "peaks", // "peaks" | "fft"
  } = options;

  const { times, values, duration } = resampleUniform(samples, fs, windowSec);
  if (values.length < 4) {
    return {
      ready: false,
      duration: 0,
      times,
      rawDisplay: values,
      clean: values,
      bpm: null,
      rawBpm: null,
      peakBpm: null,
      fftBpm: null,
      confidence: 0,
      peaks: [],
      fftBins: [],
      motionAlert: false,
    };
  }

  const motionAlert = detectMotionArtifact(values, fs);

  // Untuk tampilan before-preprocessing: hanya kurangi rata-rata awal agar skala terbaca
  const rawDisplay = new Float64Array(values.length);
  const baseVal = values[0];
  for (let i = 0; i < values.length; i++) {
    rawDisplay[i] = values[i] - baseVal;
  }

  // Hitung sinyal berdasarkan preset preprocessing
  let clean;
  if (preset === "raw") {
    clean = linearDetrend(values); // minimal center-zero agar peak detector bisa jalan
  } else if (preset === "detrend_ma") {
    const det = linearDetrend(values);
    clean = movingAverage(det, Math.max(3, Math.round(0.6 * fs)));
  } else {
    // Optimal: Detrend -> Butterworth Band-Pass (0.12 - 0.65 Hz) -> Savitzky-Golay 7-pt
    const det = linearDetrend(values);
    const bp = bandpassButterworth(det, fs, RESP_LOW_HZ, RESP_HIGH_HZ);
    clean = savitzkyGolay7(bp);
  }

  const ready = duration >= minReadySec;
  if (!ready) {
    return {
      ready: false,
      duration,
      times,
      rawDisplay,
      clean,
      bpm: null,
      rawBpm: null,
      peakBpm: null,
      fftBpm: null,
      confidence: 0,
      peaks: [],
      fftBins: [],
      motionAlert,
    };
  }

  // Hitung juga BPM sebelum preprocessing (untuk bukti perbandingan di UI/PNG)
  const rawDetrended = linearDetrend(values);
  const rawPeakRes = estimateBpmPeaks(rawDetrended, fs, 0.25, false); // tanpa batas napas -> tunjukkan efek noise!

  const peakRes = estimateBpmPeaks(clean, fs, 1.5);
  const fftRes = estimateBpmFFT(clean, fs, RESP_LOW_HZ, RESP_HIGH_HZ);

  const primaryBpm = estimator === "fft" ? fftRes.bpm : peakRes.bpm ?? fftRes.bpm;

  return {
    ready: true,
    duration,
    times,
    rawDisplay,
    clean,
    bpm: primaryBpm,
    rawBpm: rawPeakRes.bpm,
    peakBpm: peakRes.bpm,
    fftBpm: fftRes.bpm,
    confidence: fftRes.confidence,
    peaks: peakRes.peaks,
    fftBins: fftRes.bins,
    motionAlert,
  };
}

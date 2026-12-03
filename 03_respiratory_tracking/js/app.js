/**
 * app.js
 * Orkestrator aplikasi Respiratory Tracking live:
 * - Mengelola izin webcam & mirror canvas
 * - Toggle Metode A (Klasik Optical Flow LK) vs Metode B (MediaPipe Pose 11 & 12)
 * - Visualisasi overlay titik/ROI bahu + grafik sinyal 30 detik + spektrum FFT
 * - Export grafik Before/After PNG & CSV untuk laporan README
 */

import { PoseShoulderTracker } from "./tracker-pose.js";
import { ClassicalShoulderTracker } from "./tracker-classical.js";
import {
  DEFAULT_FS,
  DEFAULT_WINDOW_SEC,
  MIN_READY_SEC,
  RESP_HIGH_HZ,
  RESP_LOW_HZ,
  processSignalPipeline,
} from "./signal-processing.js";

const video = document.getElementById("webcamVideo");
const videoCanvas = document.getElementById("videoCanvas");
const vCtx = videoCanvas.getContext("2d");
const signalCanvas = document.getElementById("signalChart");
const sCtx = signalCanvas.getContext("2d");
const fftCanvas = document.getElementById("fftChart");
const fCtx = fftCanvas.getContext("2d");

const camOverlayHint = document.getElementById("camOverlayHint");
const fpsBadge = document.getElementById("fpsBadge");
const statusBar = document.getElementById("statusBar");
const statusIcon = document.getElementById("statusIcon");
const statusText = document.getElementById("statusText");
const bufferProgress = document.getElementById("bufferProgress");

const btnStartCam = document.getElementById("btnStartCam");
const btnStopCam = document.getElementById("btnStopCam");
const btnAutoRoi = document.getElementById("btnAutoRoi");
const btnResetBuffer = document.getElementById("btnResetBuffer");
const btnExportPng = document.getElementById("btnExportPng");
const btnExportCsv = document.getElementById("btnExportCsv");

const methodButtons = document.querySelectorAll("#methodToggle .seg-btn");
const methodDesc = document.getElementById("methodDesc");
const presetSelect = document.getElementById("presetSelect");
const estimatorSelect = document.getElementById("estimatorSelect");

const bpmValueEl = document.getElementById("bpmValue");
const bpmCategoryEl = document.getElementById("bpmCategory");
const rawBpmValueEl = document.getElementById("rawBpmValue");
const peakBpmValueEl = document.getElementById("peakBpmValue");
const fftBpmValueEl = document.getElementById("fftBpmValue");
const confValueEl = document.getElementById("confValue");

const poseTracker = new PoseShoulderTracker();
const classicalTracker = new ClassicalShoulderTracker();

// Offscreen canvas untuk cermin frame sebelum masuk ke tracker
const mirrorCanvas = document.createElement("canvas");
mirrorCanvas.width = 640;
mirrorCanvas.height = 480;
const mCtx = mirrorCanvas.getContext("2d");

let stream = null;
let rafId = null;
let running = false;
let activeMethod = "pose"; // "pose" | "classical"
let samples = []; // { t: detik, y: float }
let startTimeMs = 0;
let lastFrameMs = 0;
let fpsEma = 0;
let lastSignalDrawMs = 0;
let lastMetricUpdateMs = 0;
let lastPipelineResult = null;

function setStatus(type, icon, text) {
  statusBar.className = `status-bar status-${type}`;
  statusIcon.textContent = icon;
  statusText.textContent = text;
}

function resetSignalBuffer() {
  samples = [];
  startTimeMs = performance.now();
  lastPipelineResult = null;
  poseTracker.reset();
  classicalTracker.reset();
  bpmValueEl.textContent = "--";
  bpmCategoryEl.textContent = "Mengumpulkan data...";
  rawBpmValueEl.textContent = "--";
  peakBpmValueEl.textContent = "--";
  fftBpmValueEl.textContent = "--";
  confValueEl.textContent = "--";
  bufferProgress.textContent = `0.0 / ${DEFAULT_WINDOW_SEC} dtk`;
  btnExportPng.disabled = true;
  btnExportCsv.disabled = true;
  drawEmptyCharts();
}

function drawEmptyCharts() {
  sCtx.fillStyle = "#020617";
  sCtx.fillRect(0, 0, signalCanvas.width, signalCanvas.height);
  sCtx.fillStyle = "#64748b";
  sCtx.font = "13px Inter, sans-serif";
  sCtx.textAlign = "center";
  sCtx.fillText("Menunggu sinyal gerak bahu...", signalCanvas.width / 2, signalCanvas.height / 2);

  fCtx.fillStyle = "#020617";
  fCtx.fillRect(0, 0, fftCanvas.width, fftCanvas.height);
}

function classifyBpm(bpm) {
  if (bpm === null) return "Mengumpulkan data...";
  if (bpm < 12) return "Napas Lambat (< 12 napas/menit)";
  if (bpm <= 20) return "Napas Normal (12 – 20 napas/menit)";
  return "Napas Cepat (> 20 napas/menit)";
}

function drawPoseOverlay(ctx, w, h, res) {
  if (!res.landmarks) return;
  const lm = res.landmarks;
  const pairs = [
    [11, 12],
    [11, 13],
    [13, 15],
    [12, 14],
    [14, 16],
    [11, 23],
    [12, 24],
    [23, 24],
  ];

  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
  for (const [a, b] of pairs) {
    if ((lm[a]?.visibility ?? 0) >= 0.4 && (lm[b]?.visibility ?? 0) >= 0.4) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * w, lm[a].y * h);
      ctx.lineTo(lm[b].x * w, lm[b].y * h);
      ctx.stroke();
    }
  }

  // Sorot bahu kiri (11) & kanan (12)
  const shoulderColor = res.status === "ok" ? "#10b981" : "#f59e0b";
  for (const [idx, label] of [
    [11, "11"],
    [12, "12"],
  ]) {
    const p = lm[idx];
    if (!p) continue;
    const px = p.x * w;
    const py = p.y * h;
    ctx.fillStyle = shoulderColor;
    ctx.beginPath();
    ctx.arc(px, py, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 12px Inter, sans-serif";
    ctx.fillText(`Bahu ${label} (${(p.visibility ?? 1).toFixed(2)})`, px + 10, py - 8);
  }

  // Titik tengah bahu
  if (res.left && res.right && res.status === "ok") {
    const mx = ((res.left.x + res.right.x) / 2) * w;
    const my = ((res.left.y + res.right.y) / 2) * h;
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(mx, my, 5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawClassicalOverlay(ctx, w, h, res) {
  if (res.faceBox) {
    const f = res.faceBox;
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.75)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(f.x * w, f.y * h, f.w * w, f.h * h);
    ctx.fillStyle = "rgba(148, 163, 184, 0.9)";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText("Jangkar Wajah", f.x * w + 4, Math.max(12, f.y * h - 5));
    ctx.restore();
  }

  const rois = [
    { roi: res.leftRoi, label: "ROI Bahu Kiri" },
    { roi: res.rightRoi, label: "ROI Bahu Kanan" },
  ];
  for (const item of rois) {
    if (!item.roi) continue;
    const r = item.roi;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.strokeRect(r.x * w, r.y * h, r.w * w, r.h * h);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 11px Inter, sans-serif";
    ctx.fillText(item.label, r.x * w + 3, Math.max(12, r.y * h - 4));
  }

  if (res.points) {
    ctx.fillStyle = "#10b981";
    for (const p of res.points) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function renderSignalChart(ctx, width, height, result, options = {}) {
  const { showHeaderText = false, mode = "combined" } = options;
  ctx.fillStyle = "#020617";
  ctx.fillRect(0, 0, width, height);

  if (!result || result.clean.length < 4) {
    drawEmptyCharts();
    return;
  }

  const padL = 42;
  const padR = 14;
  const padT = showHeaderText ? 26 : 14;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  // Grid horizontal
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(width - padR, gy);
    ctx.stroke();
  }

  // Sumbu waktu (0 .. duration)
  const times = result.times;
  const t0 = times[0];
  const dur = Math.max(1, times[times.length - 1] - t0);

  // Fungsi bantu skala Y z-normalized agar mentah & bersih bisa digambar atau dipisah
  const drawSeries = (arr, color, lineWidth, labelPeakIndices = null) => {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] < minV) minV = arr[i];
      if (arr[i] > maxV) maxV = arr[i];
    }
    const span = Math.max(maxV - minV, 1e-6);

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + ((times[i] - t0) / dur) * plotW;
      const y = padT + plotH - ((arr[i] - minV) / span) * (plotH * 0.85) - plotH * 0.075;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    if (labelPeakIndices && labelPeakIndices.length > 0) {
      for (const idx of labelPeakIndices) {
        const x = padL + ((times[idx] - t0) / dur) * plotW;
        const y = padT + plotH - ((arr[idx] - minV) / span) * (plotH * 0.85) - plotH * 0.075;
        ctx.fillStyle = "#ef4444";
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
  };

  if (mode === "raw_only") {
    drawSeries(result.rawDisplay, "#94a3b8", 1.8, null);
  } else if (mode === "clean_only") {
    drawSeries(result.clean, "#10b981", 2.4, result.peaks);
  } else {
    // Combined: raw tipis di belakang, clean terang di depan
    drawSeries(result.rawDisplay, "rgba(148, 163, 184, 0.42)", 1.3, null);
    drawSeries(result.clean, "#10b981", 2.3, result.peaks);
  }

  // Label sumbu X
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("0 dtk", padL, height - 6);
  ctx.textAlign = "right";
  ctx.fillText(`${dur.toFixed(1)} dtk`, width - padR, height - 6);
  ctx.textAlign = "left";
  ctx.fillText("↑ Tarik napas", 4, padT + 10);
}

function renderFftChart(result) {
  const w = fftCanvas.width;
  const h = fftCanvas.height;
  fCtx.fillStyle = "#020617";
  fCtx.fillRect(0, 0, w, h);

  if (!result || !result.fftBins || result.fftBins.length === 0) return;

  const padL = 42;
  const padR = 14;
  const padT = 10;
  const padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  let maxP = 1e-12;
  for (const b of result.fftBins) {
    if (b.power > maxP) maxP = b.power;
  }

  fCtx.fillStyle = "rgba(56, 189, 248, 0.22)";
  fCtx.strokeStyle = "#38bdf8";
  fCtx.lineWidth = 1.8;
  fCtx.beginPath();

  const bins = result.fftBins;
  for (let i = 0; i < bins.length; i++) {
    const x = padL + ((bins[i].freq - RESP_LOW_HZ) / (RESP_HIGH_HZ - RESP_LOW_HZ)) * plotW;
    const y = padT + plotH - (bins[i].power / maxP) * plotH;
    if (i === 0) fCtx.moveTo(x, padT + plotH);
    fCtx.lineTo(x, y);
  }
  fCtx.lineTo(padL + plotW, padT + plotH);
  fCtx.closePath();
  fCtx.fill();
  fCtx.stroke();

  // Garis BPM dominan
  if (result.fftBpm) {
    const peakHz = result.fftBpm / 60;
    const px = padL + ((peakHz - RESP_LOW_HZ) / (RESP_HIGH_HZ - RESP_LOW_HZ)) * plotW;
    fCtx.strokeStyle = "#10b981";
    fCtx.lineWidth = 1.5;
    fCtx.beginPath();
    fCtx.moveTo(px, padT);
    fCtx.lineTo(px, padT + plotH);
    fCtx.stroke();
  }

  fCtx.fillStyle = "#64748b";
  fCtx.font = "10px Inter, sans-serif";
  fCtx.textAlign = "left";
  fCtx.fillText("7 BPM", padL, h - 4);
  fCtx.textAlign = "center";
  fCtx.fillText("20 BPM", padL + plotW * 0.4, h - 4);
  fCtx.textAlign = "right";
  fCtx.fillText("39 BPM", w - padR, h - 4);
}

function updateMetricsUI(result) {
  if (!result) return;
  const durStr = `${Math.min(result.duration, DEFAULT_WINDOW_SEC).toFixed(1)} / ${DEFAULT_WINDOW_SEC} dtk`;
  bufferProgress.textContent = durStr;

  if (!result.ready) {
    bpmValueEl.textContent = "--";
    bpmCategoryEl.textContent = `Mengumpulkan data (${result.duration.toFixed(1)} / ${MIN_READY_SEC} dtk)...`;
    rawBpmValueEl.textContent = "--";
    peakBpmValueEl.textContent = "--";
    fftBpmValueEl.textContent = "--";
    confValueEl.textContent = "--";
    return;
  }

  btnExportPng.disabled = false;
  btnExportCsv.disabled = false;

  bpmValueEl.textContent = result.bpm !== null ? result.bpm.toFixed(1) : "--";
  bpmCategoryEl.textContent = classifyBpm(result.bpm);
  rawBpmValueEl.textContent = result.rawBpm !== null ? `${result.rawBpm.toFixed(1)} BPM` : "--";
  peakBpmValueEl.textContent = result.peakBpm !== null ? `${result.peakBpm.toFixed(1)} BPM` : "--";
  fftBpmValueEl.textContent = result.fftBpm !== null ? `${result.fftBpm.toFixed(1)} BPM` : "--";
  confValueEl.textContent = `${Math.round(result.confidence * 100)}%`;
}

function mainLoop(nowMs) {
  if (!running) return;

  if (video.readyState >= 2) {
    // Hitung FPS
    if (lastFrameMs > 0) {
      const dt = Math.max(1, nowMs - lastFrameMs);
      const instFps = 1000 / dt;
      fpsEma = fpsEma === 0 ? instFps : 0.9 * fpsEma + 0.1 * instFps;
      fpsBadge.textContent = `${Math.round(fpsEma)} FPS`;
    }
    lastFrameMs = nowMs;

    // Gambar video ter-mirror ke mirrorCanvas
    const vw = mirrorCanvas.width;
    const vh = mirrorCanvas.height;
    mCtx.save();
    mCtx.translate(vw, 0);
    mCtx.scale(-1, 1);
    mCtx.drawImage(video, 0, 0, vw, vh);
    mCtx.restore();

    // Salin ke tampilan utama videoCanvas
    vCtx.drawImage(mirrorCanvas, 0, 0, videoCanvas.width, videoCanvas.height);

    const tSec = (nowMs - startTimeMs) / 1000;
    const usePreprocess = presetSelect.value !== "raw";
    let trackRes;

    if (activeMethod === "pose") {
      trackRes = poseTracker.processFrame(mirrorCanvas, nowMs);
      drawPoseOverlay(vCtx, videoCanvas.width, videoCanvas.height, trackRes);
    } else {
      trackRes = classicalTracker.processFrame(mirrorCanvas, nowMs, usePreprocess);
      drawClassicalOverlay(vCtx, videoCanvas.width, videoCanvas.height, trackRes);
    }

    if (trackRes.status === "ok" && trackRes.yNorm !== null) {
      samples.push({ t: tSec, y: trackRes.yNorm });
      // Simpan maksimal 35 detik terakhir agar memori tetap ringan
      const cutoff = tSec - (DEFAULT_WINDOW_SEC + 5);
      while (samples.length > 0 && samples[0].t < cutoff) {
        samples.shift();
      }
    }

    // Update pengolahan sinyal & grafik real-time (~10 Hz)
    if (nowMs - lastSignalDrawMs >= 100 && samples.length >= 2) {
      lastSignalDrawMs = nowMs;
      const result = processSignalPipeline(samples, {
        fs: DEFAULT_FS,
        windowSec: DEFAULT_WINDOW_SEC,
        minReadySec: MIN_READY_SEC,
        preset: presetSelect.value,
        estimator: estimatorSelect.value,
      });
      lastPipelineResult = result;
      renderSignalChart(sCtx, signalCanvas.width, signalCanvas.height, result, { mode: "combined" });
      renderFftChart(result);

      if (nowMs - lastMetricUpdateMs >= 450) {
        lastMetricUpdateMs = nowMs;
        updateMetricsUI(result);
      }

      // Update status bar
      if (trackRes.status === "no_pose") {
        setStatus("warn", "⚠️", "Tubuh tidak terdeteksi. Pastikan posisi menghadap kamera dan kedua bahu terlihat.");
      } else if (trackRes.status === "low_visibility") {
        setStatus("warn", "⚠️", "Bahu kurang terlihat (visibility < 0,5). Mundur sedikit agar kedua bahu masuk frame.");
      } else if (result.motionAlert) {
        setStatus("warn", "⚠️", "Terlalu banyak gerakan badan! Harap duduk tenang agar pembacaan akurat.");
      } else if (!result.ready) {
        setStatus(
          "collecting",
          "⏳",
          `Mengumpulkan data awal... (${result.duration.toFixed(1)} / ${MIN_READY_SEC} detik)`
        );
      } else {
        const label = activeMethod === "pose" ? "MediaPipe Pose (11 & 12)" : `Klasik LK (${trackRes.pointCount ?? 0} titik)`;
        setStatus("ok", "✅", `Pelacakan aktif [${label}] · Laju napas diperbarui berkala.`);
      }
    }
  }

  rafId = requestAnimationFrame(mainLoop);
}

async function startCamera() {
  try {
    setStatus("collecting", "⏳", "Meminta izin kamera & memuat model...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    mirrorCanvas.width = vw;
    mirrorCanvas.height = vh;
    videoCanvas.width = vw;
    videoCanvas.height = vh;

    // Muat tracker aktif (dan siapkan tracker cadangan di latar belakang)
    if (activeMethod === "pose") {
      await poseTracker.init((msg) => setStatus("collecting", "⏳", msg));
      classicalTracker.init();
    } else {
      await classicalTracker.init((msg) => setStatus("collecting", "⏳", msg));
      poseTracker.init();
    }

    camOverlayHint.classList.add("hidden");
    running = true;
    btnStartCam.disabled = true;
    btnStopCam.disabled = false;
    btnAutoRoi.disabled = activeMethod !== "classical";
    btnResetBuffer.disabled = false;

    resetSignalBuffer();
    rafId = requestAnimationFrame(mainLoop);
  } catch (err) {
    console.error(err);
    setStatus("warn", "❌", `Gagal mengakses kamera: ${err.message}. Pastikan izin kamera diberikan.`);
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  camOverlayHint.classList.remove("hidden");
  btnStartCam.disabled = false;
  btnStopCam.disabled = true;
  btnAutoRoi.disabled = true;
  btnResetBuffer.disabled = true;
  fpsBadge.textContent = "0 FPS";
  setStatus("idle", "ℹ️", "Kamera dihentikan.");
}

// Event Listeners
btnStartCam.addEventListener("click", startCamera);
btnStopCam.addEventListener("click", stopCamera);
btnResetBuffer.addEventListener("click", resetSignalBuffer);
btnAutoRoi.addEventListener("click", () => {
  classicalTracker.requestAutoRoi();
  resetSignalBuffer();
});

// Toggle Metode A vs B
methodButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const newMethod = btn.dataset.method;
    if (newMethod === activeMethod) return;
    activeMethod = newMethod;
    methodButtons.forEach((b) => b.classList.toggle("active", b.dataset.method === activeMethod));

    if (activeMethod === "pose") {
      methodDesc.textContent =
        "Menggunakan MediaPipe Pose Landmarker (titik 11 & 12) dengan filter visibility ≥ 0,5 dan normalisasi lebar bahu.";
      btnAutoRoi.disabled = true;
      if (running) await poseTracker.init((msg) => setStatus("collecting", "⏳", msg));
    } else {
      methodDesc.textContent =
        "Menggunakan Classical CV: Grayscale + CLAHE + Blur + Auto-ROI Wajah + Lucas-Kanade Optical Flow (klik bahu di video untuk atur manual).";
      btnAutoRoi.disabled = !running;
      if (running) await classicalTracker.init((msg) => setStatus("collecting", "⏳", msg));
    }
    resetSignalBuffer();
  });
});

// Penyesuaian manual ROI pada mode Klasik dengan klik di videoCanvas
videoCanvas.addEventListener("click", (e) => {
  if (!running || activeMethod !== "classical") return;
  const rect = videoCanvas.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;
  classicalTracker.setManualRoiPoint(nx, ny);
  resetSignalBuffer();
});

// Export grafik Before vs After (PNG) untuk laporan README
btnExportPng.addEventListener("click", () => {
  if (!lastPipelineResult || !lastPipelineResult.ready) return;
  const res = lastPipelineResult;
  const outCanvas = document.createElement("canvas");
  outCanvas.width = 960;
  outCanvas.height = 560;
  const ctx = outCanvas.getContext("2d");

  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, outCanvas.width, outCanvas.height);

  ctx.fillStyle = "#f1f5f9";
  ctx.font = "bold 18px Inter, sans-serif";
  ctx.fillText(
    `Bukti Preprocessing Sinyal Napas — Metode: ${activeMethod === "pose" ? "Pose (MediaPipe 11 & 12)" : "Klasik (Optical Flow LK)"}`,
    24,
    32
  );

  // Panel Atas: Sebelum Preprocessing
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "bold 14px Inter, sans-serif";
  const rawTxt = res.rawBpm !== null ? `${res.rawBpm.toFixed(1)} BPM` : "--";
  ctx.fillText(`1. Sebelum Preprocessing (Sinyal Mentah + Drift) | Estimasi Mentah: ${rawTxt}`, 24, 64);

  const topChart = document.createElement("canvas");
  topChart.width = 912;
  topChart.height = 195;
  renderSignalChart(topChart.getContext("2d"), 912, 195, res, { mode: "raw_only" });
  ctx.drawImage(topChart, 24, 74);

  // Panel Bawah: Sesudah Preprocessing
  ctx.fillStyle = "#6ee7b7";
  ctx.font = "bold 14px Inter, sans-serif";
  const pTxt = res.peakBpm !== null ? `${res.peakBpm.toFixed(1)} BPM` : "--";
  const fTxt = res.fftBpm !== null ? `${res.fftBpm.toFixed(1)} BPM` : "--";
  ctx.fillText(
    `2. Sesudah Preprocessing (Resample 15Hz + Detrend + Bandpass 0.12-0.65 Hz + SavGol) | Peak: ${pTxt} | FFT: ${fTxt}`,
    24,
    302
  );

  const botChart = document.createElement("canvas");
  botChart.width = 912;
  botChart.height = 215;
  renderSignalChart(botChart.getContext("2d"), 912, 215, res, { mode: "clean_only" });
  ctx.drawImage(botChart, 24, 312);

  ctx.fillStyle = "#64748b";
  ctx.font = "12px Inter, sans-serif";
  ctx.fillText(
    `Durasi jendela: ${res.duration.toFixed(1)} dtk | Keyakinan spektral FFT: ${Math.round(res.confidence * 100)}%`,
    24,
    546
  );

  const link = document.createElement("a");
  link.download = `respiratory_before_after_${activeMethod}.png`;
  link.href = outCanvas.toDataURL("image/png");
  link.click();
});

// Export CSV untuk dokumentasi & eksperimen
btnExportCsv.addEventListener("click", () => {
  if (!lastPipelineResult) return;
  const r = lastPipelineResult;
  const rows = ["time_s,raw_normalized,preprocessed_signal"];
  for (let i = 0; i < r.times.length; i++) {
    rows.push(`${r.times[i].toFixed(3)},${r.rawDisplay[i].toFixed(6)},${r.clean[i].toFixed(6)}`);
  }
  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.download = `respiratory_signal_${activeMethod}.csv`;
  link.href = url;
  link.click();
  URL.revokeObjectURL(url);
});

drawEmptyCharts();

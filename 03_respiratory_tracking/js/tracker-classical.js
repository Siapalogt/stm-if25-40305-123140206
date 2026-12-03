/**
 * tracker-classical.js
 * Metode A: Metode Klasik (Tanpa Model Pose)
 * - Preprocessing frame: Grayscale + CLAHE lokal (kontras ROI) + Gaussian Blur 3x3
 * - Auto-ROI 2 bahu dari kotak wajah (MediaPipe FaceDetector) atau penyesuaian manual klik
 * - Deteksi titik sudut Shi-Tomasi (dengan fallback kisi 4x4 jika baju polos)
 * - Pelacakan Pyramidal Lucas-Kanade Optical Flow (3 level piramida) + filter outlier median
 */

const TASKS_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const FACE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";

export const PROC_W = 320;
export const PROC_H = 240;

/**
 * Konversi RGBA ImageData ke grayscale Float32 [0..255].
 */
export function rgbaToGray(rgba, w, h) {
  const gray = new Float32Array(w * h);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return gray;
}

/**
 * CLAHE-style local histogram equalization (clip-limited) di dalam kotak ROI
 * supaya tepi kerah/bahu tetap jelas di pencahayaan redup atau baju gelap.
 */
export function applyLocalClahe(gray, w, h, rois, clipLimit = 2.5) {
  const out = new Float32Array(gray);
  for (const roi of rois) {
    const x0 = Math.max(0, Math.floor(roi.x * w) - 8);
    const y0 = Math.max(0, Math.floor(roi.y * h) - 8);
    const x1 = Math.min(w, Math.ceil((roi.x + roi.w) * w) + 8);
    const y1 = Math.min(h, Math.ceil((roi.y + roi.h) * h) + 8);
    const area = (x1 - x0) * (y1 - y0);
    if (area < 16) continue;

    const hist = new Float32Array(256);
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const bin = Math.max(0, Math.min(255, Math.round(gray[row + x])));
        hist[bin]++;
      }
    }

    // Clip histogram & redistribusi kelebihan
    const limit = (clipLimit * area) / 256;
    let excess = 0;
    for (let b = 0; b < 256; b++) {
      if (hist[b] > limit) {
        excess += hist[b] - limit;
        hist[b] = limit;
      }
    }
    const bonus = excess / 256;
    const cdf = new Float32Array(256);
    let cum = 0;
    for (let b = 0; b < 256; b++) {
      cum += hist[b] + bonus;
      cdf[b] = (cum / area) * 255;
    }

    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const bin = Math.max(0, Math.min(255, Math.round(gray[row + x])));
        out[row + x] = cdf[bin];
      }
    }
  }
  return out;
}

/**
 * Gaussian Blur 3x3 ringan untuk mengurangi bintik noise kamera.
 */
export function gaussianBlur3x3(gray, w, h) {
  const out = new Float32Array(gray.length);
  for (let y = 0; y < h; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < h - 1 ? y + 1 : h - 1;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < w - 1 ? x + 1 : w - 1;
      const val =
        gray[ym * w + xm] +
        2 * gray[ym * w + x] +
        gray[ym * w + xp] +
        2 * gray[y * w + xm] +
        4 * gray[y * w + x] +
        2 * gray[y * w + xp] +
        gray[yp * w + xm] +
        2 * gray[yp * w + x] +
        gray[yp * w + xp];
      out[y * w + x] = val * 0.0625;
    }
  }
  return out;
}

function downsample2x(gray, w, h) {
  const nw = Math.floor(w / 2);
  const nh = Math.floor(h / 2);
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = y * 2;
    for (let x = 0; x < nw; x++) {
      const sx = x * 2;
      out[y * nw + x] =
        0.25 *
        (gray[sy * w + sx] +
          gray[sy * w + sx + 1] +
          gray[(sy + 1) * w + sx] +
          gray[(sy + 1) * w + sx + 1]);
    }
  }
  return { data: out, w: nw, h: nh };
}

export function buildPyramid(gray, w, h, levels = 3) {
  const pyr = [{ data: gray, w, h }];
  for (let l = 1; l < levels; l++) {
    const prev = pyr[l - 1];
    pyr.push(downsample2x(prev.data, prev.w, prev.h));
  }
  return pyr;
}

function sampleBilinear(data, w, h, x, y) {
  if (x < 0 || y < 0 || x >= w - 1 || y >= h - 1) return null;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const i00 = data[y0 * w + x0];
  const i10 = data[y0 * w + x0 + 1];
  const i01 = data[(y0 + 1) * w + x0];
  const i11 = data[(y0 + 1) * w + x0 + 1];
  return (1 - fy) * ((1 - fx) * i00 + fx * i10) + fy * ((1 - fx) * i01 + fx * i11);
}

/**
 * Deteksi titik fitur Shi-Tomasi di dalam satu ROI (koordinat piksel PROC_W x PROC_H),
 * dengan fallback kisi 4x4 jika pakaian polos (mirip 10_hidung_badut.py).
 */
export function detectFeaturesInRoi(gray, w, h, roi, sideTag, maxCorners = 16, minDist = 6) {
  const x0 = Math.max(4, Math.floor(roi.x * w));
  const y0 = Math.max(4, Math.floor(roi.y * h));
  const x1 = Math.min(w - 5, Math.ceil((roi.x + roi.w) * w));
  const y1 = Math.min(h - 5, Math.ceil((roi.y + roi.h) * h));

  const candidates = [];
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      let ixx = 0;
      let iyy = 0;
      let ixy = 0;
      // Structure tensor pada patch 3x3
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const idx = (y + dy) * w + (x + dx);
          const gx = 0.5 * (gray[idx + 1] - gray[idx - 1]);
          const gy = 0.5 * (gray[idx + w] - gray[idx - w]);
          ixx += gx * gx;
          iyy += gy * gy;
          ixy += gx * gy;
        }
      }
      const trace = ixx + iyy;
      const disc = Math.sqrt((ixx - iyy) * (ixx - iyy) + 4 * ixy * ixy);
      const minEig = 0.5 * (trace - disc);
      if (minEig > 25.0) {
        candidates.push({ x, y, score: minEig, side: sideTag });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const selected = [];
  for (const c of candidates) {
    if (selected.every((s) => (s.x - c.x) ** 2 + (s.y - c.y) ** 2 >= minDist ** 2)) {
      selected.push({ x: c.x, y: c.y, side: sideTag });
      if (selected.length >= maxCorners) break;
    }
  }

  // Fallback kisi 4x4 jika fitur sudut kurang (permukaan baju terlalu polos)
  if (selected.length < 6 && x1 > x0 + 4 && y1 > y0 + 4) {
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const px = x0 + ((gx + 0.5) / 4) * (x1 - x0);
        const py = y0 + ((gy + 0.5) / 4) * (y1 - y0);
        selected.push({ x: px, y: py, side: sideTag });
      }
    }
  }

  return selected;
}

/**
 * Pyramidal Lucas-Kanade Optical Flow untuk sekumpulan titik 2D.
 * Mengembalikan titik yang berhasil dilacak beserta (dx, dy) dalam piksel level 0.
 */
export function trackPointsLK(prevPyr, currPyr, points, winRadius = 6, iterations = 5) {
  const levels = prevPyr.length;
  const tracked = [];

  for (const pt of points) {
    let gx = 0;
    let gy = 0;
    let valid = true;

    for (let l = levels - 1; l >= 0; l--) {
      const scale = 1 / (1 << l);
      const px = pt.x * scale;
      const py = pt.y * scale;
      const { data: I, w, h } = prevPyr[l];
      const { data: J } = currPyr[l];

      const r = Math.max(3, Math.round(winRadius * (l === 0 ? 1 : 0.75)));
      if (px - r - 1 < 0 || py - r - 1 < 0 || px + r + 1 >= w - 1 || py + r + 1 >= h - 1) {
        valid = false;
        break;
      }

      // Hitung gradien spasial & matriks G pada gambar lama I
      let gxx = 0;
      let gyy = 0;
      let gxy = 0;
      const patchPrev = [];
      const patchGx = [];
      const patchGy = [];

      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const sx = px + dx;
          const sy = py + dy;
          const val = sampleBilinear(I, w, h, sx, sy);
          const ix =
            0.5 * (sampleBilinear(I, w, h, sx + 1, sy) - sampleBilinear(I, w, h, sx - 1, sy));
          const iy =
            0.5 * (sampleBilinear(I, w, h, sx, sy + 1) - sampleBilinear(I, w, h, sx, sy - 1));
          patchPrev.push(val);
          patchGx.push(ix);
          patchGy.push(iy);
          gxx += ix * ix;
          gyy += iy * iy;
          gxy += ix * iy;
        }
      }

      const det = gxx * gyy - gxy * gxy;
      if (det < 1e-3) {
        valid = false;
        break;
      }

      let vx = 0;
      let vy = 0;
      let mae = 0;

      for (let it = 0; it < iterations; it++) {
        let bx = 0;
        let by = 0;
        let absErr = 0;
        let count = 0;
        let k = 0;

        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            const tx = px + dx + gx + vx;
            const ty = py + dy + gy + vy;
            const jVal = sampleBilinear(J, w, h, tx, ty);
            if (jVal === null) {
              k++;
              continue;
            }
            const itDiff = jVal - patchPrev[k];
            const ix = patchGx[k];
            const iy = patchGy[k];
            bx += itDiff * ix;
            by += itDiff * iy;
            absErr += Math.abs(itDiff);
            count++;
            k++;
          }
        }

        if (count < patchPrev.length * 0.6) {
          valid = false;
          break;
        }

        mae = absErr / count;
        // Persamaan normal LK: G * dv = -b
        const dvx = -(gyy * bx - gxy * by) / det;
        const dvy = -(-gxy * bx + gxx * by) / det;
        vx += dvx;
        vy += dvy;

        if (dvx * dvx + dvy * dvy < 1e-4) break;
      }

      if (!valid || mae > 32 || Math.hypot(vx, vy) > r * 1.6) {
        valid = false;
        break;
      }

      if (l > 0) {
        gx = 2 * (gx + vx);
        gy = 2 * (gy + vy);
      } else {
        gx += vx;
        gy += vy;
      }
    }

    if (valid && Math.hypot(gx, gy) < 18) {
      tracked.push({
        x: pt.x + gx,
        y: pt.y + gy,
        dx: gx,
        dy: gy,
        side: pt.side,
      });
    }
  }

  return tracked;
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[m - 1] + s[m]) / 2 : s[m];
}

export class ClassicalShoulderTracker {
  constructor() {
    this.faceDetector = null;
    this.loadingPromise = null;
    this.lastTimestampMs = -1;

    // Default ROI (koordinat normalized 0..1) sebelum wajah ditemukan
    this.leftRoi = { x: 0.22, y: 0.58, w: 0.14, h: 0.14 };
    this.rightRoi = { x: 0.64, y: 0.58, w: 0.14, h: 0.14 };
    this.faceBox = null;
    this.scaleRef = 0.22; // referensi lebar wajah untuk normalisasi skala
    this.roiSource = "default"; // "face" | "manual" | "default"

    this.prevPyr = null;
    this.points = [];
    this.yCum = 0;
    this.offCanvas = document.createElement("canvas");
    this.offCanvas.width = PROC_W;
    this.offCanvas.height = PROC_H;
    this.offCtx = this.offCanvas.getContext("2d", { willReadFrequently: true });
    this.frameCounter = 0;
  }

  async init(onStatus) {
    if (this.faceDetector) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      if (onStatus) onStatus("Memuat Detektor Wajah untuk Auto-ROI Klasik...");
      const vision = await import(TASKS_CDN);
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_ROOT);
      this.faceDetector = await vision.FaceDetector.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: FACE_MODEL_URL,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        minDetectionConfidence: 0.5,
      });
      if (onStatus) onStatus("Tracker Klasik siap");
    })().catch((err) => {
      console.warn("FaceDetector gagal dimuat, mode ROI manual tetap tersedia:", err);
    });

    return this.loadingPromise;
  }

  reset() {
    this.prevPyr = null;
    this.points = [];
    this.yCum = 0;
    this.frameCounter = 0;
    if (this.roiSource !== "manual") {
      this.faceBox = null;
      this.roiSource = "default";
    }
  }

  requestAutoRoi() {
    this.faceBox = null;
    this.roiSource = "default";
    this.points = [];
    this.prevPyr = null;
  }

  /**
   * Penyesuaian manual ROI lewat klik pada video (koordinat normalized 0..1).
   */
  setManualRoiPoint(nx, ny) {
    const rw = 0.14;
    const rh = 0.14;
    const clampedX = Math.max(0.02, Math.min(0.98 - rw, nx - rw / 2));
    const clampedY = Math.max(0.05, Math.min(0.95 - rh, ny - rh / 2));
    if (nx < 0.5) {
      this.leftRoi = { x: clampedX, y: clampedY, w: rw, h: rh };
    } else {
      this.rightRoi = { x: clampedX, y: clampedY, w: rw, h: rh };
    }
    this.scaleRef = Math.max(0.15, Math.abs(this.rightRoi.x - this.leftRoi.x) * 0.5);
    this.roiSource = "manual";
    this.points = [];
    this.prevPyr = null;
  }

  _clampRoi(r) {
    const w = Math.max(0.08, Math.min(0.24, r.w));
    const h = Math.max(0.08, Math.min(0.24, r.h));
    const x = Math.max(0.02, Math.min(0.98 - w, r.x));
    const y = Math.max(0.02, Math.min(0.98 - h, r.y));
    return { x, y, w, h };
  }

  _tryDetectFaceRoi(source, nowMs, srcW, srcH) {
    if (!this.faceDetector) return false;
    const ts = Math.max(Math.round(nowMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = ts;

    const res = this.faceDetector.detectForVideo(source, ts);
    if (!res.detections || res.detections.length === 0) return false;

    // Ambil wajah terbesar
    let best = res.detections[0].boundingBox;
    for (const d of res.detections) {
      const bb = d.boundingBox;
      if (bb.width * bb.height > best.width * best.height) best = bb;
    }

    const fx = best.originX / srcW;
    const fy = best.originY / srcH;
    const fw = best.width / srcW;
    const fh = best.height / srcH;

    this.faceBox = { x: fx, y: fy, w: fw, h: fh };
    this.scaleRef = Math.max(0.1, fw);

    // Estimasi posisi bahu kiri & kanan di bawah kotak wajah
    const roiW = fw * 0.65;
    const roiH = fh * 0.55;
    const shoulderY = fy + fh * 1.08;

    this.leftRoi = this._clampRoi({
      x: fx - roiW * 0.9,
      y: shoulderY,
      w: roiW,
      h: roiH,
    });
    this.rightRoi = this._clampRoi({
      x: fx + fw - roiW * 0.1,
      y: shoulderY,
      w: roiW,
      h: roiH,
    });
    this.roiSource = "face";
    return true;
  }

  processFrame(source, nowMs, usePreprocess = true) {
    const srcW = source.videoWidth || source.width;
    const srcH = source.videoHeight || source.height;
    if (!srcW || !srcH) {
      return { status: "loading", yNorm: null };
    }

    // 1. Jika ROI belum terkunci dari wajah (dan bukan manual), cari wajah
    if (this.roiSource === "default" && this.faceDetector) {
      this._tryDetectFaceRoi(source, nowMs, srcW, srcH);
    }

    // 2. Resize cepat ke 320x240 lalu Grayscale + CLAHE + Blur
    this.offCtx.drawImage(source, 0, 0, PROC_W, PROC_H);
    const imgData = this.offCtx.getImageData(0, 0, PROC_W, PROC_H);
    let gray = rgbaToGray(imgData.data, PROC_W, PROC_H);

    if (usePreprocess) {
      gray = applyLocalClahe(gray, PROC_W, PROC_H, [this.leftRoi, this.rightRoi], 2.5);
      gray = gaussianBlur3x3(gray, PROC_W, PROC_H);
    }

    const currPyr = buildPyramid(gray, PROC_W, PROC_H, 3);
    this.frameCounter++;

    // 3. Inisialisasi atau reseed titik fitur jika belum ada / terlalu sedikit
    if (!this.prevPyr || this.points.length < 8 || this.frameCounter % 90 === 0) {
      const leftPts = detectFeaturesInRoi(gray, PROC_W, PROC_H, this.leftRoi, "L", 14, 5);
      const rightPts = detectFeaturesInRoi(gray, PROC_W, PROC_H, this.rightRoi, "R", 14, 5);
      this.points = [...leftPts, ...rightPts];
      this.prevPyr = currPyr;

      return {
        status: "ok",
        yNorm: this.yCum,
        leftRoi: this.leftRoi,
        rightRoi: this.rightRoi,
        faceBox: this.faceBox,
        points: this.points.map((p) => ({ x: p.x / PROC_W, y: p.y / PROC_H, side: p.side })),
        roiSource: this.roiSource,
        pointCount: this.points.length,
      };
    }

    // 4. Lacak titik dengan Pyramidal Lucas-Kanade
    const tracked = trackPointsLK(this.prevPyr, currPyr, this.points, 6, 5);

    if (tracked.length < 4) {
      // Kehilangan terlalu banyak titik -> reseed
      this.prevPyr = currPyr;
      this.points = [];
      return {
        status: "reinit",
        yNorm: this.yCum,
        leftRoi: this.leftRoi,
        rightRoi: this.rightRoi,
        faceBox: this.faceBox,
        points: [],
        roiSource: this.roiSource,
        pointCount: 0,
      };
    }

    // 5. Filter outlier memakai median & MAD
    const dys = tracked.map((t) => t.dy);
    const dxs = tracked.map((t) => t.dx);
    const medDy = median(dys);
    const medDx = median(dxs);
    const madDy = median(dys.map((d) => Math.abs(d - medDy)));
    const tol = Math.max(1.0, 2.5 * madDy);

    const inliers = tracked.filter((t) => Math.abs(t.dy - medDy) <= tol);
    const cleanDyPx = inliers.length >= 3 ? median(inliers.map((t) => t.dy)) : medDy;
    const cleanDxPx = inliers.length >= 3 ? median(inliers.map((t) => t.dx)) : medDx;

    // Normalisasi terhadap tinggi frame & lebar referensi (inversi: naik = positif)
    const dyNorm = cleanDyPx / PROC_H;
    this.yCum -= dyNorm / Math.max(this.scaleRef, 0.1);

    // Geser halus ROI agar tetap menempel pada bahu
    const dxNorm = cleanDxPx / PROC_W;
    this.leftRoi = this._clampRoi({
      ...this.leftRoi,
      x: this.leftRoi.x + dxNorm,
      y: this.leftRoi.y + dyNorm,
    });
    this.rightRoi = this._clampRoi({
      ...this.rightRoi,
      x: this.rightRoi.x + dxNorm,
      y: this.rightRoi.y + dyNorm,
    });

    this.points = inliers.length >= 4 ? inliers : tracked;
    this.prevPyr = currPyr;

    return {
      status: "ok",
      yNorm: this.yCum,
      leftRoi: this.leftRoi,
      rightRoi: this.rightRoi,
      faceBox: this.faceBox,
      points: this.points.map((p) => ({ x: p.x / PROC_W, y: p.y / PROC_H, side: p.side })),
      roiSource: this.roiSource,
      pointCount: this.points.length,
    };
  }
}

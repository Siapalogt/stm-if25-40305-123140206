/**
 * tracker-pose.js
 * Metode B: Pose Landmarker (MediaPipe Tasks API)
 * Mengambil landmark bahu kiri (11) & bahu kanan (12), mengecek visibility >= 0.5,
 * lalu menghitung posisi vertikal ternormalisasi terhadap lebar bahu.
 */

const TASKS_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

export class PoseShoulderTracker {
  constructor() {
    this.landmarker = null;
    this.lastTimestampMs = -1;
    this.loadingPromise = null;
  }

  async init(onStatus) {
    if (this.landmarker) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      if (onStatus) onStatus("Memuat MediaPipe Pose Landmarker...");
      const vision = await import(TASKS_CDN);
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_ROOT);
      this.landmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: POSE_MODEL_URL,
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      if (onStatus) onStatus("Pose Landmarker siap");
    })().catch(async (err) => {
      // Fallback ke CPU delegate jika WebGL/GPU gagal di browser tertentu
      console.warn("GPU delegate gagal, fallback ke CPU:", err);
      const vision = await import(TASKS_CDN);
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_ROOT);
      this.landmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: POSE_MODEL_URL,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    });

    return this.loadingPromise;
  }

  reset() {
    // Tidak perlu reset model, timestamp tetap harus monotonik untuk detectForVideo
  }

  /**
   * Proses satu frame video (atau canvas yang sudah di-flip).
   * @param {HTMLVideoElement | HTMLCanvasElement} source
   * @param {number} nowMs
   */
  processFrame(source, nowMs) {
    if (!this.landmarker) {
      return { status: "loading", yNorm: null, left: null, right: null };
    }

    // MediaPipe Tasks mensyaratkan timestamp strictly increasing
    const ts = Math.max(Math.round(nowMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = ts;

    const result = this.landmarker.detectForVideo(source, ts);
    if (!result.landmarks || result.landmarks.length === 0) {
      return { status: "no_pose", yNorm: null, left: null, right: null };
    }

    const lm = result.landmarks[0];
    const left = lm[11];  // Bahu kiri pemilik tubuh
    const right = lm[12]; // Bahu kanan pemilik tubuh

    if (!left || !right) {
      return { status: "no_pose", yNorm: null, left: null, right: null };
    }

    const visLeft = left.visibility ?? 1.0;
    const visRight = right.visibility ?? 1.0;

    if (visLeft < 0.5 || visRight < 0.5) {
      return {
        status: "low_visibility",
        yNorm: null,
        left,
        right,
        landmarks: lm,
        minVis: Math.min(visLeft, visRight),
      };
    }

    const yMid = (left.y + right.y) / 2;
    const shoulderWidth = Math.hypot(left.x - right.x, left.y - right.y);
    // Inversi (-): bahu naik (y mengecil) -> nilai yNorm naik!
    const yNorm = -yMid / Math.max(shoulderWidth, 0.08);

    return {
      status: "ok",
      yNorm,
      left,
      right,
      shoulderWidth,
      landmarks: lm,
      minVis: Math.min(visLeft, visRight),
    };
  }
}

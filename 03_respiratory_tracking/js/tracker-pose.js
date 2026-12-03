/**
 * tracker-pose.js
 * Metode B: Pose Landmarker (MediaPipe Tasks API)
 * Mengambil landmark bahu kiri (11) & bahu kanan (12), mengecek visibility >= 0.5,
 * lalu menghitung posisi vertikal ternormalisasi terhadap lebar bahu yang dihaluskan (EMA)
 * agar getaran koordinat X tidak memperbesar noise pada sinyal Y.
 */

const TASKS_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

export class PoseShoulderTracker {
  constructor() {
    this.landmarker = null;
    this.lastTimestampMs = -1;
    this.loadingPromise = null;
    this.widthEma = null;
    this.yRef = null;
  }

  async init(onStatus) {
    if (this.landmarker) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      if (onStatus) onStatus("Memuat MediaPipe Pose Landmarker (Full)...");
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
    this.widthEma = null;
    this.yRef = null;
  }

  processFrame(source, nowMs) {
    if (!this.landmarker) {
      return { status: "loading", yNorm: null, left: null, right: null };
    }

    const ts = Math.max(Math.round(nowMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = ts;

    const result = this.landmarker.detectForVideo(source, ts);
    if (!result.landmarks || result.landmarks.length === 0) {
      return { status: "no_pose", yNorm: null, left: null, right: null };
    }

    const lm = result.landmarks[0];
    const left = lm[11];
    const right = lm[12];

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
    const rawWidth = Math.hypot(left.x - right.x, left.y - right.y);

    // Haluskan lebar bahu dengan EMA lambat agar jitter sumbu X tidak merusak sinyal Y
    this.widthEma = this.widthEma === null ? rawWidth : 0.98 * this.widthEma + 0.02 * rawWidth;
    if (this.yRef === null) this.yRef = yMid;

    // Kurangkan yRef terlebih dahulu sebelum normalisasi skala
    const yNorm = -(yMid - this.yRef) / Math.max(this.widthEma, 0.08);

    return {
      status: "ok",
      yNorm,
      left,
      right,
      shoulderWidth: this.widthEma,
      landmarks: lm,
      minVis: Math.min(visLeft, visRight),
    };
  }
}

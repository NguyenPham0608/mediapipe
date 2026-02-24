import {
  HandLandmarker,
  FaceLandmarker,
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

// ── DOM refs ──────────────────────────────────────────────
const video       = document.getElementById("webcam");
const canvas      = document.getElementById("output-canvas");
const ctx         = canvas.getContext("2d");
const statusEl    = document.getElementById("status");
const infoEl      = document.getElementById("tracking-info");
const toggleFace  = document.getElementById("toggle-face");
const togglePose  = document.getElementById("toggle-pose");
const toggleHands = document.getElementById("toggle-hands");
const toggleGlow  = document.getElementById("toggle-glow");

// ── Settings ──────────────────────────────────────────────
let showFace  = true;
let showPose  = false;
let showHands = true;
let glowEnabled = false;

toggleFace.addEventListener("change",  () => { showFace  = toggleFace.checked; });
togglePose.addEventListener("change",  () => { showPose  = togglePose.checked; });
toggleHands.addEventListener("change", () => { showHands = toggleHands.checked; });
toggleGlow.addEventListener("change",  () => { glowEnabled = toggleGlow.checked; });

// ── Colour palettes ──────────────────────────────────────

// Hands — per-finger
const FINGER_COLORS = {
  thumb:  { line: "#ff6b9d", joint: "#ff8fb3" },
  index:  { line: "#00dc82", joint: "#33e69b" },
  middle: { line: "#0096ff", joint: "#33abff" },
  ring:   { line: "#a855f7", joint: "#bb77ff" },
  pinky:  { line: "#f59e0b", joint: "#f7b84d" },
  palm:   { line: "#64748b", joint: "#94a3b8" },
};

// Face
const FACE_MESH_COLOR = "rgba(255, 255, 255, 0.45)";

// Pose regions
const POSE_COLORS = {
  torso:    { line: "#ff8c42", joint: "#ffaa66" },
  leftArm:  { line: "#00b4d8", joint: "#48cae4" },
  rightArm: { line: "#0096ff", joint: "#33abff" },
  leg:      { line: "rgba(100,100,120,0.3)", joint: "rgba(100,100,120,0.4)" },
  face:     { line: "rgba(180,180,200,0.3)", joint: "rgba(180,180,200,0.4)" },
};

// ── Hand connections grouped by finger ────────────────────
const HAND_CONNECTIONS = {
  thumb:  [[0,1],[1,2],[2,3],[3,4]],
  index:  [[0,5],[5,6],[6,7],[7,8]],
  middle: [[0,9],[9,10],[10,11],[11,12]],
  ring:   [[0,13],[13,14],[14,15],[15,16]],
  pinky:  [[0,17],[17,18],[18,19],[19,20]],
  palm:   [[5,9],[9,13],[13,17]],
};

const FINGERTIP_IDS = new Set([4, 8, 12, 16, 20]);

function handJointRadius(id) {
  if (id === 0) return 7;
  if (FINGERTIP_IDS.has(id)) return 6;
  return 4;
}

function fingerForJoint(id) {
  if (id === 0) return "palm";
  if (id <= 4) return "thumb";
  if (id <= 8) return "index";
  if (id <= 12) return "middle";
  if (id <= 16) return "ring";
  return "pinky";
}

// ── Pose landmark regions ─────────────────────────────────
// MediaPipe Pose landmark indices:
//  0-10: face, 11-12: shoulders, 13-14: elbows, 15-16: wrists,
// 17-22: hands, 23-24: hips, 25-26: knees, 27-28: ankles, 29-32: feet
const UPPER_BODY_LANDMARKS = new Set([11,12,13,14,15,16,23,24]);
const ARM_LEFT  = new Set([11,13,15]);
const ARM_RIGHT = new Set([12,14,16]);
const TORSO_SET = new Set([11,12,23,24]);
const FACE_POSE = new Set([0,1,2,3,4,5,6,7,8,9,10]);

function poseRegion(a, b) {
  // Both in face region
  if (FACE_POSE.has(a) && FACE_POSE.has(b)) return "face";
  // Left arm connections
  if (ARM_LEFT.has(a) && ARM_LEFT.has(b)) return "leftArm";
  // Right arm connections
  if (ARM_RIGHT.has(a) && ARM_RIGHT.has(b)) return "rightArm";
  // Torso connections (shoulders to hips)
  if (TORSO_SET.has(a) && TORSO_SET.has(b)) return "torso";
  // Face-to-shoulder
  if ((FACE_POSE.has(a) && (b === 11 || b === 12)) ||
      (FACE_POSE.has(b) && (a === 11 || a === 12))) return "face";
  // Anything involving legs/feet
  if (a >= 25 || b >= 25) return "leg";
  // Hand detail points (17-22)
  if ((a >= 17 && a <= 22) || (b >= 17 && b <= 22)) {
    if (ARM_LEFT.has(a) || ARM_LEFT.has(b)) return "leftArm";
    if (ARM_RIGHT.has(a) || ARM_RIGHT.has(b)) return "rightArm";
    return "leg"; // dim fallback
  }
  // Hip-to-knee or anything else lower
  if (a >= 23 || b >= 23) return "leg";
  return "torso";
}

function poseJointRegion(id) {
  if (FACE_POSE.has(id)) return "face";
  if (ARM_LEFT.has(id)) return "leftArm";
  if (ARM_RIGHT.has(id)) return "rightArm";
  if (TORSO_SET.has(id)) return "torso";
  return "leg";
}

// ── Models ────────────────────────────────────────────────
let handLandmarker, faceLandmarker, poseLandmarker;
let lastTimestamp = -1;

async function init() {
  statusEl.textContent = "Loading models...";
  statusEl.className = "loading";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
  );

  // Load all 3 models in parallel
  const [hand, face, pose] = await Promise.all([
    HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    }),
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    }),
    PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    }),
  ]);

  handLandmarker = hand;
  faceLandmarker = face;
  poseLandmarker = pose;

  statusEl.textContent = "Starting camera...";
  await startCamera();
}

// ── Camera ────────────────────────────────────────────────
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: "user" },
    });
    video.srcObject = stream;
    await video.play();

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);

    statusEl.textContent = "Waiting for detection...";
    statusEl.className = "waiting";
    requestAnimationFrame(detect);
  } catch (err) {
    statusEl.textContent = "Camera access denied";
    statusEl.className = "error";
    console.error(err);
  }
}

function resizeCanvas() {
  canvas.width  = window.innerWidth;
  canvas.height = window.innerHeight;
}

// ── Detection loop ────────────────────────────────────────
function detect() {
  if (video.readyState < 2) {
    requestAnimationFrame(detect);
    return;
  }

  const timestamp = video.currentTime;
  if (timestamp !== lastTimestamp) {
    lastTimestamp = timestamp;
    const now = performance.now();

    const handResults = handLandmarker.detectForVideo(video, now);
    const faceResults = faceLandmarker.detectForVideo(video, now);
    const poseResults = poseLandmarker.detectForVideo(video, now);

    draw(handResults, faceResults, poseResults);
  }

  requestAnimationFrame(detect);
}

// ── Main draw ─────────────────────────────────────────────
function draw(handResults, faceResults, poseResults) {
  const w = canvas.width;
  const h = canvas.height;

  // Compute cover-fit crop for the video
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const canvasRatio = w / h;
  const videoRatio  = vw / vh;

  let sx, sy, sw, sh;
  if (videoRatio > canvasRatio) {
    // Video is wider — crop sides
    sh = vh;
    sw = vh * canvasRatio;
    sx = (vw - sw) / 2;
    sy = 0;
  } else {
    // Video is taller — crop top/bottom
    sw = vw;
    sh = vw / canvasRatio;
    sx = 0;
    sy = (vh - sh) / 2;
  }

  // Draw mirrored, cropped camera feed
  ctx.save();
  ctx.translate(w, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, w, h);
  ctx.restore();

  const numHands = handResults.landmarks?.length || 0;
  const numFaces = faceResults.faceLandmarks?.length || 0;
  const numPoses = poseResults.landmarks?.length || 0;

  // Status
  const parts = [];
  if (numFaces > 0) parts.push("Face");
  if (numPoses > 0) parts.push("Pose");
  if (numHands > 0) parts.push(`${numHands} Hand${numHands > 1 ? "s" : ""}`);

  if (parts.length > 0) {
    statusEl.textContent = `Tracking: ${parts.join(" + ")}`;
    statusEl.className = "tracking";
  } else {
    statusEl.textContent = "Waiting for detection...";
    statusEl.className = "waiting";
  }

  // Info panel
  if (parts.length > 0) {
    infoEl.classList.add("visible");
    const lines = [];
    if (numFaces > 0) lines.push(`Face: 478 landmarks`);
    if (numPoses > 0) lines.push(`Pose: 33 landmarks`);
    if (numHands > 0) lines.push(`Hands: ${numHands * 21} landmarks`);
    infoEl.textContent = lines.join(" · ");
  } else {
    infoEl.classList.remove("visible");
  }

  // Landmark transform: MediaPipe gives coords in full video space (0-1),
  // we need to map through the same crop used for the video.
  // lm.x/lm.y are normalised to video dimensions.
  // pixelX = lm.x * vw, pixelY = lm.y * vh
  // After crop: screenX = (pixelX - sx) / sw * w, screenY = (pixelY - sy) / sh * h
  // Then mirror X: screenX = w - screenX
  const lmTransform = { sx, sy, sw, sh, w, h, vw, vh };

  // Draw layers (order: pose behind, then face, then hands on top)
  if (showPose && numPoses > 0)  drawPose(poseResults.landmarks, lmTransform);
  if (showFace && numFaces > 0)  drawFace(faceResults.faceLandmarks, lmTransform);
  if (showHands && numHands > 0) drawHands(handResults.landmarks, lmTransform);
}

// ── Landmark coordinate mapping ───────────────────────────
function mapLandmarks(landmarks, t) {
  return landmarks.map(lm => ({
    x: t.w - ((lm.x * t.vw - t.sx) / t.sw * t.w),
    y: (lm.y * t.vh - t.sy) / t.sh * t.h,
    z: lm.z,
    visibility: lm.visibility ?? 0,
  }));
}

// ── Draw face ─────────────────────────────────────────────
function drawFace(faceLandmarksArray, t) {
  for (const landmarks of faceLandmarksArray) {
    const pts = mapLandmarks(landmarks, t);

    // Tesselation wireframe only
    drawConnections(pts, FaceLandmarker.FACE_LANDMARKS_TESSELATION, FACE_MESH_COLOR, 2, false);
  }
}

function drawConnections(pts, connections, color, lineWidth, glow) {
  if (!connections) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (glow && glowEnabled) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 10;
  }

  ctx.beginPath();
  for (const c of connections) {
    const a = pts[c.start];
    const b = pts[c.end];
    if (a && b) {
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

// ── Draw pose ─────────────────────────────────────────────
function drawPose(poseLandmarksArray, t) {
  const connections = PoseLandmarker.CONNECTIONS;

  for (const landmarks of poseLandmarksArray) {
    const pts = mapLandmarks(landmarks, t);

    // Draw bones
    if (connections) {
      for (const c of connections) {
        const a = c.start;
        const b = c.end;
        const region = poseRegion(a, b);
        const colors = POSE_COLORS[region];
        // Skip face landmarks from pose (we have FaceLandmarker for that)
        if (region === "face") continue;

        const ptA = pts[a];
        const ptB = pts[b];
        if (ptA.visibility < 0.3 || ptB.visibility < 0.3) continue;

        drawBone(ptA, ptB, colors.line, region === "leg" ? 2 : 4);
      }
    }

    // Draw joints (skip face landmarks, skip low-visibility)
    for (let i = 0; i < pts.length; i++) {
      if (FACE_POSE.has(i)) continue;
      if (pts[i].visibility < 0.3) continue;
      const region = poseJointRegion(i);
      const colors = POSE_COLORS[region];
      const radius = UPPER_BODY_LANDMARKS.has(i) ? 6 : 3;
      drawJoint(pts[i], radius, colors.joint);
    }
  }
}

// ── Draw hands ────────────────────────────────────────────
function drawHands(handsLandmarks, t) {
  for (const landmarks of handsLandmarks) {
    const pts = mapLandmarks(landmarks, t);

    // Bones
    for (const [finger, connections] of Object.entries(HAND_CONNECTIONS)) {
      const color = FINGER_COLORS[finger].line;
      for (const [a, b] of connections) {
        drawBone(pts[a], pts[b], color, 4);
      }
    }

    // Joints
    for (let i = 0; i < pts.length; i++) {
      const finger = fingerForJoint(i);
      const color = FINGER_COLORS[finger].joint;
      const radius = handJointRadius(i);
      drawJoint(pts[i], radius, color);
    }
  }
}

// ── Primitive drawing ─────────────────────────────────────
function drawBone(a, b, color, lineWidth = 4) {
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";

  if (glowEnabled) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 12;
  }

  ctx.stroke();
  ctx.restore();
}

function drawJoint(pt, radius, color) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);

  const grad = ctx.createRadialGradient(pt.x, pt.y, 0, pt.x, pt.y, radius);
  grad.addColorStop(0, "#ffffff");
  grad.addColorStop(0.4, color);
  grad.addColorStop(1, color);
  ctx.fillStyle = grad;

  if (glowEnabled) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 16;
  }

  ctx.fill();

  ctx.strokeStyle = "rgba(255,255,255,0.4)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

// ── Bootstrap ─────────────────────────────────────────────
init().catch(err => {
  statusEl.textContent = "Failed to initialize";
  statusEl.className = "error";
  console.error(err);
});

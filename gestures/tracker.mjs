// Coordinates normalized to frame width and height. Time in milliseconds.
const defaults = Object.freeze({
  zoomStartMs: 100,
  trackingGapMs: 220,
  fistThumbSpread: 0.76,
  pointingMinGap: 0.53,
  pointingMaxThumbSpread: 0.86,
  fingerExtendAngle: 154,
  fingerCloseAngle: 125,
  thumbSpread: 0.57,
});

function distance(a, b, aspect) {
  return Math.hypot((a.x - b.x) * aspect, a.y - b.y);
}

function jointAngle(a, b, c, aspect) {
  const ab = [(a.x - b.x) * aspect, a.y - b.y, (a.z - b.z) * aspect];
  const cb = [(c.x - b.x) * aspect, c.y - b.y, (c.z - b.z) * aspect];
  const dot = ab[0] * cb[0] + ab[1] * cb[1] + ab[2] * cb[2];
  const product = Math.hypot(...ab) * Math.hypot(...cb);
  return Math.acos(Math.max(-1, Math.min(1, dot / Math.max(product, 1e-7)))) * 180 / Math.PI;
}

function measureHand(points, side, aspect, config) {
  const palm = Math.max(distance(points[0], points[9], aspect), 0.001);
  const fingers = [5, 9, 13, 17].map((i) => jointAngle(points[i], points[i + 1], points[i + 3], aspect));
  const pinch = distance(points[4], points[8], aspect) / palm;
  const thumbSpread = distance(points[4], points[5], aspect) / palm;
  const nearPalm = [8, 12, 16, 20].map((tip) => distance(points[tip], points[0], aspect) < palm * 1.13);
  const curled = fingers.map((angle, i) => angle <= config.fingerCloseAngle || nearPalm[i]);
  const fist = thumbSpread <= config.fistThumbSpread &&
    fingers.every((angle, i) => angle <= config.fingerCloseAngle && nearPalm[i]);
  const open = fingers.every((angle) => angle >= config.fingerExtendAngle) && thumbSpread > config.thumbSpread;
  const indexOnly = fingers[0] >= config.fingerExtendAngle && !curled[0] && curled.slice(1).every(Boolean);
  const pointing = indexOnly && thumbSpread <= config.pointingMaxThumbSpread && pinch >= config.pointingMinGap;
  return { side, palm, fingers, pinch, thumbSpread, fist, open, pointing, indexTip: points[8] };
}

export function createGestureTracker({ onZoom, onStatus }, config = defaults) {
  let zoomDirection = 0;
  let candidateDirection = 0;
  let poseStarted = 0;
  let previousFrame = -Infinity;

  function stopZoom() {
    if (zoomDirection) onZoom(0);
    zoomDirection = 0;
  }

  function reset() {
    stopZoom();
    candidateDirection = 0;
    previousFrame = -Infinity;
  }

  function update(landmarks, handedness, now, aspect) {
    const hands = landmarks.map((hand, i) => measureHand(hand, handedness[i]?.[0]?.categoryName ?? String(i), aspect, config));
    const single = hands.length === 1 ? hands[0] : null;
    const direction = single?.open ? 1 : single?.fist ? -1 : 0;
    if (direction !== candidateDirection || now - previousFrame > config.trackingGapMs) {
      stopZoom();
      candidateDirection = direction;
      poseStarted = now;
    }

    let status = hands.length ? '等待手势' : '未检测到手';
    const holding = direction ? now - poseStarted : 0;
    let point = null;

    if (direction) {
      if (!zoomDirection && holding >= config.zoomStartMs && onZoom(direction) !== false) {
        zoomDirection = direction;
      }
      status = direction === 1 ? '五指张开 · 放大' : '握拳 · 缩小';
    } else if (single?.pointing) {
      status = '食指指向';
      point = { x: 1 - single.indexTip.x, y: single.indexTip.y, side: single.side };
    }

    previousFrame = now;
    onStatus(status, { hands, holding, point, now, zoomDirection });
  }

  return { reset, update };
}

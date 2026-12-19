import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createGestureTracker } from './tracker.mjs';
import { pose } from './poses.mjs';

function fixture(allow = () => true) {
  const events = [];
  let info;
  const tracker = createGestureTracker({
    onZoom(d) { events.push(d); return allow(); },
    onStatus(_, frame) { info = frame; }
  });
  function frame(time, ...poses) {
    tracker.update(poses.map(pose), [], time, 1);
    return info;
  }
  return { events, frame, reset: tracker.reset };
}

test('short pulses never activate zoom', () => {
  const { events, frame } = fixture();
  frame(0, 'open'); frame(99, 'open'); frame(100);
  assert.deepEqual(events, []);
});
test('sustained pose starts once and loss stops it', () => {
  const { events, frame } = fixture();
  frame(0, 'open'); frame(100, 'open'); frame(180, 'open'); frame(200);
  assert.deepEqual(events, [1, 0]);
});
test('reversal has its own hold time', () => {
  const { events, frame } = fixture();
  frame(0, 'open'); frame(100, 'open'); frame(120, 'fist'); frame(219, 'fist');
  assert.deepEqual(events, [1, 0]);
  frame(220, 'fist');
  assert.deepEqual(events, [1, 0, -1]);
});
test('220 ms is continuous, 221 ms forces a new hold', () => {
  const { events, frame } = fixture();
  frame(0, 'fist'); frame(220, 'fist'); frame(441, 'fist'); frame(541, 'fist');
  assert.deepEqual(events, [-1, 0, -1]);
});
test('two hands cancel a single-hand command', () => {
  const { events, frame } = fixture();
  frame(0, 'open'); frame(100, 'open'); frame(120, 'open', 'open');
  assert.deepEqual(events, [1, 0]);
});
test('pointing mirrors x, preserves y and does not zoom', () => {
  const { events, frame } = fixture();
  const point = frame(0, 'point').point;
  assert.deepEqual(point, {x: .62, y: .18, side: '0'});
  assert.deepEqual(events, []);
});
test('reset cancels active zoom and forgets previous hold', () => {
  const { events, frame, reset } = fixture();
  frame(0, 'fist'); frame(100, 'fist'); reset(); reset(); frame(170, 'fist');
  assert.deepEqual(events, [-1, 0]);
});
test('consumer may reject zoom at a limit', () => {
  const { frame } = fixture(() => false);
  frame(0, 'open');
  assert.equal(frame(100, 'open').zoomDirection, 0);
});

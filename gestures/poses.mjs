// Synthetic fixtures, one point per landmark. No camera or stored hand data.
export function pose(kind) {
  const points = Array.from({length: 21}, () => ({x: .5, y: .82, z: 0}));
  const set = (i, x, y) => Object.assign(points[i], {x, y});
  const thumbX = kind === 'open' ? .14 : .46;
  for (let i = 1; i <= 4; i++) set(i, .5 + (thumbX - .5)*i/4, .82 - .062*i);
  for (let i = 5; i <= 17; i += 4) {
    const x = .38 + (i-5)*.02;
    const extended = kind === 'open' || (kind === 'point' && i === 5);
    set(i, x, .54);
    set(i+1, x, .40);
    set(i+2, x + (extended ? 0 : .04), extended ? .29 : .48);
    set(i+3, x, extended ? .18 : .61);
  }
  return points;
}

// Draw a quiet contour map once per resize. The lines are a backdrop, never obstacles.
export function terrain(canvas: HTMLCanvasElement, w: number, h: number) {
  const ratio = Math.min(devicePixelRatio, 2)
  canvas.width = w * ratio
  canvas.height = h * ratio
  const ctx = canvas.getContext('2d')!
  ctx.scale(ratio, ratio)
  const cx = w / 2,
    cy = h / 2
  const shade = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(cx, cy) * 1.2)
  shade.addColorStop(0, '#13191f')
  shade.addColorStop(1, '#0c1014')
  ctx.fillStyle = shade
  ctx.fillRect(0, 0, w, h)

  const sin = Math.sin,
    cos = Math.cos
  function elevation(x: number, y: number) {
    const u = x / 75 + 0.38 * sin(y / 58) + 0.095 * sin((x + y) / 25)
    const v = y / 80 + 0.33 * cos(x / 66) + 0.11 * cos((x - y) / 33)
    return (
      sin(1.12 * u + 0.63 * v) +
      cos(1.4 * v - u * 0.8) +
      0.43 * sin(u * 2.8 - v) +
      0.16 * cos(4.9 * v + u * 2.2) +
      0.05 * sin(u * 6 + v * 7) +
      0.018 * cos(u * 20 - v * 9)
    )
  }
  const d = 4,
    cols = Math.ceil(w / d) + 1,
    rows = Math.ceil(h / d) + 1
  const z = Array.from({ length: rows }, (_, j) =>
    Array.from({ length: cols }, (_, i) => elevation(i * d, j * d)),
  )
  const contour = ctx.createRadialGradient(cx, cy, 20, cx, cy, Math.max(cx, cy))
  contour.addColorStop(0, '#4659690a')
  contour.addColorStop(0.55, '#54677838')
  contour.addColorStop(1, '#5467784a')
  ctx.lineWidth = 0.85
  ctx.strokeStyle = contour
  ctx.beginPath()
  for (let j = 0; j < rows - 1; j++)
    for (let i = 0; i < cols - 1; i++) {
      const a = z[j][i],
        b = z[j][i + 1],
        c = z[j + 1][i + 1],
        e = z[j + 1][i]
      const top = Math.max(a, b, c, e)
      for (let k = Math.ceil(Math.min(a, b, c, e) * 4); k <= top * 4; k++) {
        const l = k / 4
        let pen = false
        const mark = (x: number, y: number) => {
          if (pen) ctx.lineTo((i + x) * d, (j + y) * d)
          else ctx.moveTo((i + x) * d, (j + y) * d)
          pen = !pen
        }
        if (a < l !== b < l) mark((l - a) / (b - a), 0)
        if (b < l !== c < l) mark(1, (l - b) / (c - b))
        if (e < l !== c < l) mark((l - e) / (c - e), 1)
        if (a < l !== e < l) mark(0, (l - a) / (e - a))
      }
    }
  ctx.stroke()
  ctx.lineWidth = 1
  ctx.strokeStyle = '#9eb3c112'
  ctx.beginPath()
  for (let x = (Math.round(cx) % 40) + 0.5; x < w; x += 40) {
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
  }
  for (let y = (Math.round(cy) % 40) + 0.5; y < h; y += 40) {
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
  }
  ctx.stroke()
  ctx.beginPath()
  ctx.strokeStyle = '#aec1d14a'
  for (let x = (Math.round(cx) % 120) + 0.5; x < w; x += 120)
    for (let y = (Math.round(cy) % 120) + 0.5; y < h; y += 120) {
      ctx.moveTo(x - 3, y)
      ctx.lineTo(x + 3, y)
      ctx.moveTo(x, y - 3)
      ctx.lineTo(x, y + 3)
    }
  ctx.stroke()
}

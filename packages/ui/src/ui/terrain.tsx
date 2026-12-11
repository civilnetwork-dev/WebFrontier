/**
 * Expert routing drawn as terrain: MoE layers down, experts across, contour lines every tenth
 * of the peak routing count, and a survey benchmark on the hottest expert of each layer.
 */
import { Show, createEffect, createMemo, onSettled, untrack } from "solid-js";

interface Props {
  /** Routing counts, layer-major (`layers × experts`). */
  usage: Uint32Array | null;
  experts: number;
  tokens: number;
}

const FINE_W = 120;
const FINE_H = 84;
const LEVELS = 10;

/** Log-scaled, smoothed, peak-normalised grid of the counts. */
function heights(usage: Uint32Array, experts: number): { grid: Float32Array; rows: number } {
  const rows = Math.max(1, Math.floor(usage.length / experts));
  const raw = new Float32Array(rows * experts);
  for (let i = 0; i < raw.length; i++) raw[i] = Math.log1p(usage[i] ?? 0);
  const grid = new Float32Array(raw.length);
  let peak = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < experts; c++) {
      // 3×3 binomial blur: routing noise reads as terrain, not static.
      let sum = 0;
      let w = 0;
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const rr = r + dr;
          const cc = c + dc;
          if (rr < 0 || rr >= rows || cc < 0 || cc >= experts) continue;
          const k = (2 - Math.abs(dr)) * (2 - Math.abs(dc));
          sum += raw[rr * experts + cc]! * k;
          w += k;
        }
      }
      const v = (sum / w) * 0.5 + raw[r * experts + c]! * 0.5;
      grid[r * experts + c] = v;
      peak = Math.max(peak, v);
    }
  }
  if (peak > 0) for (let i = 0; i < grid.length; i++) grid[i]! /= peak;
  return { grid, rows };
}

const cubic = (p0: number, p1: number, p2: number, p3: number, t: number) =>
  p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));

/** Catmull-Rom (bicubic) resample onto the fine grid, so small grids still read as terrain. */
function resample(grid: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(FINE_W * FINE_H);
  const at = (r: number, c: number) =>
    grid[Math.min(rows - 1, Math.max(0, r)) * cols + Math.min(cols - 1, Math.max(0, c))]!;
  for (let y = 0; y < FINE_H; y++) {
    const gy = (y / (FINE_H - 1)) * (rows - 1);
    const r = Math.floor(gy);
    const ty = gy - r;
    for (let x = 0; x < FINE_W; x++) {
      const gx = (x / (FINE_W - 1)) * (cols - 1);
      const c = Math.floor(gx);
      const tx = gx - c;
      const row = (rr: number) => cubic(at(rr, c - 1), at(rr, c), at(rr, c + 1), at(rr, c + 2), tx);
      out[y * FINE_W + x] = Math.min(
        1,
        Math.max(0, cubic(row(r - 1), row(r), row(r + 1), row(r + 2), ty)),
      );
    }
  }
  return out;
}

type Pt = [number, number];

/** Marching squares: the segments of one iso-line over the fine grid. */
function isoline(f: Float32Array, level: number): Pt[] {
  const seg: Pt[] = [];
  const at = (x: number, y: number) => f[y * FINE_W + x]!;
  const lerp = (p: number, q: number) => (p === q ? 0.5 : (level - p) / (q - p));
  for (let y = 0; y < FINE_H - 1; y++) {
    for (let x = 0; x < FINE_W - 1; x++) {
      const a = at(x, y);
      const b = at(x + 1, y);
      const c = at(x + 1, y + 1);
      const d = at(x, y + 1);
      const idx =
        (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      const top: Pt = [x + lerp(a, b), y];
      const right: Pt = [x + 1, y + lerp(b, c)];
      const bottom: Pt = [x + lerp(d, c), y + 1];
      const left: Pt = [x, y + lerp(a, d)];
      switch (idx) {
        case 1:
        case 14:
          seg.push(left, bottom);
          break;
        case 2:
        case 13:
          seg.push(bottom, right);
          break;
        case 3:
        case 12:
          seg.push(left, right);
          break;
        case 4:
        case 11:
          seg.push(top, right);
          break;
        case 5:
          seg.push(top, right, left, bottom);
          break;
        case 6:
        case 9:
          seg.push(top, bottom);
          break;
        case 7:
        case 8:
          seg.push(left, top);
          break;
        case 10:
          seg.push(left, top, bottom, right);
          break;
      }
    }
  }
  return seg;
}

/** A design token resolved to a colour the canvas understands. */
function color(probe: HTMLElement, token: string): string {
  probe.style.color = `var(${token})`;
  return getComputedStyle(probe).color;
}

export function Terrain(props: Props) {
  let figure!: HTMLElement;
  let canvas!: HTMLCanvasElement;
  let probe!: HTMLSpanElement;
  let shown: Float32Array | null = null;
  const redraw = () => draw(shown);
  let frame = 0;

  const shape = createMemo(() =>
    props.usage && props.experts > 0 && props.usage.some((v) => v > 0)
      ? heights(props.usage, props.experts)
      : null,
  );

  const summary = createMemo(() => {
    const u = props.usage;
    if (!u || !props.experts) return "Expert routing map: no routing recorded yet.";
    let best = 0;
    let used = 0;
    for (let i = 0; i < u.length; i++) {
      if (u[i]! > u[best]!) best = i;
      if (u[i]! > 0) used++;
    }
    return `Expert routing map. ${used} of ${u.length} layer-expert pairs used. Most used: layer ${Math.floor(best / props.experts)}, expert ${best % props.experts}, routed ${u[best]} times.`;
  });

  function draw(fine: Float32Array | null) {
    const s = shape();
    const dpr = window.devicePixelRatio || 1;
    const w = figure.clientWidth;
    const h = figure.clientHeight;
    if (!w || !h) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const pad = { l: 34, r: 10, t: 10, b: 24 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const ink2 = color(probe, "--ink-2");
    const rule = color(probe, "--rule");
    const contour = color(probe, "--contour");
    const tint = color(probe, "--contour-tint");
    const survey = color(probe, "--survey");
    const hair = 1 / dpr;

    // Section grid: one cell per expert/layer when it reads, otherwise tenths.
    const rows = s?.rows ?? 8;
    const cols = props.experts || 16;
    g.strokeStyle = rule;
    g.lineWidth = hair;
    g.beginPath();
    const stepC = cols <= 32 ? 1 : Math.ceil(cols / 16);
    const stepR = rows <= 24 ? 1 : Math.ceil(rows / 12);
    for (let c = 0; c <= cols; c += stepC) {
      const x = Math.round(pad.l + (c / cols) * pw) + 0.5 * hair;
      g.moveTo(x, pad.t);
      g.lineTo(x, pad.t + ph);
    }
    for (let r = 0; r <= rows; r += stepR) {
      const y = Math.round(pad.t + (r / rows) * ph) + 0.5 * hair;
      g.moveTo(pad.l, y);
      g.lineTo(pad.l + pw, y);
    }
    g.stroke();

    g.fillStyle = ink2;
    g.font = `500 10.5px "Public Sans", system-ui, sans-serif`;
    g.textBaseline = "middle";
    g.textAlign = "right";
    for (let r = 0; r < rows; r += Math.max(stepR, Math.ceil(rows / 8)))
      g.fillText(String(r), pad.l - 6, pad.t + ((r + 0.5) / rows) * ph);
    g.textAlign = "center";
    g.textBaseline = "top";
    for (let c = 0; c < cols; c += Math.max(stepC, Math.ceil(cols / 10)))
      g.fillText(String(c), pad.l + ((c + 0.5) / cols) * pw, pad.t + ph + 6);

    if (!s || !fine) return;
    const sx = pw / (FINE_W - 1);
    const sy = ph / (FINE_H - 1);

    // Hypsometric wash: a whisper of sienna that deepens with height.
    g.fillStyle = tint;
    for (let y = 0; y < FINE_H - 1; y++) {
      for (let x = 0; x < FINE_W - 1; x++) {
        const v = fine[y * FINE_W + x]!;
        if (v < 0.05) continue;
        g.globalAlpha = Math.min(1, v * 0.9);
        g.fillRect(pad.l + x * sx, pad.t + y * sy, sx + 0.5, sy + 0.5);
      }
    }
    g.globalAlpha = 1;

    g.strokeStyle = contour;
    g.lineCap = "round";
    for (let i = 1; i < LEVELS; i++) {
      const seg = isoline(fine, i / LEVELS);
      if (!seg.length) continue;
      const index = i % 5 === 0;
      g.lineWidth = index ? 1.6 : 0.9;
      g.globalAlpha = index ? 1 : 0.8;
      g.beginPath();
      for (let k = 0; k < seg.length; k += 2) {
        const [x0, y0] = seg[k]!;
        const [x1, y1] = seg[k + 1]!;
        g.moveTo(pad.l + x0 * sx, pad.t + y0 * sy);
        g.lineTo(pad.l + x1 * sx, pad.t + y1 * sy);
      }
      g.stroke();
    }
    g.globalAlpha = 1;

    // Benchmarks: the hottest expert of each layer.
    if (props.usage && s.rows <= 96) {
      g.fillStyle = survey;
      const cw = pw / cols;
      const rh = ph / s.rows;
      const size = Math.max(3.5, Math.min(6, Math.min(cw, rh) * 0.35));
      for (let r = 0; r < s.rows; r++) {
        let best = -1;
        let max = 0;
        for (let c = 0; c < cols; c++) {
          const v = props.usage[r * cols + c] ?? 0;
          if (v > max) {
            max = v;
            best = c;
          }
        }
        if (best < 0) continue;
        const cx = pad.l + (best + 0.5) * cw;
        const cy = pad.t + (r + 0.5) * rh;
        g.beginPath();
        g.moveTo(cx, cy - size);
        g.lineTo(cx + size * 0.9, cy + size * 0.6);
        g.lineTo(cx - size * 0.9, cy + size * 0.6);
        g.closePath();
        g.fill();
      }
    }
  }

  function render() {
    const s = shape();
    const next = s ? resample(s.grid, s.rows, props.experts) : null;
    cancelAnimationFrame(frame);
    const from = shown;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!next || !from || from.length !== next.length || still) {
      shown = next;
      draw(next);
      return;
    }
    // The one authored motion: new routing raises the terrain into place.
    const start = performance.now();
    const blend = new Float32Array(next.length);
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / 700);
      const e = 1 - Math.pow(1 - t, 4);
      for (let i = 0; i < blend.length; i++) blend[i] = from[i]! + (next[i]! - from[i]!) * e;
      draw(blend);
      if (t < 1) frame = requestAnimationFrame(step);
      else shown = next;
    };
    frame = requestAnimationFrame(step);
  }

  createEffect(
    () => [shape(), props.experts] as const,
    () => untrack(render),
  );

  onSettled(() => {
    const ro = new ResizeObserver(redraw);
    ro.observe(figure);
    const scheme = matchMedia("(prefers-color-scheme: dark)");
    scheme.addEventListener("change", redraw);
    return () => {
      ro.disconnect();
      scheme.removeEventListener("change", redraw);
      cancelAnimationFrame(frame);
    };
  });

  return (
    <section class="terrain" aria-labelledby="terrain-title">
      <h3 id="terrain-title">Expert terrain</h3>
      <figure ref={figure}>
        <canvas ref={canvas} role="img" aria-label={summary()} />
        <span ref={probe} hidden />
      </figure>
      <Show
        when={shape()}
        fallback={
          <p class="small muted">
            Generate a reply and the experts this model routes to rise here, layer by layer.
          </p>
        }
      >
        <div class="legend">
          <span>
            <svg width="18" height="8" aria-hidden="true">
              <path d="M1 6 Q9 0 17 6" fill="none" stroke="var(--contour)" stroke-width="1.6" />
            </svg>
            Contour every 10% of peak routing
          </span>
          <span>
            <svg width="10" height="9" aria-hidden="true">
              <path d="M5 0.5 9.5 8.5H0.5z" fill="var(--survey)" />
            </svg>
            Hottest expert per layer
          </span>
          <span class="num">{props.tokens.toLocaleString()} tokens surveyed</span>
        </div>
      </Show>
    </section>
  );
}

/** Small shared pieces: number formats and the reading cell. */
import { fmt } from "@webfrontier/sdk";
import type { Element } from "solid-js";

export const bytes = (n: number) => (n > 0 ? fmt(n) : "0 B");

export function rate(tps: number): string {
  if (!tps) return "–";
  return tps >= 100
    ? Math.round(tps).toLocaleString()
    : tps >= 10
      ? tps.toFixed(1)
      : tps >= 0.1
        ? tps.toFixed(2)
        : tps.toPrecision(2);
}

export function percent(part: number, whole: number): string {
  return whole > 0 ? `${Math.round((part / whole) * 100)}%` : "–";
}

export function duration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "–";
  if (seconds < 60) return `${Math.ceil(seconds)} s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
}

export const engineName = { colibri: "Colibri", maya: "Maya", native: "Native helper" } as const;

export const engineWhat = {
  colibri: "CPU WebAssembly, SIMD threads, experts cached in RAM",
  maya: "WebAssembly with WebGPU offload and a VRAM expert tier",
  native: "The same engine compiled natively, on this machine's server",
} as const;

/** One fixed cell of the readings grid. `job` picks the map colour that owns the value. */
export function Reading(props: {
  label: string;
  job?: "mem" | "stream" | "route" | "ready" | undefined;
  children: Element;
}) {
  return (
    <div class={props.job}>
      <dt>{props.label}</dt>
      <dd>{props.children}</dd>
    </div>
  );
}

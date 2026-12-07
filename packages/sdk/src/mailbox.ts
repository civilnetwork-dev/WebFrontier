/**
 * A blocking call channel over a SharedArrayBuffer. The engine thread (inside synchronous
 * WebAssembly) calls and waits with Atomics.wait; the host worker serves the call with
 * asynchronous I/O and wakes it.
 */

const STATE = 0;
const OP = 1;
const RESULT = 2;
/** BigInt64 slots for the arguments (pointers past 4 GiB on wasm64). */
const ARGS = 2;

export const op = {
  read: 1,
  gpuAlloc: 2,
  gpuRun: 3,
  gpuFree: 4,
  prefetch: 5,
  gpuLoad: 6,
  gpuSubmit: 7,
  gpuWait: 8,
} as const;
export type Op = (typeof op)[keyof typeof op];

export function createMailbox(): SharedArrayBuffer {
  return new SharedArrayBuffer(64);
}

/** Engine side: run `op` on the host and wait for its result. */
export function call(box: SharedArrayBuffer, code: Op, a: number, b: number): number {
  const i32 = new Int32Array(box);
  const i64 = new BigInt64Array(box);
  i64[ARGS] = BigInt(a);
  i64[ARGS + 1] = BigInt(b);
  Atomics.store(i32, OP, code);
  Atomics.store(i32, STATE, 1);
  Atomics.notify(i32, STATE);
  while (Atomics.load(i32, STATE) === 1) Atomics.wait(i32, STATE, 1);
  return Atomics.load(i32, RESULT);
}

/** Host side: answer calls forever. A handler that throws answers -1. */
export async function serve(
  box: SharedArrayBuffer,
  handler: (code: Op, a: number, b: number) => Promise<number>,
): Promise<never> {
  const i32 = new Int32Array(box);
  const i64 = new BigInt64Array(box);
  for (;;) {
    while (Atomics.load(i32, STATE) !== 1) {
      const w = Atomics.waitAsync?.(i32, STATE, 0);
      if (w?.async) await w.value;
      else if (!w) await new Promise((r) => setTimeout(r, 0));
    }
    let result: number;
    try {
      result = await handler(Atomics.load(i32, OP) as Op, Number(i64[ARGS]), Number(i64[ARGS + 1]));
    } catch (e) {
      console.error(e);
      result = -1;
    }
    Atomics.store(i32, RESULT, result);
    Atomics.store(i32, STATE, 0);
    Atomics.notify(i32, STATE);
  }
}

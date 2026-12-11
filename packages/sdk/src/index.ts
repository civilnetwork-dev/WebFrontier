/**
 * @webfrontier/sdk: run frontier MoE models locally in the browser.
 *
 * ```ts
 * import { Session } from "@webfrontier/sdk";
 * const s = await Session.open({ source: { kind: "hf", repo: "Qwen/Qwen3-30B-A3B" } });
 * for await (const text of s.chat([{ role: "user", content: "Hi!" }])) console.info(text);
 * ```
 */
export * from "./types.ts";
export { catalog, supportedFamilies, type CatalogEntry } from "./catalog.ts";
export {
  Session,
  planFor,
  type OpenOptions,
  type GenerateOptions,
  type TurnResult,
} from "./session.ts";
export {
  detectNative,
  estimate,
  fmt,
  plan,
  probeHardware,
  profileModel,
  type Estimate,
  type Hardware,
  type ModelProfile,
  type NativeInfo,
  type Plan,
  type Preferences,
} from "./router.ts";
export { openReader, listHf, isModelFile, setHfToken, type Reader, type Range } from "./sources.ts";
export {
  download,
  modelId,
  pickFolder,
  rateMeter,
  type Destination,
  type DownloadOptions,
} from "./download.ts";
export {
  clearRangeCache,
  deleteModel,
  ensurePermission,
  getHandle,
  listModels,
  requestPersistence,
  storageStatus,
  type StorageStatus,
  type StoredModel,
} from "./storage.ts";
export { listNativeModels, openNative, type NativeModel } from "./native.ts";
export { Tokenizer } from "./tokenizer.ts";
export { ChatTemplate, TemplateError } from "./template.ts";
export type { Backend, EngineInfo, GenerateRequest, GenerateResult } from "./backend.ts";

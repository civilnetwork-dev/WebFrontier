//! The Zig library: parallel positional reads, and the engine core's `wf_*` ABI.

use std::ffi::c_int;

#[repr(C)]
struct Req {
    file: u32,
    pad: u32,
    offset: u64,
    len: u64,
    dst: u64,
}

/// Sampler parameters (engines/core/src/sampler.zig `Params`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub top_k: u32,
    pub penalty_window: u32,
}

/// Engine counters (engines/core/src/abi.zig `Stats`).
#[repr(C)]
#[derive(Default, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    pub resident_bytes: u64,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_bytes_read: u64,
    pub tokens: u64,
    pub heap_bytes: u64,
    pub gpu_bytes: u64,
}

unsafe extern "C" {
    fn wfd_init();
    fn wfd_open(path: *const u8, len: usize) -> c_int;
    fn wfd_read(reqs: *const Req, n: usize) -> c_int;
    fn wf_open_dir(dir: *const u8, len: usize, threads: u32) -> c_int;
    fn wf_init(opts: *const u8, len: usize) -> c_int;
    fn wf_error(out: *mut u8, cap: usize) -> usize;
    fn wf_info(out: *mut u8, cap: usize) -> usize;
    fn wf_forward(token: u32, pos: u32) -> c_int;
    fn wf_sample(p: *const SamplerParams) -> u32;
    fn wf_accept(token: u32);
    fn wf_seed(seed: u64);
    fn wf_reset();
    fn wf_stats(out: *mut Stats);
    fn wf_usage(len: *mut u64) -> *const u32;
}

pub fn init() {
    // SAFETY: called once at startup, before any other call into the library.
    unsafe { wfd_init() }
}

/// Open a file for `read`; returns its handle.
pub fn open(path: &str) -> Option<u32> {
    // SAFETY: the pointer and length describe a live UTF-8 string.
    let h = unsafe { wfd_open(path.as_ptr(), path.len()) };
    u32::try_from(h).ok()
}

/// Read `(handle, offset, len)` spans back to back into `buf`, replacing its contents.
pub fn read_into(spans: &[(u32, u64, u64)], buf: &mut Vec<u8>) -> bool {
    let Ok(total) = usize::try_from(spans.iter().map(|s| s.2).sum::<u64>()) else {
        return false;
    };
    buf.clear();
    buf.reserve(total);
    let mut at = buf.as_mut_ptr() as u64;
    let reqs: Vec<Req> = spans
        .iter()
        .map(|&(file, offset, len)| {
            let r = Req {
                file,
                pad: 0,
                offset,
                len,
                dst: at,
            };
            at += len;
            r
        })
        .collect();
    // SAFETY: every request writes inside `buf`'s capacity; on success all bytes are set.
    unsafe {
        if wfd_read(reqs.as_ptr(), reqs.len()) != 0 {
            return false;
        }
        buf.set_len(total);
    }
    true
}

fn last_error() -> String {
    let mut b = [0u8; 256];
    // SAFETY: the engine writes at most `cap` bytes.
    let n = unsafe { wf_error(b.as_mut_ptr(), b.len()) };
    String::from_utf8_lossy(&b[..n.min(b.len())]).into_owned()
}

/// The native engine. Not thread-safe: the server keeps it behind a mutex.
pub struct Engine;

impl Engine {
    pub fn load(dir: &str, opts_json: &str, threads: u32) -> Result<Engine, String> {
        // SAFETY: pointers and lengths describe live strings.
        unsafe {
            if wf_open_dir(dir.as_ptr(), dir.len(), threads) != 0
                || wf_init(opts_json.as_ptr(), opts_json.len()) != 0
            {
                return Err(last_error());
            }
        }
        Ok(Engine)
    }

    pub fn info(&self) -> String {
        let mut b = vec![0u8; 1024];
        // SAFETY: the engine writes at most `cap` bytes.
        let n = unsafe { wf_info(b.as_mut_ptr(), b.len()) };
        b.truncate(n);
        String::from_utf8_lossy(&b).into_owned()
    }

    pub fn forward(&mut self, token: u32, pos: u32) -> Result<(), String> {
        // SAFETY: plain call into the loaded engine.
        if unsafe { wf_forward(token, pos) } != 0 {
            Err(last_error())
        } else {
            Ok(())
        }
    }

    pub fn sample(&mut self, p: &SamplerParams) -> u32 {
        // SAFETY: `p` outlives the call.
        unsafe { wf_sample(p) }
    }

    pub fn accept(&mut self, token: u32) {
        // SAFETY: plain call into the loaded engine.
        unsafe { wf_accept(token) }
    }

    pub fn seed(&mut self, seed: u64) {
        // SAFETY: plain call into the loaded engine.
        unsafe { wf_seed(seed) }
    }

    pub fn reset(&mut self) {
        // SAFETY: plain call into the loaded engine.
        unsafe { wf_reset() }
    }

    pub fn stats(&self) -> Stats {
        let mut s = Stats::default();
        // SAFETY: `s` is a valid out-pointer of the engine's layout.
        unsafe { wf_stats(&mut s) };
        s
    }

    pub fn usage(&self) -> Vec<u32> {
        let mut len = 0u64;
        // SAFETY: the engine returns a pointer to `len` counters it owns.
        unsafe {
            let p = wf_usage(&mut len);
            if p.is_null() || len == 0 {
                return Vec::new();
            }
            std::slice::from_raw_parts(p, len as usize).to_vec()
        }
    }
}

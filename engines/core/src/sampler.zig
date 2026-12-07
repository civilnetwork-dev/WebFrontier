//! Next-token sampling: repetition penalty, temperature, top-k, top-p, min-p.
const std = @import("std");

pub const Params = extern struct {
    temperature: f32 = 0,
    top_p: f32 = 1,
    min_p: f32 = 0,
    repetition_penalty: f32 = 1,
    top_k: u32 = 0,
    /// Tokens of the recent context the repetition penalty applies to.
    penalty_window: u32 = 64,
};

pub const Sampler = struct {
    probs: []f32,
    order: []u32,
    rng: std.Random.DefaultPrng,
    recent: [1024]u32 = undefined,
    n_recent: usize = 0,

    pub fn init(gpa: std.mem.Allocator, vocab: usize) !Sampler {
        return .{ .probs = try gpa.alloc(f32, vocab), .order = try gpa.alloc(u32, vocab), .rng = .init(0x5eed) };
    }

    pub fn seed(self: *Sampler, s: u64) void {
        self.rng = .init(s);
    }

    pub fn accept(self: *Sampler, token: u32) void {
        self.recent[self.n_recent % self.recent.len] = token;
        self.n_recent += 1;
    }

    pub fn reset(self: *Sampler) void {
        self.n_recent = 0;
    }

    pub fn sample(self: *Sampler, logits: []const f32, p: Params) u32 {
        const n = logits.len;
        const probs = self.probs[0..n];
        @memcpy(probs, logits);
        if (p.repetition_penalty != 1) {
            const w = @min(@min(self.n_recent, self.recent.len), p.penalty_window);
            for (0..w) |i| {
                const t = self.recent[(self.n_recent - 1 - i) % self.recent.len];
                const v = &probs[t];
                v.* = if (v.* > 0) v.* / p.repetition_penalty else v.* * p.repetition_penalty;
            }
        }
        if (p.temperature <= 0) {
            var best: usize = 0;
            for (probs, 0..) |v, i| if (v > probs[best]) {
                best = i;
            };
            return @intCast(best);
        }
        // Softmax at temperature, then keep candidates sorted by probability.
        var mx: f32 = -std.math.inf(f32);
        for (probs) |v| mx = @max(mx, v);
        var sum: f32 = 0;
        for (probs) |*v| {
            v.* = @exp((v.* - mx) / p.temperature);
            sum += v.*;
        }
        const order = self.order[0..n];
        for (order, 0..) |*o, i| o.* = @intCast(i);
        const Ctx = struct {
            pr: []const f32,
            fn lessThan(c: @This(), a: u32, b: u32) bool {
                return c.pr[a] > c.pr[b];
            }
        };
        // Only the head of the distribution matters: partially order the top candidates.
        const k = if (p.top_k > 0) @min(p.top_k, n) else @min(n, 1024);
        partialSort(order, k, Ctx{ .pr = probs });
        var keep: usize = k;
        const top = probs[order[0]];
        var cum: f32 = 0;
        for (order[0..k], 0..) |t, i| {
            const pv = probs[t] / sum;
            if (p.min_p > 0 and probs[t] < p.min_p * top) {
                keep = @max(i, 1);
                break;
            }
            cum += pv;
            if (cum >= p.top_p) {
                keep = i + 1;
                break;
            }
        }
        var total: f32 = 0;
        for (order[0..keep]) |t| total += probs[t];
        var r = self.rng.random().float(f32) * total;
        for (order[0..keep]) |t| {
            r -= probs[t];
            if (r <= 0) return t;
        }
        return order[keep - 1];
    }
};

fn partialSort(items: []u32, k: usize, ctx: anytype) void {
    // Selection of the k best by a bounded insertion: k is small next to the vocabulary.
    var heap_len: usize = 0;
    for (items) |it| {
        if (heap_len < k) {
            var j = heap_len;
            items[j] = it;
            while (j > 0 and ctx.lessThan(items[j], items[j - 1])) : (j -= 1) std.mem.swap(u32, &items[j], &items[j - 1]);
            heap_len += 1;
        } else if (ctx.lessThan(it, items[k - 1])) {
            var j = k - 1;
            items[j] = it;
            while (j > 0 and ctx.lessThan(items[j], items[j - 1])) : (j -= 1) std.mem.swap(u32, &items[j], &items[j - 1]);
        }
    }
}

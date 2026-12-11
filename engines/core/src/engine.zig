//! An engine instance: index the model's files, pick the family, decode tokens, sample.
const std = @import("std");
const host = @import("host.zig");
const index = @import("index.zig");
const model = @import("model.zig");
const sampler = @import("sampler.zig");
const gpu = @import("gpu.zig");
const pager = @import("pager.zig");
const qwen3_moe = @import("families/qwen3_moe.zig");
const qwen3_5_moe = @import("families/qwen3_5_moe.zig");
const deepseek_v4 = @import("families/deepseek_v4.zig");
const glm_moe_dsa = @import("families/glm_moe_dsa.zig");
const glm5_next = @import("families/glm5_next.zig");
const inkling2 = @import("families/inkling2.zig");
const hy_v4 = @import("families/hy_v4.zig");
const ergo = @import("families/ergo.zig");
const minimax_m2 = @import("families/minimax_m2.zig");
const minimax = @import("families/minimax.zig");
const minimax_m3 = @import("families/minimax_m3.zig");
const qwen4 = @import("families/qwen4.zig");
const hy_v4_flash = @import("families/hy_v4_flash.zig");

pub const Family = union(enum) {
    qwen3_moe: *qwen3_moe.Qwen3Moe,
    qwen3_5_moe: *qwen3_5_moe.Qwen3_5Moe,
    deepseek_v4: *deepseek_v4.DeepseekV4,
    glm_moe_dsa: *glm_moe_dsa.GlmMoeDsa,
    glm5_next: *glm5_next.Glm5Next,
    inkling2: *inkling2.Inkling2,
    hy_v4: *hy_v4.HyV4,
    ergo: *ergo.Ergo,
    minimax_m2: *minimax_m2.MiniMaxM2,
    minimax: *minimax.MiniMax,
    minimax_m3: *minimax_m3.MiniMaxM3,
    qwen4: *qwen4.Qwen4,
    hy_v4_flash: *hy_v4_flash.HyV4Flash,

    /// transformers `model_type`s (and GGUF `general.architecture`s) of each family.
    pub const names = .{
        .{ "qwen3_moe", "qwen3moe" },
        .{ "qwen3_5_moe", "qwen3_5_moe_text", "qwen35moe", "qwen3_next", "qwen3next", "qwen3_5", "qwen3_5_text", "qwen35" },
        .{ "deepseek_v4", "deepseek4", "deepseek_v41", "deepseek_v41_text", "deepseek41" },
        .{ "glm_moe_dsa", "glm-dsa", "glm5" },
        .{ "glm5_next", "glm5_next_text", "glm5next", "glm5-next" },
        .{ "inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text" },
        .{ "hy_v4", "hyv4", "hy_v4_vl", "hy_v4_vl_text" },
        .{"ergo"},
        .{ "minimax_m2", "minimax-m2" },
        .{ "minimax", "minimax_text_01", "minimax_m1" },
        .{ "minimax_m3_vl", "minimax_m3_vl_text", "minimax_m3" },
        .{ "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text" },
        .{ "hy_v4_flash", "hy_v4_flash_text" },
    };

    fn load(kind: []const u8, m: *model.Model) !Family {
        const info = @typeInfo(Family).@"union";
        inline for (info.field_names, info.field_types, names) |fname, ftype, n| {
            inline for (n) |alias| if (std.mem.eql(u8, kind, alias)) {
                const T = @typeInfo(ftype).pointer.child;
                return @unionInit(Family, fname, try T.load(m));
            };
        }
        host.log(.err, "unsupported model type {s}", .{kind});
        return error.UnsupportedModel;
    }

    /// Clear per-sequence state that position overwrites do not reset (recurrent states).
    pub fn reset(self: Family) void {
        switch (self) {
            inline else => |f| if (@hasDecl(@TypeOf(f.*), "reset")) f.reset(),
        }
    }

    pub fn forward(self: Family, token: u32, pos: usize, logits: []f32) !void {
        switch (self) {
            inline else => |f| try f.forward(token, pos, logits),
        }
    }
};

pub const Engine = struct {
    m: *model.Model,
    family: Family,
    kind: []const u8,
    vocab: usize,
    logits: []f32,
    sampler: sampler.Sampler,

    pub fn init(gpa: std.mem.Allocator, opts: model.Options) !*Engine {
        gpu.budget = opts.gpu_bytes;
        pager.init(opts.page_bytes);
        const idx = try index.open(gpa);
        const m = try gpa.create(model.Model);
        const cfg_value = idx.config orelse return error.MissingConfig;
        m.* = .{ .gpa = gpa, .idx = idx, .cfg = .init(cfg_value), .opts = opts };
        const kind = m.cfg.str("model_type") orelse return error.MissingConfig;
        const e = try gpa.create(Engine);
        const vocab = m.cfg.usize_("vocab_size", 0);
        e.* = .{
            .m = m,
            .family = try Family.load(kind, m),
            .kind = kind,
            .vocab = vocab,
            .logits = try gpa.alloc(f32, vocab),
            .sampler = try .init(gpa, vocab),
        };
        try pager.ready(gpa);
        if (pager.total > 0) host.log(.info, "{d} MB of weights every token uses do not fit in memory: each token reads them again", .{pager.total >> 20});
        return e;
    }

    /// Run one token at `pos`; the logits for the next position land in `self.logits`.
    pub fn forward(self: *Engine, token: u32, pos: usize) !void {
        if (pos >= self.m.opts.max_ctx) return error.ContextFull;
        if (token >= self.vocab) return error.BadToken;
        pager.begin();
        try self.family.forward(token, pos, self.logits);
        if (pager.failed) return error.HostRead;
        self.m.stats.tokens += 1;
        if (gpu.enabled and (self.m.stats.tokens % 16 == 0 or (self.m.stats.tokens % 4 == 0 and gpu.used + self.m.experts.slot_bytes <= gpu.budget)))
            try self.m.experts.promote(&self.m.stats);
    }
};

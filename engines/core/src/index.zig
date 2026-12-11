//! Tensor index over a model's files: GGUF (single or split) and safetensors (single or
//! sharded). Headers are read through the host; tensor bytes stay where they are until
//! the engine asks for them.
const std = @import("std");
const host = @import("host.zig");
const DType = @import("quant.zig").DType;

pub const TensorInfo = struct {
    dtype: DType,
    /// GGUF order: ne[0] is the innermost (contiguous) dimension.
    ne: [4]u64 = .{ 1, 1, 1, 1 },
    n_dims: u8,
    file: u32,
    offset: u64,
    nbytes: u64,
    /// The scales of a split-scale tensor (dtype.isSplit()), stored as their own tensor.
    scale: ?Part = null,

    pub const Part = struct { file: u32, offset: u64, nbytes: u64 };

    pub fn rows(self: TensorInfo) u64 {
        return self.ne[1] * self.ne[2] * self.ne[3];
    }
};

pub const Index = struct {
    gpa: std.mem.Allocator,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    /// GGUF key-values, or the safetensors `__metadata__`, as JSON values.
    meta: std.json.ObjectMap,
    /// config.json when the model has one (safetensors checkpoints).
    config: ?std.json.Value = null,
    format: enum { gguf, safetensors } = .safetensors,

    pub fn get(self: *const Index, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn put(self: *Index, name: []const u8, info: TensorInfo) !void {
        try self.tensors.put(self.gpa, try self.gpa.dupe(u8, name), info);
    }
};

/// Reads a file's header through the host in growing chunks.
const Reader = struct {
    gpa: std.mem.Allocator,
    file: host.File,
    buf: []u8 = &.{},
    pos: usize = 0,

    fn need(self: *Reader, n: usize) ![]const u8 {
        if (self.pos + n > self.buf.len) {
            const want = @min(self.file.size, @max(self.pos + n, self.buf.len * 2, 1 << 20));
            if (self.pos + n > want) return error.TruncatedHeader;
            const old = self.buf.len;
            self.buf = try self.gpa.realloc(self.buf, want);
            try host.readInto(self.file.index, old, self.buf[old..]);
        }
        defer self.pos += n;
        return self.buf[self.pos..][0..n];
    }

    fn int(self: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try self.need(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn str(self: *Reader) ![]const u8 {
        const n = try self.int(u64);
        return self.need(@intCast(n));
    }
};

pub fn open(gpa: std.mem.Allocator) !Index {
    var idx: Index = .{ .gpa = gpa, .meta = .empty };
    const files = try host.files(gpa);
    for (files) |f| {
        if (std.mem.endsWith(u8, f.name, ".gguf")) {
            idx.format = .gguf;
            try readGguf(&idx, f);
        } else if (std.mem.endsWith(u8, f.name, ".safetensors")) {
            try readSafetensors(&idx, f);
        } else if (std.mem.eql(u8, std.fs.path.basename(f.name), "config.json") and
            // The repo root's wins: subfolders hold other configs (DeepSeek's inference/config.json).
            (idx.config == null or std.mem.indexOfScalar(u8, f.name, '/') == null))
        {
            const bytes = try gpa.alloc(u8, @intCast(f.size));
            try host.readInto(f.index, 0, bytes);
            idx.config = try std.json.parseFromSliceLeaky(std.json.Value, gpa, bytes, .{});
        }
    }
    if (idx.tensors.count() == 0) return error.NoWeights;
    try attachScales(&idx);
    if (idx.format == .gguf) try ggufToHf(&idx);
    try aliasLanguageModel(&idx);
    return idx;
}

/// Multimodal checkpoints nest the text model under `model.language_model.` (or, MiniMax M3,
/// `language_model.model.` with `language_model.lm_head`); the families look its tensors up
/// under `model.` and `lm_head`.
fn aliasLanguageModel(idx: *Index) !void {
    const prefixes = [_][2][]const u8{
        .{ "model.language_model.", "model." },
        .{ "language_model.model.", "model." },
        .{ "language_model.lm_head.", "lm_head." },
    };
    var aliases: std.ArrayList(struct { []const u8, TensorInfo }) = .empty;
    var it = idx.tensors.iterator();
    while (it.next()) |e| for (prefixes) |p| if (std.mem.startsWith(u8, e.key_ptr.*, p[0]))
        try aliases.append(idx.gpa, .{ try std.mem.concat(idx.gpa, u8, &.{ p[1], e.key_ptr.*[p[0].len..] }), e.value_ptr.* });
    for (aliases.items) |a| if (idx.get(a[0]) == null) try idx.tensors.put(idx.gpa, a[0], a[1]);
}

/// GGUF checkpoints carry no config.json: build one from the `{arch}.*` keys, and give
/// llama.cpp tensor names their transformers / checkpoint aliases so every family finds them.
fn ggufToHf(idx: *Index) !void {
    const gpa = idx.gpa;
    const arch_v = idx.meta.get("general.architecture") orelse return;
    if (arch_v != .string) return;
    const arch = arch_v.string;
    if (idx.config == null) {
        var cfg: std.json.ObjectMap = .empty;
        try cfg.put(gpa, "model_type", arch_v);
        const keys = [_][2][]const u8{
            .{ "block_count", "num_hidden_layers" },
            .{ "context_length", "max_position_embeddings" },
            .{ "embedding_length", "hidden_size" },
            .{ "feed_forward_length", "intermediate_size" },
            .{ "expert_feed_forward_length", "moe_intermediate_size" },
            .{ "expert_shared_feed_forward_length", "shared_expert_intermediate_size" },
            .{ "expert_count", "num_experts" },
            .{ "expert_count", "num_local_experts" },
            .{ "expert_count", "n_routed_experts" },
            .{ "expert_used_count", "num_experts_per_tok" },
            .{ "expert_weights_norm", "norm_topk_prob" },
            .{ "expert_weights_scale", "routed_scaling_factor" },
            .{ "expert_group_count", "n_group" },
            .{ "expert_group_used_count", "topk_group" },
            .{ "expert_shared_count", "n_shared_experts" },
            .{ "leading_dense_block_count", "first_k_dense_replace" },
            .{ "full_attention_interval", "full_attention_interval" },
            .{ "attention.head_count", "num_attention_heads" },
            .{ "attention.head_count_kv", "num_key_value_heads" },
            .{ "attention.key_length", "head_dim" },
            .{ "attention.value_length", "v_head_dim" },
            .{ "attention.value_length_mla", "v_head_dim" },
            .{ "attention.q_lora_rank", "q_lora_rank" },
            .{ "attention.kv_lora_rank", "kv_lora_rank" },
            .{ "attention.layer_norm_rms_epsilon", "rms_norm_eps" },
            .{ "attention.sliding_window", "sliding_window" },
            .{ "rope.freq_base", "rope_theta" },
            .{ "rope.dimension_count", "rotary_dim" },
            .{ "rope.dimension_count", "qk_rope_head_dim" },
            .{ "ssm.conv_kernel", "linear_conv_kernel_dim" },
            .{ "ssm.state_size", "linear_key_head_dim" },
            .{ "ssm.group_count", "linear_num_key_heads" },
            .{ "ssm.time_step_rank", "linear_num_value_heads" },
            .{ "final_logit_softcapping", "final_logit_softcapping" },
            .{ "vocab_size", "vocab_size" },
        };
        var buf: [128]u8 = undefined;
        for (keys) |k| {
            const v = idx.meta.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ arch, k[0] })) orelse continue;
            if (v != .array) try cfg.put(gpa, k[1], v); // per-layer arrays have no config.json form
        }
        // Derived GGUF keys: partial_rotary_factor, DeltaNet linear_value_head_dim, MLA qk_nope_head_dim.
        const metaInt = struct {
            fn f(meta: std.json.ObjectMap, a: []const u8, k: []const u8) ?i64 {
                var mb: [128]u8 = undefined;
                const v = meta.get(std.fmt.bufPrint(&mb, "{s}.{s}", .{ a, k }) catch return null) orelse return null;
                return if (v == .integer) v.integer else null;
            }
        }.f;
        if (metaInt(idx.meta, arch, "ssm.inner_size")) |inner| {
            if (metaInt(idx.meta, arch, "ssm.time_step_rank")) |nv| if (nv > 0)
                try cfg.put(gpa, "linear_value_head_dim", .{ .integer = @divTrunc(inner, nv) });
        }
        if (metaInt(idx.meta, arch, "rope.dimension_count")) |rot| {
            if (metaInt(idx.meta, arch, "attention.key_length")) |hd| if (hd > 0 and rot > 0 and rot < hd)
                try cfg.put(gpa, "partial_rotary_factor", .{ .float = @as(f64, @floatFromInt(rot)) / @as(f64, @floatFromInt(hd)) });
            if (metaInt(idx.meta, arch, "attention.key_length_mla")) |mla| if (mla > rot)
                try cfg.put(gpa, "qk_nope_head_dim", .{ .integer = mla - rot });
        } else if (metaInt(idx.meta, arch, "attention.key_length_mla")) |mla| {
            try cfg.put(gpa, "qk_nope_head_dim", .{ .integer = mla });
        }
        // llama.cpp renormalizes the chosen experts' weights unless the file says otherwise.
        if (cfg.get("norm_topk_prob") == null) try cfg.put(gpa, "norm_topk_prob", .{ .bool = true });
        if (cfg.get("vocab_size") == null) if (idx.get("token_embd.weight")) |t|
            try cfg.put(gpa, "vocab_size", .{ .integer = @intCast(t.ne[1]) });
        if (idx.meta.get("tokenizer.ggml.eos_token_id")) |v| try cfg.put(gpa, "eos_token_id", v);
        idx.config = .{ .object = cfg };
    }

    const is_dsv4 = std.mem.eql(u8, arch, "deepseek4") or std.mem.eql(u8, arch, "deepseek41");
    const globals_hf = [_][2][]const u8{
        .{ "token_embd.weight", "model.embed_tokens.weight" },
        .{ "output_norm.weight", "model.norm.weight" },
        .{ "output.weight", "lm_head.weight" },
    };
    const globals_dsv4 = [_][2][]const u8{
        .{ "token_embd.weight", "embed.weight" },
        .{ "output_norm.weight", "norm.weight" },
        .{ "output.weight", "head.weight" },
        .{ "output_hc_fn.weight", "hc_head_fn" },
        .{ "output_hc_base.weight", "hc_head_base" },
        .{ "output_hc_scale.weight", "hc_head_scale" },
    };
    const layer_hf = [_][2][]const u8{
        .{ "attn_norm.weight", "input_layernorm.weight" },
        .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
        .{ "post_attention_norm.weight", "post_attention_layernorm.weight" },
        .{ "attn_q.weight", "self_attn.q_proj.weight" },
        .{ "attn_q.bias", "self_attn.q_proj.bias" },
        .{ "attn_k.weight", "self_attn.k_proj.weight" },
        .{ "attn_k.bias", "self_attn.k_proj.bias" },
        .{ "attn_v.weight", "self_attn.v_proj.weight" },
        .{ "attn_v.bias", "self_attn.v_proj.bias" },
        .{ "attn_output.weight", "self_attn.o_proj.weight" },
        .{ "attn_output.bias", "self_attn.o_proj.bias" },
        .{ "attn_q_norm.weight", "self_attn.q_norm.weight" },
        .{ "attn_k_norm.weight", "self_attn.k_norm.weight" },
        // DeltaNet / Qwen3.5 / Qwen3.8 / MiniMax linear attention
        .{ "attn_qkv.weight", "linear_attn.in_proj_qkv.weight" },
        .{ "attn_qkv.weight", "self_attn.qkv_proj.weight" },
        .{ "attn_gate.weight", "linear_attn.in_proj_z.weight" },
        .{ "attn_gate.weight", "self_attn.gate_proj.weight" },
        .{ "ssm_alpha.weight", "linear_attn.in_proj_a.weight" },
        .{ "ssm_beta.weight", "linear_attn.in_proj_b.weight" },
        .{ "ssm_beta.weight", "self_attn.b_proj.weight" },
        .{ "ssm_out.weight", "linear_attn.out_proj.weight" },
        .{ "ssm_conv1d.weight", "linear_attn.conv1d.weight" },
        .{ "ssm_conv1d_q.weight", "self_attn.q_conv1d.weight" },
        .{ "ssm_conv1d_k.weight", "self_attn.k_conv1d.weight" },
        .{ "ssm_conv1d_v.weight", "self_attn.v_conv1d.weight" },
        .{ "ssm_dt.bias", "linear_attn.dt_bias" },
        .{ "ssm_dt.bias", "self_attn.dt_bias" },
        .{ "ssm_dt", "linear_attn.dt_bias" },
        .{ "ssm_a", "linear_attn.A_log" },
        .{ "ssm_a", "self_attn.A_log" },
        .{ "ssm_norm.weight", "linear_attn.norm.weight" },
        .{ "ssm_norm.weight", "self_attn.o_norm.weight" },
        .{ "ssm_f_a.weight", "self_attn.f_a_proj.weight" },
        .{ "ssm_f_b.weight", "self_attn.f_b_proj.weight" },
        .{ "ssm_g_a.weight", "self_attn.g_a_proj.weight" },
        .{ "ssm_g_b.weight", "self_attn.g_b_proj.weight" },
        // MLA + DSA indexer + hyper-connections (GLM-5, GLM-5.3, Hy4)
        .{ "attn_q_a.weight", "self_attn.q_a_proj.weight" },
        .{ "attn_q_a.bias", "self_attn.q_a_proj.bias" },
        .{ "attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight" },
        .{ "attn_q_b.weight", "self_attn.q_b_proj.weight" },
        .{ "attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight" },
        .{ "attn_kv_a_mqa.bias", "self_attn.kv_a_proj_with_mqa.bias" },
        .{ "attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight" },
        .{ "attn_kv_b.weight", "self_attn.kv_b_proj.weight" },
        .{ "attn_k_b.weight", "self_attn.k_b_proj.weight" },
        .{ "attn_v_b.weight", "self_attn.v_b_proj.weight" },
        .{ "indexer.attn_q_b.weight", "self_attn.indexer.wq_b.weight" },
        .{ "indexer.attn_k.weight", "self_attn.indexer.wk.weight" },
        .{ "indexer.proj.weight", "self_attn.indexer.weights_proj.weight" },
        .{ "indexer.k_norm.weight", "self_attn.indexer.k_norm.weight" },
        .{ "indexer.k_norm.bias", "self_attn.indexer.k_norm.bias" },
        .{ "indexer_compressor_ape.weight", "self_attn.indexer.index_kpool_compress_ape" },
        .{ "indexer_compressor_gate.weight", "self_attn.indexer.index_kpool_compress_gate" },
        .{ "hc_attn_fn.weight", "hc_attn_fn" },
        .{ "hc_attn_base.weight", "hc_attn_base" },
        .{ "hc_attn_scale.weight", "hc_attn_scale" },
        .{ "hc_ffn_fn.weight", "hc_ffn_fn" },
        .{ "hc_ffn_base.weight", "hc_ffn_base" },
        .{ "hc_ffn_scale.weight", "hc_ffn_scale" },
        // MoE / FFN (both mlp.* and block_sparse_moe.*, singular and plural shared experts)
        .{ "ffn_gate_inp.weight", "mlp.gate.weight" },
        .{ "ffn_gate_inp.weight", "block_sparse_moe.gate.weight" },
        .{ "exp_probs_b.bias", "mlp.gate.e_score_correction_bias" },
        .{ "exp_probs_b.bias", "block_sparse_moe.e_score_correction_bias" },
        .{ "exp_probs_b", "mlp.gate.e_score_correction_bias" },
        .{ "exp_probs_b", "block_sparse_moe.e_score_correction_bias" },
        .{ "ffn_gate.weight", "mlp.gate_proj.weight" },
        .{ "ffn_up.weight", "mlp.up_proj.weight" },
        .{ "ffn_down.weight", "mlp.down_proj.weight" },
        .{ "ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight" },
        .{ "ffn_gate_shexp.weight", "mlp.shared_experts.gate_proj.weight" },
        .{ "ffn_gate_shexp.weight", "block_sparse_moe.shared_experts.gate_proj.weight" },
        .{ "ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight" },
        .{ "ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight" },
        .{ "ffn_up_shexp.weight", "block_sparse_moe.shared_experts.up_proj.weight" },
        .{ "ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight" },
        .{ "ffn_down_shexp.weight", "mlp.shared_experts.down_proj.weight" },
        .{ "ffn_down_shexp.weight", "block_sparse_moe.shared_experts.down_proj.weight" },
        .{ "ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight" },
        .{ "ffn_gate_up_exps.weight", "mlp.experts.gate_up_proj" },
        .{ "ffn_down_exps.weight", "mlp.experts.down_proj" },
    };
    const layer_dsv4 = [_][2][]const u8{
        .{ "hc_attn_fn.weight", "hc_attn_fn" },
        .{ "hc_attn_base.weight", "hc_attn_base" },
        .{ "hc_attn_scale.weight", "hc_attn_scale" },
        .{ "hc_ffn_fn.weight", "hc_ffn_fn" },
        .{ "hc_ffn_base.weight", "hc_ffn_base" },
        .{ "hc_ffn_scale.weight", "hc_ffn_scale" },
        .{ "attn_sinks.weight", "attn.attn_sink" },
        .{ "attn_q_a.weight", "attn.wq_a.weight" },
        .{ "attn_q_b.weight", "attn.wq_b.weight" },
        .{ "attn_q_a_norm.weight", "attn.q_norm.weight" },
        .{ "attn_kv.weight", "attn.wkv.weight" },
        .{ "attn_kv_a_norm.weight", "attn.kv_norm.weight" },
        .{ "attn_output_a.weight", "attn.wo_a.weight" },
        .{ "attn_output_b.weight", "attn.wo_b.weight" },
        .{ "attn_compressor_ape.weight", "attn.compressor.ape" },
        .{ "attn_compressor_kv.weight", "attn.compressor.wkv.weight" },
        .{ "attn_compressor_gate.weight", "attn.compressor.wgate.weight" },
        .{ "attn_compressor_norm.weight", "attn.compressor.norm.weight" },
        .{ "indexer.attn_q_b.weight", "attn.indexer.wq_b.weight" },
        .{ "indexer.attn_k.weight", "attn.indexer.wk.weight" },
        .{ "indexer.k_norm.weight", "attn.indexer.k_norm.weight" },
        .{ "indexer.proj.weight", "attn.indexer.weights_proj.weight" },
        .{ "indexer_compressor_ape.weight", "attn.indexer.compressor.ape" },
        .{ "indexer_compressor_kv.weight", "attn.indexer.compressor.wkv.weight" },
        .{ "indexer_compressor_gate.weight", "attn.indexer.compressor.wgate.weight" },
        .{ "indexer_compressor_norm.weight", "attn.indexer.compressor.norm.weight" },
        .{ "attn_norm.weight", "attn_norm.weight" },
        .{ "ffn_norm.weight", "ffn_norm.weight" },
        .{ "ffn_gate_inp.weight", "ffn.gate.weight" },
        .{ "exp_probs_b.bias", "ffn.gate.bias" },
        .{ "ffn_gate_tid2eid.weight", "ffn.gate.tid2eid" },
        .{ "ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight" },
        .{ "ffn_down_shexp.weight", "ffn.shared_experts.w2.weight" },
        .{ "ffn_up_shexp.weight", "ffn.shared_experts.w3.weight" },
    };
    const globals: []const [2][]const u8 = if (is_dsv4) &globals_dsv4 else &globals_hf;
    const layer_map: []const [2][]const u8 = if (is_dsv4) &layer_dsv4 else &layer_hf;
    const layer_pre: []const u8 = if (is_dsv4) "layers." else "model.layers.";
    var aliases: std.ArrayList(struct { []const u8, TensorInfo }) = .empty;
    var it = idx.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        for (globals) |g| if (std.mem.eql(u8, name, g[0])) try aliases.append(gpa, .{ g[1], e.value_ptr.* });
        // blk.{N}.{rest} (supports 3-part names like blk.0.ssm_a and multi-dot names like blk.0.indexer.attn_q_b.weight)
        if (!std.mem.startsWith(u8, name, "blk.")) continue;
        const after_blk = name["blk.".len..];
        const dot = std.mem.indexOfScalar(u8, after_blk, '.') orelse continue;
        const n = after_blk[0..dot];
        const rest = after_blk[dot + 1 ..];
        for (layer_map) |l| if (std.mem.eql(u8, rest, l[0])) {
            const alias = try std.fmt.allocPrint(gpa, "{s}{s}.{s}", .{ layer_pre, n, l[1] });
            try aliases.append(gpa, .{ alias, e.value_ptr.* });
        };
    }
    for (aliases.items) |a| if (idx.get(a[0]) == null) try idx.put(a[0], a[1]);
}

/// Pair quantized tensors with their separately stored scales: `X_scale` (MXFP4 experts,
/// NVFP4/MXFP8 `*_weight_scale`), `X.scale` for `X.weight` (E8M0) and `X.weight_scale_inv`
/// (f32 128x128 blocks). The base tensor becomes a split dtype with logical columns.
fn attachScales(idx: *Index) !void {
    const suffixes = [_]struct { s: []const u8, base: []const u8 }{
        .{ .s = "_scale_inv", .base = "" },
        .{ .s = "_scale", .base = "" },
        .{ .s = ".scale", .base = ".weight" },
    };
    var it = idx.tensors.iterator();
    var buf: [512]u8 = undefined;
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const sc = e.value_ptr.*;
        for (suffixes) |sf| {
            if (!std.mem.endsWith(u8, name, sf.s)) continue;
            const stem = name[0 .. name.len - sf.s.len];
            const base_name = std.fmt.bufPrint(&buf, "{s}{s}", .{ stem, sf.base }) catch break;
            const base = idx.tensors.getPtr(base_name) orelse break;
            if (base.scale != null) break;
            const fp4 = base.dtype == .u8 or base.dtype == .i8;
            if (!fp4 and base.dtype != .f8) break;
            const cols = if (fp4) base.ne[0] * 2 else base.ne[0];
            const rows = base.ne[1];
            // Same rows: a scale per group of columns; else a scale per 128x128 block.
            const blocked = sc.ne[1] != rows or (sc.n_dims == 1);
            const group = cols / @max(sc.ne[0], 1);
            const dt: DType = if (fp4 and sc.dtype == .f8 and group == 16) .nv4 else if (fp4 and group == 32) .mx4 else if (!fp4 and !blocked and group == 32) .mx8 else if (!fp4 and blocked and sc.dtype == .f32) .f8b else if (!fp4 and blocked and sc.dtype == .e8m0 and sc.ne[0] == (cols + 31) / 32 and sc.ne[1] == (rows + 31) / 32) .f8be32 else if (!fp4 and blocked) .f8be else break;
            base.dtype = dt;
            base.ne[0] = cols;
            base.scale = .{ .file = sc.file, .offset = sc.offset, .nbytes = sc.nbytes };
            break;
        }
    }
}

fn readSafetensors(idx: *Index, f: host.File) !void {
    var r: Reader = .{ .gpa = idx.gpa, .file = f };
    const n = try r.int(u64);
    const json = try r.need(@intCast(n));
    const base = 8 + n;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, idx.gpa, json, .{});
    var it = root.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) {
            if (e.value_ptr.* == .object) {
                var mi = e.value_ptr.object.iterator();
                while (mi.next()) |m| try idx.meta.put(idx.gpa, m.key_ptr.*, m.value_ptr.*);
            }
            continue;
        }
        const o = e.value_ptr.object;
        const dt = o.get("dtype").?.string;
        const dtype = safetensorsDType(dt) orelse continue;
        const shape = o.get("shape").?.array.items;
        const offs = o.get("data_offsets").?.array.items;
        var info: TensorInfo = .{ .dtype = dtype, .n_dims = @intCast(@min(shape.len, 4)), .file = f.index, .offset = base + @as(u64, @intCast(offs[0].integer)), .nbytes = @intCast(offs[1].integer - offs[0].integer) };
        // ne[0] is the innermost dim; dims past the fourth fold into ne[3] (e.g. conv3d kernels).
        for (shape, 0..) |d, i| {
            const j = @min(shape.len - 1 - i, 3);
            info.ne[j] = if (j == 3) info.ne[3] * @as(u64, @intCast(d.integer)) else @intCast(d.integer);
        }
        if (shape.len == 0) info.n_dims = 1;
        // compressed-tensors' NVFP4/MXFP4 call the packed bytes `weight_packed` (MiniMax M3.1 Flash).
        const name = e.key_ptr.*;
        const packed_fp4 = dtype == .u8 and std.mem.endsWith(u8, name, ".weight_packed");
        try idx.put(if (packed_fp4) name[0 .. name.len - "_packed".len] else name, info);
    }
}

fn safetensorsDType(s: []const u8) ?DType {
    const map = [_]struct { []const u8, DType }{
        .{ "F32", .f32 }, .{ "F16", .f16 }, .{ "BF16", .bf16 }, .{ "I8", .i8 },      .{ "I16", .i16 },
        .{ "I32", .i32 }, .{ "I64", .i64 }, .{ "U8", .u8 },     .{ "F8_E4M3", .f8 }, .{ "F8_E8M0", .e8m0 },
    };
    for (map) |m| if (std.mem.eql(u8, s, m[0])) return m[1];
    return null;
}

fn ggufValue(r: *Reader, gpa: std.mem.Allocator, ty: u32) !std.json.Value {
    return switch (ty) {
        0 => .{ .integer = try r.int(u8) },
        1 => .{ .integer = try r.int(i8) },
        2 => .{ .integer = try r.int(u16) },
        3 => .{ .integer = try r.int(i16) },
        4 => .{ .integer = try r.int(u32) },
        5 => .{ .integer = try r.int(i32) },
        6 => .{ .float = @as(f32, @bitCast(try r.int(u32))) },
        7 => .{ .bool = try r.int(u8) != 0 },
        8 => .{ .string = try gpa.dupe(u8, try r.str()) },
        9 => blk: {
            const et = try r.int(u32);
            const n = try r.int(u64);
            var arr = try std.json.Array.initCapacity(gpa, @intCast(n));
            for (0..@intCast(n)) |_| arr.appendAssumeCapacity(try ggufValue(r, gpa, et));
            break :blk .{ .array = arr };
        },
        10 => .{ .integer = @bitCast(try r.int(u64)) },
        11 => .{ .integer = try r.int(i64) },
        12 => .{ .float = @bitCast(try r.int(u64)) },
        else => error.BadGgufType,
    };
}

fn readGguf(idx: *Index, f: host.File) !void {
    var r: Reader = .{ .gpa = idx.gpa, .file = f };
    if (!std.mem.eql(u8, try r.need(4), "GGUF")) return error.NotGguf;
    const version = try r.int(u32);
    if (version < 2) return error.GgufTooOld;
    const n_tensors = try r.int(u64);
    const n_kv = try r.int(u64);
    var alignment: u64 = 32;
    var skip = false;
    var local_meta: std.ArrayList(struct { []const u8, std.json.Value }) = .empty;
    for (0..@intCast(n_kv)) |_| {
        const key = try idx.gpa.dupe(u8, try r.str());
        const v = try ggufValue(&r, idx.gpa, try r.int(u32));
        if (std.mem.eql(u8, key, "general.alignment")) alignment = @intCast(v.integer);
        if (std.mem.eql(u8, key, "general.architecture") and v == .string) {
            if (std.mem.eql(u8, v.string, "clip") or std.mem.eql(u8, v.string, "dflash")) skip = true;
        }
        try local_meta.append(idx.gpa, .{ key, v });
    }
    if (skip) return;
    for (local_meta.items) |kv| {
        if (!idx.meta.contains(kv[0])) try idx.meta.put(idx.gpa, kv[0], kv[1]);
    }
    const Pending = struct { name: []const u8, info: TensorInfo };
    const pend = try idx.gpa.alloc(Pending, @intCast(n_tensors));
    for (pend) |*p| {
        p.name = try idx.gpa.dupe(u8, try r.str());
        const nd = try r.int(u32);
        var info: TensorInfo = .{ .dtype = undefined, .n_dims = @intCast(nd), .file = f.index, .offset = 0, .nbytes = 0 };
        var count: u64 = 1;
        for (0..nd) |d| {
            info.ne[d] = try r.int(u64);
            count *= info.ne[d];
        }
        info.dtype = @fromBackingInt(@intCast(try r.int(u32)));
        info.offset = try r.int(u64);
        info.nbytes = if (info.dtype.supported()) info.dtype.rowBytes(count) else 0;
        p.* = .{ .name = p.name, .info = info };
    }
    const data_start = std.mem.alignForward(u64, r.pos, alignment);
    for (pend) |p| {
        var info = p.info;
        info.offset += data_start;
        try idx.put(p.name, info);
    }
}

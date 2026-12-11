//! Every family against transformers: decode the oracle prompt token by token and compare
//! the logits of each position with the reference model's.
const std = @import("std");
const core = @import("core");
const options = @import("options");

/// Resident, then experts streamed through a one-layer cache (every router's read-ahead guess
/// runs), then nothing resident: every other matrix read a few rows at a time as well.
fn checkFamily(comptime family: []const u8) !void {
    try check(family, .{});
    try check(family, .{ .expert_cache_bytes = 1 });
    try check(family, .{ .expert_cache_bytes = 1, .dense_cache_bytes = 1, .page_bytes = 1 << 10 });
    try std.testing.expect(core.pager.total > 0);
}

fn check(comptime family: []const u8, opts: core.model.Options) !void {
    const io = std.testing.io;
    const gpa = core.mem.gpa;
    const dir = options.fixtures ++ "/models/" ++ family;
    try core.host_native.open(gpa, io, dir);
    var o = opts;
    o.max_ctx = 64;
    const e = try core.engine.Engine.init(gpa, o);

    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    const ref_bytes = try d.readFileAlloc(io, "logits.f32", gpa, .unlimited);
    const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref_bytes);
    const expect_json = try d.readFileAlloc(io, "expect.json", gpa, .unlimited);
    const expect = try std.json.parseFromSliceLeaky(struct { family: []const u8, tokens: []const u32, vocab: usize }, gpa, expect_json, .{});

    var worst: f32 = 0;
    for (expect.tokens, 0..) |tok, pos| {
        try e.forward(tok, pos);
        const want = ref[pos * expect.vocab ..][0..expect.vocab];
        var scale: f32 = 1e-3;
        for (want) |w| scale = @max(scale, @abs(w));
        for (want, e.logits[0..expect.vocab], 0..) |w, g, i| {
            const err = @abs(w - g) / scale;
            worst = @max(worst, err);
            if (err > 2e-3) {
                std.debug.print("{s} pos {d} logit {d}: want {d} got {d}\n", .{ family, pos, i, w, g });
                return error.LogitMismatch;
            }
        }
    }
    std.debug.print("{s}: {d} positions match (worst relative error {e})\n", .{ family, expect.tokens.len, worst });
}

test "engram hash multipliers match numpy default_rng" {
    const rng = core.npy_rng;
    var o: [4]u64 = undefined;
    try rng.integers(20014, 38170521101387, o[0..3]);
    try std.testing.expectEqualSlices(u64, &.{ 31374787658017, 15213361085587, 9287418799278 }, o[0..3]);
    try rng.integers(1234, 922337203685477580, o[0..2]);
    try std.testing.expectEqualSlices(u64, &.{ 900846531656622843, 350668671091139129 }, o[0..2]);
    try rng.integers((1 << 40) + 7, 4611686018427387, o[0..3]);
    try std.testing.expectEqualSlices(u64, &.{ 3826836511160501, 1177387229190954, 709234494063161 }, o[0..3]);
    // DeepSeek V4.1's layer-1 engram: seed 10007, 99092 compressed ids.
    try rng.hashMultipliers(10007, 99092, &o);
    try std.testing.expectEqualSlices(u64, &.{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 }, &o);
}

test "qwen3_moe" {
    try checkFamily("qwen3_moe");
}

test "streamed experts read ahead" {
    // A cache of top-k slots misses on every sparse layer, so each fetch also guesses the next
    // sparse layer and reads ahead. Guesses must never change the result.
    const before = core.host_native.bytes_prefetched;
    try check("qwen3_moe", .{ .expert_cache_bytes = 1 });
    try std.testing.expect(core.host_native.bytes_prefetched > before);
}

test "qwen3_moe from GGUF" {
    // The same model as GGUF only (webfrontier_oracle.gguf_fixture): config and names come from its metadata.
    try checkFamily("qwen3_moe_gguf");
}

test "qwen3_5_moe" {
    try checkFamily("qwen3_5_moe_text");
}

test "qwen3_5 (dense, multimodal checkpoint)" {
    try checkFamily("qwen3_5");
}

test "hy_v4_vl" {
    try checkFamily("hy_v4_vl");
}

test "minimax_m2" {
    try checkFamily("minimax_m2");
}

test "minimax (lightning attention)" {
    try checkFamily("minimax");
}

test "minimax_m3_vl (block-sparse indexed attention)" {
    try checkFamily("minimax_m3_vl");
}

test "qwen4_moe (hyper-connections, QSA, n-gram PLE)" {
    try checkFamily("qwen4_moe");
}

test "hy_v4_flash" {
    // transformers has Hy4-flash only in an unmerged pull request (#50903), so this fixture may not
    // have been generated.
    var d = std.Io.Dir.cwd().openDir(std.testing.io, options.fixtures ++ "/models/hy_v4_flash", .{}) catch return error.SkipZigTest;
    d.close(std.testing.io);
    try checkFamily("hy_v4_flash");
}

test "deepseek_v4" {
    try checkFamily("deepseek_v4");
}

test "deepseek_v4 as released" {
    // The release's tensor names and config keys, which transformers converts on load.
    try checkFamily("deepseek_v4_release");
}

test "deepseek_v41" {
    // No transformers implementation: this fixture comes from the release's own inference code
    // (uv run python -m webfrontier_oracle.deepseek_v41), so it may not have been generated.
    var d = std.Io.Dir.cwd().openDir(std.testing.io, options.fixtures ++ "/models/deepseek_v41", .{}) catch return error.SkipZigTest;
    d.close(std.testing.io);
    try checkFamily("deepseek_v41");
}

test "glm_moe_dsa" {
    try checkFamily("glm_moe_dsa");
}

test "glm5_next" {
    try checkFamily("glm5_next");
}

test "inkling2" {
    try checkFamily("inkling2");
}

test "inkling2_loop" {
    try checkFamily("inkling2_loop");
}

test "hy_v4" {
    try checkFamily("hy_v4");
}

test "ergo" {
    try checkFamily("ergo");
}

test "ergo as released" {
    try checkFamily("ergo_release");
}

const std = @import("std");

pub fn build(b: *std.Build) void {
    const optimize = b.standardOptimizeOption(.{});
    const target = b.standardTargetOptions(.{});
    const fixtures = b.option([]const u8, "fixtures", "Oracle output directory") orelse "tools/oracle/out";

    const options = b.addOptions();
    options.addOption([]const u8, "fixtures", fixtures);

    const core = b.createModule(.{
        .root_source_file = b.path("engines/core/src/core.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Browser engines: wasm32 everywhere, wasm64 for models whose resident part passes 4 GiB.
    // Zig 0.17-dev's compiler_rt returns i64 from f128 compares on wasm64 where LLVM expects
    // i32, so engine code must not compare f128 values (see wf_init in abi.zig).
    const wasm64 = b.option(bool, "wasm64", "Also build the memory64 engines") orelse true;
    const arches: []const std.Target.Cpu.Arch = if (wasm64) &.{ .wasm32, .wasm64 } else &.{.wasm32};
    for (arches) |arch| {
        const wasm = b.resolveTargetQuery(.{
            .cpu_arch = arch,
            .os_tag = .freestanding,
            .cpu_features_add = std.Target.wasm.featureSet(&.{ .atomics, .bulk_memory, .simd128, .sign_ext, .mutable_globals, .nontrapping_fptoint }),
        });
        const wcore = b.createModule(.{ .root_source_file = b.path("engines/core/src/core.zig"), .target = wasm, .optimize = optimize });
        for ([_][]const u8{ "colibri", "maya" }) |name| {
            const exe = b.addExecutable(.{
                .name = b.fmt("{s}-{s}", .{ name, @tagName(arch) }),
                .root_module = b.createModule(.{
                    .root_source_file = b.path(b.fmt("engines/{s}/src/main.zig", .{name})),
                    .target = wasm,
                    .optimize = optimize,
                    .single_threaded = false,
                    .imports = &.{.{ .name = "core", .module = wcore }},
                }),
            });
            exe.entry = .disabled;
            exe.root_module.export_symbol_names = &.{
                "wf_alloc",       "wf_init",        "wf_error", "wf_info",  "wf_forward", "wf_logits",          "wf_sample",
                "wf_accept",      "wf_seed",        "wf_reset", "wf_stats", "wf_usage",   "wf_prepare_threads", "wf_threads_started",
                "wf_set_threads", "wf_worker_main",
            };
            exe.import_memory = true;
            exe.shared_memory = true;
            exe.import_symbols = true;
            exe.stack_size = 8 << 20;
            exe.max_memory = if (arch == .wasm32) 4 << 30 else 16 << 30;
            b.getInstallStep().dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "wasm" } } }).step);
        }
    }

    // The native library linked into webfrontier-server (Rust): `zig build native`.
    const native_target = b.resolveTargetQuery(if (@import("builtin").os.tag == .windows) .{ .abi = .msvc } else .{});
    const native_core = b.createModule(.{ .root_source_file = b.path("engines/core/src/core.zig"), .target = native_target, .optimize = optimize });
    const native = b.addLibrary(.{
        .name = "webfrontier_native",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = b.path("server/zig/native.zig"),
            .target = native_target,
            .optimize = optimize,
            .imports = &.{.{ .name = "core", .module = native_core }},
        }),
    });
    native.bundle_compiler_rt = false;
    b.step("native", "Build the server's native library").dependOn(&b.addInstallArtifact(native, .{}).step);

    const test_step = b.step("test", "Run engine core tests against the oracle fixtures");
    for ([_][]const u8{ "quant_test", "family_test" }) |name| {
        const mod = b.createModule(.{
            .root_source_file = b.path(b.fmt("engines/core/tests/{s}.zig", .{name})),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "core", .module = core },
                .{ .name = "options", .module = options.createModule() },
            },
        });
        const t = b.addTest(.{ .name = name, .root_module = mod });
        const run = b.addRunArtifact(t);
        run.setCwd(b.path("."));
        test_step.dependOn(&run.step);
    }
}

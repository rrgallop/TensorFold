//! Build targets for Ergo CUDA Stage 1 (`ergo-stage1-check` and `ergo-stage1`).
const std = @import("std");
const tp_build = @import("tp.zig");

pub fn targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    stage: *std.Build.Module,
    nvcc: ?[]const u8,
    strip: ?bool,
) void {
    if (target.result.os.tag != .linux) return;
    const tp_mod = tp_build.module(b, target, optimize, cuda);
    const tp_kernel_mod = tp_build.mailboxModuleForNvcc(b, nvcc);
    const imports: []const std.Build.Module.Import = &.{
        .{ .name = "cuda", .module = cuda },
        .{ .name = "core", .module = core },
        .{ .name = "stage", .module = stage },
        .{ .name = "tp", .module = tp_mod },
        .{ .name = "tp_kernel", .module = tp_kernel_mod },
    };

    const check_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ergo/stage1_check_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = imports,
    });
    const check_exe = b.addExecutable(.{ .name = "ergo-stage1-check", .root_module = check_mod });
    const check_install = b.addInstallArtifact(check_exe, .{});
    b.step("ergo-stage1-check", "Build Ergo Stage 1 CUDA single-vs-TCP split verifier").dependOn(&check_install.step);

    const serve_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ergo/stage1_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = imports,
    });
    const serve_exe = b.addExecutable(.{ .name = "ergo-stage1", .root_module = serve_mod });
    const serve_install = b.addInstallArtifact(serve_exe, .{});
    b.step("ergo-stage1", "Build Ergo Stage 1 CUDA pure-MoE fabric/stage server").dependOn(&serve_install.step);
}

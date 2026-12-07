//! Build script for TensorFold `mlx_tf`:
//! Builds the standalone `mlx_tf` CLI/server binary and `libmlxtf.dylib` C ABI shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });
    const sys_mod = b.createModule(.{
        .root_source_file = b.path("../../zig/src/platform/sys.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const stage_mod = b.createModule(.{
        .root_source_file = b.path("../../zig/src/fabric/stage/stage.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
        },
    });

    const sme2_flags: []const []const u8 = if (target.result.cpu.arch == .aarch64)
        &.{ "-O3", "-march=armv9.2-a+sme2+bf16" }
    else
        &.{"-O3"};
    const ane_flags: []const []const u8 = &.{ "-O3", "-fobjc-arc" };
    const clang_rt_osx: ?[]const u8 = if (target.result.os.tag == .macos and target.result.cpu.arch == .aarch64) blk: {
        const rt_dir = std.mem.trim(u8, b.run(&.{ "clang", "--print-runtime-dir" }), " \r\n\t");
        break :blk b.fmt("{s}/libclang_rt.osx.a", .{rt_dir});
    } else null;

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    exe_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    exe_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| exe_mod.addObjectFile(.{ .cwd_relative = rt });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("CoreML", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    lib_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| lib_mod.addObjectFile(.{ .cwd_relative = rt });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("CoreML", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const oracle_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_pp2_oracle.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    oracle_mod.linkSystemLibrary("objc", .{});
    oracle_mod.linkFramework("Metal", .{});
    oracle_mod.linkFramework("Foundation", .{});
    const oracle_exe = b.addExecutable(.{
        .name = "ergo-pp2-oracle",
        .root_module = oracle_mod,
    });
    const install_oracle = b.addInstallArtifact(oracle_exe, .{});
    const oracle_step = b.step("ergo-pp2-oracle", "Build Ergo PP=2 synthetic fixture generator and FP64 oracle");
    oracle_step.dependOn(&install_oracle.step);

    const stage0_check_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_stage0_check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
            .{ .name = "stage", .module = stage_mod },
        },
    });
    stage0_check_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    stage0_check_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| stage0_check_mod.addObjectFile(.{ .cwd_relative = rt });
    stage0_check_mod.linkSystemLibrary("objc", .{});
    stage0_check_mod.linkFramework("Metal", .{});
    stage0_check_mod.linkFramework("CoreML", .{});
    stage0_check_mod.linkFramework("Foundation", .{});
    stage0_check_mod.linkFramework("ImageIO", .{});
    stage0_check_mod.linkFramework("CoreGraphics", .{});
    stage0_check_mod.linkFramework("CoreFoundation", .{});
    const stage0_check_exe = b.addExecutable(.{
        .name = "ergo-stage0-check",
        .root_module = stage0_check_mod,
    });
    const install_stage0_check = b.addInstallArtifact(stage0_check_exe, .{});
    const stage0_check_step = b.step("ergo-stage0-check", "Build Ergo Stage 0 Metal loopback split checker");
    stage0_check_step.dependOn(&install_stage0_check.step);

    const stage0_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_stage0.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
            .{ .name = "stage", .module = stage_mod },
        },
    });
    stage0_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    stage0_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| stage0_mod.addObjectFile(.{ .cwd_relative = rt });
    stage0_mod.linkSystemLibrary("objc", .{});
    stage0_mod.linkFramework("Metal", .{});
    stage0_mod.linkFramework("CoreML", .{});
    stage0_mod.linkFramework("Foundation", .{});
    stage0_mod.linkFramework("ImageIO", .{});
    stage0_mod.linkFramework("CoreGraphics", .{});
    stage0_mod.linkFramework("CoreFoundation", .{});
    const stage0_exe = b.addExecutable(.{
        .name = "ergo-stage0",
        .root_module = stage0_mod,
    });
    const install_stage0 = b.addInstallArtifact(stage0_exe, .{});
    const stage0_step = b.step("ergo-stage0", "Build Ergo Stage 0 Metal client over fabric/stage TCP");
    stage0_step.dependOn(&install_stage0.step);

    const stage0_serve_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_stage0_serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
            .{ .name = "stage", .module = stage_mod },
        },
    });
    stage0_serve_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    stage0_serve_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| stage0_serve_mod.addObjectFile(.{ .cwd_relative = rt });
    stage0_serve_mod.linkSystemLibrary("objc", .{});
    stage0_serve_mod.linkFramework("Metal", .{});
    stage0_serve_mod.linkFramework("CoreML", .{});
    stage0_serve_mod.linkFramework("Foundation", .{});
    stage0_serve_mod.linkFramework("ImageIO", .{});
    stage0_serve_mod.linkFramework("CoreGraphics", .{});
    stage0_serve_mod.linkFramework("CoreFoundation", .{});
    const stage0_serve_exe = b.addExecutable(.{
        .name = "ergo-stage0-serve",
        .root_module = stage0_serve_mod,
    });
    const install_stage0_serve = b.addInstallArtifact(stage0_serve_exe, .{});
    const stage0_serve_step = b.step("ergo-stage0-serve", "Build Ergo Stage 0 OpenAI HTTP/SSE server over fabric/stage TCP");
    stage0_serve_step.dependOn(&install_stage0_serve.step);

    const test_step = b.step("test", "Run unit tests");

    const test_oracle = b.addTest(.{ .root_module = oracle_mod });
    const run_test_oracle = b.addRunArtifact(test_oracle);
    test_step.dependOn(&run_test_oracle.step);
    const test_oracle_step = b.step("test-ergo-pp2-oracle", "Run Ergo PP=2 oracle unit tests");
    test_oracle_step.dependOn(&run_test_oracle.step);

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_tfq6_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq6.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq6_mod.linkSystemLibrary("objc", .{});
    test_tfq6_mod.linkFramework("Metal", .{});
    test_tfq6_mod.linkFramework("Foundation", .{});
    const test_tfq6 = b.addTest(.{ .root_module = test_tfq6_mod });
    const run_test_tfq6 = b.addRunArtifact(test_tfq6);
    test_step.dependOn(&run_test_tfq6.step);
    const test_tfq6_step = b.step("test-tfq6", "Run TFQ v6 unit and live Metal 4 NAX GPU parity tests");
    test_tfq6_step.dependOn(&run_test_tfq6.step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    test_ergo_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| test_ergo_mod.addObjectFile(.{ .cwd_relative = rt });
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("CoreML", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_dspark_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_dspark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_dspark_mod.addCSourceFile(.{ .file = b.path("src/sme2_bf16.c"), .flags = sme2_flags });
    test_dspark_mod.addCSourceFile(.{ .file = b.path("src/ergo_ane.m"), .flags = ane_flags });
    if (clang_rt_osx) |rt| test_dspark_mod.addObjectFile(.{ .cwd_relative = rt });
    test_dspark_mod.linkSystemLibrary("objc", .{});
    test_dspark_mod.linkFramework("Metal", .{});
    test_dspark_mod.linkFramework("CoreML", .{});
    test_dspark_mod.linkFramework("Foundation", .{});
    const test_dspark = b.addTest(.{ .root_module = test_dspark_mod });
    test_step.dependOn(&b.addRunArtifact(test_dspark).step);
}

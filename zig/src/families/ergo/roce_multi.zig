//! Multirank RoCE relay hook for Ergo CUDA Stage 1 (`cuda.tp_group.Group.multi`).
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const tp = @import("tp");
const tp_kernel = @import("tp_kernel");

const Group = cuda.tp_group.Group;

pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, g: *Group) !void {
    if (comptime builtin.os.tag != .linux) return;
    if (g.world < 3) return;
    const relay_env = std.c.getenv("TF_TP_ROCE_RELAY");
    const backend_env = std.c.getenv("TF_COMM_BACKEND");
    const want_roce = (relay_env != null and std.mem.eql(u8, std.mem.span(relay_env.?), "1")) or
        (backend_env != null and std.mem.eql(u8, std.mem.span(backend_env.?), "roce"));
    if (!want_roce) return;

    const cfg = tp.Config.fromEnvFor(@intCast(g.world), @intCast(g.rank)) catch |err| {
        std.log.warn("rank {d}: ergo roce_multi config error ({s}); keeping NCCL", .{ g.rank, @errorName(err) });
        return;
    };
    var entered = false;
    const w = borrow(gpa, io, d, g, cfg, &entered) catch |err| {
        if (cfg.roce_fallback == .@"error" or (entered and err != error.ProbeMismatch)) return err;
        std.log.warn("rank {d}: ergo roce_multi unavailable ({s}); keeping NCCL", .{ g.rank, @errorName(err) });
        return;
    };
    g.multi = .{ .ctx = w, .fits = fits, .gather = gather, .check = check, .abort = abort, .deinit = deinit };
}

fn borrow(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, g: *const Group, cfg: tp.Config, entered: *bool) !*Wire {
    var owned_img: ?[]align(16) u8 = null;
    defer if (owned_img) |buf| gpa.free(buf);
    const image: []const u8 = blk: {
        if (std.c.getenv("TF_TP_KERNEL_IMAGE")) |p| {
            const path = std.mem.span(p);
            if (path.len > 0) {
                owned_img = try std.Io.Dir.cwd().readFileAllocOptions(io, path, gpa, .limited(1 << 26), .@"16", null);
                break :blk owned_img.?;
            }
        }
        if (tp_kernel.mailbox.len == 0) return error.NoKernelImage;
        break :blk tp_kernel.mailbox;
    };

    var b = try tp.Bootstrap.open(cfg);
    defer b.close();
    try b.agree(&cfg.digest(), "ergo fabric/tp settings");
    var specs: [tp.roce_verbs.max_hcas]tp.roce_verbs.HcaSpec = undefined;
    var picked = true;
    const n = if (cfg.roce_wire == .verbs) tp.roce_pick.resolve(cfg, &b, &specs) catch blk: {
        picked = false;
        break :blk 0;
    } else 0;
    if (!try everyRank(&b, picked)) return error.RoceHcaSelectionFailed;

    const r = try tp.roce_multi.Roce.init(d, &b, image, .{
        .relay = cfg.roce_relay,
        .relay_max_bytes = cfg.roce_relay_max_bytes,
        .wire = if (cfg.roce_wire == .shm) .shm else .verbs,
        .hcas = specs[0..n],
        .traffic_class = cfg.roce_tc,
        .cpu = cfg.roce_cpu,
        .max_bytes = cfg.mailbox_max_bytes,
        .timeout_ns = cfg.mailbox_timeout_ns,
        .fast = cfg.roce_fast,
        .blocks = cfg.roce_blocks,
    });
    errdefer r.deinit();

    const w = try gpa.create(Wire);
    errdefer gpa.destroy(w);
    w.* = .{ .gpa = gpa, .r = r, .rank = g.rank };

    // Probe bit-exactness against NCCL on a 4 KiB all-gather before lending the wire.
    const probe_n: usize = 4096;
    const world = g.world;
    var dev = try cuda.DeviceBuffer.alloc(d, 2 * world * probe_n);
    defer dev.free();
    var s = try cuda.Stream.init(d, true);
    defer s.deinit();
    var mine: [probe_n]u8 = undefined;
    tp.reference.fill(&mine, .bf16, @intCast(g.rank), 0x7072_6f62);
    try dev.uploadAsync(g.rank * probe_n, &mine, s.handle);
    try dev.uploadAsync((world + g.rank) * probe_n, &mine, s.handle);
    try s.synchronize();
    if (!try everyRank(&b, true)) return error.ProbeUnprepared;

    const wired_ok = if (r.allGatherBytes(dev.ptr + g.rank * probe_n, dev.ptr, probe_n, s.handle)) |_| true else |_| false;
    entered.* = true;
    try g.allGather(s, dev.ptr + (world + g.rank) * probe_n, dev.ptr + world * probe_n, probe_n);
    try s.synchronize();

    var same = false;
    if (wired_ok) {
        if (r.check()) |_| {
            const got = try gpa.alloc(u8, 2 * world * probe_n);
            defer gpa.free(got);
            try dev.download(0, got);
            same = std.mem.eql(u8, got[0 .. world * probe_n], got[world * probe_n ..]);
        } else |_| {}
    }
    if (!try everyRank(&b, same)) return error.ProbeMismatch;

    var line: [384]u8 = undefined;
    const ceiling = if (r.relay) @min(r.slot_bytes, r.relay_max_bytes) else r.slot_bytes;
    std.log.info("rank {d}: ergo roce_multi up (up to {d} KiB/rank, probe exact vs NCCL): {s}", .{
        g.rank,
        ceiling / 1024,
        r.describeLink(&line),
    });
    return w;
}

fn everyRank(b: *tp.Bootstrap, yes: bool) !bool {
    var blobs: [tp.bootstrap.max_ranks][]const u8 = undefined;
    var buf: [tp.bootstrap.max_ranks]u8 = undefined;
    const votes = try b.allGather(&.{@intFromBool(yes)}, &buf, &blobs);
    for (votes) |v| if (v.len != 1 or v[0] != 1) return false;
    return true;
}

const Wire = struct {
    gpa: std.mem.Allocator,
    r: *tp.roce_multi.Roce,
    rank: usize,
    gathers: std.atomic.Value(u64) = .init(0),
};

fn of(ctx: *anyopaque) *Wire {
    return @ptrCast(@alignCast(ctx));
}

fn fits(ctx: *anyopaque, bytes: usize) bool {
    return of(ctx).r.fits(bytes);
}

fn gather(ctx: *anyopaque, s: cuda.abi.Stream, mine: cuda.abi.DevicePtr, all: cuda.abi.DevicePtr, bytes: usize) anyerror!void {
    const w = of(ctx);
    try w.r.allGatherBytes(mine, all, bytes, s);
    if (w.gathers.fetchAdd(1, .monotonic) == 0) {
        std.log.info("rank {d}: ergo roce_multi active (first gather {d} B/rank)", .{ w.rank, bytes });
    }
}

fn check(ctx: *anyopaque) anyerror!void {
    return of(ctx).r.check();
}

fn abort(ctx: *anyopaque) void {
    of(ctx).r.abort();
}

fn deinit(ctx: *anyopaque) void {
    const w = of(ctx);
    w.r.deinit();
    w.gpa.destroy(w);
}

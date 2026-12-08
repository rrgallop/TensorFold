//! Ergo CUDA Stage 1 server (`ergo-stage1`): serves pure-MoE layers `[first_layer..end_layer)`
//! over `fabric/stage` TCP (`Driver(B).serve`) with FP32 residual rows and optional TP=4 over NCCL.
const std = @import("std");
const cuda = @import("cuda");
const stage = @import("stage");
const s1 = @import("cuda_stage1.zig");
const drv = @import("cuda_stage_driver.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn ensureNcclLibEnv(io: std.Io) void {
    if (std.c.getenv("TF_NCCL_LIB")) |v| {
        if (std.mem.span(v).len > 0) return;
    }
    if (std.DynLib.open("libnccl.so.2")) |lib_ok| {
        var l = lib_ok;
        l.close();
        return;
    } else |_| {}

    var path_buf: [512]u8 = undefined;
    if (std.c.getenv("HOME")) |home_ptr| {
        const home = std.mem.span(home_ptr);
        if (std.fmt.bufPrintSentinel(&path_buf, "{s}/.local/lib/libnccl.so.2", .{home}, 0)) |p| {
            if (std.Io.Dir.cwd().access(io, p, .{})) |_| {
                _ = setenv("TF_NCCL_LIB", p.ptr, 1);
                return;
            } else |_| {}
        } else |_| {}
    }
    for ([_][:0]const u8{
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/local/lib/libnccl.so.2",
    }) |p| {
        if (std.Io.Dir.cwd().access(io, p, .{})) |_| {
            _ = setenv("TF_NCCL_LIB", p.ptr, 1);
            return;
        } else |_| {}
    }
}

/// Sets switchless/routed RoCE ring NCCL defaults only when unset by the caller (`overwrite = 0`).
fn setDefaultNcclRingEnv() void {
    const ib_disabled = if (std.c.getenv("NCCL_IB_DISABLE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (ib_disabled) return;
    const defaults = [_][2][:0]const u8{
        .{ "NCCL_IB_MERGE_NICS", "0" },
        .{ "NCCL_IB_GID_INDEX", "3" },
        .{ "NCCL_IB_SUBNET_PREFIX_LEN", "24" },
        .{ "NCCL_CROSS_NIC", "1" },
        .{ "NCCL_IB_SUBNET_AWARE_ROUTING", "1" },
        .{ "NCCL_ALGO", "Ring" },
        .{ "NCCL_MIN_NCHANNELS", "4" },
        .{ "NCCL_MAX_NCHANNELS", "4" },
    };
    for (defaults) |kv| {
        _ = setenv(kv[0].ptr, kv[1].ptr, 0);
    }
}

const RendezvousResult = struct {
    lib: cuda.nccl.Library,
    id: cuda.nccl.UniqueId,
};

fn rendezvousUniqueId(master_host: []const u8, master_port: u16, rank: u32, world: u32) !RendezvousResult {
    const magic: u32 = 0x4E43_434C;
    var lib = try cuda.nccl.Library.open();
    errdefer lib.close();
    try lib.requireSupportedVersion();

    const deadline = stage.net.nowNs() + 120 * std.time.ns_per_s;
    var id: cuda.nccl.UniqueId = undefined;

    if (rank == 0) {
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        const listener = try stage.net.listen(master_host, master_port);
        defer stage.net.close(listener);

        var seen: u64 = 1;
        var accepted: u32 = 1;
        while (accepted < world) {
            const conn = try stage.net.accept(listener, deadline);
            defer stage.net.close(conn);
            var hello: [12]u8 = undefined;
            try stage.net.recvExact(conn, &hello, deadline);
            const m = std.mem.readInt(u32, hello[0..4], .little);
            const pr = std.mem.readInt(u32, hello[4..8], .little);
            const pw = std.mem.readInt(u32, hello[8..12], .little);
            if (m != magic or pw != world or pr == 0 or pr >= world) return error.BadTpRendezvous;
            const bit: u64 = @as(u64, 1) << @intCast(pr);
            if ((seen & bit) != 0) return error.DuplicateTpRank;
            seen |= bit;
            try stage.net.sendAll(conn, &id.internal, deadline);
            accepted += 1;
        }
    } else {
        const conn = try stage.net.connect(master_host, master_port, deadline);
        defer stage.net.close(conn);
        var hello: [12]u8 = undefined;
        std.mem.writeInt(u32, hello[0..4], magic, .little);
        std.mem.writeInt(u32, hello[4..8], rank, .little);
        std.mem.writeInt(u32, hello[8..12], world, .little);
        try stage.net.sendAll(conn, &hello, deadline);
        try stage.net.recvExact(conn, &id.internal, deadline);
    }
    return .{ .lib = lib, .id = id };
}

fn parseHostPort(raw: []const u8) !struct { host: []const u8, port: u16 } {
    const colon = std.mem.lastIndexOfScalar(u8, raw, ':') orelse return error.InvalidListenAddress;
    const host = raw[0..colon];
    const port = try std.fmt.parseInt(u16, raw[colon + 1 ..], 10);
    if (host.len == 0 or port == 0) return error.InvalidListenAddress;
    return .{ .host = host, .port = port };
}

fn loadStageKey() !stage.secret.Key {
    if (std.c.getenv("TF_STAGE_SECRET_FILE")) |p| {
        return stage.secret.fromFile(std.mem.span(p));
    }
    return drv.default_stage_key;
}

fn serveOneConnection(
    gpa: std.mem.Allocator,
    se: *drv.Stage1Engine,
    conn: stage.net.Fd,
    cfg_bytes: []const u8,
    key: stage.secret.Key,
    first_layer: u32,
    end_layer: u32,
) !void {
    defer stage.net.close(conn);

    const timeout_ns: u64 = 300 * std.time.ns_per_s;
    const deadline = stage.net.nowNs() + timeout_ns;

    // Round 0 hello + mutual HMAC proof (matches Stage 0 connectStage0Duplex).
    // Supports serving any active_first_layer in [first_layer..end_layer) without reloading weights.
    var raw: [stage.frame.size]u8 = undefined;
    try stage.net.recvExact(conn, &raw, deadline);
    const hh = try stage.frame.decode(&raw, 40);
    if (hh.kind != .hello or hh.round != 0 or hh.bytes != 40) return error.WrongKind;
    var theirs: [40]u8 = undefined;
    try stage.net.recvExact(conn, &theirs, deadline);
    if (std.mem.readInt(u32, theirs[0..4], .little) != 0) return error.NotNeighbour;
    if (std.mem.readInt(u32, theirs[4..8], .little) != 2) return error.OtherWorld;

    var matched_split: ?u32 = null;
    var fp: [32]u8 = undefined;
    var ranges: [2]stage.boot.Range = undefined;
    var cand: u32 = first_layer;
    while (cand < end_layer) : (cand += 1) {
        const cand_ranges = [2]stage.boot.Range{
            .{ .first = 0, .end = cand },
            .{ .first = cand, .end = end_layer },
        };
        const cand_fp = stage.driver.fingerprint(drv.version, cfg_bytes, &cand_ranges);
        if (std.mem.eql(u8, theirs[8..40], &cand_fp)) {
            matched_split = cand;
            fp = cand_fp;
            ranges = cand_ranges;
            break;
        }
    }
    const active_fl = matched_split orelse return error.OtherFingerprint;
    try se.eng.setActiveFirstLayer(active_fl);

    var mine: [40]u8 = undefined;
    std.mem.writeInt(u32, mine[0..4], 1, .little);
    std.mem.writeInt(u32, mine[4..8], 2, .little);
    mine[8..40].* = fp;
    const h_out = stage.frame.encode(.{ .kind = .hello, .round = 0, .rows = 0, .bytes = 40 });
    try stage.net.sendAll(conn, &h_out, deadline);
    try stage.net.sendAll(conn, &mine, deadline);

    var their_nonce: stage.secret.Nonce = undefined;
    try stage.net.recvExact(conn, &their_nonce, deadline);
    const my_nonce = try stage.secret.nonce();
    try stage.net.sendAll(conn, &my_nonce, deadline);

    var their_proof: stage.secret.Proof = undefined;
    try stage.net.recvExact(conn, &their_proof, deadline);
    const want_proof = stage.secret.proof(&key, .connector, 0, 2, &fp, &my_nonce, &their_nonce);
    if (!stage.secret.same(&their_proof, &want_proof)) return error.BadSecret;
    const my_proof = stage.secret.proof(&key, .acceptor, 1, 2, &fp, &their_nonce, &my_nonce);
    try stage.net.sendAll(conn, &my_proof, deadline);

    var ring: stage.Ring = .{
        .rank = 1,
        .world = 2,
        .max_bytes = 256 << 20,
        .timeout_ns = timeout_ns,
        .next = conn,
        .prev = conn,
    };

    // Boot Round 1: receive rank 0's description, adopt its parallel/context shapes, append ours.
    const most_desc = 2 * (stage.boot.describe_fixed + 4 * stage.boot.most_taps + stage.boot.most_version);
    const buf = try gpa.alloc(u8, most_desc);
    defer gpa.free(buf);
    const h1 = try ring.recv(.plan, 1, buf);
    const d0_bytes = buf[0..@intCast(h1.bytes)];
    const desc0 = try stage.boot.decodeDescription(d0_bytes);
    const parallel = desc0.shapes.parallel;
    const context = desc0.shapes.context;

    const desc1 = try drv.Driver.describe(se, 1, 2, ranges[1], parallel, context);
    var mine_desc: [stage.boot.describe_fixed + 4 * stage.boot.most_taps + stage.boot.most_version]u8 = undefined;
    const d1_bytes = try stage.boot.encodeDescription(&desc1, &mine_desc);
    try ring.send(.plan, 1, 0, &.{ d0_bytes, d1_bytes });

    // Boot Round 2: ready reports.
    const h2 = try ring.recv(.plan, 2, buf);
    var ready_buf: [stage.boot.ready_size]u8 = undefined;
    const rd1 = try stage.boot.encodeReady(.{ .rank = 1, .loaded = true, .warm = true }, &ready_buf);
    try ring.send(.plan, 2, 0, &.{ buf[0..@intCast(h2.bytes)], rd1 });

    se.next_slot_idx = 0;
    se.resetTimingStats();
    defer se.logTimingStats(active_fl, end_layer);
    try se.configureWorkers(parallel, context);
    try drv.Driver.serve(gpa, se, &ring, parallel, context, 3);
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = std.heap.smp_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir: ?[]const u8 = null;
    var first_layer: ?u32 = null;
    var end_layer: ?u32 = null;
    var listen_addr: ?[]const u8 = null;
    var tp_world: u32 = 1;
    var tp_rank: u32 = 0;
    var master_addr: ?[]const u8 = null;
    var master_port: u16 = 29512;
    var context: u32 = 4096;
    var parallel: u32 = 4;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model-dir") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--first-layer") and i + 1 < args.len) {
            i += 1;
            first_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--end-layer") and i + 1 < args.len) {
            i += 1;
            end_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--listen") and i + 1 < args.len) {
            i += 1;
            listen_addr = args[i];
        } else if (std.mem.eql(u8, arg, "--tp") and i + 1 < args.len) {
            i += 1;
            tp_world = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--rank") and i + 1 < args.len) {
            i += 1;
            tp_rank = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--master") and i + 1 < args.len) {
            i += 1;
            master_addr = args[i];
        } else if (std.mem.eql(u8, arg, "--master-port") and i + 1 < args.len) {
            i += 1;
            master_port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--context") and i + 1 < args.len) {
            i += 1;
            context = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--parallel") and i + 1 < args.len) {
            i += 1;
            parallel = try std.fmt.parseInt(u32, args[i], 10);
        } else {
            std.debug.print("usage: ergo-stage1 --model-dir <dir> --first-layer <N> --end-layer <N> [--listen <addr:port>] --tp <1|4> [--rank R --master ADDR --master-port P]\n", .{});
            return 2;
        }
    }

    const dir = model_dir orelse return error.MissingModelDir;
    const fl = first_layer orelse return error.MissingFirstLayer;
    const el = end_layer orelse return error.MissingEndLayer;
    if (tp_world != 1 and tp_world != 4 and tp_world != 2) return error.UnsupportedTpSize;
    if (tp_rank >= tp_world) return error.InvalidTpRank;

    var rdv: ?RendezvousResult = null;
    if (tp_world > 1) {
        ensureNcclLibEnv(io);
        setDefaultNcclRingEnv();
        if (std.c.getenv("NCCL_COMM_ID") == null and master_addr != null) {
            rdv = try rendezvousUniqueId(master_addr.?, master_port, tp_rank, tp_world);
        }
    }
    errdefer if (rdv) |*r| r.lib.close();

    const eng = try s1.Engine.open(gpa, io, .{
        .model_dir = dir,
        .first_layer = fl,
        .end_layer = el,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .context = context,
        .nccl_lib = if (rdv) |r| r.lib else null,
        .nccl_id = if (rdv) |r| r.id else null,
    });
    rdv = null;
    defer eng.deinit();

    var se = try drv.Stage1Engine.init(gpa, eng);
    defer se.deinit();

    if (tp_world > 1 and tp_rank > 0) {
        try drv.serveTpWorker(gpa, &se, parallel, context);
        return 0;
    }

    // Standard multi-host fabric/stage ring mode when TF_STAGE_PEERS is configured.
    if (std.c.getenv("TF_STAGE_PEERS") != null) {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
        defer gpa.free(cfg_bytes);
        const ranges = [2]stage.boot.Range{
            .{ .first = 0, .end = fl },
            .{ .first = fl, .end = el },
        };
        var settings: stage.config.Settings = undefined;
        try stage.config.parse(stage.config.Env{}, &settings);
        const fp = stage.driver.fingerprint(drv.version, cfg_bytes, &ranges);
        var ring = try stage.Ring.open(settings.options(fp));
        defer ring.close();
        const desc1 = try drv.Driver.describe(&se, 1, 2, ranges[1], parallel, context);
        const model: stage.boot.Model = .{
            .version = drv.version,
            .kv_dtype = .bf16,
            .layers = el,
            .boundary = drv.Binding.boundary(&se),
            .shapes = drv.Binding.shapes(parallel, context),
            .taps = &.{},
        };
        const first_round = try stage.driver.bootRing(gpa, &ring, &desc1, &model, &ranges, .cuda);
        defer se.broadcastStop();
        try se.configureWorkers(parallel, context);
        try drv.Driver.serve(gpa, &se, &ring, parallel, context, first_round);
        return 0;
    }

    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
    defer gpa.free(cfg_bytes);
    const key = try loadStageKey();

    const listen_raw = listen_addr orelse return error.MissingListenAddress;
    const hp = try parseHostPort(listen_raw);
    const listener = try stage.net.listen(hp.host, hp.port);
    defer stage.net.close(listener);
    defer se.broadcastStop();

    std.log.info("ergo-stage1 listening on {s}:{d} layers=[{d}..{d}) tp={d}", .{ hp.host, hp.port, fl, el, tp_world });

    while (true) {
        const deadline = stage.net.nowNs() + 3600 * std.time.ns_per_s;
        const conn = stage.net.accept(listener, deadline) catch |err| switch (err) {
            error.Timeout => continue,
            else => return err,
        };
        serveOneConnection(gpa, &se, conn, cfg_bytes, key, fl, el) catch |err| {
            if (err != error.Closed and err != error.Stopped) {
                std.log.err("ergo-stage1 connection ended with error: {s}", .{@errorName(err)});
            }
        };
    }
}

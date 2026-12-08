//! `zig/src/fabric/stage/driver.zig` binding for Ergo CUDA Stage 1 (FP32 residual boundary).
const std = @import("std");
const stage = @import("stage");
const cuda = @import("cuda");
const s1 = @import("cuda_stage1.zig");

const boot = stage.boot;
const plan = stage.plan;
const driver = stage.driver;

pub const version = "tensorfold ergo-pp2 stage-v1";
pub const backend: stage.payload.Backend = .cuda;
pub const max_streams: usize = 16;
pub const default_stage_key: stage.secret.Key = @splat(0x3C);

/// Control header broadcast from TP rank 0 to worker ranks `1..tp-1` before each Stage 1 op.
pub const TpControl = extern struct {
    pub const magic: u32 = 0x4552_4731;
    pub const Op = enum(u32) {
        forward = 1,
        reset = 2,
        rollback = 3,
        stop = 4,
        configure = 5,
    };
    tag: u32 = magic,
    op: u32 = 0,
    is_window: u32 = 0,
    n_parts: u32 = 0,
    total_rows: u32 = 0,
    slot_idx: u32 = 0,
    accepted: u32 = 0,
    context: u32 = 0,
    part_slots: [max_streams]u32 = @splat(0),
    part_rows: [max_streams]u32 = @splat(0),
};

pub const Stage1Engine = struct {
    gpa: std.mem.Allocator,
    eng: *s1.Engine,
    io_buf: []u8,
    tp_ctrl_dev: ?cuda.DeviceBuffer = null,
    next_slot_idx: u32 = 0,
    decode_1s_rounds: u64 = 0,
    decode_1s_ns: u64 = 0,
    decode_2s_rounds: u64 = 0,
    decode_2s_ns: u64 = 0,
    decode_4s_rounds: u64 = 0,
    decode_4s_ns: u64 = 0,

    pub fn resetTimingStats(self: *Stage1Engine) void {
        self.decode_1s_rounds = 0;
        self.decode_1s_ns = 0;
        self.decode_2s_rounds = 0;
        self.decode_2s_ns = 0;
        self.decode_4s_rounds = 0;
        self.decode_4s_ns = 0;
        self.eng.resetNcclStats();
    }

    pub fn logTimingStats(self: *const Stage1Engine, active_fl: u32, end_l: u32) void {
        if (self.eng.tp_rank != 0) return;
        const ms1 = if (self.decode_1s_rounds > 0) @as(f64, @floatFromInt(self.decode_1s_ns)) / (@as(f64, @floatFromInt(self.decode_1s_rounds)) * 1e6) else 0.0;
        const ms2 = if (self.decode_2s_rounds > 0) @as(f64, @floatFromInt(self.decode_2s_ns)) / (@as(f64, @floatFromInt(self.decode_2s_rounds)) * 1e6) else 0.0;
        const ms4 = if (self.decode_4s_rounds > 0) @as(f64, @floatFromInt(self.decode_4s_ns)) / (@as(f64, @floatFromInt(self.decode_4s_rounds)) * 1e6) else 0.0;
        const nccl_ms = self.eng.avgNcclMsPerTok();
        std.log.info("stage1_gpu_timing split={d}..{d} 1s_n={d} 1s_ms={d:.3} nccl_ms={d:.3} 2s_n={d} 2s_ms={d:.3} 4s_n={d} 4s_ms={d:.3}", .{
            active_fl,
            end_l,
            self.decode_1s_rounds,
            ms1,
            nccl_ms,
            self.decode_2s_rounds,
            ms2,
            self.decode_4s_rounds,
            ms4,
        });
    }

    pub fn init(gpa: std.mem.Allocator, eng: *s1.Engine) !Stage1Engine {
        const buf_bytes: usize = @as(usize, s1.max_rows) * eng.cfg.hidden_size * 4;
        const io_buf = try gpa.alloc(u8, buf_bytes);
        errdefer gpa.free(io_buf);
        var ctrl_dev: ?cuda.DeviceBuffer = null;
        if (eng.tp_world > 1) {
            ctrl_dev = try cuda.DeviceBuffer.alloc(&eng.driver, @sizeOf(TpControl));
        }
        return .{
            .gpa = gpa,
            .eng = eng,
            .io_buf = io_buf,
            .tp_ctrl_dev = ctrl_dev,
        };
    }

    pub fn deinit(self: *Stage1Engine) void {
        if (self.tp_ctrl_dev) |*b| b.free();
        self.gpa.free(self.io_buf);
        self.* = undefined;
    }

    pub fn broadcastCtrl(self: *Stage1Engine, ctrl: *const TpControl) !void {
        const g = &(self.eng.tp_group orelse return);
        const dev = self.tp_ctrl_dev orelse return error.InvalidTpConfig;
        try dev.upload(0, std.mem.asBytes(ctrl));
        try g.lib.check(g.lib.api.ncclBroadcast(dev.ptr, dev.ptr, @sizeOf(TpControl), .u8, 0, g.comm, self.eng.stream.handle), "ncclBroadcast ctrl");
        try self.eng.stream.synchronize();
    }

    pub fn broadcastCtrlAsync(self: *Stage1Engine, ctrl: *const TpControl) !void {
        const g = &(self.eng.tp_group orelse return);
        const dev = self.tp_ctrl_dev orelse return error.InvalidTpConfig;
        try dev.upload(0, std.mem.asBytes(ctrl));
        try g.lib.check(g.lib.api.ncclBroadcast(dev.ptr, dev.ptr, @sizeOf(TpControl), .u8, 0, g.comm, self.eng.stream.handle), "ncclBroadcast ctrl");
    }

    pub fn recvCtrl(self: *Stage1Engine, ctrl: *TpControl) !void {
        const g = &(self.eng.tp_group orelse return error.InvalidTpConfig);
        const dev = self.tp_ctrl_dev orelse return error.InvalidTpConfig;
        try g.lib.check(g.lib.api.ncclBroadcast(dev.ptr, dev.ptr, @sizeOf(TpControl), .u8, 0, g.comm, self.eng.stream.handle), "ncclBroadcast ctrl");
        try self.eng.stream.synchronize();
        try dev.download(0, std.mem.asBytes(ctrl));
        if (ctrl.tag != TpControl.magic) return error.BadTpControl;
    }

    pub fn configureWorkers(self: *Stage1Engine, parallel: u32, context: u32) !void {
        if (self.eng.tp_world <= 1 or self.eng.tp_rank != 0) return;
        const ctrl: TpControl = .{
            .op = @intFromEnum(TpControl.Op.configure),
            .n_parts = parallel,
            .context = context,
            .slot_idx = self.eng.active_first_layer,
        };
        try self.broadcastCtrl(&ctrl);
    }

    pub fn broadcastStop(self: *Stage1Engine) void {
        if (self.eng.tp_world <= 1 or self.eng.tp_rank != 0) return;
        const ctrl: TpControl = .{ .op = @intFromEnum(TpControl.Op.stop) };
        self.broadcastCtrl(&ctrl) catch {};
    }
};

pub const CacheSlot = struct {
    slot_idx: u32,
    inner: s1.Cache,
};

pub const Binding = struct {
    pub const Engine = Stage1Engine;
    pub const Cache = CacheSlot;
    pub const Part = struct { cache: *Cache, rows: u32 };
    pub const version = @import("cuda_stage_driver.zig").version;
    pub const backend = @import("cuda_stage_driver.zig").backend;
    pub const most_streams = max_streams;

    pub fn boundary(e: *const Engine) boot.Boundary {
        return .{
            .hidden = e.eng.cfg.hidden_size,
            .row_dtype = .f32,
            .planes = 1,
            .draft_width = 0,
        };
    }

    pub fn shapes(parallel: u32, context: u32) boot.Shapes {
        return .{
            .prompt_chunk = s1.max_rows,
            .max_rows = s1.max_rows,
            .parallel = parallel,
            .context = context,
        };
    }

    pub fn kvDtype(_: *const Engine) stage.payload.Dtype {
        return .bf16;
    }

    pub fn open(gpa: std.mem.Allocator, e: *Engine, context: u32) !Cache {
        const idx = e.next_slot_idx;
        e.next_slot_idx += 1;
        return .{
            .slot_idx = idx,
            .inner = try s1.Cache.init(gpa, e.eng, context),
        };
    }

    pub fn close(gpa: std.mem.Allocator, c: *Cache) void {
        c.inner.deinit(gpa);
    }

    pub fn reset(e: *Engine, c: *Cache) !void {
        if (e.eng.tp_world > 1 and e.eng.tp_rank == 0) {
            const ctrl: TpControl = .{
                .op = @intFromEnum(TpControl.Op.reset),
                .slot_idx = c.slot_idx,
            };
            try e.broadcastCtrl(&ctrl);
        }
        c.inner.reset();
    }

    pub fn position(c: *const Cache) u32 {
        return c.inner.len;
    }

    pub fn window(c: *const Cache) ?driver.Window {
        if (!c.inner.has_last) return null;
        return .{ .start = c.inner.last_start, .rows = c.inner.last_rows };
    }

    pub fn rollback(e: *Engine, c: *Cache, accepted: u32) !void {
        if (c.inner.has_last and accepted == c.inner.last_rows) {
            c.inner.has_last = false;
            return;
        }
        if (e.eng.tp_world > 1 and e.eng.tp_rank == 0) {
            const ctrl: TpControl = .{
                .op = @intFromEnum(TpControl.Op.rollback),
                .slot_idx = c.slot_idx,
                .accepted = accepted,
            };
            try e.broadcastCtrl(&ctrl);
        }
        c.inner.rollback(accepted);
    }

    pub const Held = struct {};

    pub fn hold(_: std.mem.Allocator, _: *Engine) !Held {
        return .{};
    }

    pub fn unhold(_: std.mem.Allocator, _: *Held) void {}

    pub fn issue(_: *Engine, _: []const Part, _: []const u32, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.Stage1IsFollowerOnly;
    }

    pub fn complete(_: *Engine, _: []const Part, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.Stage1IsFollowerOnly;
    }

    pub fn forward(e: *Engine, parts: []const Part, _: []const u32, mode: plan.Mode, hop: ?driver.Hop) !void {
        const h = hop orelse return error.MissingStageHop;
        if (parts.len == 0 or parts.len > max_streams) return error.InvalidParts;
        var total_rows: u32 = 0;
        var s1_parts: [max_streams]s1.Part = undefined;
        var ctrl: TpControl = .{
            .op = @intFromEnum(TpControl.Op.forward),
            .is_window = @intFromBool(mode == .window),
            .n_parts = @intCast(parts.len),
        };
        for (parts, 0..) |p, i| {
            total_rows += p.rows;
            s1_parts[i] = .{ .cache = &p.cache.inner, .rows = p.rows };
            ctrl.part_slots[i] = p.cache.slot_idx;
            ctrl.part_rows[i] = p.rows;
        }
        ctrl.total_rows = total_rows;
        if (total_rows == 0 or total_rows > s1.max_rows) return error.InvalidRowCount;

        const elems: usize = @as(usize, total_rows) * e.eng.cfg.hidden_size;
        const nbytes: usize = elems * 4;
        const buf = e.io_buf[0..nbytes];

        try h.take(h.ctx, total_rows, buf);

        const t0 = stage.net.nowNs();
        try e.eng.makeCurrent();
        try e.eng.res_f32.upload(0, buf);
        if (e.eng.tp_world > 1 and e.eng.tp_rank == 0) {
            try e.broadcastCtrlAsync(&ctrl);
            const g = &(e.eng.tp_group.?);
            try g.lib.check(
                g.lib.api.ncclBroadcast(e.eng.res_f32.ptr, e.eng.res_f32.ptr, elems, .f32, 0, g.comm, e.eng.stream.handle),
                "ncclBroadcast res_f32",
            );
        }
        try e.eng.forwardDevice(s1_parts[0..parts.len], mode == .window, total_rows);
        try e.eng.stream.synchronize();
        if (e.eng.tp_group) |*g| try g.check();
        try e.eng.res_f32.download(0, buf);
        const dt = stage.net.nowNs() - t0;
        if (mode == .window) {
            if (total_rows == 1) {
                e.decode_1s_rounds += 1;
                e.decode_1s_ns += dt;
            } else if (total_rows == 2) {
                e.decode_2s_rounds += 1;
                e.decode_2s_ns += dt;
            } else if (total_rows == 4) {
                e.decode_4s_rounds += 1;
                e.decode_4s_ns += dt;
            }
        }

        try h.give(h.ctx, total_rows, buf);
    }
};

pub const Driver = driver.Driver(Binding);

/// Runs TP worker ranks (`rank > 0`) in lockstep with rank 0 until rank 0 broadcasts `.stop`.
pub fn serveTpWorker(gpa: std.mem.Allocator, se: *Stage1Engine, initial_parallel: u32, initial_context: u32) !void {
    var caches: []s1.Cache = &.{};
    var cur_parallel: u32 = 0;
    defer {
        for (caches) |*c| c.deinit(gpa);
        if (caches.len > 0) gpa.free(caches);
    }

    const rebuildCaches = struct {
        fn call(alloc: std.mem.Allocator, eng: *s1.Engine, cur: *[]s1.Cache, cur_p: *u32, par: u32, ctx: u32) !void {
            if (par == 0 or par > max_streams) return error.BadTpControl;
            for (cur.*) |*c| c.deinit(alloc);
            if (cur.*.len > 0) alloc.free(cur.*);
            cur.* = &.{};
            cur_p.* = 0;
            const next = try alloc.alloc(s1.Cache, par);
            var made: usize = 0;
            errdefer {
                for (next[0..made]) |*c| c.deinit(alloc);
                alloc.free(next);
            }
            for (next) |*c| {
                c.* = try s1.Cache.init(alloc, eng, ctx);
                made += 1;
            }
            cur.* = next;
            cur_p.* = par;
        }
    }.call;

    try rebuildCaches(gpa, se.eng, &caches, &cur_parallel, initial_parallel, initial_context);

    const g = &(se.eng.tp_group orelse return error.InvalidTpConfig);
    try se.eng.makeCurrent();
    while (true) {
        var ctrl: TpControl = undefined;
        try se.recvCtrl(&ctrl);
        switch (@as(TpControl.Op, @enumFromInt(ctrl.op))) {
            .stop => return,
            .configure => {
                if (ctrl.slot_idx >= se.eng.first_layer and ctrl.slot_idx < se.eng.end_layer) {
                    try se.eng.setActiveFirstLayer(ctrl.slot_idx);
                }
                try rebuildCaches(gpa, se.eng, &caches, &cur_parallel, ctrl.n_parts, ctrl.context);
            },
            .reset => {
                if (ctrl.slot_idx >= cur_parallel) return error.BadTpControl;
                caches[ctrl.slot_idx].reset();
            },
            .rollback => {
                if (ctrl.slot_idx >= cur_parallel) return error.BadTpControl;
                caches[ctrl.slot_idx].rollback(ctrl.accepted);
            },
            .forward => {
                if (ctrl.n_parts == 0 or ctrl.n_parts > max_streams) return error.BadTpControl;
                var parts: [max_streams]s1.Part = undefined;
                for (0..ctrl.n_parts) |i| {
                    const slot = ctrl.part_slots[i];
                    if (slot >= cur_parallel) return error.BadTpControl;
                    parts[i] = .{ .cache = &caches[slot], .rows = ctrl.part_rows[i] };
                }
                const elems: usize = @as(usize, ctrl.total_rows) * se.eng.cfg.hidden_size;
                try g.lib.check(
                    g.lib.api.ncclBroadcast(se.eng.res_f32.ptr, se.eng.res_f32.ptr, elems, .f32, 0, g.comm, se.eng.stream.handle),
                    "ncclBroadcast res_f32",
                );
                try se.eng.forwardDevice(parts[0..ctrl.n_parts], ctrl.is_window != 0, ctrl.total_rows);
                try se.eng.stream.synchronize();
                try g.check();
            },
        }
    }
}

/// Rank 0 proxy driver binding for local TCP split verification in `ergo-stage1-check`.
pub const LeadProxy = struct {
    pub const Engine = struct {
        hidden: u32,
        in_f32: []const f32 = &.{},
        out_f32: []f32 = &.{},
    };
    pub const Cache = struct {
        len: u32 = 0,
        last: ?driver.Window = null,
    };
    pub const Part = struct { cache: *Cache, rows: u32 };
    pub const version = @import("cuda_stage_driver.zig").version;
    pub const backend = @import("cuda_stage_driver.zig").backend;
    pub const most_streams = max_streams;

    pub fn boundary(e: *const Engine) boot.Boundary {
        return .{ .hidden = e.hidden, .row_dtype = .f32, .planes = 1, .draft_width = 0 };
    }

    pub fn shapes(parallel: u32, context: u32) boot.Shapes {
        return .{ .prompt_chunk = s1.max_rows, .max_rows = s1.max_rows, .parallel = parallel, .context = context };
    }

    pub fn kvDtype(_: *const Engine) stage.payload.Dtype {
        return .bf16;
    }

    pub fn open(_: std.mem.Allocator, _: *Engine, _: u32) !Cache {
        return .{};
    }

    pub fn close(_: std.mem.Allocator, _: *Cache) void {}

    pub fn reset(_: *Engine, c: *Cache) !void {
        c.* = .{};
    }

    pub fn position(c: *const Cache) u32 {
        return c.len;
    }

    pub fn window(c: *const Cache) ?driver.Window {
        return c.last;
    }

    pub fn rollback(_: *Engine, c: *Cache, accepted: u32) !void {
        c.len = c.last.?.start + accepted;
        c.last = null;
    }

    pub const Held = struct {};

    pub fn hold(_: std.mem.Allocator, _: *Engine) !Held {
        return .{};
    }

    pub fn unhold(_: std.mem.Allocator, _: *Held) void {}

    pub fn issue(_: *Engine, _: []const Part, _: []const u32, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.NotSupported;
    }

    pub fn complete(_: *Engine, _: []const Part, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.NotSupported;
    }

    pub fn forward(e: *Engine, parts: []const Part, _: []const u32, mode: plan.Mode, hop: ?driver.Hop) !void {
        const h = hop orelse return error.MissingStageHop;
        var total_rows: usize = 0;
        for (parts) |p| total_rows += p.rows;
        const elems = total_rows * e.hidden;
        try h.give(h.ctx, total_rows, std.mem.sliceAsBytes(e.in_f32[0..elems]));
        try h.take(h.ctx, total_rows, std.mem.sliceAsBytes(e.out_f32[0..elems]));
        for (parts) |p| {
            if (mode == .window) {
                p.cache.last = .{ .start = p.cache.len, .rows = p.rows };
            } else {
                p.cache.last = null;
            }
            p.cache.len += p.rows;
        }
    }
};

pub const LeadDriver = driver.Driver(LeadProxy);

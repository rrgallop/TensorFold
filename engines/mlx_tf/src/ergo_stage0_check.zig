//! `ergo-stage0-check`: verifies 0-bit identical Metal<->Metal 2-stage TCP split
//! over `fabric/stage` vs single-process `mlx_tf` and verifies layer-range loading.
const std = @import("std");
const stage = @import("stage");
const mtl = @import("metal4.zig");
const objc = @import("objc.zig");
const cfg_mod = @import("config.zig");
const model_mod = @import("model.zig");
const es = @import("ergo_stage.zig");

const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const ErgoStage = es.ErgoStage;
const Driver = es.Driver;

const RunOutput = struct {
    tokens: []u32,
    logits: []f32,
    nan_count: usize = 0,
    loaded_start: usize = 0,
    loaded_end: usize = 0,

    fn deinit(self: *RunOutput, a: std.mem.Allocator) void {
        a.free(self.tokens);
        a.free(self.logits);
    }
};

fn runSingleProcess(
    a: std.mem.Allocator,
    model_dir: []const u8,
    max_layers: usize,
    prompt: []const u32,
    steps: usize,
    max_context: u32,
) !RunOutput {
    const pool = objc.Pool.push();
    defer pool.pop();

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    var m = try Model.init(a, &ctx, model_dir, .{
        .max_rows = @max(@as(u32, 128), @as(u32, @intCast(prompt.len))),
        .max_context = max_context,
        .layer_start = 0,
        .layer_end = max_layers,
        .load_embed = true,
        .load_head = true,
    });
    defer m.deinit();

    const V = m.c.vocab_size;
    const tokens = try a.alloc(u32, steps);
    errdefer a.free(tokens);
    const logits = try a.alloc(f32, steps * V);
    errdefer a.free(logits);

    var nan_count: usize = 0;
    var next_tok = try m.prefill(prompt, ErgoStage.max_prompt_chunk);
    tokens[0] = next_tok;
    nan_count += es.copyRowLogitsF32(&m, 0, logits[0..V]);

    for (1..steps) |s| {
        next_tok = try m.stepWithLogits(next_tok);
        tokens[s] = next_tok;
        nan_count += es.copyRowLogitsF32(&m, 0, logits[s * V ..][0..V]);
    }

    return .{
        .tokens = tokens,
        .logits = logits,
        .nan_count = nan_count,
        .loaded_start = m.layer_start,
        .loaded_end = m.layer_end,
    };
}

const FollowerCtx = struct {
    a: std.mem.Allocator,
    model_dir: []const u8,
    ring_opts: stage.Options,
    listener: stage.net.Fd,
    ranges: [2]stage.boot.Range,
    max_layers: u32,
    max_context: u32,
    prompt_len: usize,
    loaded_start: usize = 0,
    loaded_end: usize = 0,
    err: ?anyerror = null,
};

fn followerMain(fc: *FollowerCtx) void {
    followerRun(fc) catch |err| {
        fc.err = err;
    };
}

fn followerRun(fc: *FollowerCtx) !void {
    const pool = objc.Pool.push();
    defer pool.pop();

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    const mine = fc.ranges[1];
    var m = try Model.init(fc.a, &ctx, fc.model_dir, .{
        .max_rows = @max(@as(u32, 128), @as(u32, @intCast(fc.prompt_len))),
        .max_context = fc.max_context,
        .layer_start = mine.first,
        .layer_end = mine.end,
        .load_embed = false,
        .load_head = false,
    });
    defer m.deinit();

    // Verify follower only loaded TFQ6 MoE shards inside [mine.first..mine.end)
    if (m.w.tfq6_store) |*t6| {
        var it = t6.moe_layers.keyIterator();
        while (it.next()) |k| {
            if (k.* < mine.first or k.* >= mine.end) return error.UnexpectedShardLoaded;
        }
    }
    fc.loaded_start = m.layer_start;
    fc.loaded_end = m.layer_end;

    var r = try stage.Ring.join(fc.ring_opts, fc.listener);
    defer r.close();
    defer r.stop();

    var eng = ErgoStage.Engine{ .model = &m, .want_logits = false };
    const own = try Driver.describe(&eng, 1, 2, mine, 1, fc.max_context);
    const model_desc = stage.boot.Model{
        .version = ErgoStage.version,
        .kv_dtype = ErgoStage.kvDtype(&eng),
        .layers = fc.max_layers,
        .boundary = ErgoStage.boundary(&eng),
        .shapes = own.shapes,
        .taps = &.{},
    };
    const next_round = try stage.driver.bootRing(fc.a, &r, &own, &model_desc, &fc.ranges, .metal);
    try Driver.serve(fc.a, &eng, &r, 1, fc.max_context, next_round);
}

fn runLoopbackSplit(
    a: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    split: usize,
    max_layers: usize,
    prompt: []const u32,
    steps: usize,
    max_context: u32,
) !struct { out: RunOutput, follower_start: usize, follower_end: usize } {
    const pool = objc.Pool.push();
    defer pool.pop();

    const cfg_path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .unlimited);
    defer a.free(cfg_bytes);

    const ranges = [2]stage.boot.Range{
        .{ .first = 0, .end = @intCast(split) },
        .{ .first = @intCast(split), .end = @intCast(max_layers) },
    };
    const fp = stage.driver.fingerprint(ErgoStage.version, cfg_bytes, &ranges);
    const key = try es.loadStageKey(a);

    const l0 = try stage.net.listen("127.0.0.1", 0);
    errdefer stage.net.close(l0);
    const l1 = try stage.net.listen("127.0.0.1", 0);
    errdefer stage.net.close(l1);

    const peers = [2]stage.Peer{
        .{ .host = "127.0.0.1", .port = try stage.net.port(l0) },
        .{ .host = "127.0.0.1", .port = try stage.net.port(l1) },
    };

    var fc = FollowerCtx{
        .a = a,
        .model_dir = model_dir,
        .ring_opts = .{
            .rank = 1,
            .world = 2,
            .peers = &peers,
            .fingerprint = fp,
            .key = key,
            .timeout_ns = 120 * std.time.ns_per_s,
        },
        .listener = l1,
        .ranges = ranges,
        .max_layers = @intCast(max_layers),
        .max_context = max_context,
        .prompt_len = prompt.len,
    };

    const th = try std.Thread.spawn(.{}, followerMain, .{&fc});

    var lead_res: RunOutput = undefined;
    var lead_err: ?anyerror = null;
    blk: {
        var ctx0 = mtl.Context.init(1024) catch |e| {
            lead_err = e;
            stage.net.close(l0);
            break :blk;
        };
        defer ctx0.deinit();

        var m0 = Model.init(a, &ctx0, model_dir, .{
            .max_rows = @max(@as(u32, 128), @as(u32, @intCast(prompt.len))),
            .max_context = max_context,
            .layer_start = 0,
            .layer_end = split,
            .load_embed = true,
            .load_head = true,
        }) catch |e| {
            lead_err = e;
            stage.net.close(l0);
            break :blk;
        };
        defer m0.deinit();

        // Verify Stage 0 only loaded TFQ6 MoE shards inside [0..split)
        if (m0.w.tfq6_store) |*t6| {
            var it = t6.moe_layers.keyIterator();
            while (it.next()) |k| {
                if (k.* >= split) {
                    lead_err = error.UnexpectedShardLoaded;
                    stage.net.close(l0);
                    break :blk;
                }
            }
        }

        const r0_opts = stage.Options{
            .rank = 0,
            .world = 2,
            .peers = &peers,
            .fingerprint = fp,
            .key = key,
            .timeout_ns = 120 * std.time.ns_per_s,
        };
        var r0 = stage.Ring.join(r0_opts, l0) catch |e| {
            lead_err = e;
            break :blk;
        };
        defer r0.close();
        defer r0.stop();

        var eng0 = ErgoStage.Engine{ .model = &m0, .want_logits = true };
        const own0 = Driver.describe(&eng0, 0, 2, ranges[0], 1, max_context) catch |e| {
            lead_err = e;
            break :blk;
        };
        const model_desc = stage.boot.Model{
            .version = ErgoStage.version,
            .kv_dtype = ErgoStage.kvDtype(&eng0),
            .layers = @intCast(max_layers),
            .boundary = ErgoStage.boundary(&eng0),
            .shapes = own0.shapes,
            .taps = &.{},
        };
        const next_round = stage.driver.bootRing(a, &r0, &own0, &model_desc, &ranges, .metal) catch |e| {
            lead_err = e;
            break :blk;
        };

        var lead = Driver.Lead.init(a, &eng0, &r0, 1, max_context, next_round) catch |e| {
            lead_err = e;
            break :blk;
        };
        defer lead.deinit(a);

        const V = m0.c.vocab_size;
        const tokens = a.alloc(u32, steps) catch |e| {
            lead_err = e;
            break :blk;
        };
        errdefer a.free(tokens);
        const logits = a.alloc(f32, steps * V) catch |e| {
            a.free(tokens);
            lead_err = e;
            break :blk;
        };

        var nan_count: usize = 0;

        // Prefill prompt in chunks of max_prompt_chunk
        var off: usize = 0;
        var opened = false;
        while (off < prompt.len) {
            const n: usize = @min(prompt.len - off, ErgoStage.max_prompt_chunk);
            const is_last = (off + n == prompt.len);
            eng0.want_logits = is_last;
            const entry = stage.driver.Entry{
                .id = 1,
                .op = if (!opened) .open else .@"continue",
                .rows = @intCast(n),
            };
            opened = true;
            lead.step(&.{entry}, prompt[off..][0..n], .prompt) catch |e| {
                a.free(tokens);
                a.free(logits);
                lead_err = e;
                break :blk;
            };
            off += n;
        }

        var next_tok = eng0.last_tok;
        tokens[0] = next_tok;
        nan_count += es.copyRowLogitsF32(&m0, 0, logits[0..V]);

        eng0.want_logits = true;
        for (1..steps) |s| {
            const tok_in = [1]u32{next_tok};
            const accepted: u32 = if (s == 1) 0 else 1;
            const entry = stage.driver.Entry{
                .id = 1,
                .op = .@"continue",
                .rows = 1,
                .accepted = accepted,
            };
            lead.step(&.{entry}, &tok_in, .window) catch |e| {
                a.free(tokens);
                a.free(logits);
                lead_err = e;
                break :blk;
            };
            next_tok = eng0.last_tok;
            tokens[s] = next_tok;
            nan_count += es.copyRowLogitsF32(&m0, 0, logits[s * V ..][0..V]);
        }

        lead.step(&.{.{ .id = 1, .op = .close }}, &.{}, .window) catch |e| {
            a.free(tokens);
            a.free(logits);
            lead_err = e;
            break :blk;
        };

        lead_res = .{
            .tokens = tokens,
            .logits = logits,
            .nan_count = nan_count,
            .loaded_start = m0.layer_start,
            .loaded_end = m0.layer_end,
        };
    }

    th.join();
    if (lead_err) |e| return e;
    if (fc.err) |e| return e;

    return .{
        .out = lead_res,
        .follower_start = fc.loaded_start,
        .follower_end = fc.loaded_end,
    };
}

pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.smp_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var split: usize = 0;
    var max_layers_opt: ?usize = null;
    var steps: usize = 16;
    var prefill: usize = 64;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model-dir") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--split") and i + 1 < args.len) {
            i += 1;
            split = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--max-layers") and i + 1 < args.len) {
            i += 1;
            max_layers_opt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--steps") and i + 1 < args.len) {
            i += 1;
            steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--prefill") and i + 1 < args.len) {
            i += 1;
            prefill = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else {
            std.debug.print("usage: ergo-stage0-check --model-dir <dir> --split <K> [--max-layers <M>] [--steps <S>] [--prefill <P>] --out <json>\n", .{});
            return 2;
        }
    }

    const dir = model_dir orelse {
        std.debug.print("missing --model-dir\n", .{});
        return 2;
    };
    const out = out_path orelse {
        std.debug.print("missing --out\n", .{});
        return 2;
    };

    const c = try ModelConfig.load(a, dir);
    const max_layers = @min(c.num_layers, max_layers_opt orelse c.num_layers);
    if (split == 0 or split >= max_layers) {
        std.debug.print("invalid --split {d} for max_layers {d}\n", .{ split, max_layers });
        return 2;
    }
    if (steps == 0 or prefill == 0) {
        std.debug.print("--steps and --prefill must be > 0\n", .{});
        return 2;
    }

    const max_context: u32 = @max(@as(u32, 1024), @as(u32, @intCast(prefill + steps + 64)));
    const prompt = try es.buildDeterministicPrompt(a, c, prefill);
    defer a.free(prompt);

    var single = try runSingleProcess(a, dir, max_layers, prompt, steps, max_context);
    defer single.deinit(a);

    var split_res = try runLoopbackSplit(a, io, dir, split, max_layers, prompt, steps, max_context);
    defer split_res.out.deinit(a);

    var max_ulp: u32 = 0;
    for (single.logits, split_res.out.logits) |sa, sb| {
        const d = es.f32UlpDiff(sa, sb);
        if (d > max_ulp) max_ulp = d;
    }
    const toks_eq = std.mem.eql(u32, single.tokens, split_res.out.tokens);
    const bit_exact = (max_ulp == 0) and toks_eq and single.nan_count == 0 and split_res.out.nan_count == 0;
    const sha_split = es.logitsSha256Hex(split_res.out.logits);
    const sha_single = es.logitsSha256Hex(single.logits);

    if (std.fs.path.dirname(out)) |parent| {
        if (parent.len > 0) {
            std.Io.Dir.cwd().access(io, parent, .{}) catch {
                try std.Io.Dir.cwd().createDirPath(io, parent);
            };
        }
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.print(a,
        \\{{
        \\  "bit_exact_vs_single": {s},
        \\  "max_ulp_diff": {d},
        \\  "loaded_layer_range": [{d}, {d}],
        \\  "follower_layer_range": [{d}, {d}],
        \\  "steps": {d},
        \\  "prefill": {d},
        \\  "nan_count": {d},
        \\  "logits_sha256": "{s}",
        \\  "single_logits_sha256": "{s}",
        \\  "greedy_tokens": [
    , .{
        if (bit_exact) "true" else "false",
        max_ulp,
        split_res.out.loaded_start,
        split_res.out.loaded_end,
        split_res.follower_start,
        split_res.follower_end,
        steps,
        prefill,
        split_res.out.nan_count,
        sha_split,
        sha_single,
    });
    for (split_res.out.tokens, 0..) |t, idx| {
        if (idx > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{t});
    }
    try buf.appendSlice(a, "]\n}\n");

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = buf.items });
    return if (bit_exact) 0 else 1;
}

//! `ergo-stage0`: Stage 0 Metal client connecting to Stage 1 (`--peer host:port`)
//! over `fabric/stage` TCP for hybrid PP=2 Ergo inference, oracle verification,
//! multi-stream decode, and sanity prompt suites.
const std = @import("std");
const stage = @import("stage");
const mtl = @import("metal4.zig");
const objc = @import("objc.zig");
const cfg_mod = @import("config.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const es = @import("ergo_stage.zig");

const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const Tokenizer = tok_mod.Tokenizer;
const ErgoStage = es.ErgoStage;
const Driver = es.Driver;
const nowMs = model_mod.nowMs;

const sanity_prompts = [_][]const u8{
    "What is the capital of France? Answer in one short sentence.",
    "Write a Python function to compute the factorial of n.",
    "List three prime numbers greater than 20.",
    "What is 17 * 23? Show the final number.",
    "Write a one-line bash command to count lines in a file named data.txt.",
};

const TimingAccum = struct {
    t_stage0_mac: f64 = 0.0,
    t_stage1_spark: f64 = 0.0,
    t_wire: f64 = 0.0,
    wire_rtt_ms: f64 = 0.0,

    fn addRound(self: *TimingAccum, st: model_mod.StageTiming) void {
        self.t_stage0_mac += st.stage0_mac_ms;
        const remote = @max(st.remote_ms, 0.0);
        if (remote > 0.0) {
            const wire_est = @max(st.give_ms, self.wire_rtt_ms);
            const wire_clamped = @min(remote * 0.9, @max(wire_est, @min(remote * 0.1, 0.001)));
            self.t_wire += wire_clamped;
            self.t_stage1_spark += @max(remote - wire_clamped, 0.001);
        }
    }
};

fn measureWireRttMs(lead: *Driver.Lead) !f64 {
    const rounds: usize = 3;
    var best: f64 = std.math.inf(f64);
    for (0..rounds) |_| {
        const t0 = nowMs();
        try lead.beat();
        const dt = nowMs() - t0;
        if (dt < best) best = dt;
    }
    return if (std.math.isFinite(best) and best > 0.0) best else 0.01;
}

fn runStreamPrefill(
    lead: *Driver.Lead,
    eng: *ErgoStage.Engine,
    stream_id: u32,
    prompt: []const u32,
    timing: *TimingAccum,
) !u32 {
    var off: usize = 0;
    var opened = false;
    while (off < prompt.len) {
        const n: usize = @min(prompt.len - off, ErgoStage.max_prompt_chunk);
        const is_last = (off + n == prompt.len);
        eng.want_logits = is_last;
        const entry = stage.driver.Entry{
            .id = stream_id,
            .op = if (!opened) .open else .@"continue",
            .rows = @intCast(n),
        };
        opened = true;
        try lead.step(&.{entry}, prompt[off..][0..n], .prompt);
        timing.addRound(eng.model.last_stage_timing);
        off += n;
    }
    return eng.last_tok;
}

pub fn main(init: std.process.Init) !u8 {
    const pool = objc.Pool.push();
    defer pool.pop();

    const a = std.heap.smp_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir: ?[]const u8 = null;
    var peer_spec: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var oracle_path: ?[]const u8 = null;
    var split: usize = 0;
    var max_layers_opt: ?usize = null;
    var steps: usize = 16;
    var prefill: usize = 64;
    var streams: usize = 1;
    var sanity_suite: bool = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model-dir") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--peer") and i + 1 < args.len) {
            i += 1;
            peer_spec = args[i];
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
        } else if (std.mem.eql(u8, arg, "--streams") and i + 1 < args.len) {
            i += 1;
            streams = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--oracle") and i + 1 < args.len) {
            i += 1;
            oracle_path = args[i];
        } else if (std.mem.eql(u8, arg, "--sanity-suite")) {
            sanity_suite = true;
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else {
            std.debug.print(
                "usage: ergo-stage0 --model-dir <dir> --split <K> --peer <host:port> [--max-layers <M>] [--steps <S>] [--prefill <P>] [--streams <N>] [--oracle <json>] [--sanity-suite] --out <json>\n",
                .{},
            );
            return 2;
        }
    }

    const dir = model_dir orelse {
        std.debug.print("missing --model-dir\n", .{});
        return 2;
    };
    const peer_str = peer_spec orelse {
        std.debug.print("missing --peer\n", .{});
        return 2;
    };
    const out = out_path orelse {
        std.debug.print("missing --out\n", .{});
        return 2;
    };

    if (streams == 0 or streams > ErgoStage.most_streams) {
        std.debug.print("--streams must be in 1..{d}\n", .{ErgoStage.most_streams});
        return 2;
    }
    if (steps == 0 or prefill == 0) {
        std.debug.print("--steps and --prefill must be > 0\n", .{});
        return 2;
    }

    const peer = try es.parseHostPort(peer_str);
    const c = try ModelConfig.load(a, dir);
    const max_layers = @min(c.num_layers, max_layers_opt orelse c.num_layers);
    if (split == 0 or split >= max_layers) {
        std.debug.print("invalid --split {d} for max_layers {d}\n", .{ split, max_layers });
        return 2;
    }

    var oracle_opt: ?es.OracleData = if (oracle_path) |op| try es.loadOracleJson(a, io, op) else null;
    defer if (oracle_opt) |*od| od.deinit(a);

    const slot_need: u32 = @max(@as(u32, 1024), @as(u32, @intCast(prefill + steps + 128)));
    const max_context: u32 = if (streams > 1)
        ((slot_need + 255) & ~@as(u32, 255)) * @as(u32, @intCast(streams))
    else
        @max(@as(u32, 4096), slot_need);

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    var m = try Model.init(a, &ctx, dir, .{
        .max_rows = @max(@as(u32, 128), @as(u32, @intCast(@min(prefill, ErgoStage.max_prompt_chunk)))),
        .max_context = max_context,
        .max_ergo_slots = @intCast(streams),
        .layer_start = 0,
        .layer_end = split,
        .load_embed = true,
        .load_head = true,
    });
    defer m.deinit();

    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .unlimited);
    defer a.free(cfg_bytes);

    const ranges = [2]stage.boot.Range{
        .{ .first = 0, .end = @intCast(split) },
        .{ .first = @intCast(split), .end = @intCast(max_layers) },
    };
    const fp = stage.driver.fingerprint(ErgoStage.version, cfg_bytes, &ranges);
    const key = try es.loadStageKey(a);

    var ring = try es.connectStage0Duplex(peer, fp, key, 180 * std.time.ns_per_s);
    defer ring.close();
    defer ring.stop();

    var eng = ErgoStage.Engine{ .model = &m, .want_logits = true };
    const own = try Driver.describe(&eng, 0, 2, ranges[0], @intCast(streams), max_context);
    const model_desc = stage.boot.Model{
        .version = ErgoStage.version,
        .kv_dtype = ErgoStage.kvDtype(&eng),
        .layers = @intCast(max_layers),
        .boundary = ErgoStage.boundary(&eng),
        .shapes = own.shapes,
        .taps = &.{},
    };
    const next_round = try es.bootRingStage0Hetero(a, &ring, &own, &model_desc, &ranges);

    var lead = try Driver.Lead.init(a, &eng, &ring, @intCast(streams), max_context, next_round);
    defer lead.deinit(a);

    var timing = TimingAccum{};
    timing.wire_rtt_ms = try measureWireRttMs(&lead);

    const V = m.c.vocab_size;
    var nan_count: usize = 0;
    var greedy_tokens = try a.alloc(u32, steps);
    defer a.free(greedy_tokens);
    @memset(greedy_tokens, 0);
    const step_logits = try a.alloc(f32, steps * V);
    defer a.free(step_logits);
    @memset(step_logits, 0.0);

    var sanity_outputs: std.ArrayList([]u8) = .empty;
    defer {
        for (sanity_outputs.items) |s| a.free(s);
        sanity_outputs.deinit(a);
    }

    var all_sha = std.crypto.hash.sha2.Sha256.init(.{});

    if (sanity_suite) {
        var tok_opt: ?Tokenizer = Tokenizer.load(a, dir) catch null;
        defer if (tok_opt) |*tk| tk.deinit();

        for (sanity_prompts, 0..) |prompt_text, p_idx| {
            const p_toks: []u32 = if (tok_opt) |*tk| blk: {
                const formatted = try tk.formatChat(a, prompt_text, false);
                defer a.free(formatted);
                break :blk try tk.encode(a, formatted);
            } else try es.buildDeterministicPrompt(a, c, prefill);
            defer a.free(p_toks);

            const sid: u32 = @intCast(p_idx + 1);
            var next_tok = try runStreamPrefill(&lead, &eng, sid, p_toks, &timing);
            var gen_text: std.ArrayList(u8) = .empty;
            defer gen_text.deinit(a);

            const row_tmp = try a.alloc(f32, V);
            defer a.free(row_tmp);

            for (0..steps) |s| {
                if (s > 0) {
                    const tok_in = [1]u32{next_tok};
                    const accepted: u32 = if (s == 1) 0 else 1;
                    eng.want_logits = true;
                    try lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window);
                    timing.addRound(m.last_stage_timing);
                    next_tok = eng.last_tok;
                }
                nan_count += es.copyRowLogitsF32(&m, 0, row_tmp);
                all_sha.update(std.mem.sliceAsBytes(row_tmp));
                if (p_idx == 0) {
                    greedy_tokens[s] = next_tok;
                    @memcpy(step_logits[s * V ..][0..V], row_tmp);
                }
                if (tok_opt) |*tk| {
                    if (c.isEos(next_tok)) break;
                    try gen_text.appendSlice(a, tk.decodeToken(next_tok));
                } else {
                    try gen_text.print(a, "{d} ", .{next_tok});
                }
            }
            try lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window);
            try sanity_outputs.append(a, try gen_text.toOwnedSlice(a));
        }
    } else if (streams == 1) {
        const prompt = if (oracle_opt) |*od|
            try a.dupe(u32, od.prompt_tokens)
        else
            try es.buildDeterministicPrompt(a, c, prefill);
        defer a.free(prompt);

        var next_tok = try runStreamPrefill(&lead, &eng, 1, prompt, &timing);
        greedy_tokens[0] = next_tok;
        nan_count += es.copyRowLogitsF32(&m, 0, step_logits[0..V]);

        eng.want_logits = true;
        for (1..steps) |s| {
            const tok_in = [1]u32{next_tok};
            const accepted: u32 = if (s == 1) 0 else 1;
            try lead.step(&.{.{ .id = 1, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window);
            timing.addRound(m.last_stage_timing);
            next_tok = eng.last_tok;
            greedy_tokens[s] = next_tok;
            nan_count += es.copyRowLogitsF32(&m, 0, step_logits[s * V ..][0..V]);
        }
        try lead.step(&.{.{ .id = 1, .op = .close }}, &.{}, .window);
        all_sha.update(std.mem.sliceAsBytes(step_logits));
    } else {
        // Multi-stream concurrent decode (`--streams N >= 2`).
        // Stream 0 uses oracle prompt when `--oracle` is provided so RFC #2005 scoring is exact.
        var cur_toks: [ErgoStage.most_streams]u32 = @splat(0);
        for (0..streams) |s_idx| {
            const p = if (s_idx == 0 and oracle_opt != null)
                try a.dupe(u32, oracle_opt.?.prompt_tokens)
            else
                try es.buildDeterministicPrompt(a, c, prefill);
            defer a.free(p);

            cur_toks[s_idx] = try runStreamPrefill(&lead, &eng, @intCast(s_idx + 1), p, &timing);
            if (s_idx == 0) {
                greedy_tokens[0] = cur_toks[0];
                nan_count += es.copyRowLogitsF32(&m, 0, step_logits[0..V]);
            }
        }

        var entries: [ErgoStage.most_streams]stage.driver.Entry = undefined;
        var ids_in: [ErgoStage.most_streams]u32 = undefined;
        eng.want_logits = true;
        for (1..steps) |step_i| {
            const accepted: u32 = if (step_i == 1) 0 else 1;
            for (0..streams) |s_idx| {
                entries[s_idx] = .{
                    .id = @intCast(s_idx + 1),
                    .op = .@"continue",
                    .rows = 1,
                    .accepted = accepted,
                };
                ids_in[s_idx] = cur_toks[s_idx];
            }
            try lead.step(entries[0..streams], ids_in[0..streams], .window);
            timing.addRound(m.last_stage_timing);
            for (0..streams) |s_idx| {
                cur_toks[s_idx] = eng.last_batch_toks[s_idx];
            }
            greedy_tokens[step_i] = cur_toks[0];
            nan_count += es.copyRowLogitsF32(&m, 0, step_logits[step_i * V ..][0..V]);
        }

        for (0..streams) |s_idx| {
            entries[s_idx] = .{ .id = @intCast(s_idx + 1), .op = .close };
        }
        try lead.step(entries[0..streams], &.{}, .window);
        all_sha.update(std.mem.sliceAsBytes(step_logits));
    }

    var digest: [32]u8 = undefined;
    all_sha.final(&digest);
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    const om = if (oracle_opt) |*od|
        es.scoreAgainstOracle(greedy_tokens, step_logits, V, od)
    else
        es.OracleMetrics{};

    const rss_gib = es.macRssGib();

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
        \\  "logits_sha256": "{s}",
        \\  "loaded_layer_range": [{d}, {d}],
        \\  "streams": {d},
        \\  "steps": {d},
        \\  "prefill": {d},
        \\  "greedy_tokens": [
    , .{ sha_hex, m.layer_start, m.layer_end, streams, steps, prefill });
    for (greedy_tokens, 0..) |t, idx| {
        if (idx > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{t});
    }
    try buf.print(a,
        \\],
        \\  "kl_vs_fp64": {d:.8},
        \\  "max_logit_diff": {d:.6},
        \\  "top1_agree": {d:.6},
        \\  "greedy_splits": {d},
        \\  "nan_count": {d},
        \\  "mac_rss_gib": {d:.4},
        \\  "timing_ms": {{
        \\    "t_stage0_mac": {d:.4},
        \\    "t_stage1_spark": {d:.4},
        \\    "t_wire": {d:.4}
        \\  }},
        \\  "outputs": [
    , .{
        om.kl_vs_fp64,
        om.max_logit_diff,
        om.top1_agree,
        om.greedy_splits,
        nan_count,
        rss_gib,
        timing.t_stage0_mac,
        timing.t_stage1_spark,
        timing.t_wire,
    });
    for (sanity_outputs.items, 0..) |s, idx| {
        if (idx > 0) try buf.append(a, ',');
        try es.appendJsonEscapedString(a, &buf, s);
    }
    try buf.appendSlice(a, "]\n}\n");

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = buf.items });
    return 0;
}

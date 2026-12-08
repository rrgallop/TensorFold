//! `ergo-stage0`: Stage 0 Metal client connecting to Stage 1 (`--peer host:port`)
//! over `fabric/stage` TCP for hybrid PP=2 Ergo inference, oracle verification,
//! multi-stream decode, warm repeat determinism, soak testing, and sanity prompt suites.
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
    prefill_ms: f64 = 0.0,
    prefill_tokens: usize = 0,
    decode_ms: f64 = 0.0,
    decode_mac_ms: f64 = 0.0,
    decode_spark_ms: f64 = 0.0,
    decode_wire_ms: f64 = 0.0,
    decode_tokens: usize = 0,

    fn resetWork(self: *TimingAccum) void {
        const rtt = self.wire_rtt_ms;
        self.* = .{ .wire_rtt_ms = rtt };
    }

    fn addRound(self: *TimingAccum, st: model_mod.StageTiming, is_decode: bool, tokens: usize) void {
        self.t_stage0_mac += st.stage0_mac_ms;
        const remote = @max(st.remote_ms, 0.0);
        var wire_part: f64 = 0.0;
        var spark_part: f64 = 0.0;
        if (remote > 0.0) {
            const wire_est = @max(st.give_ms, self.wire_rtt_ms);
            wire_part = @min(remote * 0.9, @max(wire_est, @min(remote * 0.1, 0.001)));
            spark_part = @max(remote - wire_part, 0.001);
            self.t_wire += wire_part;
            self.t_stage1_spark += spark_part;
        }
        const total = st.stage0_mac_ms + remote;
        if (is_decode) {
            self.decode_ms += total;
            self.decode_mac_ms += st.stage0_mac_ms;
            self.decode_spark_ms += spark_part;
            self.decode_wire_ms += wire_part;
            self.decode_tokens += tokens;
        } else {
            self.prefill_ms += total;
            self.prefill_tokens += tokens;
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
    const chunk_cap: usize = @min(@as(usize, ErgoStage.max_prompt_chunk), 512);
    while (off < prompt.len) {
        const n: usize = @min(prompt.len - off, chunk_cap);
        const is_last = (off + n == prompt.len);
        eng.want_logits = is_last;
        const entry = stage.driver.Entry{
            .id = stream_id,
            .op = if (!opened) .open else .@"continue",
            .rows = @intCast(n),
        };
        opened = true;
        try lead.step(&.{entry}, prompt[off..][0..n], .prompt);
        timing.addRound(eng.model.last_stage_timing, false, n);
        off += n;
    }
    return eng.last_tok;
}

const BenchMode = enum { none, sweep, full };

const CellResult = struct {
    decode_tok_s: f64 = 0.0,
    prefill_tok_s: f64 = 0.0,
    repeat_0bit_exact: bool = true,
    nan_count: usize = 0,
    timing: TimingAccum = .{},
};

fn runBenchCell(
    a: std.mem.Allocator,
    c: ModelConfig,
    m: *Model,
    lead: *Driver.Lead,
    eng: *ErgoStage.Engine,
    next_sid: *u32,
    wire_rtt_ms: f64,
    n_streams: usize,
    n_steps: usize,
    n_prefill: usize,
    n_repeats: usize,
) !CellResult {
    const V = m.c.vocab_size;
    const row_tmp = try a.alloc(f32, V);
    defer a.free(row_tmp);

    var timing = TimingAccum{ .wire_rtt_ms = wire_rtt_ms };
    var first_sha: [64]u8 = @splat('0');
    var exact = true;
    var nan_count: usize = 0;

    for (0..n_repeats) |rep| {
        timing.resetWork();
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        if (n_streams == 1) {
            const prompt = try es.buildDeterministicPrompt(a, c, n_prefill);
            defer a.free(prompt);
            const sid = next_sid.*;
            next_sid.* += 1;
            var next_tok = try runStreamPrefill(lead, eng, sid, prompt, &timing);
            nan_count += es.copyRowLogitsF32(m, 0, row_tmp);
            sha.update(std.mem.sliceAsBytes(row_tmp));
            eng.want_logits = true;
            for (1..n_steps) |s| {
                const tok_in = [1]u32{next_tok};
                const accepted: u32 = if (s == 1) 0 else 1;
                try lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window);
                timing.addRound(m.last_stage_timing, true, 1);
                next_tok = eng.last_tok;
                nan_count += es.copyRowLogitsF32(m, 0, row_tmp);
                sha.update(std.mem.sliceAsBytes(row_tmp));
            }
            try lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window);
        } else {
            var sids: [ErgoStage.most_streams]u32 = undefined;
            var cur_toks: [ErgoStage.most_streams]u32 = @splat(0);
            for (0..n_streams) |s_idx| {
                sids[s_idx] = next_sid.*;
                next_sid.* += 1;
                const p = try es.buildDeterministicPrompt(a, c, n_prefill);
                defer a.free(p);
                cur_toks[s_idx] = try runStreamPrefill(lead, eng, sids[s_idx], p, &timing);
                if (s_idx == 0) {
                    nan_count += es.copyRowLogitsF32(m, 0, row_tmp);
                    sha.update(std.mem.sliceAsBytes(row_tmp));
                }
            }
            var entries: [ErgoStage.most_streams]stage.driver.Entry = undefined;
            var ids_in: [ErgoStage.most_streams]u32 = undefined;
            eng.want_logits = true;
            for (1..n_steps) |step_i| {
                const accepted: u32 = if (step_i == 1) 0 else 1;
                for (0..n_streams) |s_idx| {
                    entries[s_idx] = .{ .id = sids[s_idx], .op = .@"continue", .rows = 1, .accepted = accepted };
                    ids_in[s_idx] = cur_toks[s_idx];
                }
                try lead.step(entries[0..n_streams], ids_in[0..n_streams], .window);
                timing.addRound(m.last_stage_timing, true, n_streams);
                for (0..n_streams) |s_idx| cur_toks[s_idx] = eng.last_batch_toks[s_idx];
                nan_count += es.copyRowLogitsF32(m, 0, row_tmp);
                sha.update(std.mem.sliceAsBytes(row_tmp));
            }
            for (0..n_streams) |s_idx| entries[s_idx] = .{ .id = sids[s_idx], .op = .close };
            try lead.step(entries[0..n_streams], &.{}, .window);
        }
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (rep == 0) {
            first_sha = hex;
        } else if (!std.mem.eql(u8, &first_sha, &hex)) {
            exact = false;
        }
    }

    const dec_tok_s = if (timing.decode_ms > 0.0) @as(f64, @floatFromInt(timing.decode_tokens)) * 1000.0 / timing.decode_ms else 0.0;
    const pre_tok_s = if (timing.prefill_ms > 0.0) @as(f64, @floatFromInt(timing.prefill_tokens)) * 1000.0 / timing.prefill_ms else 0.0;
    return .{
        .decode_tok_s = dec_tok_s,
        .prefill_tok_s = pre_tok_s,
        .repeat_0bit_exact = exact,
        .nan_count = nan_count,
        .timing = timing,
    };
}

fn appendTimingJson(a: std.mem.Allocator, buf: *std.ArrayList(u8), t: TimingAccum) !void {
    try buf.print(a,
        \\{{
        \\    "t_stage0_mac": {d:.4},
        \\    "t_stage1_spark": {d:.4},
        \\    "t_wire": {d:.4},
        \\    "prefill_ms": {d:.4},
        \\    "decode_ms": {d:.4},
        \\    "decode_mac_ms": {d:.4},
        \\    "decode_spark_ms": {d:.4},
        \\    "decode_wire_ms": {d:.4},
        \\    "decode_tokens": {d},
        \\    "wire_rtt_ms": {d:.4}
        \\  }}
    , .{
        t.t_stage0_mac,
        t.t_stage1_spark,
        t.t_wire,
        t.prefill_ms,
        t.decode_ms,
        t.decode_mac_ms,
        t.decode_spark_ms,
        t.decode_wire_ms,
        t.decode_tokens,
        t.wire_rtt_ms,
    });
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
    var repeats: usize = 1;
    var soak_requests: usize = 0;
    var sanity_suite: bool = false;
    var do_prefault: bool = true;
    var bench_mode: BenchMode = .none;
    var prefill_lens_csv: []const u8 = "512,2048,4096";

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
        } else if (std.mem.eql(u8, arg, "--repeat") and i + 1 < args.len) {
            i += 1;
            repeats = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--soak") and i + 1 < args.len) {
            i += 1;
            soak_requests = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--oracle") and i + 1 < args.len) {
            i += 1;
            oracle_path = args[i];
        } else if (std.mem.eql(u8, arg, "--sanity-suite")) {
            sanity_suite = true;
        } else if (std.mem.eql(u8, arg, "--no-prefault")) {
            do_prefault = false;
        } else if (std.mem.eql(u8, arg, "--bench-mode") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "sweep")) {
                bench_mode = .sweep;
            } else if (std.mem.eql(u8, args[i], "full")) {
                bench_mode = .full;
            } else {
                std.debug.print("invalid --bench-mode: {s}\n", .{args[i]});
                return 2;
            }
        } else if (std.mem.eql(u8, arg, "--prefill-lens") and i + 1 < args.len) {
            i += 1;
            prefill_lens_csv = args[i];
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else {
            std.debug.print(
                "usage: ergo-stage0 --model-dir <dir> --split <K> --peer <host:port> [--max-layers <M>] [--steps <S>] [--prefill <P>] [--streams <N>] [--repeat <R>] [--soak <N>] [--oracle <json>] [--sanity-suite] [--no-prefault] --out <json>\n",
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
    if (steps == 0 or prefill == 0 or repeats == 0) {
        std.debug.print("--steps, --prefill, and --repeat must be > 0\n", .{});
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

    const slot_need: u32 = if (bench_mode == .full)
        4096
    else if (bench_mode == .sweep)
        @max(@as(u32, 1024), @as(u32, @intCast(prefill + steps + 128)))
    else
        @max(@as(u32, 1024), @as(u32, @intCast(prefill + steps + 128)));
    const eff_streams: usize = if (bench_mode == .full) 4 else if (bench_mode == .sweep) 2 else streams;
    const max_context: u32 = if (eff_streams > 1)
        ((slot_need + 255) & ~@as(u32, 255)) * @as(u32, @intCast(eff_streams))
    else
        @max(@as(u32, 4096), slot_need);
    const stage1_context: u32 = if (bench_mode != .none) ((slot_need + 255) & ~@as(u32, 255)) else max_context;

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    var m = try Model.init(a, &ctx, dir, .{
        .max_rows = @max(@as(u32, 128), @as(u32, @intCast(@min(prefill, @as(usize, 512))))),
        .max_context = max_context,
        .max_ergo_slots = @intCast(eff_streams),
        .layer_start = 0,
        .layer_end = split,
        .load_embed = true,
        .load_head = true,
    });
    defer m.deinit();

    var prefault_gib: f64 = 0.0;
    var prefault_ms: f64 = 0.0;
    if (do_prefault) {
        if (m.w.tfq6_store) |*store| {
            const t_pf0 = nowMs();
            const pf_bytes = store.prefaultAll();
            prefault_ms = nowMs() - t_pf0;
            prefault_gib = @as(f64, @floatFromInt(pf_bytes)) / (1024.0 * 1024.0 * 1024.0);
            std.debug.print("[stage0] prefaulted {d:.2} GiB of TFQ6 shards in {d:.1} ms\n", .{ prefault_gib, prefault_ms });
        }
    }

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
    const own = try Driver.describe(&eng, 0, 2, ranges[0], @intCast(eff_streams), stage1_context);
    const model_desc = stage.boot.Model{
        .version = ErgoStage.version,
        .kv_dtype = ErgoStage.kvDtype(&eng),
        .layers = @intCast(max_layers),
        .boundary = ErgoStage.boundary(&eng),
        .shapes = own.shapes,
        .taps = &.{},
    };
    const next_round = try es.bootRingStage0Hetero(a, &ring, &own, &model_desc, &ranges);

    var lead = try Driver.Lead.init(a, &eng, &ring, @intCast(eff_streams), stage1_context, next_round);
    defer lead.deinit(a);

    var timing = TimingAccum{};
    timing.wire_rtt_ms = try measureWireRttMs(&lead);

    if (bench_mode != .none) {
        var next_sid_b: u32 = 1;
        const r1 = try runBenchCell(a, c, &m, &lead, &eng, &next_sid_b, timing.wire_rtt_ms, 1, steps, prefill, repeats);
        const r2 = try runBenchCell(a, c, &m, &lead, &eng, &next_sid_b, timing.wire_rtt_ms, 2, @min(steps, 64), prefill, repeats);
        var r4 = CellResult{};
        var total_nans = r1.nan_count + r2.nan_count;

        const PrefillItem = struct { tokens: usize, prefill_ms: f64, prefill_tok_s: f64 };
        var pf_items: std.ArrayList(PrefillItem) = .empty;
        defer pf_items.deinit(a);

        var soak_fail_b: usize = 0;
        var soak_drift_b: f64 = 0.0;
        const soak_n_eff: usize = if (bench_mode == .full) soak_requests else 0;

        if (bench_mode == .full) {
            r4 = try runBenchCell(a, c, &m, &lead, &eng, &next_sid_b, timing.wire_rtt_ms, 4, @min(steps, 32), prefill, repeats);
            total_nans += r4.nan_count;

            var it_pl = std.mem.splitScalar(u8, prefill_lens_csv, ',');
            while (it_pl.next()) |tok_s| {
                const trimmed = std.mem.trim(u8, tok_s, " \t");
                if (trimmed.len == 0) continue;
                const pl = try std.fmt.parseInt(usize, trimmed, 10);
                const rp = try runBenchCell(a, c, &m, &lead, &eng, &next_sid_b, timing.wire_rtt_ms, 1, 1, pl, 1);
                total_nans += rp.nan_count;
                try pf_items.append(a, .{
                    .tokens = pl,
                    .prefill_ms = rp.timing.prefill_ms,
                    .prefill_tok_s = rp.prefill_tok_s,
                });
            }

            if (soak_n_eff > 0) {
                const rss0 = es.macRssGib();
                for (0..soak_n_eff) |req_i| {
                    const p_len: usize = if ((req_i % 3) == 0) @min(prefill, 256) else if ((req_i % 3) == 1) @min(prefill, 64) else prefill;
                    const p = try es.buildDeterministicPrompt(a, c, @max(p_len, 8));
                    defer a.free(p);
                    const sid = next_sid_b;
                    next_sid_b += 1;
                    var soak_t = TimingAccum{ .wire_rtt_ms = timing.wire_rtt_ms };
                    var tok = runStreamPrefill(&lead, &eng, sid, p, &soak_t) catch {
                        soak_fail_b += 1;
                        continue;
                    };
                    const soak_steps: usize = @min(steps, 16);
                    eng.want_logits = true;
                    var ok = true;
                    for (1..soak_steps) |s| {
                        const tok_in = [1]u32{tok};
                        const accepted: u32 = if (s == 1) 0 else 1;
                        lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window) catch {
                            soak_fail_b += 1;
                            ok = false;
                            break;
                        };
                        tok = eng.last_tok;
                    }
                    if (ok) {
                        lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window) catch {
                            soak_fail_b += 1;
                        };
                    }
                }
                const rss1 = es.macRssGib();
                soak_drift_b = @max(0.0, (rss1 - rss0) * 1024.0);
            }
        }

        const rss_gib_b = es.macRssGib();
        if (std.fs.path.dirname(out)) |parent| {
            if (parent.len > 0) {
                std.Io.Dir.cwd().access(io, parent, .{}) catch {
                    try std.Io.Dir.cwd().createDirPath(io, parent);
                };
            }
        }
        var jb: std.ArrayList(u8) = .empty;
        defer jb.deinit(a);
        try jb.print(a,
            \\{{
            \\  "bench_mode": "{s}",
            \\  "loaded_layer_range": [{d}, {d}],
            \\  "prefault_gib": {d:.4},
            \\  "prefault_ms": {d:.2},
            \\  "mac_rss_gib": {d:.4},
            \\  "repeat_0bit_exact": {s},
            \\  "nan_count": {d},
            \\  "wire_rtt_ms": {d:.4},
            \\  "decode_1stream_tok_s": {d:.4},
            \\  "decode_2stream_agg_tok_s": {d:.4},
            \\  "decode_4stream_agg_tok_s": {d:.4},
            \\  "timing_1s_ms": 
        , .{
            @tagName(bench_mode),
            m.layer_start,
            m.layer_end,
            prefault_gib,
            prefault_ms,
            rss_gib_b,
            if (r1.repeat_0bit_exact and r2.repeat_0bit_exact) "true" else "false",
            total_nans,
            timing.wire_rtt_ms,
            r1.decode_tok_s,
            r2.decode_tok_s,
            r4.decode_tok_s,
        });
        try appendTimingJson(a, &jb, r1.timing);
        try jb.appendSlice(a, ",\n  \"timing_2s_ms\": ");
        try appendTimingJson(a, &jb, r2.timing);
        try jb.appendSlice(a, ",\n  \"timing_4s_ms\": ");
        try appendTimingJson(a, &jb, r4.timing);
        try jb.appendSlice(a, ",\n  \"prefill_sweep\": [");
        for (pf_items.items, 0..) |item, idx| {
            if (idx > 0) try jb.append(a, ',');
            try jb.print(a, "\n    {{\"tokens\": {d}, \"prefill_ms\": {d:.4}, \"prefill_tok_s\": {d:.4}}}", .{
                item.tokens,
                item.prefill_ms,
                item.prefill_tok_s,
            });
        }
        try jb.print(a,
            \\
            \\  ],
            \\  "soak_requests": {d},
            \\  "soak_failures": {d},
            \\  "soak_rss_drift_mib": {d:.2}
            \\}}
            \\
        , .{ soak_n_eff, soak_fail_b, soak_drift_b });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = jb.items });
        return 0;
    }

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

    var first_sha_hex: [64]u8 = @splat('0');
    var last_sha_hex: [64]u8 = @splat('0');
    var repeat_0bit_exact: bool = true;
    var next_sid: u32 = 1;

    var tok_opt: ?Tokenizer = if (sanity_suite) (Tokenizer.load(a, dir) catch null) else null;
    defer if (tok_opt) |*tk| tk.deinit();

    for (0..repeats) |rep| {
        timing.resetWork();
        for (sanity_outputs.items) |s| a.free(s);
        sanity_outputs.clearRetainingCapacity();
        @memset(greedy_tokens, 0);
        @memset(step_logits, 0.0);

        var all_sha = std.crypto.hash.sha2.Sha256.init(.{});

        if (sanity_suite) {
            for (sanity_prompts, 0..) |prompt_text, p_idx| {
                const p_toks: []u32 = if (tok_opt) |*tk| blk: {
                    const formatted = try tk.formatChat(a, prompt_text, false);
                    defer a.free(formatted);
                    break :blk try tk.encode(a, formatted);
                } else try es.buildDeterministicPrompt(a, c, prefill);
                defer a.free(p_toks);

                const sid = next_sid;
                next_sid += 1;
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
                        timing.addRound(m.last_stage_timing, true, 1);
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

            const sid = next_sid;
            next_sid += 1;
            var next_tok = try runStreamPrefill(&lead, &eng, sid, prompt, &timing);
            greedy_tokens[0] = next_tok;
            nan_count += es.copyRowLogitsF32(&m, 0, step_logits[0..V]);

            eng.want_logits = true;
            for (1..steps) |s| {
                const tok_in = [1]u32{next_tok};
                const accepted: u32 = if (s == 1) 0 else 1;
                try lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window);
                timing.addRound(m.last_stage_timing, true, 1);
                next_tok = eng.last_tok;
                greedy_tokens[s] = next_tok;
                nan_count += es.copyRowLogitsF32(&m, 0, step_logits[s * V ..][0..V]);
            }
            try lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window);
            all_sha.update(std.mem.sliceAsBytes(step_logits));
        } else {
            var sids: [ErgoStage.most_streams]u32 = undefined;
            var cur_toks: [ErgoStage.most_streams]u32 = @splat(0);
            for (0..streams) |s_idx| {
                sids[s_idx] = next_sid;
                next_sid += 1;
                const p = if (s_idx == 0 and oracle_opt != null)
                    try a.dupe(u32, oracle_opt.?.prompt_tokens)
                else
                    try es.buildDeterministicPrompt(a, c, prefill);
                defer a.free(p);

                cur_toks[s_idx] = try runStreamPrefill(&lead, &eng, sids[s_idx], p, &timing);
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
                        .id = sids[s_idx],
                        .op = .@"continue",
                        .rows = 1,
                        .accepted = accepted,
                    };
                    ids_in[s_idx] = cur_toks[s_idx];
                }
                try lead.step(entries[0..streams], ids_in[0..streams], .window);
                timing.addRound(m.last_stage_timing, true, streams);
                for (0..streams) |s_idx| {
                    cur_toks[s_idx] = eng.last_batch_toks[s_idx];
                }
                greedy_tokens[step_i] = cur_toks[0];
                nan_count += es.copyRowLogitsF32(&m, 0, step_logits[step_i * V ..][0..V]);
            }

            for (0..streams) |s_idx| {
                entries[s_idx] = .{ .id = sids[s_idx], .op = .close };
            }
            try lead.step(entries[0..streams], &.{}, .window);
            all_sha.update(std.mem.sliceAsBytes(step_logits));
        }

        var digest: [32]u8 = undefined;
        all_sha.final(&digest);
        last_sha_hex = std.fmt.bytesToHex(digest, .lower);
        if (rep == 0) {
            first_sha_hex = last_sha_hex;
        } else if (!std.mem.eql(u8, &first_sha_hex, &last_sha_hex)) {
            repeat_0bit_exact = false;
        }
    }

    var soak_failures: usize = 0;
    var soak_rss_start: f64 = 0.0;
    var soak_rss_peak: f64 = 0.0;
    var soak_rss_end: f64 = 0.0;
    if (soak_requests > 0) {
        soak_rss_start = es.macRssGib();
        soak_rss_peak = soak_rss_start;
        for (0..soak_requests) |req_i| {
            const p_len: usize = if ((req_i % 3) == 0) @min(prefill, 256) else if ((req_i % 3) == 1) @min(prefill, 64) else prefill;
            const p = try es.buildDeterministicPrompt(a, c, @max(p_len, 8));
            defer a.free(p);
            const sid = next_sid;
            next_sid += 1;
            var soak_t = TimingAccum{ .wire_rtt_ms = timing.wire_rtt_ms };
            var tok = runStreamPrefill(&lead, &eng, sid, p, &soak_t) catch {
                soak_failures += 1;
                continue;
            };
            const soak_steps: usize = @min(steps, 16);
            eng.want_logits = true;
            var ok = true;
            for (1..soak_steps) |s| {
                const tok_in = [1]u32{tok};
                const accepted: u32 = if (s == 1) 0 else 1;
                lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window) catch {
                    soak_failures += 1;
                    ok = false;
                    break;
                };
                tok = eng.last_tok;
            }
            if (ok) {
                lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window) catch {
                    soak_failures += 1;
                };
            }
            const cur_rss = es.macRssGib();
            if (cur_rss > soak_rss_peak) soak_rss_peak = cur_rss;
        }
        soak_rss_end = es.macRssGib();
    }

    const om = if (oracle_opt) |*od|
        es.scoreAgainstOracle(greedy_tokens, step_logits, V, od)
    else
        es.OracleMetrics{};

    const rss_gib = es.macRssGib();
    const decode_tok_s = if (timing.decode_ms > 0.0) @as(f64, @floatFromInt(timing.decode_tokens)) * 1000.0 / timing.decode_ms else 0.0;
    const prefill_tok_s = if (timing.prefill_ms > 0.0) @as(f64, @floatFromInt(timing.prefill_tokens)) * 1000.0 / timing.prefill_ms else 0.0;
    const soak_drift_mib = @max(0.0, (soak_rss_end - soak_rss_start) * 1024.0);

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
        \\  "first_run_sha256": "{s}",
        \\  "repeats": {d},
        \\  "repeat_0bit_exact": {s},
        \\  "loaded_layer_range": [{d}, {d}],
        \\  "streams": {d},
        \\  "steps": {d},
        \\  "prefill": {d},
        \\  "prefault_gib": {d:.4},
        \\  "prefault_ms": {d:.2},
        \\  "greedy_tokens": [
    , .{
        last_sha_hex,
        first_sha_hex,
        repeats,
        if (repeat_0bit_exact) "true" else "false",
        m.layer_start,
        m.layer_end,
        streams,
        steps,
        prefill,
        prefault_gib,
        prefault_ms,
    });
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
        \\  "decode_tok_s": {d:.4},
        \\  "prefill_tok_s": {d:.4},
        \\  "soak_requests": {d},
        \\  "soak_failures": {d},
        \\  "soak_rss_drift_mib": {d:.2},
        \\  "timing_ms": {{
        \\    "t_stage0_mac": {d:.4},
        \\    "t_stage1_spark": {d:.4},
        \\    "t_wire": {d:.4},
        \\    "prefill_ms": {d:.4},
        \\    "decode_ms": {d:.4},
        \\    "decode_mac_ms": {d:.4},
        \\    "decode_spark_ms": {d:.4},
        \\    "decode_wire_ms": {d:.4},
        \\    "wire_rtt_ms": {d:.4}
        \\  }},
        \\  "outputs": [
    , .{
        om.kl_vs_fp64,
        om.max_logit_diff,
        om.top1_agree,
        om.greedy_splits,
        nan_count,
        rss_gib,
        decode_tok_s,
        prefill_tok_s,
        soak_requests,
        soak_failures,
        soak_drift_mib,
        timing.t_stage0_mac,
        timing.t_stage1_spark,
        timing.t_wire,
        timing.prefill_ms,
        timing.decode_ms,
        timing.decode_mac_ms,
        timing.decode_spark_ms,
        timing.decode_wire_ms,
        timing.wire_rtt_ms,
    });
    for (sanity_outputs.items, 0..) |s, idx| {
        if (idx > 0) try buf.append(a, ',');
        try es.appendJsonEscapedString(a, &buf, s);
    }
    try buf.appendSlice(a, "]\n}\n");

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = buf.items });
    return 0;
}

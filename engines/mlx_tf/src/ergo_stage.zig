//! Shared `fabric/stage` binding, duplex client connection, oracle scoring,
//! and telemetry helpers for Ergo Stage 0 Metal and Metal<->Metal verification.
const std = @import("std");
const stage = @import("stage");
const model_mod = @import("model.zig");
const cfg_mod = @import("config.zig");
const mtl = @import("metal4.zig");

pub const Model = model_mod.Model;
pub const ModelConfig = cfg_mod.ModelConfig;

pub const boot = stage.boot;
pub const plan = stage.plan;
pub const driver = stage.driver;
pub const payload = stage.payload;

extern "c" fn dup(fd: c_int) c_int;
extern "c" fn getrusage(who: c_int, usage: *std.c.rusage) c_int;

pub const default_stage_key: stage.secret.Key = @splat(0x3C);

pub const ErgoStage = struct {
    pub const version = "tensorfold ergo-pp2 stage-v1";
    pub const backend: payload.Backend = .metal;
    pub const most_streams: usize = 8;
    pub const max_prompt_chunk: u32 = 1024;
    pub const max_batch_rows: u32 = 1024;

    pub const Engine = struct {
        model: *Model,
        want_logits: bool = true,
        next_slot_id: u32 = 0,
        last_tok: u32 = 0,
        last_batch_toks: [32]u32 = @splat(0),
        last_batch_count: usize = 0,
    };

    pub const Cache = struct {
        slot_id: u32 = 0,
        pos: u32 = 0,
        last: ?driver.Window = null,
    };

    pub const Part = struct {
        cache: *Cache,
        rows: u32,
    };

    pub const Held = struct {};

    pub fn boundary(e: *const Engine) boot.Boundary {
        return .{
            .hidden = @intCast(e.model.c.hidden_size),
            .row_dtype = .f32,
            .planes = 1,
            .draft_width = 0,
        };
    }

    pub fn shapes(parallel: u32, context: u32) boot.Shapes {
        return .{
            .prompt_chunk = max_prompt_chunk,
            .max_rows = max_batch_rows,
            .parallel = parallel,
            .context = context,
        };
    }

    pub fn kvDtype(e: *const Engine) payload.Dtype {
        return if (e.model.ergo_kv_i8) .f8e4m3 else .bf16;
    }

    pub fn open(_: std.mem.Allocator, e: *Engine, _: u32) !Cache {
        const sid = e.next_slot_id;
        e.next_slot_id += 1;
        return .{ .slot_id = sid };
    }

    pub fn close(_: std.mem.Allocator, _: *Cache) void {}

    pub fn reset(e: *Engine, c: *Cache) !void {
        c.pos = 0;
        c.last = null;
        if (c.slot_id == 0 and e.model.ergo_max_slots == 1) {
            e.model.reset();
        }
    }

    pub fn position(c: *const Cache) u32 {
        return c.pos;
    }

    pub fn window(c: *const Cache) ?driver.Window {
        return c.last;
    }

    pub fn rollback(e: *Engine, c: *Cache, accepted: u32) !void {
        const w = c.last orelse return;
        c.pos = w.start + accepted;
        c.last = null;
        if (c.slot_id == 0 and e.model.ergo_max_slots == 1) {
            e.model.pos = c.pos;
        }
    }

    pub fn hold(_: std.mem.Allocator, _: *Engine) !Held {
        return .{};
    }

    pub fn unhold(_: std.mem.Allocator, _: *Held) void {}

    pub fn issue(_: *Engine, _: []const Part, _: []const u32, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.UnsupportedOperation;
    }

    pub fn complete(_: *Engine, _: []const Part, _: plan.Mode, _: driver.Hop, _: *Held) !void {
        return error.UnsupportedOperation;
    }

    pub fn forward(e: *Engine, parts: []const Part, ids: []const u32, mode: plan.Mode, hop: ?driver.Hop) !void {
        e.model.stage_hop = if (hop) |h| .{
            .ctx = h.ctx,
            .give = h.give,
            .take = h.take,
        } else null;
        defer e.model.stage_hop = null;

        if (parts.len == 1) {
            const p = parts[0];
            const start_pos = p.cache.pos;
            if (e.model.ergo_max_slots == 1 and p.cache.slot_id == 0) {
                e.model.pos = start_pos;
                e.last_tok = try e.model.prefillChunk(ids, e.want_logits);
            } else {
                e.last_tok = try e.model.prefillErgoSlotChunk(p.cache.slot_id, start_pos, 0, ids, e.want_logits);
            }
            e.last_batch_toks[0] = e.last_tok;
            e.last_batch_count = 1;
            p.cache.last = if (mode == .window) .{ .start = start_pos, .rows = p.rows } else null;
            p.cache.pos = start_pos + p.rows;
            return;
        }

        // Multi-stream batched forward (e.g. --streams 2)
        var total_rows: usize = 0;
        for (parts) |p| total_rows += p.rows;
        if (total_rows > 32 or total_rows != ids.len) return error.BatchTooLarge;

        var positions: [32]u32 = undefined;
        var kv_slots: [32]u32 = undefined;
        var descs: [32]model_mod.ErgoRowKvDesc = undefined;

        var row_idx: usize = 0;
        for (parts) |p| {
            const sid = p.cache.slot_id;
            const suffix_base = e.model.ergoSuffixBase(sid);
            const local_base = e.model.ergoLocalBase(sid);
            const local_ring = e.model.ergoLocalRing(sid);
            for (0..p.rows) |k| {
                const pos_k = p.cache.pos + @as(u32, @intCast(k));
                const sl = pos_k + 1;
                positions[row_idx] = pos_k;
                kv_slots[row_idx] = suffix_base + pos_k;
                descs[row_idx] = .{
                    .prefix_len = 0,
                    .suffix_base = suffix_base,
                    .local_base = local_base,
                    .seq_len = sl,
                    .local_ring = local_ring,
                    .split_chunk = Model.ergoSplitChunk(sl),
                };
                row_idx += 1;
            }
        }

        const picks = try e.model.forwardErgoBatch(ids, positions[0..total_rows], kv_slots[0..total_rows], descs[0..total_rows]);
        @memcpy(e.last_batch_toks[0..total_rows], picks[0..total_rows]);
        e.last_batch_count = total_rows;
        e.last_tok = picks[0];

        for (parts) |p| {
            const start_pos = p.cache.pos;
            p.cache.last = if (mode == .window) .{ .start = start_pos, .rows = p.rows } else null;
            p.cache.pos = start_pos + p.rows;
        }
    }
};

pub const Driver = driver.Driver(ErgoStage);

/// Deterministic prompt tokens matching `ergo_pp2_oracle.zig`.
pub fn buildDeterministicPrompt(a: std.mem.Allocator, c: ModelConfig, prompt_len: usize) ![]u32 {
    const prompt = try a.alloc(u32, prompt_len);
    const v_span: usize = if (c.vocab_size > 16) (c.vocab_size - 16) else @max(@as(usize, 1), c.vocab_size);
    prompt[0] = c.bos_token_id orelse 2;
    for (1..prompt_len) |i| {
        var tok: u32 = @intCast(10 + ((i * 37 + 13) % v_span));
        if (c.isEos(tok)) tok += 1;
        prompt[i] = tok;
    }
    return prompt;
}

pub fn loadStageKey(a: std.mem.Allocator) !stage.secret.Key {
    _ = a;
    if (std.c.getenv("TF_STAGE_SECRET_FILE")) |p| {
        return stage.secret.fromFile(std.mem.span(p));
    }
    return default_stage_key;
}

pub fn parseHostPort(spec: []const u8) !stage.Peer {
    const colon = std.mem.lastIndexOfScalar(u8, spec, ':') orelse return error.InvalidPeer;
    const host = spec[0..colon];
    const port = std.fmt.parseInt(u16, spec[colon + 1 ..], 10) catch return error.InvalidPeer;
    if (host.len == 0 or port == 0) return error.InvalidPeer;
    return .{ .host = host, .port = port };
}

fn tryConnectStage0DuplexOnce(
    peer: stage.Peer,
    fingerprint: [32]u8,
    key: stage.secret.Key,
    deadline: u64,
) !stage.Ring {
    const fd = try stage.net.connect(peer.host, peer.port, deadline);
    errdefer stage.net.close(fd);
    const fd2 = dup(fd);
    if (fd2 < 0) return error.SocketFailed;
    errdefer stage.net.close(fd2);

    const r: stage.Ring = .{
        .rank = 0,
        .world = 2,
        .max_bytes = 256 << 20,
        .timeout_ns = deadline -| stage.net.nowNs(),
        .next = fd,
        .prev = fd2,
    };

    // Round 0 hello (exact fabric/stage Ring wire format: 40-byte hello + mutual HMAC proof).
    var mine: [40]u8 = undefined;
    std.mem.writeInt(u32, mine[0..4], 0, .little);
    std.mem.writeInt(u32, mine[4..8], 2, .little);
    mine[8..40].* = fingerprint;
    const head = stage.frame.encode(.{ .kind = .hello, .round = 0, .rows = 0, .bytes = 40 });
    try stage.net.sendAll(r.next, &head, deadline);
    try stage.net.sendAll(r.next, &mine, deadline);

    var raw: [stage.frame.size]u8 = undefined;
    try stage.net.recvExact(r.prev, &raw, deadline);
    const h = try stage.frame.decode(&raw, 40);
    if (h.kind != .hello or h.round != 0 or h.bytes != 40) return error.WrongKind;
    var theirs: [40]u8 = undefined;
    try stage.net.recvExact(r.prev, &theirs, deadline);
    if (std.mem.readInt(u32, theirs[4..8], .little) != 2) return error.OtherWorld;
    if (std.mem.readInt(u32, theirs[0..4], .little) != 1) return error.NotNeighbour;
    if (!std.mem.eql(u8, theirs[8..40], &fingerprint)) return error.OtherFingerprint;

    // Mutual HMAC secret proof on the duplex link (connector=rank 0, acceptor=rank 1).
    const my_nonce = try stage.secret.nonce();
    try stage.net.sendAll(r.next, &my_nonce, deadline);
    var their_nonce: stage.secret.Nonce = undefined;
    try stage.net.recvExact(r.prev, &their_nonce, deadline);
    const my_proof = stage.secret.proof(&key, .connector, 0, 2, &fingerprint, &their_nonce, &my_nonce);
    try stage.net.sendAll(r.next, &my_proof, deadline);
    var their_proof: stage.secret.Proof = undefined;
    try stage.net.recvExact(r.prev, &their_proof, deadline);
    const want_proof = stage.secret.proof(&key, .acceptor, 1, 2, &fingerprint, &my_nonce, &their_nonce);
    if (!stage.secret.same(&their_proof, &want_proof)) return error.BadSecret;

    return r;
}

/// Open a 2-rank full-duplex `stage.Ring` client connection to `peer` over a single TCP socket
/// (works cleanly over a single SSH `-L` forward or direct TCP listener on Stage 1).
pub fn connectStage0Duplex(
    peer: stage.Peer,
    fingerprint: [32]u8,
    key: stage.secret.Key,
    timeout_ns: u64,
) !stage.Ring {
    const deadline = stage.net.nowNs() + timeout_ns;
    while (true) {
        var r = tryConnectStage0DuplexOnce(peer, fingerprint, key, deadline) catch |err| {
            // An SSH -L forward accepts locally and closes immediately while Stage 1 is still loading weights.
            if (err == error.Closed and stage.net.nowNs() < deadline) {
                stage.net.sleepNs(250 * std.time.ns_per_ms);
                continue;
            }
            return err;
        };
        r.timeout_ns = timeout_ns;
        return r;
    }
}

/// Boot rounds 1 & 2 on rank 0 allowing heterogeneous stage backends (e.g. rank 0 `.metal`, rank 1 `.cuda` or `.metal`).
pub fn bootRingStage0Hetero(
    gpa: std.mem.Allocator,
    ring: *stage.Ring,
    own: *const boot.Description,
    model: *const boot.Model,
    ranges: []const boot.Range,
) !u64 {
    try boot.checkLayout(model.layers, ranges);
    const world = ring.world;
    const most = world * (boot.describe_fixed + 4 * boot.most_taps + boot.most_version);
    const buf = try gpa.alloc(u8, most);
    defer gpa.free(buf);
    var mine: [boot.describe_fixed + 4 * boot.most_taps + boot.most_version]u8 = undefined;
    const d = try boot.encodeDescription(own, &mine);
    var ready: [boot.ready_size]u8 = undefined;
    const rd = try boot.encodeReady(.{ .rank = own.rank, .loaded = true, .warm = true }, &ready);

    // Round 1: descriptions
    try ring.send(.plan, 1, 0, &.{d});
    const h1 = try ring.recv(.plan, 1, buf);
    const all1 = buf[0..@intCast(h1.bytes)];
    var at: usize = 0;
    for (0..world) |rank| {
        if (all1.len < at + boot.describe_fixed) return error.BadLength;
        const n = boot.describe_fixed + 4 * @as(usize, all1[at + 20]) + all1[at + 21];
        if (all1.len < at + n) return error.BadLength;
        const desc = try boot.decodeDescription(all1[at..][0..n]);
        const expected_backend: payload.Backend = if (rank == 0) .metal else desc.backend;
        const want: boot.Expect = .{
            .model = model,
            .rank = @intCast(rank),
            .world = world,
            .backend = expected_backend,
            .range = ranges[rank],
        };
        try boot.check(want, &desc);
        at += n;
    }
    if (at != all1.len) return error.BadLength;

    // Round 2: ready reports
    try ring.send(.plan, 2, 0, &.{rd});
    const h2 = try ring.recv(.plan, 2, buf);
    const all2 = buf[0..@intCast(h2.bytes)];
    at = 0;
    for (0..world) |rank| {
        if (all2.len < at + boot.ready_size) return error.BadLength;
        const r = try boot.decodeReady(all2[at..][0..boot.ready_size]);
        if (r.rank != rank or !r.ready()) return error.NotReady;
        at += boot.ready_size;
    }
    if (at != all2.len) return error.BadLength;

    return 3;
}

pub fn copyRowLogitsF32(m: *const Model, row: usize, dst: []f32) usize {
    const V = m.c.vocab_size;
    const raw = m.logits_buf.slice(u16, (row + 1) * V)[row * V .. (row + 1) * V];
    var nan_count: usize = 0;
    for (0..V) |v| {
        const f: f32 = @bitCast(@as(u32, raw[v]) << 16);
        dst[v] = f;
        if (!std.math.isFinite(f)) nan_count += 1;
    }
    return nan_count;
}

pub fn logitsSha256Hex(logits: []const f32) [64]u8 {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update(std.mem.sliceAsBytes(logits));
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn f32UlpDiff(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    if (ua == ub) return 0;
    if (a == 0.0 and b == 0.0) return 0;
    const ia: i64 = if ((ua & 0x8000_0000) != 0) -@as(i64, @intCast(ua & 0x7FFF_FFFF)) else @as(i64, @intCast(ua));
    const ib: i64 = if ((ub & 0x8000_0000) != 0) -@as(i64, @intCast(ub & 0x7FFF_FFFF)) else @as(i64, @intCast(ub));
    const diff: u64 = @abs(ia - ib);
    return if (diff > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(diff);
}

extern "c" fn getpid() c_int;
extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;

pub fn macRssGib() f64 {
    // RUSAGE_INFO_V4 (flavor=4, sizeof=296): ri_phys_footprint is u64 at byte offset 72 (index 9).
    var buf: [37]u64 = @splat(0);
    if (proc_pid_rusage(getpid(), 4, @ptrCast(&buf)) == 0 and buf[9] > 0) {
        return @as(f64, @floatFromInt(buf[9])) / (1024.0 * 1024.0 * 1024.0);
    }
    var ru: std.c.rusage = std.mem.zeroes(std.c.rusage);
    if (getrusage(0, &ru) != 0) return 0.0;
    return @as(f64, @floatFromInt(ru.maxrss)) / (1024.0 * 1024.0 * 1024.0);
}

pub const OracleData = struct {
    vocab_size: usize,
    steps: usize,
    prompt_tokens: []u32,
    greedy_tokens: []u32,
    step_logits_f32: []f32,

    pub fn deinit(self: *OracleData, a: std.mem.Allocator) void {
        a.free(self.prompt_tokens);
        a.free(self.greedy_tokens);
        a.free(self.step_logits_f32);
    }
};

fn jsonNumberF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0.0,
    };
}

pub fn loadOracleJson(a: std.mem.Allocator, io: std.Io, path: []const u8) !OracleData {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited);
    defer a.free(data);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, data, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const vocab_size: usize = @intCast(root.get("vocab_size").?.integer);
    const steps: usize = @intCast(root.get("steps").?.integer);

    const pt_arr = root.get("prompt_tokens").?.array.items;
    const prompt_tokens = try a.alloc(u32, pt_arr.len);
    errdefer a.free(prompt_tokens);
    for (pt_arr, 0..) |v, i| prompt_tokens[i] = @intCast(v.integer);

    const gt_arr = root.get("greedy_tokens").?.array.items;
    const greedy_tokens = try a.alloc(u32, gt_arr.len);
    errdefer a.free(greedy_tokens);
    for (gt_arr, 0..) |v, i| greedy_tokens[i] = @intCast(v.integer);

    const sl_arr = root.get("step_logits_f32").?.array.items;
    const step_logits = try a.alloc(f32, sl_arr.len * vocab_size);
    errdefer a.free(step_logits);
    for (sl_arr, 0..) |row_val, s| {
        const row_items = row_val.array.items;
        for (row_items, 0..) |lv, v| {
            step_logits[s * vocab_size + v] = @floatCast(jsonNumberF64(lv));
        }
    }

    return .{
        .vocab_size = vocab_size,
        .steps = @min(steps, sl_arr.len),
        .prompt_tokens = prompt_tokens,
        .greedy_tokens = greedy_tokens,
        .step_logits_f32 = step_logits,
    };
}

pub const OracleMetrics = struct {
    kl_vs_fp64: f64 = 0.0,
    max_logit_diff: f64 = 0.0,
    top1_agree: f64 = 1.0,
    greedy_splits: usize = 0,
};

pub fn scoreAgainstOracle(
    got_tokens: []const u32,
    got_logits: []const f32,
    vocab_size: usize,
    oracle: *const OracleData,
) OracleMetrics {
    const cmp_steps = @min(got_tokens.len, oracle.steps);
    if (cmp_steps == 0) return .{};

    var max_kl: f64 = 0.0;
    var max_diff: f64 = 0.0;
    var agrees: usize = 0;
    var splits: usize = 0;

    for (0..cmp_steps) |s| {
        const g_row = got_logits[s * vocab_size ..][0..vocab_size];
        const o_row = oracle.step_logits_f32[s * oracle.vocab_size ..][0..vocab_size];

        if (got_tokens[s] == oracle.greedy_tokens[s]) {
            agrees += 1;
        } else {
            splits += 1;
        }

        var o_max: f64 = -std.math.inf(f64);
        var g_max: f64 = -std.math.inf(f64);
        for (0..vocab_size) |v| {
            const ov: f64 = @floatCast(o_row[v]);
            const gv: f64 = @floatCast(g_row[v]);
            const d = @abs(gv - ov);
            if (d > max_diff) max_diff = d;
            if (ov > o_max) o_max = ov;
            if (gv > g_max) g_max = gv;
        }

        var o_sum: f64 = 0.0;
        var g_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            o_sum += @exp(@as(f64, @floatCast(o_row[v])) - o_max);
            g_sum += @exp(@as(f64, @floatCast(g_row[v])) - g_max);
        }
        const log_o_z = o_max + @log(o_sum);
        const log_g_z = g_max + @log(g_sum);

        var kl: f64 = 0.0;
        for (0..vocab_size) |v| {
            const ov: f64 = @floatCast(o_row[v]);
            const gv: f64 = @floatCast(g_row[v]);
            const log_p = ov - log_o_z;
            const log_q = gv - log_g_z;
            const p = @exp(log_p);
            if (p > 1e-30) {
                kl += p * (log_p - log_q);
            }
        }
        if (kl < 0.0) kl = 0.0;
        if (kl > max_kl) max_kl = kl;
    }

    return .{
        .kl_vs_fp64 = max_kl,
        .max_logit_diff = max_diff,
        .top1_agree = @as(f64, @floatFromInt(agrees)) / @as(f64, @floatFromInt(cmp_steps)),
        .greedy_splits = splits,
    };
}

pub fn appendJsonEscapedString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (ch < 0x20) {
                    try out.print(a, "\\u{x:0>4}", .{ch});
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

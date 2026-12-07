//! Synthetic 4-layer Ergo TFP6 v6 (FLAG_A8_HADAMARD) fixture generator and
//! deterministic whole-model FP64 reference oracle for PP=2 verification.
const std = @import("std");
const ergo_ref = @import("ergo_ref.zig");
const cfg_mod = @import("config.zig");
const st = @import("safetensors.zig");
const tfq6 = @import("tfq6.zig");

const synth_num_layers: usize = 4;
const synth_num_dense: usize = 1;
const synth_local_window: usize = 512;
const synth_global_every: usize = 4;
const synth_hidden: usize = 256;
const synth_num_heads: usize = 8;
const synth_num_kv_heads: usize = 4;
const synth_head_dim: usize = 32;
const synth_dense_inter: usize = 512;
const synth_shared_inter: usize = 256;
const synth_moe_inter: usize = 128;
const synth_num_experts: usize = 16;
const synth_top_k: usize = 4;
const synth_vocab: usize = 1024;
const synth_max_pos: usize = 4096;
const synth_rate_x2: u32 = 6;
const synth_rms_eps: f64 = 1e-12;
const synth_rope_theta: f64 = 1_000_000.0;
const synth_routed_scale: f32 = 2.8284271247461903;
const synth_seed: u64 = 0x4552_474F_5050_3201;

const default_prompt_len: usize = 64;
const default_steps: usize = 16;
const nonmoe_filename = "nonmoe-00001-of-00001.safetensors";

const StEntry = struct {
    name: []u8,
    dtype: []const u8,
    shape: [4]usize = @splat(0),
    rank: usize = 0,
    bytes: []u8,
};

fn randNormal(rand: std.Random) f64 {
    var sum: f64 = 0.0;
    for (0..6) |_| sum += rand.float(f64) - 0.5;
    return sum * @sqrt(2.0);
}

fn fillBf16Matrix(a: std.mem.Allocator, rand: std.Random, n_elems: usize, scale: f64) ![]u8 {
    const buf = try a.alloc(u8, n_elems * 2);
    const dst = std.mem.bytesAsSlice(u16, buf);
    for (dst) |*v| {
        const x: f32 = @floatCast(randNormal(rand) * scale);
        v.* = ergo_ref.f32ToBf16(x);
    }
    return buf;
}

fn fillF32(a: std.mem.Allocator, rand: std.Random, n_elems: usize, mean: f64, spread: f64) ![]u8 {
    const buf = try a.alloc(u8, n_elems * 4);
    const dst = std.mem.bytesAsSlice(f32, buf);
    for (dst) |*v| {
        v.* = @floatCast(mean + randNormal(rand) * spread);
    }
    return buf;
}

fn fillF32Uniform(a: std.mem.Allocator, rand: std.Random, n_elems: usize, lo: f64, hi: f64) ![]u8 {
    const buf = try a.alloc(u8, n_elems * 4);
    const dst = std.mem.bytesAsSlice(f32, buf);
    for (dst) |*v| {
        v.* = @floatCast(lo + (hi - lo) * rand.float(f64));
    }
    return buf;
}

fn addEntry(
    a: std.mem.Allocator,
    list: *std.ArrayList(StEntry),
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []u8,
) !void {
    var entry = StEntry{
        .name = try a.dupe(u8, name),
        .dtype = dtype,
        .rank = shape.len,
        .bytes = bytes,
    };
    for (shape, 0..) |d, i| entry.shape[i] = d;
    try list.append(a, entry);
}

fn writeSafetensorsAndIndex(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    entries: []StEntry,
) !void {
    std.mem.sort(StEntry, entries, {}, struct {
        fn lt(_: void, lhs: StEntry, rhs: StEntry) bool {
            return std.mem.order(u8, lhs.name, rhs.name) == .lt;
        }
    }.lt);

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{\"__metadata__\":{\"format\":\"pt\"}");

    var idx: std.ArrayList(u8) = .empty;
    defer idx.deinit(a);

    var total_data: usize = 0;
    for (entries) |e| total_data += e.bytes.len;
    try idx.print(a, "{{\n  \"metadata\": {{\n    \"total_size\": {d}\n  }},\n  \"weight_map\": {{\n", .{total_data});

    var off: usize = 0;
    for (entries, 0..) |e, i| {
        const end = off + e.bytes.len;
        try hdr.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (0..e.rank) |ri| {
            if (ri > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{e.shape[ri]});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, end });
        off = end;

        const comma = if (i + 1 < entries.len) "," else "";
        try idx.print(a, "    \"{s}\": \"{s}\"{s}\n", .{ e.name, nonmoe_filename, comma });
    }
    try hdr.append(a, '}');
    try idx.appendSlice(a, "  }\n}\n");

    // Pad JSON header so data section begins on a 64-byte boundary.
    while ((8 + hdr.items.len) % 64 != 0) try hdr.append(a, ' ');

    const st_bytes = try a.alloc(u8, 8 + hdr.items.len + total_data);
    defer a.free(st_bytes);
    std.mem.writeInt(u64, st_bytes[0..8], @intCast(hdr.items.len), .little);
    @memcpy(st_bytes[8..][0..hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (entries) |e| {
        @memcpy(st_bytes[cur..][0..e.bytes.len], e.bytes);
        cur += e.bytes.len;
    }

    const st_path = try std.fs.path.join(a, &.{ dir, nonmoe_filename });
    defer a.free(st_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = st_path, .data = st_bytes });

    const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(idx_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = idx_path, .data = idx.items });
}

fn buildTfp6MoeShard(
    a: std.mem.Allocator,
    rand: std.Random,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    rate_x2: u32,
) ![]u8 {
    const num_tensors: u32 = num_experts * 2;
    const up_words: u64 = tfq6.tensorU32Words(inter, hidden, rate_x2);
    const dn_words: u64 = tfq6.tensorU32Words(hidden, inter, rate_x2);
    const up_scales: u64 = @as(u64, inter / 128) * @as(u64, hidden / 128);
    const dn_scales: u64 = @as(u64, hidden / 128) * @as(u64, inter / 128);

    const total_scales: u64 = @as(u64, num_experts) * (up_scales + dn_scales);
    const total_susv: u64 = @as(u64, num_experts) * (@as(u64, hidden) + inter + inter + hidden);
    const total_words: u64 = @as(u64, num_experts) * (up_words + dn_words);

    const off_meta: u64 = @sizeOf(tfq6.Tfp6Header);
    const meta_bytes: usize = @as(usize, num_tensors) * @sizeOf(tfq6.Tfp6TensorMeta);
    const off_scales: u64 = @intCast(tfq6.align16K(@as(usize, @intCast(off_meta)) + meta_bytes));
    const off_su_sv: u64 = @intCast(tfq6.align16K(@as(usize, @intCast(off_scales)) + @as(usize, @intCast(total_scales * 2))));
    const off_weights: u64 = @intCast(tfq6.align16K(@as(usize, @intCast(off_su_sv)) + @as(usize, @intCast(total_susv * 2))));
    const total_len: usize = tfq6.align16K(@as(usize, @intCast(off_weights)) + @as(usize, @intCast(total_words * 4)));

    const buf = try a.alloc(u8, total_len);
    errdefer a.free(buf);
    @memset(buf, 0);

    const hdr = tfq6.Tfp6Header{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = num_tensors,
        .flags = tfq6.flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_scales,
        .total_weight_words = total_words,
    };
    @memcpy(buf[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&hdr));

    const metas = try a.alloc(tfq6.Tfp6TensorMeta, num_tensors);
    defer a.free(metas);
    const scales = try a.alloc(u16, @intCast(total_scales));
    defer a.free(scales);
    const susv = try a.alloc(u16, @intCast(total_susv));
    defer a.free(susv);
    const words = try a.alloc(u32, @intCast(total_words));
    defer a.free(words);

    var sc_cur: u32 = 0;
    var sv_cur: u32 = 0;
    var w_cur: u64 = 0;
    var m_idx: usize = 0;
    const meta_flags: u32 = tfq6.flag_has_su | tfq6.flag_has_sv | tfq6.flag_a8_hadamard;

    for (0..num_experts) |e| {
        const specs = [2]struct { suffix: []const u8, r: u32, c: u32, n_w: u64, n_sc: u64 }{
            .{ .suffix = "up", .r = inter, .c = hidden, .n_w = up_words, .n_sc = up_scales },
            .{ .suffix = "down", .r = hidden, .c = inter, .n_w = dn_words, .n_sc = dn_scales },
        };
        for (specs) |sp| {
            var meta = std.mem.zeroes(tfq6.Tfp6TensorMeta);
            _ = std.fmt.bufPrint(&meta.name, "e{d:0>3}.{s}", .{ e, sp.suffix }) catch unreachable;
            meta.R = sp.r;
            meta.C = sp.c;
            meta.orig_R = sp.r;
            meta.orig_C = sp.c;
            meta.rate_x2 = rate_x2;
            meta.flags = meta_flags;
            meta.sc_off = sc_cur;
            meta.su_off = sv_cur;
            for (0..sp.c) |j| {
                const s: f16 = if (rand.boolean()) 1.0 else -1.0;
                susv[sv_cur + j] = @bitCast(s);
            }
            sv_cur += sp.c;
            meta.sv_off = sv_cur;
            for (0..sp.r) |j| {
                const s: f16 = if (rand.boolean()) 1.0 else -1.0;
                susv[sv_cur + j] = @bitCast(s);
            }
            sv_cur += sp.r;

            const scale_base: f64 = 0.85 / @sqrt(@as(f64, @floatFromInt(sp.c)));
            for (0..@as(usize, @intCast(sp.n_sc))) |si| {
                const fval: f32 = @floatCast(scale_base * (0.7 + 0.6 * rand.float(f64)));
                const h: f16 = @floatCast(fval);
                scales[sc_cur + si] = @bitCast(h);
            }
            sc_cur += @intCast(sp.n_sc);

            meta.snr_db = 25.0;
            meta.word_off = w_cur;
            meta.word_count = sp.n_w;
            const w_slice = words[@intCast(w_cur)..][0..@intCast(sp.n_w)];
            for (w_slice) |*w| w.* = rand.int(u32);
            meta.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(w_slice));
            meta.block_meta_off = 0;

            w_cur += sp.n_w;
            metas[m_idx] = meta;
            m_idx += 1;
        }
    }

    @memcpy(buf[@intCast(off_meta)..][0..meta_bytes], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0..@intCast(total_scales * 2)], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0..@intCast(total_susv * 2)], std.mem.sliceAsBytes(susv));
    @memcpy(buf[@intCast(off_weights)..][0..@intCast(total_words * 4)], std.mem.sliceAsBytes(words));

    // Self-verify generated shard against exact TFP6 v6 header, XXH64, MoE meta, and tile bounds.
    const vhdr = try tfq6.validateTfp6Header(buf);
    var parsed = try tfq6.parseMoeShardMetas(a, &vhdr, buf, metas, true);
    defer parsed.deinit(a);
    var tile: [256]i8 = undefined;
    const rp = tfq6.rate_specs[rate_x2];
    var wi: usize = 0;
    while (wi + rp.w_tot <= words.len) : (wi += rp.w_tot) {
        try tfq6.decodeTileI8(words[wi..][0..rp.w_tot], rate_x2, &tile);
    }

    return buf;
}

pub fn generateSyntheticFixture(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);

    const cfg_json = std.fmt.comptimePrint(
        \\{{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "num_hidden_layers": {d},
        \\  "num_dense_blocks": {d},
        \\  "local_attention_window": {d},
        \\  "global_attention_every_n_layers": {d},
        \\  "hidden_size": {d},
        \\  "num_attention_heads": {d},
        \\  "num_key_value_heads": {d},
        \\  "head_dim": {d},
        \\  "first_dense_intermediate_size": {d},
        \\  "intermediate_size": {d},
        \\  "shared_intermediate_size": {d},
        \\  "moe_intermediate_size": {d},
        \\  "num_experts": {d},
        \\  "num_experts_per_tok": {d},
        \\  "vocab_size": {d},
        \\  "max_position_embeddings": {d},
        \\  "rope_theta": 1000000.0,
        \\  "global_attention_scale": 1.0,
        \\  "rms_norm_eps": 1e-12,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "moe_expert_output_rms_norm": true,
        \\  "moe_routing_method": "sigmoid_topk",
        \\  "tie_word_embeddings": false,
        \\  "bos_token_id": 2,
        \\  "pad_token_id": 0,
        \\  "eos_token_id": [1, 248],
        \\  "quantization": {{
        \\    "mode": "tfq6",
        \\    "bits": 3
        \\  }}
        \\}}
        \\
    , .{
        synth_num_layers,
        synth_num_dense,
        synth_local_window,
        synth_global_every,
        synth_hidden,
        synth_num_heads,
        synth_num_kv_heads,
        synth_head_dim,
        synth_dense_inter,
        synth_moe_inter,
        synth_shared_inter,
        synth_moe_inter,
        synth_num_experts,
        synth_top_k,
        synth_vocab,
        synth_max_pos,
    });

    var prng = std.Random.DefaultPrng.init(synth_seed);
    const rand = prng.random();

    var entries: std.ArrayList(StEntry) = .empty;
    defer {
        for (entries.items) |e| {
            a.free(e.name);
            a.free(e.bytes);
        }
        entries.deinit(a);
    }

    const qkv_out = (synth_num_heads + 2 * synth_num_kv_heads) * synth_head_dim;
    const attn_o_in = synth_num_heads * synth_head_dim;

    try addEntry(a, &entries, "tok_embeddings.weight", "F32", &.{ synth_vocab, synth_hidden }, try fillF32(a, rand, synth_vocab * synth_hidden, 0.0, 0.5));
    try addEntry(a, &entries, "norm.weight", "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
    try addEntry(a, &entries, "output.weight", "BF16", &.{ synth_vocab, synth_hidden }, try fillBf16Matrix(a, rand, synth_vocab * synth_hidden, 2.0 / @sqrt(@as(f64, synth_hidden))));

    var nbuf: [128]u8 = undefined;
    for (0..synth_num_layers) |li| {
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_norm.weight", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.q_norm.weight", .{li}), "F32", &.{synth_head_dim}, try fillF32Uniform(a, rand, synth_head_dim, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.k_norm.weight", .{li}), "F32", &.{synth_head_dim}, try fillF32Uniform(a, rand, synth_head_dim, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wqkv.weight", .{li}), "BF16", &.{ qkv_out, synth_hidden }, try fillBf16Matrix(a, rand, qkv_out * synth_hidden, 0.8 / @sqrt(@as(f64, synth_hidden))));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo.weight", .{li}), "BF16", &.{ synth_hidden, attn_o_in }, try fillBf16Matrix(a, rand, synth_hidden * attn_o_in, 0.8 / @sqrt(@as(f64, attn_o_in))));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_norm.weight", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_residual.scale", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, -1.2, 1.6));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_norm.weight", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_ffn_norm.weight", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
        try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.post_ffn_residual.scale", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, -1.2, 1.6));

        if (li < synth_num_dense) {
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.up_proj.weight", .{li}), "BF16", &.{ synth_dense_inter, synth_hidden }, try fillBf16Matrix(a, rand, synth_dense_inter * synth_hidden, 0.7 / @sqrt(@as(f64, synth_hidden))));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.down_proj.weight", .{li}), "BF16", &.{ synth_hidden, synth_dense_inter }, try fillBf16Matrix(a, rand, synth_hidden * synth_dense_inter, 0.7 / @sqrt(@as(f64, synth_dense_inter))));
        } else {
            // Ergo checkpoints store gate_kernel [H, E], shared_up_proj [H, S], shared_down_proj [S, H].
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.gate_kernel", .{li}), "BF16", &.{ synth_hidden, synth_num_experts }, try fillBf16Matrix(a, rand, synth_hidden * synth_num_experts, 0.8 / @sqrt(@as(f64, synth_hidden))));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.router_bias", .{li}), "F32", &.{synth_num_experts}, try fillF32Uniform(a, rand, synth_num_experts, -0.8, 0.8));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.shared_up_proj", .{li}), "BF16", &.{ synth_hidden, synth_shared_inter }, try fillBf16Matrix(a, rand, synth_hidden * synth_shared_inter, 0.7 / @sqrt(@as(f64, synth_hidden))));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.shared_down_proj", .{li}), "BF16", &.{ synth_shared_inter, synth_hidden }, try fillBf16Matrix(a, rand, synth_shared_inter * synth_hidden, 0.7 / @sqrt(@as(f64, synth_shared_inter))));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{li}), "F32", &.{synth_hidden}, try fillF32Uniform(a, rand, synth_hidden, 0.9, 1.1));
            try addEntry(a, &entries, try std.fmt.bufPrint(&nbuf, "layers.{d}.feed_forward.expert_output_norm.scale", .{li}), "F32", &.{ synth_num_experts, synth_hidden }, try fillF32Uniform(a, rand, synth_num_experts * synth_hidden, 0.9, 1.1));

            const shard_bytes = try buildTfp6MoeShard(a, rand, synth_num_experts, synth_hidden, synth_moe_inter, synth_rate_x2);
            defer a.free(shard_bytes);
            const shard_name = try std.fmt.bufPrint(&nbuf, "moe_L{d:0>2}.tffp6", .{li});
            const shard_path = try std.fs.path.join(a, &.{ dir, shard_name });
            defer a.free(shard_path);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = shard_path, .data = shard_bytes });
        }
    }

    try writeSafetensorsAndIndex(a, io, dir, entries.items);

    // Write config.json last so its presence implies a complete fixture directory.
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });
}

// ============================================================================
// Whole-Model FP64 Ergo Reference Engine
// ============================================================================

const LoadedMoeShard = struct {
    raw: []align(16) u8,
    hdr: tfq6.Tfp6Header,
    parsed: tfq6.ParsedMoeShard,
    scales: []const u16,
    su_sv: []const u16,
    words: []const u32,

    fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !LoadedMoeShard {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const size: usize = @intCast((try f.stat(io)).size);
        const raw = try a.alignedAlloc(u8, .@"16", size);
        errdefer a.free(raw);
        var pos: usize = 0;
        while (pos < size) {
            const n = try f.readPositional(io, &.{raw[pos..]}, pos);
            if (n == 0) return error.UnexpectedEof;
            pos += n;
        }
        const hdr = try tfq6.validateTfp6Header(raw);
        const metas = try a.alloc(tfq6.Tfp6TensorMeta, hdr.num_tensors);
        defer a.free(metas);
        const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(tfq6.Tfp6TensorMeta);
        @memcpy(std.mem.sliceAsBytes(metas), raw[@intCast(hdr.off_meta)..][0..meta_bytes]);
        var parsed = try tfq6.parseMoeShardMetas(a, &hdr, raw, metas, true);
        errdefer parsed.deinit(a);

        const sc_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.off_scales))));
        const sv_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.off_su_sv))));
        const wt_ptr: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.off_weights))));
        return .{
            .raw = raw,
            .hdr = hdr,
            .parsed = parsed,
            .scales = sc_ptr[0..@intCast(hdr.total_scale_halfs)],
            .su_sv = sv_ptr[0..@intCast((hdr.off_weights - hdr.off_su_sv) / 2)],
            .words = wt_ptr[0..@intCast(hdr.total_weight_words)],
        };
    }

    fn deinit(self: *LoadedMoeShard, a: std.mem.Allocator) void {
        self.parsed.deinit(a);
        a.free(self.raw);
    }
};

fn rintF64(x: f64) f64 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    return if (@rem(f, 2.0) == 0.0) f else f + 1.0;
}

fn tfq6MatvecF64(
    shard: *const LoadedMoeShard,
    desc: tfq6.ExpertDesc,
    R: u32,
    C: u32,
    x: []const f64,
    y_out: []f64,
) !void {
    const nbr: usize = R / 128;
    const nbc: usize = C / 128;
    const rp = tfq6.rate_specs[desc.rate_x2];
    const unit: f64 = @floatCast(rp.unitF32());
    const use_a8 = (desc.flags & tfq6.flag_a8_hadamard) != 0;
    const has_su = desc.su_off != tfq6.no_vec;
    const has_sv = desc.sv_off != tfq6.no_vec;

    const w_cnt: usize = @intCast(tfq6.tensorU32Words(R, C, desc.rate_x2));
    const words = shard.words[@intCast(desc.word_off)..][0..w_cnt];
    const scales = shard.scales[desc.sc_off..][0 .. nbr * nbc];
    const su: ?[]const u16 = if (has_su) shard.su_sv[desc.su_off..][0..C] else null;
    const sv: ?[]const u16 = if (has_sv) shard.su_sv[desc.sv_off..][0..R] else null;

    var xrot_f64: [8192]f64 = undefined;
    var xrot_i8: [8192]i8 = undefined;
    var xrot_sc: [64]f64 = undefined;
    for (0..nbc) |bc| {
        var v: [128]f64 = undefined;
        for (0..128) |j| {
            var val: f64 = x[bc * 128 + j];
            if (su) |s| val *= @as(f64, @floatCast(tfq6.f16BitsToF32(s[bc * 128 + j])));
            v[j] = val;
        }
        tfq6.fwht128F64(&v);
        if (use_a8) {
            var amax: f64 = 0.0;
            for (v) |e| amax = @max(amax, @abs(e));
            const sc: f64 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f64 = if (amax > 0.0) 1.0 / sc else 0.0;
            xrot_sc[bc] = sc;
            for (0..128) |j| {
                const q = std.math.clamp(rintF64(v[j] * inv), -127.0, 127.0);
                xrot_i8[bc * 128 + j] = @intFromFloat(q);
            }
        } else {
            for (0..128) |j| xrot_f64[bc * 128 + j] = v[j];
        }
    }

    var tile: [256]i8 = undefined;
    for (0..nbr) |rb| {
        var acc: [128]f64 = @splat(0.0);
        for (0..nbc) |bc| {
            const wsc: f64 = @as(f64, @floatCast(tfq6.f16BitsToF32(scales[rb * nbc + bc]))) * unit;
            const blk_base = (rb * nbc + bc) * rp.block128Words();
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_idx = tc8 * 8 + tr8;
                    try tfq6.decodeTileI8(words[blk_base + t_idx * rp.w_tot ..][0..rp.w_tot], desc.rate_x2, &tile);
                    for (0..16) |r_in| {
                        const r_blk = tr8 * 16 + r_in;
                        if (use_a8) {
                            var isum: i32 = 0;
                            for (0..16) |c_in| {
                                isum += @as(i32, tile[r_in * 16 + c_in]) * @as(i32, xrot_i8[bc * 128 + tc8 * 16 + c_in]);
                            }
                            acc[r_blk] += @as(f64, @floatFromInt(isum)) * (wsc * xrot_sc[bc]);
                        } else {
                            var fsum: f64 = 0.0;
                            for (0..16) |c_in| {
                                fsum += @as(f64, @floatFromInt(tile[r_in * 16 + c_in])) * xrot_f64[bc * 128 + tc8 * 16 + c_in];
                            }
                            acc[r_blk] += fsum * wsc;
                        }
                    }
                }
            }
        }
        tfq6.fwht128F64(&acc);
        for (0..128) |j| {
            var val = acc[j];
            if (sv) |s| val *= @as(f64, @floatCast(tfq6.f16BitsToF32(s[rb * 128 + j])));
            y_out[rb * 128 + j] = val;
        }
    }
}

fn readTensorF64(t: st.Tensor, idx: usize) f64 {
    return switch (t.dtype) {
        .f32 => @floatCast(t.asSlice(f32)[idx]),
        .bf16 => @floatCast(ergo_ref.bf16ToF32(t.asSlice(u16)[idx])),
        .f16 => @floatCast(tfq6.f16BitsToF32(t.asSlice(u16)[idx])),
        else => unreachable,
    };
}

fn rmsNormF64(x: []const f64, w: st.Tensor, w_off: usize, eps: f64, out: []f64) void {
    var sq: f64 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| {
        out[i] = v * inv * readTensorF64(w, w_off + i);
    }
}

fn matvecRowMajorF64(w: st.Tensor, out_rows: usize, in_cols: usize, x: []const f64, y: []f64) void {
    for (0..out_rows) |r| {
        var acc: f64 = 0.0;
        const base = r * in_cols;
        for (0..in_cols) |c| {
            acc += readTensorF64(w, base + c) * x[c];
        }
        y[r] = acc;
    }
}

fn matvecColMajorF64(w: st.Tensor, in_rows: usize, out_cols: usize, x: []const f64, y: []f64) void {
    for (0..out_cols) |o| {
        var acc: f64 = 0.0;
        for (0..in_rows) |i| {
            acc += readTensorF64(w, i * out_cols + o) * x[i];
        }
        y[o] = acc;
    }
}

fn sphericalResidualUpdateF64(
    branch: []const f64,
    post_w: st.Tensor,
    res_scale: st.Tensor,
    eps: f64,
    residual: []f64,
) void {
    var sq: f64 = 0.0;
    for (branch) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(branch.len)) + eps);
    for (0..residual.len) |c| {
        const b_norm = branch[c] * inv * readTensorF64(post_w, c);
        const s = readTensorF64(res_scale, c);
        const alpha: f64 = if (s >= 0.0)
            1.0 / (1.0 + @exp(-s))
        else blk: {
            const ep = @exp(s);
            break :blk ep / (1.0 + ep);
        };
        const beta: f64 = if (s < 1.0)
            @sqrt(@max(1.0 - alpha * alpha, 0.0))
        else blk: {
            const es = @exp(-s);
            break :blk alpha * @sqrt(2.0 * es + es * es);
        };
        residual[c] = alpha * b_norm + beta * residual[c];
    }
}

fn getPrefixed(ckpt: *const st.Checkpoint, prefix: []const u8, name: []const u8) !st.Tensor {
    if (prefix.len == 0) return ckpt.get(name);
    var buf: [160]u8 = undefined;
    const full = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name });
    return ckpt.get(full);
}

fn getLayerTensor(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, suffix: []const u8) !st.Tensor {
    var buf: [160]u8 = undefined;
    const full = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ prefix, li, suffix });
    return ckpt.get(full);
}

fn getLayerTensorOpt(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, suffix: []const u8) ?st.Tensor {
    var buf: [160]u8 = undefined;
    const full = std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ prefix, li, suffix }) catch return null;
    return ckpt.getOptional(full);
}

pub const OracleResult = struct {
    prompt_tokens: []u32,
    greedy_tokens: []u32,
    step_logits_f32: []f32, // [steps * vocab_size]
    golden_l01: []f32, // [prompt_len * hidden_size]
    golden_l03: []f32, // [prompt_len * hidden_size]
    logits_sha256: [64]u8,
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,

    pub fn deinit(self: *OracleResult, a: std.mem.Allocator) void {
        a.free(self.prompt_tokens);
        a.free(self.greedy_tokens);
        a.free(self.step_logits_f32);
        a.free(self.golden_l01);
        a.free(self.golden_l03);
    }
};

pub fn runFp64Oracle(
    a: std.mem.Allocator,
    io: std.Io,
    fixture_dir: []const u8,
    prompt_len: usize,
    steps: usize,
) !OracleResult {
    const cfg_path = try std.fs.path.join(a, &.{ fixture_dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_bytes);
    const c = try cfg_mod.ModelConfig.parseJson(a, cfg_bytes);
    if (c.arch != .ergo) return error.NotErgoArchitecture;

    var ckpt = try st.Checkpoint.openDir(a, fixture_dir);
    defer ckpt.close();

    const prefix: []const u8 = if (ckpt.getOptional("model.layers.0.attention_norm.weight") != null) "model." else "";
    const L = c.num_layers;
    const H = c.hidden_size;
    const n_heads = c.num_heads;
    const n_kv = c.num_kv_heads;
    const hd = c.head_dim;
    const V = c.vocab_size;
    const D0 = c.first_dense_intermediate_size;
    const E = c.n_routed_experts;
    const top_k = c.num_experts_per_tok;
    const S = c.moe_shared_intermediate_size;
    const I_moe = c.moe_intermediate_size;
    const qkv_out = (n_heads + 2 * n_kv) * hd;
    const eps: f64 = @floatCast(c.rms_eps);
    const g_scale: f64 = @floatCast(c.global_attention_scale);
    const qk_scale_global: f64 = @floatCast(ergo_ref.qkScale(g_scale));
    const attn_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    const moe_shards = try a.alloc(?LoadedMoeShard, L);
    defer {
        for (moe_shards) |*ms| {
            if (ms.*) |*s| s.deinit(a);
        }
        a.free(moe_shards);
    }
    @memset(moe_shards, null);

    var sbuf: [64]u8 = undefined;
    for (0..L) |li| {
        if (c.isErgoMoeLayer(li)) {
            const fname = try std.fmt.bufPrint(&sbuf, "moe_L{d:0>2}.tffp6", .{li});
            const spath = try std.fs.path.join(a, &.{ fixture_dir, fname });
            defer a.free(spath);
            moe_shards[li] = try LoadedMoeShard.open(a, io, spath);
        }
    }

    const embed_w = ckpt.getOptional("tok_embeddings.weight") orelse try getPrefixed(&ckpt, prefix, "tok_embeddings.weight");
    const final_norm_w = ckpt.getOptional("norm.weight") orelse try getPrefixed(&ckpt, prefix, "norm.weight");
    const lm_head_w = ckpt.getOptional("output.weight") orelse try ckpt.get("lm_head.weight");

    const max_seq = prompt_len + steps;
    const kv_stride = n_kv * hd;
    const k_cache = try a.alloc(f64, L * max_seq * kv_stride);
    defer a.free(k_cache);
    const v_cache = try a.alloc(f64, L * max_seq * kv_stride);
    defer a.free(v_cache);
    @memset(k_cache, 0.0);
    @memset(v_cache, 0.0);

    const prompt_tokens = try a.alloc(u32, prompt_len);
    errdefer a.free(prompt_tokens);
    prompt_tokens[0] = c.bos_token_id orelse 2;
    for (1..prompt_len) |i| {
        var tok: u32 = @intCast(10 + ((i * 37 + 13) % (V - 16)));
        if (c.isEos(tok)) tok += 1;
        prompt_tokens[i] = tok;
    }

    const greedy_tokens = try a.alloc(u32, steps);
    errdefer a.free(greedy_tokens);
    const step_logits_f32 = try a.alloc(f32, steps * V);
    errdefer a.free(step_logits_f32);
    const golden_l01 = try a.alloc(f32, prompt_len * H);
    errdefer a.free(golden_l01);
    const golden_l03 = try a.alloc(f32, prompt_len * H);
    errdefer a.free(golden_l03);

    const res = try a.alloc(f64, H);
    defer a.free(res);
    const normed = try a.alloc(f64, H);
    defer a.free(normed);
    const qkv = try a.alloc(f64, qkv_out);
    defer a.free(qkv);
    const q_buf = try a.alloc(f64, n_heads * hd);
    defer a.free(q_buf);
    const attn_ctx = try a.alloc(f64, n_heads * hd);
    defer a.free(attn_ctx);
    const branch = try a.alloc(f64, H);
    defer a.free(branch);
    const dense_act = try a.alloc(f64, @max(D0, S));
    defer a.free(dense_act);
    const sh_dn = try a.alloc(f64, H);
    defer a.free(sh_dn);
    const sh_norm = try a.alloc(f64, H);
    defer a.free(sh_norm);
    const exp_up = try a.alloc(f64, I_moe);
    defer a.free(exp_up);
    const exp_dn = try a.alloc(f64, H);
    defer a.free(exp_dn);
    const exp_norm = try a.alloc(f64, H);
    defer a.free(exp_norm);
    const router_logits_f64 = try a.alloc(f64, E);
    defer a.free(router_logits_f64);
    const router_logits_f32 = try a.alloc(f32, E);
    defer a.free(router_logits_f32);
    const router_bias_f32 = try a.alloc(f32, E);
    defer a.free(router_bias_f32);
    const top_ids = try a.alloc(u32, top_k);
    defer a.free(top_ids);
    const top_wts = try a.alloc(f32, top_k);
    defer a.free(top_wts);
    const attn_scores = try a.alloc(f64, max_seq);
    defer a.free(attn_scores);
    const logits_f64 = try a.alloc(f64, V);
    defer a.free(logits_f64);

    // Precompute RoPE inverse frequencies via ergo_ref.
    const half_hd = hd / 2;
    const inv_freqs = try a.alloc(f32, half_hd);
    defer a.free(inv_freqs);
    for (0..half_hd) |i| inv_freqs[i] = ergo_ref.invFreq(i, hd, c.rope_theta);

    var next_tok: u32 = prompt_tokens[0];
    const total_tokens = prompt_len + steps - 1;
    var step_idx: usize = 0;

    for (0..total_tokens) |pos| {
        const tok: u32 = if (pos < prompt_len) prompt_tokens[pos] else next_tok;

        // 1. Embedding -> FP64 residual stream
        const emb_base = @as(usize, tok) * H;
        for (0..H) |j| res[j] = readTensorF64(embed_w, emb_base + j);

        // 2. Layers 0..L-1
        for (0..L) |li| {
            const is_local = c.isErgoLocalLayer(li);
            const is_moe = c.isErgoMoeLayer(li);

            const attn_norm_w = try getLayerTensor(&ckpt, prefix, li, "attention_norm.weight");
            const q_norm_w = try getLayerTensor(&ckpt, prefix, li, "attention.q_norm.weight");
            const k_norm_w = try getLayerTensor(&ckpt, prefix, li, "attention.k_norm.weight");
            const wqkv_w = try getLayerTensor(&ckpt, prefix, li, "attention.wqkv.weight");
            const wo_w = try getLayerTensor(&ckpt, prefix, li, "attention.wo.weight");
            const post_attn_norm_w = try getLayerTensor(&ckpt, prefix, li, "post_attention_norm.weight");
            const post_attn_scale_w = try getLayerTensor(&ckpt, prefix, li, "post_attention_residual.scale");
            const ffn_norm_w = try getLayerTensor(&ckpt, prefix, li, "ffn_norm.weight");
            const post_ffn_norm_w = try getLayerTensor(&ckpt, prefix, li, "post_ffn_norm.weight");
            const post_ffn_scale_w = try getLayerTensor(&ckpt, prefix, li, "post_ffn_residual.scale");

            // 2a. Pre-attention RMSNorm + wqkv
            rmsNormF64(res, attn_norm_w, 0, eps, normed);
            matvecRowMajorF64(wqkv_w, qkv_out, H, normed, qkv);

            // QK RMSNorm + Interleaved RoPE (local) / NoPE + qk_scale (global)
            for (0..n_heads) |qh| {
                const q_in = qkv[qh * hd ..][0..hd];
                const q_dst = q_buf[qh * hd ..][0..hd];
                rmsNormF64(q_in, q_norm_w, 0, eps, q_dst);
                if (is_local) {
                    for (0..half_hd) |i| {
                        const cs = ergo_ref.ropeCosSin(@intCast(pos), inv_freqs[i]);
                        const cf: f64 = @floatCast(cs[0]);
                        const sf: f64 = @floatCast(cs[1]);
                        const a0 = q_dst[2 * i];
                        const b0 = q_dst[2 * i + 1];
                        q_dst[2 * i] = a0 * cf - b0 * sf;
                        q_dst[2 * i + 1] = a0 * sf + b0 * cf;
                    }
                } else if (qk_scale_global != 1.0) {
                    for (q_dst) |*v| v.* *= qk_scale_global;
                }
            }

            const layer_kv_base = li * max_seq * kv_stride;
            const slot_off = layer_kv_base + pos * kv_stride;
            for (0..n_kv) |kh| {
                const k_in = qkv[(n_heads + kh) * hd ..][0..hd];
                const v_in = qkv[(n_heads + n_kv + kh) * hd ..][0..hd];
                const k_dst = k_cache[slot_off + kh * hd ..][0..hd];
                const v_dst = v_cache[slot_off + kh * hd ..][0..hd];
                rmsNormF64(k_in, k_norm_w, 0, eps, k_dst);
                if (is_local) {
                    for (0..half_hd) |i| {
                        const cs = ergo_ref.ropeCosSin(@intCast(pos), inv_freqs[i]);
                        const cf: f64 = @floatCast(cs[0]);
                        const sf: f64 = @floatCast(cs[1]);
                        const a0 = k_dst[2 * i];
                        const b0 = k_dst[2 * i + 1];
                        k_dst[2 * i] = a0 * cf - b0 * sf;
                        k_dst[2 * i + 1] = a0 * sf + b0 * cf;
                    }
                } else if (qk_scale_global != 1.0) {
                    for (k_dst) |*v| v.* *= qk_scale_global;
                }
                @memcpy(v_dst, v_in);
            }

            // Causal GQA attention (local window or global full causal)
            const k_start: usize = if (is_local and pos + 1 > c.local_attention_window)
                pos + 1 - c.local_attention_window
            else
                0;
            const k_end: usize = pos + 1;
            const q_per_kv = n_heads / n_kv;
            for (0..n_heads) |qh| {
                const kh = qh / q_per_kv;
                const q_vec = q_buf[qh * hd ..][0..hd];
                var max_s: f64 = -std.math.inf(f64);
                for (k_start..k_end) |kp| {
                    const k_vec = k_cache[layer_kv_base + kp * kv_stride + kh * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += q_vec[d] * k_vec[d];
                    const sc = dot * attn_scale;
                    attn_scores[kp] = sc;
                    if (sc > max_s) max_s = sc;
                }
                var sum_e: f64 = 0.0;
                for (k_start..k_end) |kp| {
                    const w_e = @exp(attn_scores[kp] - max_s);
                    attn_scores[kp] = w_e;
                    sum_e += w_e;
                }
                const inv_sum = 1.0 / sum_e;
                const out_head = attn_ctx[qh * hd ..][0..hd];
                @memset(out_head, 0.0);
                for (k_start..k_end) |kp| {
                    const p_w = attn_scores[kp] * inv_sum;
                    const v_vec = v_cache[layer_kv_base + kp * kv_stride + kh * hd ..][0..hd];
                    for (0..hd) |d| out_head[d] += p_w * v_vec[d];
                }
            }

            matvecRowMajorF64(wo_w, H, n_heads * hd, attn_ctx, branch);

            // 2b. Sublayer Boundary 1: post_attention_norm -> spherical residual -> ffn_norm
            sphericalResidualUpdateF64(branch, post_attn_norm_w, post_attn_scale_w, eps, res);
            rmsNormF64(res, ffn_norm_w, 0, eps, normed);

            // 2c. Feed-Forward
            if (!is_moe) {
                const up_w = getLayerTensorOpt(&ckpt, prefix, li, "feed_forward.up_proj.weight") orelse
                    try getLayerTensor(&ckpt, prefix, li, "feed_forward.up.weight");
                const dn_w = getLayerTensorOpt(&ckpt, prefix, li, "feed_forward.down_proj.weight") orelse
                    try getLayerTensor(&ckpt, prefix, li, "feed_forward.down.weight");
                matvecRowMajorF64(up_w, D0, H, normed, dense_act[0..D0]);
                for (dense_act[0..D0]) |*v| {
                    const r = @max(v.*, 0.0);
                    v.* = r * r;
                }
                matvecRowMajorF64(dn_w, H, D0, dense_act[0..D0], branch);
            } else {
                const gk_w = getLayerTensorOpt(&ckpt, prefix, li, "feed_forward.gate_kernel") orelse
                    try getLayerTensor(&ckpt, prefix, li, "feed_forward.gate_kernel.weight");
                const rb_w = try getLayerTensor(&ckpt, prefix, li, "feed_forward.router_bias");
                const sup_w = getLayerTensorOpt(&ckpt, prefix, li, "feed_forward.shared_up_proj") orelse
                    try getLayerTensor(&ckpt, prefix, li, "feed_forward.shared_up_proj.weight");
                const sdn_w = getLayerTensorOpt(&ckpt, prefix, li, "feed_forward.shared_down_proj") orelse
                    try getLayerTensor(&ckpt, prefix, li, "feed_forward.shared_down_proj.weight");
                const sh_norm_w = try getLayerTensor(&ckpt, prefix, li, "feed_forward.shared_expert_output_norm.scale");
                const exp_norm_w = try getLayerTensor(&ckpt, prefix, li, "feed_forward.expert_output_norm.scale");

                // Router: gate_kernel is [H, E] on disk
                if (gk_w.rank == 2 and gk_w.shape[0] == H and gk_w.shape[1] == E) {
                    matvecColMajorF64(gk_w, H, E, normed, router_logits_f64);
                } else {
                    matvecRowMajorF64(gk_w, E, H, normed, router_logits_f64);
                }
                for (0..E) |e| {
                    router_logits_f32[e] = @floatCast(router_logits_f64[e]);
                    router_bias_f32[e] = @floatCast(readTensorF64(rb_w, e));
                }
                ergo_ref.sigmoidTopkRouterCpu(router_logits_f32, router_bias_f32, top_k, c.routed_scaling_factor, top_ids, top_wts);

                // Routed TFQ6 v6 experts
                const shard = &moe_shards[li].?;
                @memset(branch, 0.0);
                for (0..top_k) |k| {
                    const eid = top_ids[k];
                    const wt: f64 = @floatCast(top_wts[k]);
                    try tfq6MatvecF64(shard, shard.parsed.up_descs[eid], @intCast(I_moe), @intCast(H), normed, exp_up);
                    for (exp_up) |*v| {
                        const r = @max(v.*, 0.0);
                        v.* = r * r;
                    }
                    try tfq6MatvecF64(shard, shard.parsed.down_descs[eid], @intCast(H), @intCast(I_moe), exp_up, exp_dn);
                    rmsNormF64(exp_dn, exp_norm_w, @as(usize, eid) * H, eps, exp_norm);
                    for (0..H) |j| branch[j] += wt * exp_norm[j];
                }

                // Shared expert: shared_up_proj [H, S] and shared_down_proj [S, H] on disk
                matvecColMajorF64(sup_w, H, S, normed, dense_act[0..S]);
                for (dense_act[0..S]) |*v| {
                    const r = @max(v.*, 0.0);
                    v.* = r * r;
                }
                matvecColMajorF64(sdn_w, S, H, dense_act[0..S], sh_dn);
                rmsNormF64(sh_dn, sh_norm_w, 0, eps, sh_norm);
                for (0..H) |j| branch[j] += sh_norm[j];
            }

            // 2d. Sublayer Boundary 2: post_ffn_norm -> spherical residual
            sphericalResidualUpdateF64(branch, post_ffn_norm_w, post_ffn_scale_w, eps, res);

            // Capture FP32 residual checkpoints after layer 1 and layer 3 during prompt prefill.
            if (pos < prompt_len) {
                if (li == 1) {
                    for (0..H) |j| golden_l01[pos * H + j] = @floatCast(res[j]);
                } else if (li == 3) {
                    for (0..H) |j| golden_l03[pos * H + j] = @floatCast(res[j]);
                }
            }
        }

        // 3. Final RMSNorm + LM Head for the last prompt token and every decode step
        if (pos + 1 >= prompt_len) {
            rmsNormF64(res, final_norm_w, 0, eps, normed);
            matvecRowMajorF64(lm_head_w, V, H, normed, logits_f64);

            var best_tok: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            const dst = step_logits_f32[step_idx * V ..][0..V];
            for (0..V) |v| {
                const lf: f32 = @floatCast(logits_f64[v]);
                if (!std.math.isFinite(lf)) return error.NonFiniteLogit;
                dst[v] = lf;
                if (lf > best_val) {
                    best_val = lf;
                    best_tok = @intCast(v);
                }
            }
            greedy_tokens[step_idx] = best_tok;
            next_tok = best_tok;
            step_idx += 1;
        }
    }

    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update(std.mem.sliceAsBytes(step_logits_f32));
    var digest: [32]u8 = undefined;
    sha.final(&digest);

    return .{
        .prompt_tokens = prompt_tokens,
        .greedy_tokens = greedy_tokens,
        .step_logits_f32 = step_logits_f32,
        .golden_l01 = golden_l01,
        .golden_l03 = golden_l03,
        .logits_sha256 = std.fmt.bytesToHex(digest, .lower),
        .num_layers = L,
        .hidden_size = H,
        .vocab_size = V,
    };
}

fn writeOracleJson(a: std.mem.Allocator, io: std.Io, out_path: []const u8, r: *const OracleResult) !void {
    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    const steps = r.greedy_tokens.len;
    const V = r.vocab_size;

    try buf.print(a,
        \\{{
        \\  "model_type": "ergo",
        \\  "num_hidden_layers": {d},
        \\  "hidden_size": {d},
        \\  "vocab_size": {d},
        \\  "golden_rows": {d},
        \\  "steps": {d},
        \\  "prompt_tokens": [
    , .{ r.num_layers, r.hidden_size, V, r.prompt_tokens.len, steps });
    for (r.prompt_tokens, 0..) |t, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{t});
    }
    try buf.appendSlice(a, "],\n  \"greedy_tokens\": [");
    for (r.greedy_tokens, 0..) |t, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{t});
    }
    try buf.appendSlice(a, "],\n  \"step_logits_f32\": [\n");
    for (0..steps) |s| {
        try buf.appendSlice(a, "    [");
        const row = r.step_logits_f32[s * V ..][0..V];
        for (row, 0..) |v, j| {
            if (j > 0) try buf.append(a, ',');
            try buf.print(a, "{d}", .{v});
        }
        try buf.appendSlice(a, if (s + 1 < steps) "],\n" else "]\n");
    }
    try buf.appendSlice(a, "  ],\n  \"final_logits_f32\": [");
    const final_row = r.step_logits_f32[(steps - 1) * V ..][0..V];
    for (final_row, 0..) |v, j| {
        if (j > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{v});
    }
    try buf.print(a, "],\n  \"logits_sha256\": \"{s}\"\n}}\n", .{r.logits_sha256});

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = buf.items });
}

fn fileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.smp_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var fixture_dir: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var steps: usize = default_steps;
    var prompt_len: usize = default_prompt_len;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--fixture-dir") and i + 1 < args.len) {
            i += 1;
            fixture_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--steps") and i + 1 < args.len) {
            i += 1;
            steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--prompt-len") and i + 1 < args.len) {
            i += 1;
            prompt_len = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            std.debug.print("usage: ergo-pp2-oracle --fixture-dir <dir> --out <json> [--steps <N>] [--prompt-len <N>]\n", .{});
            return 2;
        }
    }

    const dir = fixture_dir orelse {
        std.debug.print("missing --fixture-dir\n", .{});
        return 2;
    };
    const out = out_path orelse {
        std.debug.print("missing --out\n", .{});
        return 2;
    };
    if (steps == 0 or prompt_len == 0) {
        std.debug.print("--steps and --prompt-len must be > 0\n", .{});
        return 2;
    }

    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    if (!fileExists(io, cfg_path)) {
        try generateSyntheticFixture(a, io, dir);
    }

    var res = try runFp64Oracle(a, io, dir, prompt_len, steps);
    defer res.deinit(a);

    const g1_path = try std.fs.path.join(a, &.{ dir, "golden_L01_f32.bin" });
    defer a.free(g1_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = g1_path, .data = std.mem.sliceAsBytes(res.golden_l01) });

    const g3_path = try std.fs.path.join(a, &.{ dir, "golden_L03_f32.bin" });
    defer a.free(g3_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = g3_path, .data = std.mem.sliceAsBytes(res.golden_l03) });

    try writeOracleJson(a, io, out, &res);
    return 0;
}

test "synthetic Ergo TFP6 v6 fixture generation and 0-bit deterministic FP64 oracle" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);

    try generateSyntheticFixture(a, std.testing.io, dir_path);

    var r1 = try runFp64Oracle(a, std.testing.io, dir_path, 4, 4);
    defer r1.deinit(a);
    var r2 = try runFp64Oracle(a, std.testing.io, dir_path, 4, 4);
    defer r2.deinit(a);

    try std.testing.expectEqualSlices(u32, r1.prompt_tokens, r2.prompt_tokens);
    try std.testing.expectEqualSlices(u32, r1.greedy_tokens, r2.greedy_tokens);
    try std.testing.expectEqualSlices(f32, r1.step_logits_f32, r2.step_logits_f32);
    try std.testing.expectEqualSlices(f32, r1.golden_l01, r2.golden_l01);
    try std.testing.expectEqualSlices(f32, r1.golden_l03, r2.golden_l03);
    try std.testing.expectEqualStrings(&r1.logits_sha256, &r2.logits_sha256);
}

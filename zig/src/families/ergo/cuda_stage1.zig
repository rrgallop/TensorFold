//! Pure-MoE CUDA Stage 1 engine for Ergo-TFQ6 (`[first_layer..end_layer)`).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const Driver = cuda.Driver;
const Context = cuda.Context;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const ErgoConfig = cuda.ergo.ErgoConfig;
const ErgoKernels = cuda.ergo.ErgoKernels;
const Tfq6Kernels = cuda.tfq6.Kernels;
const OwnedMoeLayer = cuda.tfq6.OwnedMoeLayer;
const Norms = cuda.norms.Norms;
const QkRows = cuda.qk_rows.QkRows;
const WindowAttention = cuda.window_attention.WindowAttention;
const CublasLt = cuda.cublaslt;
const TpGroup = cuda.tp_group.Group;

pub const max_rows: u32 = 1024;

pub const OpenOptions = struct {
    model_dir: []const u8,
    first_layer: u32,
    end_layer: u32,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    context: u32 = 4096,
    device_ordinal: c_int = 0,
};

pub const LayerWeights = struct {
    layer_idx: u32,
    is_local: bool,
    qk_scale: f32,
    attn_norm_w: DeviceBuffer,
    q_norm_w: DeviceBuffer,
    k_norm_w: DeviceBuffer,
    wqkv: DeviceBuffer,
    wo: DeviceBuffer,
    post_attn_norm_w: DeviceBuffer,
    post_attn_scale: DeviceBuffer,
    ffn_norm_w: DeviceBuffer,
    gate_kernel: DeviceBuffer,
    router_bias: DeviceBuffer,
    shared_up: DeviceBuffer,
    shared_down: DeviceBuffer,
    shared_norm_w: DeviceBuffer,
    expert_norm_w: DeviceBuffer,
    post_ffn_norm_w: DeviceBuffer,
    post_ffn_scale: DeviceBuffer,
    moe: OwnedMoeLayer,

    pub fn deinit(self: *LayerWeights) void {
        self.attn_norm_w.free();
        self.q_norm_w.free();
        self.k_norm_w.free();
        self.wqkv.free();
        self.wo.free();
        self.post_attn_norm_w.free();
        self.post_attn_scale.free();
        self.ffn_norm_w.free();
        self.gate_kernel.free();
        self.router_bias.free();
        self.shared_up.free();
        self.shared_down.free();
        self.shared_norm_w.free();
        self.expert_norm_w.free();
        self.post_ffn_norm_w.free();
        self.post_ffn_scale.free();
        self.moe.deinit();
        self.* = undefined;
    }
};

pub const Cache = struct {
    len: u32 = 0,
    last_start: u32 = 0,
    last_rows: u32 = 0,
    has_last: bool = false,
    context: u32,
    k_bufs: []DeviceBuffer,
    v_bufs: []DeviceBuffer,
    rings: []u32,

    pub fn init(gpa: std.mem.Allocator, e: *const Engine, context: u32) !Cache {
        const n = e.layers.len;
        const k_bufs = try gpa.alloc(DeviceBuffer, n);
        errdefer gpa.free(k_bufs);
        const v_bufs = try gpa.alloc(DeviceBuffer, n);
        errdefer gpa.free(v_bufs);
        const rings = try gpa.alloc(u32, n);
        errdefer gpa.free(rings);

        var made: usize = 0;
        errdefer {
            for (0..made) |i| {
                k_bufs[i].free();
                v_bufs[i].free();
            }
        }
        const kv_row_bytes: usize = @as(usize, e.kv_heads_local) * e.cfg.head_dim * 2;
        for (e.layers, 0..) |*l, i| {
            const ring: u32 = if (l.is_local) e.cfg.sliding_window else @min(context, 4096);
            rings[i] = ring;
            const bytes: usize = @as(usize, ring) * kv_row_bytes;
            k_bufs[i] = try DeviceBuffer.alloc(&e.driver, bytes);
            errdefer k_bufs[i].free();
            v_bufs[i] = try DeviceBuffer.alloc(&e.driver, bytes);
            made += 1;
        }
        return .{
            .context = context,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .rings = rings,
        };
    }

    pub fn deinit(self: *Cache, gpa: std.mem.Allocator) void {
        for (self.k_bufs) |*b| b.free();
        for (self.v_bufs) |*b| b.free();
        gpa.free(self.k_bufs);
        gpa.free(self.v_bufs);
        gpa.free(self.rings);
        self.* = undefined;
    }

    pub fn reset(self: *Cache) void {
        self.len = 0;
        self.last_start = 0;
        self.last_rows = 0;
        self.has_last = false;
    }

    pub fn rollback(self: *Cache, accepted: u32) void {
        self.len = self.last_start + accepted;
        self.has_last = false;
    }
};

pub const Part = struct {
    cache: *Cache,
    rows: u32,
};

const PlanKey = struct {
    m: u32,
    n: u32,
    k: u32,
    out_f32: bool,
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    cfg: ErgoConfig,
    first_layer: u32,
    end_layer: u32,
    tp_world: u32,
    tp_rank: u32,
    q_heads_local: u32,
    kv_heads_local: u32,
    qkv_out_local: u32,
    shared_inter_local: u32,
    first_expert: u32,
    experts_local: u32,

    driver: Driver,
    ctx: Context,
    stream: Stream,
    ergo_k: ErgoKernels,
    tfq6_k: Tfq6Kernels,
    norms_k: Norms,
    qk_k: QkRows,
    win_attn: WindowAttention,
    lt: CublasLt.Library,
    plans: std.AutoHashMapUnmanaged(PlanKey, CublasLt.Linear) = .empty,
    lt_workspace: DeviceBuffer,

    tp_group: ?TpGroup = null,
    glm_glue_mod: ?cuda.Module = null,
    glm_rank_sum: ?cuda.Function = null,
    tp_partial_f32: ?DeviceBuffer = null,
    tp_gathered_f32: ?DeviceBuffer = null,

    layers: []LayerWeights,

    res_f32: DeviceBuffer,
    x_bf16: DeviceBuffer,
    ffn_in_bf16: DeviceBuffer,
    qkv_bf16: DeviceBuffer,
    q_buf: DeviceBuffer,
    k_tmp: DeviceBuffer,
    attn_ctx: DeviceBuffer,
    attn_out_bf16: DeviceBuffer,
    router_logits_f32: DeviceBuffer,
    picks_global: DeviceBuffer,
    picks_local: DeviceBuffer,
    top_weights: DeviceBuffer,
    moe_out_bf16: DeviceBuffer,
    sh_up_bf16: DeviceBuffer,
    sh_dn_bf16: DeviceBuffer,
    pos_dev: DeviceBuffer,
    attn_scratch: DeviceBuffer,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, opts: OpenOptions) !*Engine {
        if (opts.tp_world == 0 or opts.tp_rank >= opts.tp_world) return error.InvalidTpConfig;
        const cfg_path = try std.fs.path.join(gpa, &.{ opts.model_dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
        defer gpa.free(cfg_bytes);
        const cfg = try ErgoConfig.parseJson(gpa, cfg_bytes);

        if (opts.first_layer < cfg.num_dense_blocks) return error.Stage1RequiresPureMoeLayers;
        if (opts.first_layer >= opts.end_layer or opts.end_layer > cfg.num_hidden_layers) return error.InvalidLayerRange;
        if (cfg.num_attention_heads % opts.tp_world != 0) return error.InvalidTpConfig;
        if (cfg.num_key_value_heads % opts.tp_world != 0) return error.InvalidTpConfig;
        if (cfg.shared_intermediate_size % opts.tp_world != 0) return error.InvalidTpConfig;

        const q_heads_local = cfg.num_attention_heads / opts.tp_world;
        const kv_heads_local = cfg.num_key_value_heads / opts.tp_world;
        const qkv_out_local = (q_heads_local + 2 * kv_heads_local) * cfg.head_dim;
        const shared_inter_local = cfg.shared_intermediate_size / opts.tp_world;
        const ex_slice = try cuda.tfq6.expertSlice(cfg.num_experts, opts.tp_world, opts.tp_rank);

        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);

        self.gpa = gpa;
        self.cfg = cfg;
        self.first_layer = opts.first_layer;
        self.end_layer = opts.end_layer;
        self.tp_world = opts.tp_world;
        self.tp_rank = opts.tp_rank;
        self.q_heads_local = q_heads_local;
        self.kv_heads_local = kv_heads_local;
        self.qkv_out_local = qkv_out_local;
        self.shared_inter_local = shared_inter_local;
        self.first_expert = @intCast(ex_slice.first);
        self.experts_local = @intCast(ex_slice.count);
        self.plans = .empty;
        self.tp_group = null;
        self.glm_glue_mod = null;
        self.glm_rank_sum = null;
        self.tp_partial_f32 = null;
        self.tp_gathered_f32 = null;

        self.driver = try Driver.open();
        errdefer self.driver.close();
        self.ctx = try Context.init(&self.driver, opts.device_ordinal);
        errdefer self.ctx.deinit();
        self.stream = try Stream.init(&self.driver, true);
        errdefer self.stream.deinit();

        self.ergo_k = try ErgoKernels.load(&self.driver);
        errdefer self.ergo_k.unload();
        self.tfq6_k = try Tfq6Kernels.load(&self.driver);
        errdefer self.tfq6_k.unload();
        self.norms_k = try Norms.load(&self.driver);
        errdefer self.norms_k.unload();
        self.qk_k = try QkRows.load(&self.driver);
        errdefer self.qk_k.unload();
        self.win_attn = try WindowAttention.load(&self.driver);
        errdefer self.win_attn.unload();
        self.lt = try CublasLt.Library.open();
        errdefer self.lt.close();

        const chunk_rows: usize = 64;
        const act_floats = chunk_rows * (@as(usize, cfg.top_k) * cfg.moe_intermediate_size / 2 + @as(usize, cfg.top_k) * cfg.hidden_size + 64);
        try self.tfq6_k.reserveMoe(@max(act_floats, 1 << 16));
        try self.tfq6_k.reserveMoeBatch(@max(@as(usize, max_rows) * cfg.top_k, cuda.tfq6.moe_rt.default_batch_slots));

        const lt_ws_bytes: usize = 16 << 20;
        self.lt_workspace = try DeviceBuffer.alloc(&self.driver, lt_ws_bytes);
        errdefer self.lt_workspace.free();

        if (opts.tp_world > 1) {
            self.tp_group = try TpGroup.open(&self.driver, opts.tp_rank, opts.tp_world);
            errdefer if (self.tp_group) |*g| g.close();
            var gmod = try cuda.Module.load(&self.driver, cuda.kernels.glm_glue);
            errdefer gmod.unload();
            self.glm_rank_sum = try gmod.function("tf_glm_rank_sum");
            self.glm_glue_mod = gmod;
            const part_bytes = @as(usize, max_rows) * cfg.hidden_size * 4;
            self.tp_partial_f32 = try DeviceBuffer.alloc(&self.driver, part_bytes);
            errdefer if (self.tp_partial_f32) |*b| b.free();
            self.tp_gathered_f32 = try DeviceBuffer.alloc(&self.driver, part_bytes * opts.tp_world);
            errdefer if (self.tp_gathered_f32) |*b| b.free();
        }

        const H: usize = cfg.hidden_size;
        const mr: usize = max_rows;
        self.res_f32 = try DeviceBuffer.alloc(&self.driver, mr * H * 4);
        errdefer self.res_f32.free();
        self.x_bf16 = try DeviceBuffer.alloc(&self.driver, mr * H * 2);
        errdefer self.x_bf16.free();
        self.ffn_in_bf16 = try DeviceBuffer.alloc(&self.driver, mr * H * 2);
        errdefer self.ffn_in_bf16.free();
        self.qkv_bf16 = try DeviceBuffer.alloc(&self.driver, mr * qkv_out_local * 2);
        errdefer self.qkv_bf16.free();
        self.q_buf = try DeviceBuffer.alloc(&self.driver, mr * q_heads_local * cfg.head_dim * 2);
        errdefer self.q_buf.free();
        self.k_tmp = try DeviceBuffer.alloc(&self.driver, mr * kv_heads_local * cfg.head_dim * 2);
        errdefer self.k_tmp.free();
        self.attn_ctx = try DeviceBuffer.alloc(&self.driver, mr * q_heads_local * cfg.head_dim * 2);
        errdefer self.attn_ctx.free();
        self.attn_out_bf16 = try DeviceBuffer.alloc(&self.driver, mr * H * 2);
        errdefer self.attn_out_bf16.free();
        self.router_logits_f32 = try DeviceBuffer.alloc(&self.driver, mr * cfg.num_experts * 4);
        errdefer self.router_logits_f32.free();
        self.picks_global = try DeviceBuffer.alloc(&self.driver, mr * cfg.top_k * 4);
        errdefer self.picks_global.free();
        self.picks_local = try DeviceBuffer.alloc(&self.driver, mr * cfg.top_k * 4);
        errdefer self.picks_local.free();
        self.top_weights = try DeviceBuffer.alloc(&self.driver, mr * cfg.top_k * 4);
        errdefer self.top_weights.free();
        self.moe_out_bf16 = try DeviceBuffer.alloc(&self.driver, mr * H * 2);
        errdefer self.moe_out_bf16.free();
        self.sh_up_bf16 = try DeviceBuffer.alloc(&self.driver, mr * shared_inter_local * 2);
        errdefer self.sh_up_bf16.free();
        self.sh_dn_bf16 = try DeviceBuffer.alloc(&self.driver, mr * H * 2);
        errdefer self.sh_dn_bf16.free();
        self.pos_dev = try DeviceBuffer.alloc(&self.driver, mr * 4);
        errdefer self.pos_dev.free();

        const max_attn_scratch = computeAttnScratch(cfg, q_heads_local, kv_heads_local, opts.first_layer, opts.end_layer, opts.context);
        self.attn_scratch = try DeviceBuffer.alloc(&self.driver, @max(max_attn_scratch, 256));
        errdefer self.attn_scratch.free();

        self.layers = try loadLayerRange(self, io, opts.model_dir);
        errdefer {
            for (self.layers) |*l| l.deinit();
            gpa.free(self.layers);
        }

        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.stream.synchronize() catch {};
        var it = self.plans.valueIterator();
        while (it.next()) |p| p.deinit();
        self.plans.deinit(self.gpa);
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        self.attn_scratch.free();
        self.pos_dev.free();
        self.sh_dn_bf16.free();
        self.sh_up_bf16.free();
        self.moe_out_bf16.free();
        self.top_weights.free();
        self.picks_local.free();
        self.picks_global.free();
        self.router_logits_f32.free();
        self.attn_out_bf16.free();
        self.attn_ctx.free();
        self.k_tmp.free();
        self.q_buf.free();
        self.qkv_bf16.free();
        self.ffn_in_bf16.free();
        self.x_bf16.free();
        self.res_f32.free();
        if (self.tp_gathered_f32) |*b| b.free();
        if (self.tp_partial_f32) |*b| b.free();
        if (self.glm_glue_mod) |*m| m.unload();
        if (self.tp_group) |*g| g.close();
        self.lt_workspace.free();
        self.lt.close();
        self.win_attn.unload();
        self.qk_k.unload();
        self.norms_k.unload();
        self.tfq6_k.unload();
        self.ergo_k.unload();
        self.stream.deinit();
        self.ctx.deinit();
        self.driver.close();
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    pub fn makeCurrent(self: *const Engine) !void {
        try self.driver.check(self.driver.api.cuCtxSetCurrent(self.ctx.handle), "cuCtxSetCurrent");
    }

    fn getLinear(self: *Engine, m: u32, n: u32, k: u32, out_f32: bool) !*const CublasLt.Linear {
        const key: PlanKey = .{ .m = m, .n = n, .k = k, .out_f32 = out_f32 };
        const gop = try self.plans.getOrPut(self.gpa, key);
        if (!gop.found_existing) {
            errdefer _ = self.plans.remove(key);
            gop.value_ptr.* = try CublasLt.Linear.initTyped(
                &self.lt,
                m,
                n,
                k,
                .bf16,
                if (out_f32) .f32 else .bf16,
                self.lt_workspace.len,
                .none,
            );
        }
        return gop.value_ptr;
    }

    fn runLinear(self: *Engine, x: u64, w: u64, d: u64, m: u32, n: u32, k: u32, out_f32: bool) !void {
        const plan = try self.getLinear(m, n, k, out_f32);
        try plan.run(x, w, d, self.lt_workspace.ptr, self.lt_workspace.len, self.stream.handle);
    }

    fn tpReduceF32ToBf16(self: *Engine, partial_f32: u64, out_bf16: u64, rows: u32) !void {
        const g = &(self.tp_group orelse return error.InvalidTpConfig);
        const gathered = self.tp_gathered_f32 orelse return error.InvalidTpConfig;
        const fn_sum = self.glm_rank_sum orelse return error.InvalidTpConfig;
        const elems: usize = @as(usize, rows) * self.cfg.hidden_size;
        const bytes: usize = elems * 4;
        try g.allGather(self.stream, partial_f32, gathered.ptr, bytes);
        var a: cuda.Args = .{};
        a.add(gathered.ptr);
        a.add(gathered.ptr + bytes);
        a.add(out_bf16);
        a.add(@as(i64, @intCast(elems)));
        a.add(@as(i64, @intCast(self.cfg.hidden_size)));
        a.add(@as(i32, @intCast(self.tp_world)));
        a.add(@as(i32, 0));
        const blocks_y: u32 = (self.cfg.hidden_size + 1023) / 1024;
        try cuda.launch.launch(fn_sum, .{ .grid = .{ .x = rows, .y = blocks_y }, .block = .{ .x = 128 } }, self.stream, &a);
    }

    /// Runs layers `[first_layer..end_layer)` on FP32 residual rows in host memory and writes FP32 output rows.
    pub fn forwardHost(
        self: *Engine,
        parts: []const Part,
        is_window: bool,
        in_f32: []const f32,
        out_f32: []f32,
    ) !void {
        var total_rows: u32 = 0;
        for (parts) |p| total_rows += p.rows;
        if (total_rows == 0 or total_rows > max_rows) return error.InvalidRowCount;
        const elems: usize = @as(usize, total_rows) * self.cfg.hidden_size;
        if (in_f32.len < elems or out_f32.len < elems) return error.BufferTooSmall;

        try self.makeCurrent();
        try self.res_f32.upload(0, std.mem.sliceAsBytes(in_f32[0..elems]));
        try self.forwardDevice(parts, is_window, total_rows);
        try self.stream.synchronize();
        if (self.tp_group) |*g| try g.check();
        try self.res_f32.download(0, std.mem.sliceAsBytes(out_f32[0..elems]));
    }

    /// Runs layers `[first_layer..end_layer)` in-place on `self.res_f32[0..total_rows * H]`.
    pub fn forwardDevice(
        self: *Engine,
        parts: []const Part,
        is_window: bool,
        total_rows: u32,
    ) !void {
        const H = self.cfg.hidden_size;
        const hd = self.cfg.head_dim;
        const E = self.cfg.num_experts;
        const eps = self.cfg.rms_norm_eps;
        const is_tp = self.tp_world > 1;

        var pos_host: [max_rows]i32 = undefined;
        var row_off: u32 = 0;
        for (parts) |p| {
            for (0..p.rows) |i| {
                pos_host[row_off + i] = @intCast(p.cache.len + @as(u32, @intCast(i)));
            }
            row_off += p.rows;
        }
        try self.pos_dev.upload(0, std.mem.sliceAsBytes(pos_host[0..total_rows]));

        // Entry pre-attention RMSNorm for first_layer (subsequent layers fuse into previous layer's residualNorm).
        try self.norms_k.rms(
            self.stream,
            self.res_f32.ptr,
            .f32,
            self.layers[0].attn_norm_w.ptr,
            self.x_bf16.ptr,
            .bf16,
            total_rows,
            H,
            eps,
        );

        for (self.layers, 0..) |*l, li| {
            // 1. QKV projection
            try self.runLinear(self.x_bf16.ptr, l.wqkv.ptr, self.qkv_bf16.ptr, total_rows, self.qkv_out_local, H, false);

            // 2. QK-Norm + Interleaved RoPE (local) or NoPE + qk_scale (global)
            const q_ptr = self.qkv_bf16.ptr;
            const k_ptr = self.qkv_bf16.ptr + @as(u64, self.q_heads_local) * hd * 2;
            if (l.is_local) {
                try self.ergo_k.qkNormInterleavedRope(
                    self.stream,
                    q_ptr,
                    k_ptr,
                    l.q_norm_w.ptr,
                    l.k_norm_w.ptr,
                    self.pos_dev.ptr,
                    total_rows,
                    self.q_heads_local,
                    self.kv_heads_local,
                    hd,
                    self.qkv_out_local,
                    self.qkv_out_local,
                    eps,
                    self.cfg.rope_theta,
                    false,
                    false,
                );
            } else {
                try self.ergo_k.qkNormNope(
                    self.stream,
                    q_ptr,
                    k_ptr,
                    l.q_norm_w.ptr,
                    l.k_norm_w.ptr,
                    total_rows,
                    self.q_heads_local,
                    self.kv_heads_local,
                    hd,
                    self.qkv_out_local,
                    self.qkv_out_local,
                    eps,
                    l.qk_scale,
                    false,
                    false,
                );
            }

            // 3. Per-stream KV scatter + causal GQA attention (local sliding window or global causal)
            var part_row: u32 = 0;
            for (parts) |p| {
                const n = p.rows;
                const p0 = p.cache.len;
                const ring = p.cache.rings[li];
                const qkv_part = self.qkv_bf16.ptr + @as(u64, part_row) * self.qkv_out_local * 2;
                const q_part = self.q_buf.ptr + @as(u64, part_row) * self.q_heads_local * hd * 2;
                const ctx_part = self.attn_ctx.ptr + @as(u64, part_row) * self.q_heads_local * hd * 2;
                const pos_part = self.pos_dev.ptr + @as(u64, part_row) * 4;
                const kc = p.cache.k_bufs[li].ptr;
                const vc = p.cache.v_bufs[li].ptr;

                try self.qk_k.rows(
                    self.stream,
                    qkv_part,
                    .{ .h = self.q_heads_local, .hk = self.kv_heads_local, .dim = hd },
                    .{},
                    pos_part,
                    null,
                    .{ .q = q_part, .k = self.k_tmp.ptr, .v = 0, .kc = kc, .vc = vc, .len = ring },
                    n,
                );

                const win: usize = if (l.is_local) self.cfg.sliding_window else 0;
                const w: cuda.window_attention.Window = .{
                    .h = self.q_heads_local,
                    .hk = self.kv_heads_local,
                    .d = hd,
                    .win = win,
                    .ring = ring,
                    .scale = self.cfg.attnScale(l.layer_idx),
                };
                const grp = self.q_heads_local / self.kv_heads_local;
                if (hd == 128 and n > 1 and (grp % 4) == 0) {
                    try self.win_attn.prompt(self.stream, q_part, kc, vc, ctx_part, p0, n, w);
                } else {
                    try self.win_attn.decode(self.stream, q_part, kc, vc, ctx_part, pos_part, null, w, self.attn_scratch.ptr, n);
                }
                part_row += n;
            }

            // 4. Attention output projection wo (+ TP rank-order reduce if tp > 1)
            const attn_in_dim = self.q_heads_local * hd;
            if (is_tp) {
                const part_ptr = self.tp_partial_f32.?.ptr;
                try self.runLinear(self.attn_ctx.ptr, l.wo.ptr, part_ptr, total_rows, H, attn_in_dim, true);
                try self.tpReduceF32ToBf16(part_ptr, self.attn_out_bf16.ptr, total_rows);
            } else {
                try self.runLinear(self.attn_ctx.ptr, l.wo.ptr, self.attn_out_bf16.ptr, total_rows, H, attn_in_dim, false);
            }

            // 5. Sublayer boundary 1: post_attention_norm + spherical residual + ffn_norm
            try self.ergo_k.residualNorm(self.stream, .{
                .branch_bf16 = self.attn_out_bf16.ptr,
                .residual_in = self.res_f32.ptr,
                .post_w = l.post_attn_norm_w.ptr,
                .residual_scale = l.post_attn_scale.ptr,
                .next_w = l.ffn_norm_w.ptr,
                .residual_out = self.res_f32.ptr,
                .next_input_bf16 = self.ffn_in_bf16.ptr,
                .num_tokens = total_rows,
                .hidden = H,
                .eps = eps,
                .post_w_bf16 = false,
                .next_w_bf16 = false,
            });

            // 6. Router logits (BF16 -> FP32) + sigmoid top-k + TFQ6 routed experts
            try self.runLinear(self.ffn_in_bf16.ptr, l.gate_kernel.ptr, self.router_logits_f32.ptr, total_rows, E, H, true);
            if (is_tp) {
                const part_ptr = self.tp_partial_f32.?.ptr;
                try self.ergo_k.moeLayerTfq6(
                    &self.tfq6_k,
                    self.stream,
                    l.moe.layer,
                    self.ffn_in_bf16.ptr,
                    H,
                    self.router_logits_f32.ptr,
                    l.router_bias.ptr,
                    l.expert_norm_w.ptr,
                    self.picks_global.ptr,
                    self.picks_local.ptr,
                    self.top_weights.ptr,
                    part_ptr,
                    H,
                    total_rows,
                    self.cfg,
                    false,
                    true,
                    false,
                );
                try self.tpReduceF32ToBf16(part_ptr, self.moe_out_bf16.ptr, total_rows);
            } else {
                try self.ergo_k.moeLayerTfq6(
                    &self.tfq6_k,
                    self.stream,
                    l.moe.layer,
                    self.ffn_in_bf16.ptr,
                    H,
                    self.router_logits_f32.ptr,
                    l.router_bias.ptr,
                    l.expert_norm_w.ptr,
                    self.picks_global.ptr,
                    self.picks_local.ptr,
                    self.top_weights.ptr,
                    self.moe_out_bf16.ptr,
                    H,
                    total_rows,
                    self.cfg,
                    false,
                    false,
                    false,
                );
            }

            // 7. Shared expert: up -> relu^2 -> down (+ TP reduce if tp > 1)
            try self.runLinear(self.ffn_in_bf16.ptr, l.shared_up.ptr, self.sh_up_bf16.ptr, total_rows, self.shared_inter_local, H, false);
            try self.ergo_k.relu2Bf16(self.stream, self.sh_up_bf16.ptr, self.sh_up_bf16.ptr, @as(u64, total_rows) * self.shared_inter_local);
            if (is_tp) {
                const part_ptr = self.tp_partial_f32.?.ptr;
                try self.runLinear(self.sh_up_bf16.ptr, l.shared_down.ptr, part_ptr, total_rows, H, self.shared_inter_local, true);
                try self.tpReduceF32ToBf16(part_ptr, self.sh_dn_bf16.ptr, total_rows);
            } else {
                try self.runLinear(self.sh_up_bf16.ptr, l.shared_down.ptr, self.sh_dn_bf16.ptr, total_rows, H, self.shared_inter_local, false);
            }

            // 8. Sublayer boundary 2: shared output norm + add to routed + post_ffn_norm + spherical residual (+ next layer's attn_norm)
            const has_next = (li + 1 < self.layers.len);
            try self.ergo_k.residualNorm(self.stream, .{
                .branch_bf16 = self.moe_out_bf16.ptr,
                .residual_in = self.res_f32.ptr,
                .post_w = l.post_ffn_norm_w.ptr,
                .residual_scale = l.post_ffn_scale.ptr,
                .next_w = if (has_next) self.layers[li + 1].attn_norm_w.ptr else 0,
                .shared_bf16 = self.sh_dn_bf16.ptr,
                .shared_scale = l.shared_norm_w.ptr,
                .residual_out = self.res_f32.ptr,
                .next_input_bf16 = if (has_next) self.x_bf16.ptr else 0,
                .num_tokens = total_rows,
                .hidden = H,
                .eps = eps,
                .post_w_bf16 = false,
                .next_w_bf16 = false,
                .shared_scale_bf16 = false,
            });
        }

        // Advance per-stream cache positions & window tracking.
        for (parts) |p| {
            if (is_window) {
                p.cache.last_start = p.cache.len;
                p.cache.last_rows = p.rows;
                p.cache.has_last = true;
            } else {
                p.cache.has_last = false;
            }
            p.cache.len += p.rows;
        }
    }
};

fn computeAttnScratch(cfg: ErgoConfig, q_heads_local: u32, kv_heads_local: u32, first_layer: u32, end_layer: u32, context: u32) usize {
    var need: usize = 256;
    for (first_layer..end_layer) |l| {
        const is_local = cfg.isLocalLayer(@intCast(l));
        const ring: usize = if (is_local) cfg.sliding_window else @min(context, 4096);
        const w: cuda.window_attention.Window = .{
            .h = q_heads_local,
            .hk = kv_heads_local,
            .d = cfg.head_dim,
            .win = if (is_local) cfg.sliding_window else 0,
            .ring = ring,
            .scale = cfg.attnScale(@intCast(l)),
        };
        need = @max(need, WindowAttention.scratchBytes(w, max_rows));
    }
    return need;
}

/// Returns the first missing indexed non-MoE safetensors shard needed by `[first_layer..end_layer)`, or null if all exist.
pub fn missingNonmoeShard(
    gpa: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    first_layer: u32,
    end_layer: u32,
) !?[]u8 {
    const idx_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
    defer gpa.free(idx_path);
    const idx_bytes = std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(idx_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const wm_val = parsed.value.object.get("weight_map") orelse return null;
    if (wm_val != .object) return null;
    const wm = wm_val.object;

    var buf: [128]u8 = undefined;
    for (first_layer..end_layer) |li| {
        const k1 = try std.fmt.bufPrint(&buf, "layers.{d}.attention_norm.weight", .{li});
        const v1 = wm.get(k1);
        const v = if (v1 != null) v1 else blk: {
            const k2 = try std.fmt.bufPrint(&buf, "model.layers.{d}.attention_norm.weight", .{li});
            break :blk wm.get(k2);
        };
        if (v) |sv| if (sv == .string) {
            const shard_path = try std.fs.path.join(gpa, &.{ model_dir, sv.string });
            defer gpa.free(shard_path);
            std.Io.Dir.cwd().access(io, shard_path, .{}) catch {
                return try gpa.dupe(u8, sv.string);
            };
        };
    }
    return null;
}

const TensorStore = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    files: std.ArrayList(core.safetensors.File) = .empty,
    prefix: []const u8 = "",

    fn openForRange(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, first_layer: u32, end_layer: u32) !TensorStore {
        var store: TensorStore = .{ .gpa = gpa, .io = io };
        errdefer store.closeCopied();

        var shard_names: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = shard_names.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            shard_names.deinit(gpa);
        }

        const idx_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
        defer gpa.free(idx_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20))) |idx_bytes| {
            defer gpa.free(idx_bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_bytes, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsIndex;
            const wm_val = parsed.value.object.get("weight_map") orelse return error.BadSafetensorsIndex;
            if (wm_val != .object) return error.BadSafetensorsIndex;
            const wm = wm_val.object;

            var it = wm.iterator();
            while (it.next()) |kv| {
                const name = kv.key_ptr.*;
                const val = kv.value_ptr.*;
                if (val != .string) continue;
                if (layerIndexOf(name)) |li| {
                    if (li >= first_layer and li < end_layer) {
                        if (std.mem.startsWith(u8, name, "model.")) store.prefix = "model.";
                        if (!shard_names.contains(val.string)) {
                            const dup = try gpa.dupe(u8, val.string);
                            errdefer gpa.free(dup);
                            try shard_names.put(gpa, dup, {});
                        }
                    }
                }
            }
        } else |_| {
            var dir_h = try std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true });
            defer dir_h.close(io);
            var it = dir_h.iterate();
            while (try it.next(io)) |ent| {
                if (ent.kind != .file) continue;
                if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
                const dup = try gpa.dupe(u8, ent.name);
                errdefer gpa.free(dup);
                try shard_names.put(gpa, dup, {});
            }
        }

        var sit = shard_names.keyIterator();
        while (sit.next()) |fname| {
            const full = try std.fs.path.join(gpa, &.{ model_dir, fname.* });
            defer gpa.free(full);
            const st_file = try core.safetensors.File.open(gpa, io, full);
            try store.files.append(gpa, st_file);
        }
        return store;
    }

    fn closeCopied(self: *TensorStore) void {
        for (self.files.items) |*f| f.closeCopied(self.io);
        self.files.deinit(self.gpa);
        self.* = undefined;
    }

    fn getOpt(self: *const TensorStore, name: []const u8) ?core.safetensors.Tensor {
        for (self.files.items) |*f| {
            if (f.get(name)) |t| return t;
        }
        return null;
    }

    fn getLayer(self: *const TensorStore, li: u32, suffix: []const u8) !core.safetensors.Tensor {
        var buf: [160]u8 = undefined;
        const n1 = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ self.prefix, li, suffix });
        if (self.getOpt(n1)) |t| return t;
        const alt_prefix: []const u8 = if (self.prefix.len == 0) "model." else "";
        const n2 = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ alt_prefix, li, suffix });
        if (self.getOpt(n2)) |t| return t;
        std.log.err("missing Ergo tensor layers.{d}.{s}", .{ li, suffix });
        return error.MissingTensor;
    }

    fn getLayerAlt(self: *const TensorStore, li: u32, s1: []const u8, s2: []const u8) !core.safetensors.Tensor {
        var buf: [160]u8 = undefined;
        for ([_][]const u8{ s1, s2 }) |suffix| {
            const n1 = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ self.prefix, li, suffix });
            if (self.getOpt(n1)) |t| return t;
            const alt_prefix: []const u8 = if (self.prefix.len == 0) "model." else "";
            const n2 = try std.fmt.bufPrint(&buf, "{s}layers.{d}.{s}", .{ alt_prefix, li, suffix });
            if (self.getOpt(n2)) |t| return t;
        }
        std.log.err("missing Ergo tensor layers.{d}.{s} (or {s})", .{ li, s1, s2 });
        return error.MissingTensor;
    }
};

fn layerIndexOf(name: []const u8) ?u32 {
    var rest = name;
    if (std.mem.startsWith(u8, rest, "model.")) rest = rest["model.".len..];
    if (!std.mem.startsWith(u8, rest, "layers.")) return null;
    rest = rest["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn uploadF32Tensor(gpa: std.mem.Allocator, d: *const Driver, t: core.safetensors.Tensor, expected_elems: usize) !DeviceBuffer {
    if (t.numel() != expected_elems) return error.InvalidTensorShape;
    switch (t.dtype) {
        .f32 => return DeviceBuffer.fromHost(d, t.bytes),
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, t.bytes);
            const tmp = try gpa.alloc(f32, expected_elems);
            defer gpa.free(tmp);
            for (src, tmp) |b, *o| o.* = bf16ToF32(b);
            return DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(tmp));
        },
        else => return error.UnsupportedTensorDtype,
    }
}

fn uploadF32Slice(gpa: std.mem.Allocator, d: *const Driver, t: core.safetensors.Tensor, start_elem: usize, count_elems: usize) !DeviceBuffer {
    if (start_elem + count_elems > t.numel()) return error.InvalidTensorShape;
    switch (t.dtype) {
        .f32 => return DeviceBuffer.fromHost(d, t.bytes[start_elem * 4 ..][0 .. count_elems * 4]),
        .bf16 => {
            const src = std.mem.bytesAsSlice(u16, t.bytes)[start_elem..][0..count_elems];
            const tmp = try gpa.alloc(f32, count_elems);
            defer gpa.free(tmp);
            for (src, tmp) |b, *o| o.* = bf16ToF32(b);
            return DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(tmp));
        },
        else => return error.UnsupportedTensorDtype,
    }
}

fn uploadWqkv(self: *const Engine, t: core.safetensors.Tensor) !DeviceBuffer {
    if (t.dtype != .bf16) return error.UnsupportedTensorDtype;
    const H: usize = self.cfg.hidden_size;
    const hd: usize = self.cfg.head_dim;
    const q_total: usize = self.cfg.num_attention_heads * hd;
    const kv_total: usize = self.cfg.num_key_value_heads * hd;
    const qkv_total: usize = q_total + 2 * kv_total;
    if (t.rank != 2 or t.shape[0] != qkv_total or t.shape[1] != H) return error.InvalidTensorShape;
    if (self.tp_world == 1) return DeviceBuffer.fromHost(&self.driver, t.bytes);

    const q_loc: usize = self.q_heads_local * hd;
    const kv_loc: usize = self.kv_heads_local * hd;
    const r: usize = self.tp_rank;
    const row_bytes: usize = H * 2;
    const buf = try self.gpa.alloc(u8, self.qkv_out_local * row_bytes);
    defer self.gpa.free(buf);

    var dst_off: usize = 0;
    const q_src_off = (r * q_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. q_loc * row_bytes], t.bytes[q_src_off..][0 .. q_loc * row_bytes]);
    dst_off += q_loc * row_bytes;
    const k_src_off = (q_total + r * kv_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. kv_loc * row_bytes], t.bytes[k_src_off..][0 .. kv_loc * row_bytes]);
    dst_off += kv_loc * row_bytes;
    const v_src_off = (q_total + kv_total + r * kv_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. kv_loc * row_bytes], t.bytes[v_src_off..][0 .. kv_loc * row_bytes]);
    return DeviceBuffer.fromHost(&self.driver, buf);
}

fn uploadRowTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool) !DeviceBuffer {
    if (t.dtype != .bf16 or t.rank != 2) return error.UnsupportedTensorDtype;
    const src_u16 = std.mem.bytesAsSlice(u16, t.bytes);
    const cols_loc = cols_in / self.tp_world;
    const col_start = @as(usize, self.tp_rank) * cols_loc;

    if (!transposed_on_disk) {
        if (t.shape[0] != rows_out or t.shape[1] != cols_in) return error.InvalidTensorShape;
        if (self.tp_world == 1) return DeviceBuffer.fromHost(&self.driver, t.bytes);
        const dst = try self.gpa.alloc(u16, rows_out * cols_loc);
        defer self.gpa.free(dst);
        for (0..rows_out) |r| {
            @memcpy(dst[r * cols_loc ..][0..cols_loc], src_u16[r * cols_in + col_start ..][0..cols_loc]);
        }
        return DeviceBuffer.fromHost(&self.driver, std.mem.sliceAsBytes(dst));
    } else {
        // On disk: [cols_in, rows_out] -> transpose to [rows_out, cols_in], slice cols [col_start..col_start+cols_loc)
        if (t.shape[0] == cols_in and t.shape[1] == rows_out) {
            const dst = try self.gpa.alloc(u16, rows_out * cols_loc);
            defer self.gpa.free(dst);
            for (0..cols_loc) |c| {
                const src_row = (col_start + c) * rows_out;
                for (0..rows_out) |r| {
                    dst[r * cols_loc + c] = src_u16[src_row + r];
                }
            }
            return DeviceBuffer.fromHost(&self.driver, std.mem.sliceAsBytes(dst));
        } else if (t.shape[0] == rows_out and t.shape[1] == cols_in) {
            return uploadRowTpBf16(self, t, rows_out, cols_in, false);
        }
        return error.InvalidTensorShape;
    }
}

fn uploadColTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool, replicated: bool) !DeviceBuffer {
    if (t.dtype != .bf16 or t.rank != 2) return error.UnsupportedTensorDtype;
    const src_u16 = std.mem.bytesAsSlice(u16, t.bytes);
    const rows_loc = if (replicated) rows_out else rows_out / self.tp_world;
    const row_start = if (replicated) 0 else @as(usize, self.tp_rank) * rows_loc;

    if (transposed_on_disk and t.shape[0] == cols_in and t.shape[1] == rows_out) {
        const dst = try self.gpa.alloc(u16, rows_loc * cols_in);
        defer self.gpa.free(dst);
        for (0..cols_in) |c| {
            const base = c * rows_out + row_start;
            for (0..rows_loc) |r| {
                dst[r * cols_in + c] = src_u16[base + r];
            }
        }
        return DeviceBuffer.fromHost(&self.driver, std.mem.sliceAsBytes(dst));
    } else if (t.shape[0] == rows_out and t.shape[1] == cols_in) {
        const slice_bytes = t.bytes[row_start * cols_in * 2 ..][0 .. rows_loc * cols_in * 2];
        return DeviceBuffer.fromHost(&self.driver, slice_bytes);
    }
    return error.InvalidTensorShape;
}

fn loadLayerRange(self: *const Engine, io: std.Io, model_dir: []const u8) ![]LayerWeights {
    var store = try TensorStore.openForRange(self.gpa, io, model_dir, self.first_layer, self.end_layer);
    defer store.closeCopied();

    const n_layers: usize = self.end_layer - self.first_layer;
    const out = try self.gpa.alloc(LayerWeights, n_layers);
    errdefer self.gpa.free(out);

    var loaded: usize = 0;
    errdefer {
        for (out[0..loaded]) |*l| l.deinit();
    }

    const H: usize = self.cfg.hidden_size;
    const hd: usize = self.cfg.head_dim;
    const E: usize = self.cfg.num_experts;
    const S: usize = self.cfg.shared_intermediate_size;
    const attn_in_total: usize = self.cfg.num_attention_heads * hd;

    for (0..n_layers) |idx| {
        const li: u32 = self.first_layer + @as(u32, @intCast(idx));
        var attn_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "attention_norm.weight"), H);
        errdefer attn_norm_w.free();
        var q_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "attention.q_norm.weight"), hd);
        errdefer q_norm_w.free();
        var k_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "attention.k_norm.weight"), hd);
        errdefer k_norm_w.free();
        var wqkv = try uploadWqkv(self, try store.getLayer(li, "attention.wqkv.weight"));
        errdefer wqkv.free();
        var wo = try uploadRowTpBf16(self, try store.getLayer(li, "attention.wo.weight"), H, attn_in_total, false);
        errdefer wo.free();
        var post_attn_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "post_attention_norm.weight"), H);
        errdefer post_attn_norm_w.free();
        var post_attn_scale = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "post_attention_residual.scale"), H);
        errdefer post_attn_scale.free();
        var ffn_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "ffn_norm.weight"), H);
        errdefer ffn_norm_w.free();
        var gate_kernel = try uploadColTpBf16(self, try store.getLayerAlt(li, "feed_forward.gate_kernel", "feed_forward.gate_kernel.weight"), E, H, true, true);
        errdefer gate_kernel.free();
        var router_bias = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "feed_forward.router_bias"), E);
        errdefer router_bias.free();
        var shared_up = try uploadColTpBf16(self, try store.getLayerAlt(li, "feed_forward.shared_up_proj", "feed_forward.shared_up_proj.weight"), S, H, true, false);
        errdefer shared_up.free();
        var shared_down = try uploadRowTpBf16(self, try store.getLayerAlt(li, "feed_forward.shared_down_proj", "feed_forward.shared_down_proj.weight"), H, S, true);
        errdefer shared_down.free();
        var shared_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "feed_forward.shared_expert_output_norm.scale"), H);
        errdefer shared_norm_w.free();
        var expert_norm_w = try uploadF32Slice(
            self.gpa,
            &self.driver,
            try store.getLayer(li, "feed_forward.expert_output_norm.scale"),
            @as(usize, self.first_expert) * H,
            @as(usize, self.experts_local) * H,
        );
        errdefer expert_norm_w.free();
        var post_ffn_norm_w = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "post_ffn_norm.weight"), H);
        errdefer post_ffn_norm_w.free();
        var post_ffn_scale = try uploadF32Tensor(self.gpa, &self.driver, try store.getLayer(li, "post_ffn_residual.scale"), H);
        errdefer post_ffn_scale.free();

        var moe = try cuda.tfq6.uploadMoeLayerSlice(
            self.gpa,
            io,
            &self.driver,
            model_dir,
            li,
            self.cfg.num_experts,
            self.cfg.hidden_size,
            self.cfg.moe_intermediate_size,
            self.first_expert,
            self.experts_local,
        );
        errdefer moe.deinit();

        out[idx] = .{
            .layer_idx = li,
            .is_local = self.cfg.isLocalLayer(li),
            .qk_scale = try self.cfg.qkScale(li),
            .attn_norm_w = attn_norm_w,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .wqkv = wqkv,
            .wo = wo,
            .post_attn_norm_w = post_attn_norm_w,
            .post_attn_scale = post_attn_scale,
            .ffn_norm_w = ffn_norm_w,
            .gate_kernel = gate_kernel,
            .router_bias = router_bias,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .shared_norm_w = shared_norm_w,
            .expert_norm_w = expert_norm_w,
            .post_ffn_norm_w = post_ffn_norm_w,
            .post_ffn_scale = post_ffn_scale,
            .moe = moe,
        };
        loaded += 1;
    }
    return out;
}

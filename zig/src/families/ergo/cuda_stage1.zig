//! Pure-MoE CUDA Stage 1 engine for Ergo-TFQ6 (`[first_layer..end_layer)`).
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const roce_multi = @import("roce_multi.zig");

const Driver = cuda.Driver;
const Context = cuda.Context;
const Stream = cuda.Stream;
const Event = cuda.Event;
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
    nccl_lib: ?cuda.nccl.Library = null,
    nccl_id: ?cuda.nccl.UniqueId = null,
};

pub const DenseWeight = struct {
    data: DeviceBuffer,
    row_sc: ?DeviceBuffer = null,

    pub fn fromBf16(b: DeviceBuffer) DenseWeight {
        return .{ .data = b, .row_sc = null };
    }

    pub fn deinit(self: *DenseWeight) void {
        self.data.free();
        if (self.row_sc) |*s| s.free();
        self.* = undefined;
    }
};

pub const LayerWeights = struct {
    layer_idx: u32,
    is_local: bool,
    qk_scale: f32,
    attn_norm_w: DeviceBuffer,
    q_norm_w: DeviceBuffer,
    k_norm_w: DeviceBuffer,
    wqkv: DenseWeight,
    wo: DenseWeight,
    post_attn_norm_w: DeviceBuffer,
    post_attn_scale: DeviceBuffer,
    ffn_norm_w: DeviceBuffer,
    gate_kernel: DeviceBuffer,
    router_bias: DeviceBuffer,
    shared_up: DenseWeight,
    shared_down: DenseWeight,
    shared_norm_w: DeviceBuffer,
    expert_norm_w: DeviceBuffer,
    post_ffn_norm_w: DeviceBuffer,
    post_ffn_scale: DeviceBuffer,
    moe: OwnedMoeLayer,

    pub fn deinit(self: *LayerWeights) void {
        self.attn_norm_w.free();
        self.q_norm_w.free();
        self.k_norm_w.free();
        self.wqkv.deinit();
        self.wo.deinit();
        self.post_attn_norm_w.free();
        self.post_attn_scale.free();
        self.ffn_norm_w.free();
        self.gate_kernel.free();
        self.router_bias.free();
        self.shared_up.deinit();
        self.shared_down.deinit();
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
    active_first_layer: u32 = 0,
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
    shared_stream: Stream,
    ev_ffn_ready: Event,
    ev_shared_done: Event,
    nccl_ev_start: []Event,
    nccl_ev_end: []Event,
    nccl_sample_count: u64 = 0,
    nccl_sample_ms_sum: f64 = 0.0,
    decode_1s_seen: u64 = 0,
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
    tp_ffn_bf16: ?DeviceBuffer = null,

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
    w_dequant_bf16: ?DeviceBuffer = null,
    use_w8_dense: bool = false,
    profile_enabled: bool = false,
    prof_calls: u64 = 0,
    prof_wqkv_ns: u64 = 0,
    prof_attn_ns: u64 = 0,
    prof_wo_ns: u64 = 0,
    prof_nccl1_ns: u64 = 0,
    prof_res1_ns: u64 = 0,
    prof_router_ns: u64 = 0,
    prof_moe_ns: u64 = 0,
    prof_shared_ns: u64 = 0,
    prof_nccl2_ns: u64 = 0,
    prof_res2_ns: u64 = 0,
    prof_sum_ns: u64 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, opts: OpenOptions) !*Engine {
        if (opts.tp_world == 0 or opts.tp_rank >= opts.tp_world) return error.InvalidTpConfig;

        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);

        self.gpa = gpa;
        self.first_layer = opts.first_layer;
        self.end_layer = opts.end_layer;
        self.active_first_layer = opts.first_layer;
        self.tp_world = opts.tp_world;
        self.tp_rank = opts.tp_rank;
        self.plans = .empty;
        self.tp_group = null;
        self.glm_glue_mod = null;
        self.glm_rank_sum = null;
        self.tp_partial_f32 = null;
        self.tp_gathered_f32 = null;
        self.tp_ffn_bf16 = null;
        self.profile_enabled = (std.c.getenv("TF_STAGE1_PROFILE") != null);
        self.prof_calls = 0;
        self.prof_wqkv_ns = 0;
        self.prof_attn_ns = 0;
        self.prof_wo_ns = 0;
        self.prof_nccl1_ns = 0;
        self.prof_res1_ns = 0;
        self.prof_router_ns = 0;
        self.prof_moe_ns = 0;
        self.prof_shared_ns = 0;
        self.prof_nccl2_ns = 0;
        self.prof_res2_ns = 0;
        self.prof_sum_ns = 0;

        self.driver = try Driver.open();
        errdefer self.driver.close();
        self.ctx = try Context.init(&self.driver, opts.device_ordinal);
        errdefer self.ctx.deinit();
        self.stream = try Stream.init(&self.driver, true);
        errdefer self.stream.deinit();
        self.shared_stream = try Stream.init(&self.driver, true);
        errdefer self.shared_stream.deinit();
        self.ev_ffn_ready = try Event.init(&self.driver, false);
        errdefer self.ev_ffn_ready.deinit();
        self.ev_shared_done = try Event.init(&self.driver, false);
        errdefer self.ev_shared_done.deinit();
        const max_coll_ev: usize = @as(usize, opts.end_layer - opts.first_layer) * 2;
        self.nccl_ev_start = try gpa.alloc(Event, max_coll_ev);
        errdefer gpa.free(self.nccl_ev_start);
        self.nccl_ev_end = try gpa.alloc(Event, max_coll_ev);
        errdefer gpa.free(self.nccl_ev_end);
        var ev_made: usize = 0;
        errdefer for (0..ev_made) |k| {
            self.nccl_ev_start[k].deinit();
            self.nccl_ev_end[k].deinit();
        };
        for (0..max_coll_ev) |k| {
            self.nccl_ev_start[k] = try Event.init(&self.driver, true);
            errdefer self.nccl_ev_start[k].deinit();
            self.nccl_ev_end[k] = try Event.init(&self.driver, true);
            ev_made += 1;
        }
        self.nccl_sample_count = 0;
        self.nccl_sample_ms_sum = 0.0;
        self.decode_1s_seen = 0;

        if (opts.tp_world > 1) {
            self.tp_group = if (opts.nccl_id) |id|
                try TpGroup.openWithId(&self.driver, opts.nccl_lib orelse return error.InvalidTpConfig, opts.tp_rank, opts.tp_world, id)
            else
                try TpGroup.open(&self.driver, opts.tp_rank, opts.tp_world);
        }
        errdefer if (self.tp_group) |*g| g.close();

        // Check whether every rank has local access to model_dir (config.json + first_layer MoE shard).
        const has_local = hasLocalModel(gpa, io, opts.model_dir, opts.first_layer);
        var distribute_from_root = false;
        if (self.tp_group) |*g| {
            var flags_buf: [16]u32 = @splat(0);
            if (opts.tp_world > flags_buf.len) return error.InvalidTpConfig;
            const flags = flags_buf[0..opts.tp_world];
            try g.gather(u32, &self.driver, self.stream, @intFromBool(has_local), flags);
            if (flags[0] == 0) return error.MissingLocalModelOnRoot;
            for (flags) |fl| {
                if (fl == 0) {
                    distribute_from_root = true;
                    break;
                }
            }
        } else if (!has_local) {
            return error.FileNotFound;
        }

        const cfg_bytes = try loadOrBroadcastConfig(gpa, io, &self.driver, self.stream, if (self.tp_group) |*g| g else null, opts.model_dir, distribute_from_root);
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

        self.cfg = cfg;
        self.q_heads_local = q_heads_local;
        self.kv_heads_local = kv_heads_local;
        self.qkv_out_local = qkv_out_local;
        self.shared_inter_local = shared_inter_local;
        self.first_expert = @intCast(ex_slice.first);
        self.experts_local = @intCast(ex_slice.count);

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
            var gmod = try cuda.Module.load(&self.driver, cuda.kernels.glm_glue);
            errdefer gmod.unload();
            self.glm_rank_sum = try gmod.function("tf_glm_rank_sum");
            self.glm_glue_mod = gmod;
            const part_bytes = 2 * @as(usize, max_rows) * cfg.hidden_size * 4;
            self.tp_partial_f32 = try DeviceBuffer.alloc(&self.driver, part_bytes);
            errdefer if (self.tp_partial_f32) |*b| b.free();
            self.tp_gathered_f32 = try DeviceBuffer.alloc(&self.driver, part_bytes * opts.tp_world);
            errdefer if (self.tp_gathered_f32) |*b| b.free();
            self.tp_ffn_bf16 = try DeviceBuffer.alloc(&self.driver, 2 * @as(usize, max_rows) * cfg.hidden_size * 2);
            errdefer if (self.tp_ffn_bf16) |*b| b.free();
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

        self.use_w8_dense = (cfg.hidden_size >= 4096) and ((cfg.hidden_size % 256) == 0) and (std.c.getenv("TF_ERGO_STAGE1_BF16") == null);
        self.w_dequant_bf16 = null;
        if (self.use_w8_dense) {
            const max_n: usize = @max(@as(usize, qkv_out_local), @max(@as(usize, cfg.hidden_size), @as(usize, shared_inter_local)));
            const max_k: usize = @max(@as(usize, cfg.hidden_size), @max(@as(usize, q_heads_local * cfg.head_dim), @as(usize, shared_inter_local)));
            self.w_dequant_bf16 = try DeviceBuffer.alloc(&self.driver, max_n * max_k * 2);
            if (opts.tp_rank == 0) {
                std.log.info("ergo-stage1 on-load W8 dense backbone active (wqkv/wo/shared)", .{});
            }
        }
        errdefer if (self.w_dequant_bf16) |*b| b.free();

        self.layers = if (distribute_from_root)
            try loadLayerRangeDistributed(self, io, opts.model_dir)
        else
            try loadLayerRange(self, io, opts.model_dir);
        errdefer {
            for (self.layers) |*l| l.deinit();
            gpa.free(self.layers);
        }

        if (self.tp_group) |*g| {
            try roce_multi.open(gpa, io, &self.driver, g);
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
        if (self.w_dequant_bf16) |*b| b.free();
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
        if (self.tp_ffn_bf16) |*b| b.free();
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
        for (self.nccl_ev_start) |*ev| ev.deinit();
        for (self.nccl_ev_end) |*ev| ev.deinit();
        self.gpa.free(self.nccl_ev_start);
        self.gpa.free(self.nccl_ev_end);
        self.ev_shared_done.deinit();
        self.ev_ffn_ready.deinit();
        self.shared_stream.deinit();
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

    pub fn setActiveFirstLayer(self: *Engine, fl: u32) !void {
        if (fl < self.first_layer or fl >= self.end_layer) return error.InvalidLayerRange;
        self.active_first_layer = fl;
    }

    fn quantizeDenseWeight(self: *const Engine, bf16_buf: *DeviceBuffer, n: u32, k: u32) !DenseWeight {
        if (!self.use_w8_dense or (k % 256) != 0) {
            return DenseWeight.fromBf16(bf16_buf.*);
        }
        var w_i8 = try DeviceBuffer.alloc(&self.driver, @as(usize, n) * k);
        errdefer w_i8.free();
        var row_sc = try DeviceBuffer.alloc(&self.driver, @as(usize, n) * 4);
        errdefer row_sc.free();
        try self.ergo_k.quantBf16ToW8(self.stream, bf16_buf.ptr, w_i8.ptr, row_sc.ptr, n, k);
        try self.stream.synchronize();
        bf16_buf.free();
        return .{ .data = w_i8, .row_sc = row_sc };
    }

    fn runDenseOn(self: *Engine, s: Stream, x: u64, w: DenseWeight, d: u64, m: u32, n: u32, k: u32, out_f32: bool, relu2: bool) !void {
        if (w.row_sc) |sc| {
            if (m >= 1 and m <= 4 and (k % 256) == 0) {
                try self.ergo_k.w8Gemv(s, x, w.data.ptr, sc.ptr, d, m, n, k, out_f32, relu2);
                return;
            }
            const dq = self.w_dequant_bf16 orelse return error.InvalidErgoConfig;
            try self.ergo_k.dequantW8ToBf16(s, w.data.ptr, sc.ptr, dq.ptr, n, k);
            const plan = try self.getLinear(m, n, k, out_f32);
            try plan.run(x, dq.ptr, d, self.lt_workspace.ptr, self.lt_workspace.len, s.handle);
            if (relu2) {
                try self.ergo_k.relu2Bf16(s, d, d, @as(u64, m) * n);
            }
            return;
        }
        if (m >= 1 and m <= 4 and (k % 256) == 0 and std.c.getenv("TF_ERGO_DISABLE_GEMV") == null) {
            try self.ergo_k.bf16Gemv(s, x, w.data.ptr, d, m, n, k, out_f32, relu2);
            return;
        }
        const plan = try self.getLinear(m, n, k, out_f32);
        try plan.run(x, w.data.ptr, d, self.lt_workspace.ptr, self.lt_workspace.len, s.handle);
        if (relu2) {
            try self.ergo_k.relu2Bf16(s, d, d, @as(u64, m) * n);
        }
    }

    fn runDense(self: *Engine, x: u64, w: DenseWeight, d: u64, m: u32, n: u32, k: u32, out_f32: bool, relu2: bool) !void {
        return self.runDenseOn(self.stream, x, w, d, m, n, k, out_f32, relu2);
    }

    fn runLinear(self: *Engine, x: u64, w: u64, d: u64, m: u32, n: u32, k: u32, out_f32: bool) !void {
        if (m >= 1 and m <= 4 and (k % 256) == 0 and std.c.getenv("TF_ERGO_DISABLE_GEMV") == null) {
            try self.ergo_k.bf16Gemv(self.stream, x, w, d, m, n, k, out_f32, false);
            return;
        }
        const plan = try self.getLinear(m, n, k, out_f32);
        try plan.run(x, w, d, self.lt_workspace.ptr, self.lt_workspace.len, self.stream.handle);
    }

    fn runLinearRelu2(self: *Engine, x: u64, w: u64, d: u64, m: u32, n: u32, k: u32) !void {
        if (m >= 1 and m <= 4 and (k % 256) == 0 and std.c.getenv("TF_ERGO_DISABLE_GEMV") == null) {
            try self.ergo_k.bf16Gemv(self.stream, x, w, d, m, n, k, false, true);
            return;
        }
        try self.runLinear(x, w, d, m, n, k, false);
        try self.ergo_k.relu2Bf16(self.stream, d, d, @as(u64, m) * n);
    }

    fn monoNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }

    fn profSync(self: *Engine, t_prev: *u64, acc: *u64) !void {
        if (!self.profile_enabled) return;
        try self.stream.synchronize();
        const now = monoNs();
        acc.* += now - t_prev.*;
        t_prev.* = now;
    }

    pub fn resetNcclStats(self: *Engine) void {
        self.nccl_sample_count = 0;
        self.nccl_sample_ms_sum = 0.0;
        self.decode_1s_seen = 0;
    }

    pub fn avgNcclMsPerTok(self: *const Engine) f64 {
        return if (self.nccl_sample_count > 0)
            self.nccl_sample_ms_sum / @as(f64, @floatFromInt(self.nccl_sample_count))
        else
            0.0;
    }

    fn tpReduceF32ToBf16(self: *Engine, partial_f32: u64, out_bf16: u64, rows: u32, nccl_acc: *u64, ev_idx: ?usize) !void {
        const g = &(self.tp_group orelse return error.InvalidTpConfig);
        const gathered = self.tp_gathered_f32 orelse return error.InvalidTpConfig;
        const fn_sum = self.glm_rank_sum orelse return error.InvalidTpConfig;
        const elems: usize = @as(usize, rows) * self.cfg.hidden_size;
        const bytes: usize = elems * 4;
        var t0: u64 = if (self.profile_enabled) blk: {
            try self.stream.synchronize();
            break :blk monoNs();
        } else 0;
        if (ev_idx) |idx| try self.nccl_ev_start[idx].record(self.stream);
        try g.allGather(self.stream, partial_f32, gathered.ptr, bytes);
        if (ev_idx) |idx| try self.nccl_ev_end[idx].record(self.stream);
        try self.profSync(&t0, nccl_acc);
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
        try self.profSync(&t0, &self.prof_sum_ns);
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
        try self.pos_dev.uploadAsync(0, std.mem.sliceAsBytes(pos_host[0..total_rows]), self.stream.handle);

        const active_off: usize = self.active_first_layer - self.first_layer;
        const active_layers = self.layers[active_off..];
        const sample_nccl: bool = is_tp and is_window and total_rows == 1 and self.tp_rank == 0 and !self.profile_enabled and blk: {
            self.decode_1s_seen += 1;
            break :blk (self.decode_1s_seen >= 16) and ((self.decode_1s_seen & 15) == 0);
        };
        const use_conc_shared: bool = (total_rows <= 4) and ((H % 256) == 0) and !self.profile_enabled and (std.c.getenv("TF_ERGO_SERIAL_SHARED") == null);

        // Entry pre-attention RMSNorm for active_first_layer (subsequent layers fuse into previous layer's residualNorm).
        try self.norms_k.rms(
            self.stream,
            self.res_f32.ptr,
            .f32,
            active_layers[0].attn_norm_w.ptr,
            self.x_bf16.ptr,
            .bf16,
            total_rows,
            H,
            eps,
        );

        var pt: u64 = if (self.profile_enabled) blk: {
            try self.stream.synchronize();
            break :blk monoNs();
        } else 0;
        const prof_this = self.profile_enabled and is_window;

        for (active_layers, 0..) |*l, rel_i| {
            const li = active_off + rel_i;
            // 1. QKV projection
            try self.runDense(self.x_bf16.ptr, l.wqkv, self.qkv_bf16.ptr, total_rows, self.qkv_out_local, H, false, false);
            if (prof_this) try self.profSync(&pt, &self.prof_wqkv_ns);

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
            if (prof_this) try self.profSync(&pt, &self.prof_attn_ns);

            // 4. Attention output projection wo (+ TP rank-order reduce if tp > 1)
            const attn_in_dim = self.q_heads_local * hd;
            if (is_tp) {
                const part_ptr = self.tp_partial_f32.?.ptr;
                try self.runDense(self.attn_ctx.ptr, l.wo, part_ptr, total_rows, H, attn_in_dim, true, false);
                if (prof_this) try self.profSync(&pt, &self.prof_wo_ns);
                try self.tpReduceF32ToBf16(part_ptr, self.attn_out_bf16.ptr, total_rows, &self.prof_nccl1_ns, if (sample_nccl) rel_i * 2 else null);
                if (prof_this) pt = monoNs();
            } else {
                try self.runDense(self.attn_ctx.ptr, l.wo, self.attn_out_bf16.ptr, total_rows, H, attn_in_dim, false, false);
                if (prof_this) try self.profSync(&pt, &self.prof_wo_ns);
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
            if (prof_this) try self.profSync(&pt, &self.prof_res1_ns);

            // 6 & 7. Router + TFQ6 routed experts + Shared expert (single fused collective #2 for TP > 1)
            const has_next = (li + 1 < self.layers.len);
            var moe_l = l.moe.layer;
            // Use solo M=1 / mid-M TFQ6 decode kernels for small batches (M <= 4); keep A8 Tensor Core TILE_BM=16 for prefill.
            if (total_rows <= 4) moe_l.prefers_a8 = false;
            if (is_tp) {
                const moe_part_ptr = self.tp_partial_f32.?.ptr;
                const sh_part_ptr = moe_part_ptr + @as(u64, total_rows) * H * 4;
                const ffn_red_ptr = self.tp_ffn_bf16.?.ptr;
                if (use_conc_shared) {
                    try self.ev_ffn_ready.record(self.stream);
                    try self.shared_stream.wait(self.ev_ffn_ready);
                    try self.runDenseOn(self.shared_stream, self.ffn_in_bf16.ptr, l.shared_up, self.sh_up_bf16.ptr, total_rows, self.shared_inter_local, H, false, true);
                    try self.runDenseOn(self.shared_stream, self.sh_up_bf16.ptr, l.shared_down, sh_part_ptr, total_rows, H, self.shared_inter_local, true, false);
                    try self.ev_shared_done.record(self.shared_stream);
                }
                try self.runLinear(self.ffn_in_bf16.ptr, l.gate_kernel.ptr, self.router_logits_f32.ptr, total_rows, E, H, true);
                if (prof_this) try self.profSync(&pt, &self.prof_router_ns);
                try self.ergo_k.moeLayerTfq6(
                    &self.tfq6_k,
                    self.stream,
                    moe_l,
                    self.ffn_in_bf16.ptr,
                    H,
                    self.router_logits_f32.ptr,
                    l.router_bias.ptr,
                    l.expert_norm_w.ptr,
                    self.picks_global.ptr,
                    self.picks_local.ptr,
                    self.top_weights.ptr,
                    moe_part_ptr,
                    H,
                    total_rows,
                    self.cfg,
                    false,
                    true,
                    false,
                );
                if (prof_this) try self.profSync(&pt, &self.prof_moe_ns);
                if (use_conc_shared) {
                    try self.stream.wait(self.ev_shared_done);
                } else {
                    try self.runDense(self.ffn_in_bf16.ptr, l.shared_up, self.sh_up_bf16.ptr, total_rows, self.shared_inter_local, H, false, true);
                    try self.runDense(self.sh_up_bf16.ptr, l.shared_down, sh_part_ptr, total_rows, H, self.shared_inter_local, true, false);
                    if (prof_this) try self.profSync(&pt, &self.prof_shared_ns);
                }
                // Collective #2: reduce [moe_partial, sh_dn_partial] in one All-Gather + deterministic rank-order sum.
                try self.tpReduceF32ToBf16(moe_part_ptr, ffn_red_ptr, 2 * total_rows, &self.prof_nccl2_ns, if (sample_nccl) rel_i * 2 + 1 else null);
                if (prof_this) pt = monoNs();

                try self.ergo_k.residualNorm(self.stream, .{
                    .branch_bf16 = ffn_red_ptr,
                    .residual_in = self.res_f32.ptr,
                    .post_w = l.post_ffn_norm_w.ptr,
                    .residual_scale = l.post_ffn_scale.ptr,
                    .next_w = if (has_next) self.layers[li + 1].attn_norm_w.ptr else 0,
                    .shared_bf16 = ffn_red_ptr + @as(u64, total_rows) * H * 2,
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
                if (prof_this) try self.profSync(&pt, &self.prof_res2_ns);
            } else {
                try self.runLinear(self.ffn_in_bf16.ptr, l.gate_kernel.ptr, self.router_logits_f32.ptr, total_rows, E, H, true);
                if (prof_this) try self.profSync(&pt, &self.prof_router_ns);
                try self.ergo_k.moeLayerTfq6(
                    &self.tfq6_k,
                    self.stream,
                    moe_l,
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
                if (prof_this) try self.profSync(&pt, &self.prof_moe_ns);
                try self.runDense(self.ffn_in_bf16.ptr, l.shared_up, self.sh_up_bf16.ptr, total_rows, self.shared_inter_local, H, false, true);
                try self.runDense(self.sh_up_bf16.ptr, l.shared_down, self.sh_dn_bf16.ptr, total_rows, H, self.shared_inter_local, false, false);
                if (prof_this) try self.profSync(&pt, &self.prof_shared_ns);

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
                if (prof_this) try self.profSync(&pt, &self.prof_res2_ns);
            }
        }
        if (prof_this) {
            self.prof_calls += 1;
            if (self.tp_rank == 0 and (self.prof_calls == 8 or self.prof_calls == 16)) {
                const denom: f64 = @as(f64, @floatFromInt(self.prof_calls * active_layers.len)) * 1e6;
                std.log.info(
                    "stage1_profile (ms/layer, n={d}): wqkv={d:.3} attn={d:.3} wo={d:.3} nccl1={d:.3} res1={d:.3} router={d:.3} moe={d:.3} shared={d:.3} nccl2={d:.3} sum={d:.3} res2={d:.3}",
                    .{
                        self.prof_calls,
                        @as(f64, @floatFromInt(self.prof_wqkv_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_attn_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_wo_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_nccl1_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_res1_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_router_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_moe_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_shared_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_nccl2_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_sum_ns)) / denom,
                        @as(f64, @floatFromInt(self.prof_res2_ns)) / denom,
                    },
                );
            }
        }

        if (sample_nccl) {
            try self.stream.synchronize();
            var sum_ms: f64 = 0.0;
            for (0..active_layers.len * 2) |k| {
                const ems = Event.elapsedMs(self.nccl_ev_start[k], self.nccl_ev_end[k]) catch 0.0;
                if (ems > 0.0) sum_ms += @floatCast(ems);
            }
            self.nccl_sample_ms_sum += sum_ms;
            self.nccl_sample_count += 1;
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

fn uploadWqkvForRank(self: *const Engine, t: core.safetensors.Tensor, rank: u32) ![]u8 {
    if (t.dtype != .bf16) return error.UnsupportedTensorDtype;
    const H: usize = self.cfg.hidden_size;
    const hd: usize = self.cfg.head_dim;
    const q_total: usize = self.cfg.num_attention_heads * hd;
    const kv_total: usize = self.cfg.num_key_value_heads * hd;
    const qkv_total: usize = q_total + 2 * kv_total;
    if (t.rank != 2 or t.shape[0] != qkv_total or t.shape[1] != H) return error.InvalidTensorShape;
    const row_bytes: usize = H * 2;
    if (self.tp_world == 1) return self.gpa.dupe(u8, t.bytes);

    const q_loc: usize = self.q_heads_local * hd;
    const kv_loc: usize = self.kv_heads_local * hd;
    const r: usize = rank;
    const buf = try self.gpa.alloc(u8, self.qkv_out_local * row_bytes);
    errdefer self.gpa.free(buf);

    var dst_off: usize = 0;
    const q_src_off = (r * q_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. q_loc * row_bytes], t.bytes[q_src_off..][0 .. q_loc * row_bytes]);
    dst_off += q_loc * row_bytes;
    const k_src_off = (q_total + r * kv_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. kv_loc * row_bytes], t.bytes[k_src_off..][0 .. kv_loc * row_bytes]);
    dst_off += kv_loc * row_bytes;
    const v_src_off = (q_total + kv_total + r * kv_loc) * row_bytes;
    @memcpy(buf[dst_off..][0 .. kv_loc * row_bytes], t.bytes[v_src_off..][0 .. kv_loc * row_bytes]);
    return buf;
}

fn uploadWqkv(self: *const Engine, t: core.safetensors.Tensor) !DeviceBuffer {
    const buf = try uploadWqkvForRank(self, t, self.tp_rank);
    defer self.gpa.free(buf);
    return DeviceBuffer.fromHost(&self.driver, buf);
}

fn extractRowTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool, rank: u32) ![]u8 {
    if (t.dtype != .bf16 or t.rank != 2) return error.UnsupportedTensorDtype;
    const cols_loc = cols_in / self.tp_world;
    const col_start = @as(usize, rank) * cols_loc;

    if (!transposed_on_disk) {
        if (t.shape[0] != rows_out or t.shape[1] != cols_in) return error.InvalidTensorShape;
        if (self.tp_world == 1) return self.gpa.dupe(u8, t.bytes);
        const dst = try self.gpa.alloc(u8, rows_out * cols_loc * 2);
        errdefer self.gpa.free(dst);
        for (0..rows_out) |r| {
            @memcpy(
                dst[r * cols_loc * 2 ..][0 .. cols_loc * 2],
                t.bytes[(r * cols_in + col_start) * 2 ..][0 .. cols_loc * 2],
            );
        }
        return dst;
    } else {
        if (t.shape[0] == cols_in and t.shape[1] == rows_out) {
            const dst = try self.gpa.alloc(u8, rows_out * cols_loc * 2);
            errdefer self.gpa.free(dst);
            for (0..cols_loc) |c| {
                const src_row = (col_start + c) * rows_out;
                for (0..rows_out) |r| {
                    const src_off = (src_row + r) * 2;
                    const dst_off = (r * cols_loc + c) * 2;
                    dst[dst_off..][0..2].* = t.bytes[src_off..][0..2].*;
                }
            }
            return dst;
        } else if (t.shape[0] == rows_out and t.shape[1] == cols_in) {
            return extractRowTpBf16(self, t, rows_out, cols_in, false, rank);
        }
        return error.InvalidTensorShape;
    }
}

fn uploadRowTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool) !DeviceBuffer {
    const buf = try extractRowTpBf16(self, t, rows_out, cols_in, transposed_on_disk, self.tp_rank);
    defer self.gpa.free(buf);
    return DeviceBuffer.fromHost(&self.driver, buf);
}

fn extractColTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool, replicated: bool, rank: u32) ![]u8 {
    if (t.dtype != .bf16 or t.rank != 2) return error.UnsupportedTensorDtype;
    const rows_loc = if (replicated) rows_out else rows_out / self.tp_world;
    const row_start = if (replicated) 0 else @as(usize, rank) * rows_loc;

    if (transposed_on_disk and t.shape[0] == cols_in and t.shape[1] == rows_out) {
        const dst = try self.gpa.alloc(u8, rows_loc * cols_in * 2);
        errdefer self.gpa.free(dst);
        for (0..cols_in) |c| {
            const base = c * rows_out + row_start;
            for (0..rows_loc) |r| {
                const src_off = (base + r) * 2;
                const dst_off = (r * cols_in + c) * 2;
                dst[dst_off..][0..2].* = t.bytes[src_off..][0..2].*;
            }
        }
        return dst;
    } else if (t.shape[0] == rows_out and t.shape[1] == cols_in) {
        const slice_bytes = t.bytes[row_start * cols_in * 2 ..][0 .. rows_loc * cols_in * 2];
        return self.gpa.dupe(u8, slice_bytes);
    }
    return error.InvalidTensorShape;
}

fn uploadColTpBf16(self: *const Engine, t: core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool, replicated: bool) !DeviceBuffer {
    const buf = try extractColTpBf16(self, t, rows_out, cols_in, transposed_on_disk, replicated, self.tp_rank);
    defer self.gpa.free(buf);
    return DeviceBuffer.fromHost(&self.driver, buf);
}

fn hasLocalModel(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, first_layer: u32) bool {
    const cfg_path = std.fs.path.join(gpa, &.{ model_dir, "config.json" }) catch return false;
    defer gpa.free(cfg_path);
    std.Io.Dir.cwd().access(io, cfg_path, .{}) catch return false;
    return cuda.tfq6.hasMoeLayer(gpa, io, model_dir, first_layer);
}

fn loadOrBroadcastConfig(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    stream: Stream,
    tp_group: ?*const TpGroup,
    model_dir: []const u8,
    distribute_from_root: bool,
) ![]u8 {
    if (!distribute_from_root) {
        const cfg_path = try std.fs.path.join(gpa, &.{ model_dir, "config.json" });
        defer gpa.free(cfg_path);
        return std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
    }
    const g = tp_group orelse return error.InvalidTpConfig;
    var root_bytes: ?[]u8 = null;
    errdefer if (root_bytes) |b| gpa.free(b);
    var cfg_len: u64 = 0;
    if (g.rank == 0) {
        const cfg_path = try std.fs.path.join(gpa, &.{ model_dir, "config.json" });
        defer gpa.free(cfg_path);
        root_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 << 20));
        cfg_len = root_bytes.?.len;
    }
    var len_dev = try DeviceBuffer.alloc(d, 8);
    defer len_dev.free();
    if (g.rank == 0) try len_dev.upload(0, std.mem.asBytes(&cfg_len));
    try g.broadcastBytes(stream, len_dev.ptr, 8, 0);
    try stream.synchronize();
    if (g.rank != 0) try len_dev.download(0, std.mem.asBytes(&cfg_len));
    if (cfg_len == 0 or cfg_len > (4 << 20)) return error.InvalidErgoConfig;

    var buf_dev = try DeviceBuffer.alloc(d, @intCast(cfg_len));
    defer buf_dev.free();
    if (g.rank == 0) try buf_dev.upload(0, root_bytes.?);
    try g.broadcastBytes(stream, buf_dev.ptr, @intCast(cfg_len), 0);
    try stream.synchronize();
    if (g.rank == 0) return root_bytes.?;

    const out = try gpa.alloc(u8, @intCast(cfg_len));
    errdefer gpa.free(out);
    try buf_dev.download(0, out);
    return out;
}

fn bcastF32Tensor(self: *const Engine, t_opt: ?core.safetensors.Tensor, expected_elems: usize) !DeviceBuffer {
    const g = &(self.tp_group.?);
    const bytes = expected_elems * 4;
    var dev = try DeviceBuffer.alloc(&self.driver, bytes);
    errdefer dev.free();
    if (self.tp_rank == 0) {
        const t = t_opt.?;
        if (t.numel() != expected_elems) return error.InvalidTensorShape;
        switch (t.dtype) {
            .f32 => try dev.upload(0, t.bytes),
            .bf16 => {
                const src = std.mem.bytesAsSlice(u16, t.bytes);
                const tmp = try self.gpa.alloc(f32, expected_elems);
                defer self.gpa.free(tmp);
                for (src, tmp) |b, *o| o.* = bf16ToF32(b);
                try dev.upload(0, std.mem.sliceAsBytes(tmp));
            },
            else => return error.UnsupportedTensorDtype,
        }
    }
    try g.broadcastBytes(self.stream, dev.ptr, bytes, 0);
    try self.stream.synchronize();
    return dev;
}

fn bcastColBf16(self: *const Engine, t_opt: ?core.safetensors.Tensor, rows_out: usize, cols_in: usize, transposed_on_disk: bool) !DeviceBuffer {
    const g = &(self.tp_group.?);
    const bytes = rows_out * cols_in * 2;
    var dev = try DeviceBuffer.alloc(&self.driver, bytes);
    errdefer dev.free();
    if (self.tp_rank == 0) {
        const host = try extractColTpBf16(self, t_opt.?, rows_out, cols_in, transposed_on_disk, true, 0);
        defer self.gpa.free(host);
        try dev.upload(0, host);
    }
    try g.broadcastBytes(self.stream, dev.ptr, bytes, 0);
    try self.stream.synchronize();
    return dev;
}

const StagingBuf = struct {
    buf: ?DeviceBuffer = null,

    fn ensure(self: *StagingBuf, d: *const Driver, bytes: usize) !DeviceBuffer {
        if (self.buf) |b| {
            if (b.len >= bytes) return b;
            var old = b;
            old.free();
            self.buf = null;
        }
        const fresh = try DeviceBuffer.alloc(d, bytes);
        self.buf = fresh;
        return fresh;
    }

    fn deinit(self: *StagingBuf) void {
        if (self.buf) |*b| b.free();
        self.buf = null;
    }
};

fn scatterHostBytes(self: *const Engine, staging: *StagingBuf, local_bytes: usize, peer_fn: anytype) !DeviceBuffer {
    const g = &(self.tp_group.?);
    var own = try DeviceBuffer.alloc(&self.driver, local_bytes);
    errdefer own.free();
    const stage_dev = try staging.ensure(&self.driver, local_bytes);
    if (self.tp_rank == 0) {
        const mine = try peer_fn.sliceForRank(0);
        defer self.gpa.free(mine);
        try own.upload(0, mine);
    }
    for (1..self.tp_world) |peer| {
        if (self.tp_rank == 0) {
            const p_host = try peer_fn.sliceForRank(@intCast(peer));
            defer self.gpa.free(p_host);
            try stage_dev.upload(0, p_host);
        }
        const dst_ptr = if (self.tp_rank == peer) own.ptr else stage_dev.ptr;
        try g.broadcastBytes(self.stream, dst_ptr, local_bytes, 0);
        try self.stream.synchronize();
    }
    return own;
}

const MoeTransferHdr = extern struct {
    words_bytes: u64,
    scales_bytes: u64,
    su_sv_bytes: u64,
    metas_bytes: u64,
    has_gate: u32,
    prefers_a8: u32,
};

fn bcastOptionalSlice(
    self: *const Engine,
    staging: *StagingBuf,
    peer: usize,
    bytes: usize,
    root_slice: ?[]const u8,
) !?DeviceBuffer {
    if (bytes == 0) return null;
    const g = &(self.tp_group.?);
    if (self.tp_rank == peer) {
        var own = try DeviceBuffer.alloc(&self.driver, bytes);
        errdefer own.free();
        if (self.tp_rank == 0) {
            try own.upload(0, root_slice.?);
        }
        try g.broadcastBytes(self.stream, own.ptr, bytes, 0);
        try self.stream.synchronize();
        return own;
    }
    const stage_dev = try staging.ensure(&self.driver, bytes);
    if (self.tp_rank == 0) {
        try stage_dev.upload(0, root_slice.?);
    }
    try g.broadcastBytes(self.stream, stage_dev.ptr, bytes, 0);
    try self.stream.synchronize();
    return null;
}

fn distributeMoeLayer(self: *const Engine, io: std.Io, staging: *StagingBuf, model_dir: []const u8, li: u32) !OwnedMoeLayer {
    const g = &(self.tp_group.?);
    var hdr_dev = try DeviceBuffer.alloc(&self.driver, @sizeOf(MoeTransferHdr));
    defer hdr_dev.free();

    var root_file: ?std.Io.File = null;
    defer if (root_file) |*f| {
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.fadvise(f.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
        }
        f.close(io);
    };
    var root_map: ?std.Io.File.MemoryMap = null;
    defer if (root_map) |*m| m.destroy(io);
    var parsed_opt: ?cuda.tfq3_format.tfq6.Tfp6Shard = null;

    var my_w: ?DeviceBuffer = null;
    errdefer if (my_w) |*b| b.free();
    var my_sc: ?DeviceBuffer = null;
    errdefer if (my_sc) |*b| b.free();
    var my_susv: ?DeviceBuffer = null;
    errdefer if (my_susv) |*b| b.free();
    var my_metas: ?DeviceBuffer = null;
    errdefer if (my_metas) |*b| b.free();
    var my_has_gate: bool = false;
    var my_prefers_a8: bool = false;

    if (self.tp_rank == 0) {
        const path = (try cuda.tfq6.findMoeShard(self.gpa, io, model_dir, li)) orelse return error.MissingTfq6MoeShard;
        defer self.gpa.free(path);
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer f.close(io);
        const len: usize = std.math.cast(usize, (try f.stat(io)).size) orelse return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.madvise(map.memory.ptr, map.memory.len, std.os.linux.MADV.SEQUENTIAL);
        }
        const parsed = try cuda.tfq3_format.tfq6.validateTfp6Shard(map.memory);
        root_file = f;
        root_map = map;
        parsed_opt = parsed;

        var own_comp = try cuda.tfq6.moe_rt.compactMoeSlice(
            self.gpa,
            parsed,
            self.cfg.num_experts,
            self.cfg.hidden_size,
            self.cfg.moe_intermediate_size,
            self.first_expert,
            self.experts_local,
        );
        defer own_comp.deinit(self.gpa);
        my_w = try DeviceBuffer.fromHost(&self.driver, own_comp.words);
        my_sc = try DeviceBuffer.fromHost(&self.driver, own_comp.scales);
        my_susv = if (own_comp.su_sv.len > 0) try DeviceBuffer.fromHost(&self.driver, own_comp.su_sv) else null;
        my_metas = try DeviceBuffer.fromHost(&self.driver, std.mem.sliceAsBytes(own_comp.metas));
        my_has_gate = own_comp.has_gate;
        my_prefers_a8 = own_comp.prefers_a8;
    }

    for (1..self.tp_world) |peer| {
        var peer_comp: ?cuda.tfq6.moe_rt.CompactedMoeSlice = null;
        defer if (peer_comp) |*c| c.deinit(self.gpa);

        var hdr: MoeTransferHdr = undefined;
        if (self.tp_rank == 0) {
            const ex = try cuda.tfq6.expertSlice(self.cfg.num_experts, self.tp_world, peer);
            const comp = try cuda.tfq6.moe_rt.compactMoeSlice(
                self.gpa,
                parsed_opt.?,
                self.cfg.num_experts,
                self.cfg.hidden_size,
                self.cfg.moe_intermediate_size,
                @intCast(ex.first),
                @intCast(ex.count),
            );
            peer_comp = comp;
            hdr = .{
                .words_bytes = comp.words.len,
                .scales_bytes = comp.scales.len,
                .su_sv_bytes = comp.su_sv.len,
                .metas_bytes = std.mem.sliceAsBytes(comp.metas).len,
                .has_gate = @intFromBool(comp.has_gate),
                .prefers_a8 = @intFromBool(comp.prefers_a8),
            };
            try hdr_dev.upload(0, std.mem.asBytes(&hdr));
        }
        try g.broadcastBytes(self.stream, hdr_dev.ptr, @sizeOf(MoeTransferHdr), 0);
        try self.stream.synchronize();
        if (self.tp_rank != 0) {
            try hdr_dev.download(0, std.mem.asBytes(&hdr));
        }

        const w_opt = try bcastOptionalSlice(self, staging, peer, @intCast(hdr.words_bytes), if (peer_comp) |c| c.words else null);
        errdefer if (w_opt) |b| {
            var tmp = b;
            tmp.free();
        };
        const sc_opt = try bcastOptionalSlice(self, staging, peer, @intCast(hdr.scales_bytes), if (peer_comp) |c| c.scales else null);
        errdefer if (sc_opt) |b| {
            var tmp = b;
            tmp.free();
        };
        const susv_opt = try bcastOptionalSlice(self, staging, peer, @intCast(hdr.su_sv_bytes), if (peer_comp) |c| c.su_sv else null);
        errdefer if (susv_opt) |b| {
            var tmp = b;
            tmp.free();
        };
        const metas_opt = try bcastOptionalSlice(self, staging, peer, @intCast(hdr.metas_bytes), if (peer_comp) |c| std.mem.sliceAsBytes(c.metas) else null);
        errdefer if (metas_opt) |b| {
            var tmp = b;
            tmp.free();
        };

        if (self.tp_rank == peer) {
            my_w = w_opt;
            my_sc = sc_opt;
            my_susv = susv_opt;
            my_metas = metas_opt;
            my_has_gate = hdr.has_gate != 0;
            my_prefers_a8 = hdr.prefers_a8 != 0;
        }
    }

    const d_w = my_w orelse return error.InvalidTfq6Shard;
    const d_sc = my_sc orelse return error.InvalidTfq6Shard;
    const d_susv = my_susv;
    const d_metas = my_metas orelse return error.InvalidTfq6Shard;
    const bytes = d_w.len + d_sc.len + (if (d_susv) |b| b.len else 0) + d_metas.len;
    return .{
        .layer = .{
            .words = d_w.ptr,
            .scales = d_sc.ptr,
            .su_sv = if (d_susv) |b| b.ptr else 0,
            .metas = d_metas.ptr,
            .dims = self.cfg.hidden_size,
            .inter = self.cfg.moe_intermediate_size,
            .experts = self.experts_local,
            .first_expert = self.first_expert,
            .total_experts = self.cfg.num_experts,
            .has_gate = my_has_gate,
            .prefers_a8 = my_prefers_a8,
        },
        .words = d_w,
        .scales = d_sc,
        .su_sv = d_susv,
        .metas = d_metas,
        .bytes = bytes,
    };
}

fn loadLayerRangeDistributed(self: *const Engine, io: std.Io, model_dir: []const u8) ![]LayerWeights {
    var store_opt: ?TensorStore = if (self.tp_rank == 0)
        try TensorStore.openForRange(self.gpa, io, model_dir, self.first_layer, self.end_layer)
    else
        null;
    defer if (store_opt) |*s| s.closeCopied();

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
    const attn_in_local: usize = self.q_heads_local * hd;
    const is_root = self.tp_rank == 0;

    var staging: StagingBuf = .{};
    defer staging.deinit();

    for (0..n_layers) |idx| {
        const li: u32 = self.first_layer + @as(u32, @intCast(idx));
        var attn_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "attention_norm.weight") else null, H);
        errdefer attn_norm_w.free();
        var q_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "attention.q_norm.weight") else null, hd);
        errdefer q_norm_w.free();
        var k_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "attention.k_norm.weight") else null, hd);
        errdefer k_norm_w.free();

        const wqkv_t = if (is_root) try store_opt.?.getLayer(li, "attention.wqkv.weight") else undefined;
        var wqkv_raw = try scatterHostBytes(self, &staging, @as(usize, self.qkv_out_local) * H * 2, struct {
            eng: *const Engine,
            t: core.safetensors.Tensor,
            fn sliceForRank(ctx: @This(), rank: u32) ![]u8 {
                return uploadWqkvForRank(ctx.eng, ctx.t, rank);
            }
        }{ .eng = self, .t = wqkv_t });
        errdefer wqkv_raw.free();
        var wqkv = try self.quantizeDenseWeight(&wqkv_raw, self.qkv_out_local, @intCast(H));
        errdefer wqkv.deinit();

        const wo_t = if (is_root) try store_opt.?.getLayer(li, "attention.wo.weight") else undefined;
        var wo_raw = try scatterHostBytes(self, &staging, H * attn_in_local * 2, struct {
            eng: *const Engine,
            t: core.safetensors.Tensor,
            h: usize,
            in_tot: usize,
            fn sliceForRank(ctx: @This(), rank: u32) ![]u8 {
                return extractRowTpBf16(ctx.eng, ctx.t, ctx.h, ctx.in_tot, false, rank);
            }
        }{ .eng = self, .t = wo_t, .h = H, .in_tot = attn_in_total });
        errdefer wo_raw.free();
        var wo = try self.quantizeDenseWeight(&wo_raw, @intCast(H), @intCast(attn_in_local));
        errdefer wo.deinit();

        var post_attn_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "post_attention_norm.weight") else null, H);
        errdefer post_attn_norm_w.free();
        var post_attn_scale = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "post_attention_residual.scale") else null, H);
        errdefer post_attn_scale.free();
        var ffn_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "ffn_norm.weight") else null, H);
        errdefer ffn_norm_w.free();
        var gate_kernel = try bcastColBf16(self, if (is_root) try store_opt.?.getLayerAlt(li, "feed_forward.gate_kernel", "feed_forward.gate_kernel.weight") else null, E, H, true);
        errdefer gate_kernel.free();
        var router_bias = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "feed_forward.router_bias") else null, E);
        errdefer router_bias.free();

        const sh_up_t = if (is_root) try store_opt.?.getLayerAlt(li, "feed_forward.shared_up_proj", "feed_forward.shared_up_proj.weight") else undefined;
        var sh_up_raw = try scatterHostBytes(self, &staging, @as(usize, self.shared_inter_local) * H * 2, struct {
            eng: *const Engine,
            t: core.safetensors.Tensor,
            s: usize,
            h: usize,
            fn sliceForRank(ctx: @This(), rank: u32) ![]u8 {
                return extractColTpBf16(ctx.eng, ctx.t, ctx.s, ctx.h, true, false, rank);
            }
        }{ .eng = self, .t = sh_up_t, .s = S, .h = H });
        errdefer sh_up_raw.free();
        var shared_up = try self.quantizeDenseWeight(&sh_up_raw, self.shared_inter_local, @intCast(H));
        errdefer shared_up.deinit();

        const sh_dn_t = if (is_root) try store_opt.?.getLayerAlt(li, "feed_forward.shared_down_proj", "feed_forward.shared_down_proj.weight") else undefined;
        var sh_dn_raw = try scatterHostBytes(self, &staging, H * @as(usize, self.shared_inter_local) * 2, struct {
            eng: *const Engine,
            t: core.safetensors.Tensor,
            h: usize,
            s: usize,
            fn sliceForRank(ctx: @This(), rank: u32) ![]u8 {
                return extractRowTpBf16(ctx.eng, ctx.t, ctx.h, ctx.s, true, rank);
            }
        }{ .eng = self, .t = sh_dn_t, .h = H, .s = S });
        errdefer sh_dn_raw.free();
        var shared_down = try self.quantizeDenseWeight(&sh_dn_raw, @intCast(H), self.shared_inter_local);
        errdefer shared_down.deinit();

        var shared_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "feed_forward.shared_expert_output_norm.scale") else null, H);
        errdefer shared_norm_w.free();

        const ex_norm_t = if (is_root) try store_opt.?.getLayer(li, "feed_forward.expert_output_norm.scale") else undefined;
        var expert_norm_w = try scatterHostBytes(self, &staging, @as(usize, self.experts_local) * H * 4, struct {
            eng: *const Engine,
            t: core.safetensors.Tensor,
            h: usize,
            fn sliceForRank(ctx: @This(), rank: u32) ![]u8 {
                const ex = try cuda.tfq6.expertSlice(ctx.eng.cfg.num_experts, ctx.eng.tp_world, rank);
                const start_elem = ex.first * ctx.h;
                const count_elems = ex.count * ctx.h;
                if (start_elem + count_elems > ctx.t.numel()) return error.InvalidTensorShape;
                switch (ctx.t.dtype) {
                    .f32 => return ctx.eng.gpa.dupe(u8, ctx.t.bytes[start_elem * 4 ..][0 .. count_elems * 4]),
                    .bf16 => {
                        const dst = try ctx.eng.gpa.alloc(u8, count_elems * 4);
                        for (0..count_elems) |k| {
                            const b = std.mem.readInt(u16, ctx.t.bytes[(start_elem + k) * 2 ..][0..2], .little);
                            const f = bf16ToF32(b);
                            dst[k * 4 ..][0..4].* = std.mem.asBytes(&f).*;
                        }
                        return dst;
                    },
                    else => return error.UnsupportedTensorDtype,
                }
            }
        }{ .eng = self, .t = ex_norm_t, .h = H });
        errdefer expert_norm_w.free();

        var post_ffn_norm_w = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "post_ffn_norm.weight") else null, H);
        errdefer post_ffn_norm_w.free();
        var post_ffn_scale = try bcastF32Tensor(self, if (is_root) try store_opt.?.getLayer(li, "post_ffn_residual.scale") else null, H);
        errdefer post_ffn_scale.free();

        var moe = try distributeMoeLayer(self, io, &staging, model_dir, li);
        errdefer moe.deinit();

        if (is_root and (idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == n_layers)) {
            std.log.info("ergo-stage1 distributed layer {d}/{d} (L{d})", .{ idx + 1, n_layers, li });
        }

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
        var wqkv_raw = try uploadWqkv(self, try store.getLayer(li, "attention.wqkv.weight"));
        errdefer wqkv_raw.free();
        var wqkv = try self.quantizeDenseWeight(&wqkv_raw, self.qkv_out_local, @intCast(H));
        errdefer wqkv.deinit();
        var wo_raw = try uploadRowTpBf16(self, try store.getLayer(li, "attention.wo.weight"), H, attn_in_total, false);
        errdefer wo_raw.free();
        var wo = try self.quantizeDenseWeight(&wo_raw, @intCast(H), self.q_heads_local * @as(u32, @intCast(hd)));
        errdefer wo.deinit();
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
        var sh_up_raw = try uploadColTpBf16(self, try store.getLayerAlt(li, "feed_forward.shared_up_proj", "feed_forward.shared_up_proj.weight"), S, H, true, false);
        errdefer sh_up_raw.free();
        var shared_up = try self.quantizeDenseWeight(&sh_up_raw, self.shared_inter_local, @intCast(H));
        errdefer shared_up.deinit();
        var sh_dn_raw = try uploadRowTpBf16(self, try store.getLayerAlt(li, "feed_forward.shared_down_proj", "feed_forward.shared_down_proj.weight"), H, S, true);
        errdefer sh_dn_raw.free();
        var shared_down = try self.quantizeDenseWeight(&sh_dn_raw, @intCast(H), self.shared_inter_local);
        errdefer shared_down.deinit();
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

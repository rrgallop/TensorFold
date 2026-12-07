//! `ergo-stage0-serve`: OpenAI-compatible HTTP/SSE server backed by Stage 0 Metal
//! + `fabric/stage` Lead connecting to Stage 1 (`--peer host:port`).
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions  (streaming SSE + non-streaming JSON)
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

const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = 2,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = @splat(0),
};

extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn signal(sig: c_int, handler: usize) usize;

const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xffff;
const SO_REUSEADDR: c_int = 0x0004;
const SO_NOSIGPIPE: c_int = 0x1022;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;
const SIGPIPE: c_int = 13;
const SIG_IGN: usize = 1;

fn writeAll(fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn sendJson(fd: c_int, status: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    ) catch return;
    _ = writeAll(fd, hdr);
    _ = writeAll(fd, body);
}

fn readHttpRequest(a: std.mem.Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_length: usize = 0;

    while (true) {
        if (header_end) |he| {
            if (buf.items.len >= he + content_length) break;
        }
        const n = read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try buf.appendSlice(a, tmp[0..@intCast(n)]);
        if (buf.items.len > 32 * 1024 * 1024) return error.RequestTooLarge;
        if (header_end == null) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |pos| {
                header_end = pos + 4;
                const headers = buf.items[0..pos];
                var it = std.mem.splitSequence(u8, headers, "\r\n");
                while (it.next()) |line| {
                    if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
                        const val = std.mem.trim(u8, line["content-length:".len..], " \t");
                        content_length = std.fmt.parseInt(usize, val, 10) catch 0;
                    }
                }
            }
        }
    }
    return buf.toOwnedSlice(a);
}

fn parseIpv4(host: []const u8) u32 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return 0;
    if (std.mem.eql(u8, host, "localhost")) return std.mem.nativeToBig(u32, 0x7f000001);
    var parts: [4]u8 = .{ 127, 0, 0, 1 };
    var it = std.mem.splitScalar(u8, host, '.');
    var idx: usize = 0;
    while (it.next()) |seg| : (idx += 1) {
        if (idx >= 4) break;
        parts[idx] = std.fmt.parseInt(u8, seg, 10) catch 0;
    }
    return @bitCast(parts);
}

fn runPrefill(
    lead: *Driver.Lead,
    eng: *ErgoStage.Engine,
    sid: u32,
    prompt: []const u32,
) !u32 {
    var off: usize = 0;
    var opened = false;
    while (off < prompt.len) {
        const n: usize = @min(prompt.len - off, ErgoStage.max_prompt_chunk);
        const is_last = (off + n == prompt.len);
        eng.want_logits = is_last;
        const entry = stage.driver.Entry{
            .id = sid,
            .op = if (!opened) .open else .@"continue",
            .rows = @intCast(n),
        };
        opened = true;
        try lead.step(&.{entry}, prompt[off..][0..n], .prompt);
        off += n;
    }
    return eng.last_tok;
}

pub fn main(init: std.process.Init) !u8 {
    _ = signal(SIGPIPE, SIG_IGN);
    const pool = objc.Pool.push();
    defer pool.pop();

    const a = std.heap.smp_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir: ?[]const u8 = null;
    var peer_spec: ?[]const u8 = null;
    var host_str: []const u8 = "127.0.0.1";
    var port: u16 = 19480;
    var served_model: []const u8 = "ergo-tfq-3.00";
    var split: usize = 0;
    var max_layers_opt: ?usize = null;
    var max_context: u32 = 32768;
    var do_prefault: bool = true;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--model-dir") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--peer") and i + 1 < args.len) {
            i += 1;
            peer_spec = args[i];
        } else if (std.mem.eql(u8, arg, "--host") and i + 1 < args.len) {
            i += 1;
            host_str = args[i];
        } else if (std.mem.eql(u8, arg, "--port") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--model-name") and i + 1 < args.len) {
            i += 1;
            served_model = args[i];
        } else if (std.mem.eql(u8, arg, "--split") and i + 1 < args.len) {
            i += 1;
            split = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--max-layers") and i + 1 < args.len) {
            i += 1;
            max_layers_opt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--max-context") and i + 1 < args.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--no-prefault")) {
            do_prefault = false;
        } else {
            std.debug.print(
                "usage: ergo-stage0-serve --model-dir <dir> --split <K> --peer <host:port> [--host 127.0.0.1] [--port 19480] [--max-layers M] [--max-context C] [--model-name NAME] [--no-prefault]\n",
                .{},
            );
            return 2;
        }
    }

    const dir = model_dir orelse return 2;
    const peer_str = peer_spec orelse return 2;
    const peer = try es.parseHostPort(peer_str);
    const c = try ModelConfig.load(a, dir);
    const max_layers = @min(c.num_layers, max_layers_opt orelse c.num_layers);
    if (split == 0 or split >= max_layers) return 2;

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    var m = try Model.init(a, &ctx, dir, .{
        .max_rows = ErgoStage.max_prompt_chunk,
        .max_context = max_context,
        .max_ergo_slots = 1,
        .layer_start = 0,
        .layer_end = split,
        .load_embed = true,
        .load_head = true,
    });
    defer m.deinit();

    if (do_prefault) {
        if (m.w.tfq6_store) |*store| {
            const t0 = nowMs();
            const nb = store.prefaultAll();
            std.debug.print("[stage0-serve] prefaulted {d:.2} GiB in {d:.1} ms (footprint={d:.2} GiB)\n", .{
                @as(f64, @floatFromInt(nb)) / (1024.0 * 1024.0 * 1024.0),
                nowMs() - t0,
                es.macRssGib(),
            });
        }
    }

    var tok_opt: ?Tokenizer = Tokenizer.load(a, dir) catch null;
    defer if (tok_opt) |*tk| tk.deinit();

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
    const own = try Driver.describe(&eng, 0, 2, ranges[0], 1, max_context);
    const model_desc = stage.boot.Model{
        .version = ErgoStage.version,
        .kv_dtype = ErgoStage.kvDtype(&eng),
        .layers = @intCast(max_layers),
        .boundary = ErgoStage.boundary(&eng),
        .shapes = own.shapes,
        .taps = &.{},
    };
    const next_round = try es.bootRingStage0Hetero(a, &ring, &own, &model_desc, &ranges);

    var lead = try Driver.Lead.init(a, &eng, &ring, 1, max_context, next_round);
    defer lead.deinit(a);

    const sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return error.SocketFailed;
    defer _ = close(sfd);
    var one: c_int = 1;
    _ = setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));

    var addr = SockAddrIn{
        .sin_port = std.mem.nativeToBig(u16, port),
        .sin_addr = parseIpv4(host_str),
    };
    if (bind(sfd, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
    if (listen(sfd, 16) < 0) return error.ListenFailed;

    std.debug.print("[stage0-serve] listening on http://{s}:{d} model={s} split={d}/{d}\n", .{
        host_str, port, served_model, split, max_layers,
    });

    var req_counter: u32 = 1;
    while (true) {
        const cfd = accept(sfd, null, null);
        if (cfd < 0) continue;
        defer _ = close(cfd);
        _ = setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
        _ = setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));

        const req_raw = readHttpRequest(a, cfd) catch {
            sendJson(cfd, "400 Bad Request", "{\"error\":\"bad request\"}");
            continue;
        };
        defer a.free(req_raw);

        const first_line_end = std.mem.indexOf(u8, req_raw, "\r\n") orelse {
            sendJson(cfd, "400 Bad Request", "{\"error\":\"malformed\"}");
            continue;
        };
        const req_line = req_raw[0..first_line_end];
        var parts = std.mem.splitScalar(u8, req_line, ' ');
        const method = parts.next() orelse "";
        const path_full = parts.next() orelse "";
        const path = if (std.mem.indexOfScalar(u8, path_full, '?')) |q| path_full[0..q] else path_full;

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            var hb: [256]u8 = undefined;
            const hbody = std.fmt.bufPrint(&hb, "{{\"status\":\"ok\",\"model\":\"{s}\",\"footprint_gib\":{d:.2}}}", .{
                served_model, es.macRssGib(),
            }) catch "{\"status\":\"ok\"}";
            sendJson(cfd, "200 OK", hbody);
            continue;
        }
        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            var mb: [512]u8 = undefined;
            const mbody = std.fmt.bufPrint(
                &mb,
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold-pp2\"}}]}}",
                .{served_model},
            ) catch "{\"object\":\"list\",\"data\":[]}";
            sendJson(cfd, "200 OK", mbody);
            continue;
        }
        if (!std.mem.eql(u8, method, "POST") or !std.mem.eql(u8, path, "/v1/chat/completions")) {
            sendJson(cfd, "404 Not Found", "{\"error\":\"not found\"}");
            continue;
        }

        const body_start = (std.mem.indexOf(u8, req_raw, "\r\n\r\n") orelse req_raw.len) + 4;
        const body = if (body_start <= req_raw.len) req_raw[body_start..] else "";

        var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
            sendJson(cfd, "400 Bad Request", "{\"error\":\"invalid json\"}");
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendJson(cfd, "400 Bad Request", "{\"error\":\"expected object\"}");
            continue;
        }
        const obj = parsed.value.object;

        var max_tokens: usize = 256;
        if (obj.get("max_tokens") orelse obj.get("max_completion_tokens")) |mv| {
            if (mv == .integer and mv.integer > 0) max_tokens = @intCast(mv.integer);
        }
        var stream_mode = false;
        if (obj.get("stream")) |sv| {
            if (sv == .bool) stream_mode = sv.bool;
        }

        var chat_msgs: std.ArrayList(Tokenizer.ChatMessage) = .empty;
        defer chat_msgs.deinit(a);
        if (obj.get("messages")) |mv| {
            if (mv == .array) {
                for (mv.array.items) |item| {
                    if (item != .object) continue;
                    const role_v = item.object.get("role") orelse continue;
                    const role = if (role_v == .string) role_v.string else "user";
                    const cont_v = item.object.get("content") orelse continue;
                    const cont = if (cont_v == .string) cont_v.string else "";
                    try chat_msgs.append(a, .{ .role = role, .content = cont });
                }
            }
        }

        const prompt_tokens: []u32 = if (tok_opt) |*tk| blk: {
            const formatted = if (chat_msgs.items.len > 0)
                try tk.formatChatStyleMessages(a, chat_msgs.items, true, false)
            else
                try tk.formatChat(a, "Hello", false);
            defer a.free(formatted);
            break :blk try tk.encode(a, formatted);
        } else try es.buildDeterministicPrompt(a, c, 16);
        defer a.free(prompt_tokens);

        const sid = req_counter;
        req_counter += 1;

        const max_gen = @min(max_tokens, if (max_context > prompt_tokens.len + 4) @as(usize, max_context) - prompt_tokens.len - 4 else 1);

        var next_tok = runPrefill(&lead, &eng, sid, prompt_tokens) catch {
            sendJson(cfd, "500 Internal Server Error", "{\"error\":\"prefill failed\"}");
            continue;
        };

        var id_buf: [64]u8 = undefined;
        const req_id = std.fmt.bufPrint(&id_buf, "chatcmpl-pp2-{d}", .{sid}) catch "chatcmpl-pp2";

        if (stream_mode) {
            const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            _ = writeAll(cfd, sse_hdr);

            var comp_tokens: usize = 0;
            var finish_reason: []const u8 = "length";
            var tok_buf: std.ArrayList(u8) = .empty;
            defer tok_buf.deinit(a);

            for (0..max_gen) |step_i| {
                if (step_i > 0) {
                    const tok_in = [1]u32{next_tok};
                    const accepted: u32 = if (step_i == 1) 0 else 1;
                    eng.want_logits = true;
                    lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window) catch break;
                    next_tok = eng.last_tok;
                }
                if (tok_opt != null and c.isEos(next_tok)) {
                    finish_reason = "stop";
                    break;
                }
                comp_tokens += 1;
                var piece_tmp: [32]u8 = undefined;
                const piece: []const u8 = if (tok_opt) |*tk|
                    tk.decodeToken(next_tok)
                else
                    (std.fmt.bufPrint(&piece_tmp, "{d} ", .{next_tok}) catch "");

                tok_buf.clearRetainingCapacity();
                try tok_buf.print(
                    a,
                    "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":",
                    .{ req_id, served_model },
                );
                try es.appendJsonEscapedString(a, &tok_buf, piece);
                try tok_buf.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
                if (!writeAll(cfd, tok_buf.items)) break;
            }
            _ = lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window) catch {};

            tok_buf.clearRetainingCapacity();
            try tok_buf.print(
                a,
                "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n",
                .{ req_id, served_model, finish_reason, prompt_tokens.len, comp_tokens, prompt_tokens.len + comp_tokens },
            );
            _ = writeAll(cfd, tok_buf.items);
        } else {
            var out_text: std.ArrayList(u8) = .empty;
            defer out_text.deinit(a);
            var comp_tokens: usize = 0;
            var finish_reason: []const u8 = "length";

            for (0..max_gen) |step_i| {
                if (step_i > 0) {
                    const tok_in = [1]u32{next_tok};
                    const accepted: u32 = if (step_i == 1) 0 else 1;
                    eng.want_logits = true;
                    lead.step(&.{.{ .id = sid, .op = .@"continue", .rows = 1, .accepted = accepted }}, &tok_in, .window) catch break;
                    next_tok = eng.last_tok;
                }
                if (tok_opt != null and c.isEos(next_tok)) {
                    finish_reason = "stop";
                    break;
                }
                comp_tokens += 1;
                if (tok_opt) |*tk| {
                    try out_text.appendSlice(a, tk.decodeToken(next_tok));
                } else {
                    try out_text.print(a, "{d} ", .{next_tok});
                }
            }
            _ = lead.step(&.{.{ .id = sid, .op = .close }}, &.{}, .window) catch {};

            var resp: std.ArrayList(u8) = .empty;
            defer resp.deinit(a);
            try resp.print(
                a,
                "{{\"id\":\"{s}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
                .{ req_id, served_model },
            );
            try es.appendJsonEscapedString(a, &resp, out_text.items);
            try resp.print(
                a,
                "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                .{ finish_reason, prompt_tokens.len, comp_tokens, prompt_tokens.len + comp_tokens },
            );
            sendJson(cfd, "200 OK", resp.items);
        }
    }
}

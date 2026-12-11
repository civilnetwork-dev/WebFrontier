//! Matrices every token uses that memory cannot hold (`Options.dense_cache_bytes`): each product
//! reads its matrix from the host again, a block of rows at a time, so a model's size never stops
//! it from loading. Tokens read the same blocks in the same order, so the host is asked for the
//! next few while this one is multiplied.
const std = @import("std");
const host = @import("host.zig");
const mem = @import("mem.zig");
const index = @import("index.zig");
const model = @import("model.zig");
const Mat = model.Mat;

/// Smaller matrices stay in memory: they add up to little, and each read costs a round trip.
pub const min_bytes: u64 = 1 << 20;
/// Blocks the host reads ahead of the one being multiplied.
const ahead = 4;

const Block = struct {
    w: Mat,
    r: usize,
    n: usize,

    fn eql(a: Block, b: Block) bool {
        return a.w.page == b.w.page and a.w.page_row == b.w.page_row and a.r == b.r and a.n == b.n;
    }
};

var block_bytes: usize = undefined;
/// A read failed in this token: its results are garbage, and `Engine.forward` says so.
pub var failed = false;
/// The bytes paged matrices add up to: what a token reads for them.
pub var total: u64 = 0;
var buf: []align(64) u8 = &.{};
var need: usize = 0;
/// The matrix `buf` holds all of (see `whole`).
var held: ?*const index.TensorInfo = null;
/// What the last token read, in order. This one is at `order[at]` and has asked for `order[0..asked]`.
var order: std.ArrayList(Block) = .empty;
var at: usize = 0;
var asked: usize = 0;

/// A new model: forget the last one's matrices.
pub fn init(block: usize) void {
    block_bytes = block;
    failed = false;
    total = 0;
    need = 0;
    held = null;
    order = .empty;
}

/// Leave `m` (tensor `t`) on the host.
pub fn add(gpa: std.mem.Allocator, m: *Mat, t: index.TensorInfo) !void {
    const p = try gpa.create(index.TensorInfo);
    p.* = t;
    m.page = p;
    total += t.nbytes + if (t.scale) |s| s.nbytes else 0;
    reserve(m.*, @min(m.rows, blockRows(m.*)));
}

/// Make the buffer fit `n` rows of `w` at once. Only before `ready`.
pub fn reserve(w: Mat, n: usize) void {
    if (w.page != null) need = @max(need, model.scaleStart(n * w.row_bytes) + scaleBytes(w, n));
}

/// The model is loaded: every matrix that will be read is known.
pub fn ready(gpa: std.mem.Allocator) !void {
    buf = try gpa.alignedAlloc(u8, .@"64", need);
}

/// A new token starts from the first matrix.
pub fn begin() void {
    failed = false;
    at = 0;
    asked = 0;
}

/// Rows of `w` per read: about `block_bytes`, a multiple of the rows that share scales.
fn blockRows(w: Mat) usize {
    const div = w.dtype.scaleRowDiv();
    return @max(1, block_bytes / w.row_bytes / div) * div;
}

fn scaleBytes(w: Mat, n: usize) usize {
    const div = w.dtype.scaleRowDiv();
    return (n + div - 1) / div * w.scale_row_bytes;
}

/// The reads that bring `b` to `dst`: its rows, then the scales of split dtypes.
fn requests(b: Block, dst: usize, out: *[2]host.ReadReq) []const host.ReadReq {
    const t = b.w.page.?;
    const len = b.n * b.w.row_bytes;
    const r: u64 = b.w.page_row + b.r;
    out[0] = .{ .file = t.file, .offset = t.offset + r * b.w.row_bytes, .len = len, .dst = dst };
    const s = t.scale orelse return out[0..1];
    const first = r / b.w.dtype.scaleRowDiv();
    out[1] = .{ .file = s.file, .offset = s.offset + first * b.w.scale_row_bytes, .len = scaleBytes(b.w, b.n), .dst = dst + model.scaleStart(len) };
    return out[0..2];
}

/// Ask for the blocks the last token read after `b`.
fn readAhead(b: Block) void {
    if (at >= order.items.len or !order.items[at].eql(b)) {
        // The first token, or one that takes another path: only the rest of this matrix is certain.
        order.shrinkRetainingCapacity(at);
        asked = at;
        var r = b.r;
        while (r < b.w.rows) : (r += b.n) order.append(mem.gpa, .{ .w = b.w, .r = r, .n = @min(b.n, b.w.rows - r) }) catch return;
    }
    at += 1;
    asked = @max(asked, at);
    var reqs: [2 * ahead]host.ReadReq = undefined;
    var nr: usize = 0;
    while (asked < @min(order.items.len, at + ahead)) : (asked += 1) nr += requests(order.items[asked], 0, reqs[nr..][0..2]).len;
    host.prefetch(reqs[0..nr]);
}

/// Rows [r, r + n) of a paged matrix in memory, valid until the next read.
fn load(w: Mat, r: usize, n: usize) Mat {
    const b: Block = .{ .w = w, .r = r, .n = n };
    held = null;
    if (!failed) {
        readAhead(b);
        var reqs: [2]host.ReadReq = undefined;
        host.read(requests(b, @intFromPtr(buf.ptr), &reqs)) catch {
            failed = true;
        };
    }
    var m = w;
    m.page = null;
    m.rows = n;
    m.data = buf.ptr;
    m.scales = buf.ptr + model.scaleStart(n * w.row_bytes);
    return m;
}

/// `w` in memory, for products that read its rows in their own order: itself, or a paged matrix
/// read in one piece (after `reserve` of all its rows), valid until the next read.
pub fn whole(w: Mat) Mat {
    const t = w.page orelse return w;
    if (held != t) {
        _ = load(w, 0, w.rows);
        held = if (failed) null else t;
    }
    var m = w;
    m.page = null;
    m.data = buf.ptr;
    m.scales = buf.ptr + model.scaleStart(w.rows * w.row_bytes);
    return m;
}

/// A matrix as pieces in memory, top to bottom: itself, or the blocks of a paged one, each valid
/// until the next.
pub const Pieces = struct {
    w: Mat,
    r: usize = 0,

    pub fn next(self: *Pieces) ?struct { w: Mat, r: usize } {
        const r = self.r;
        if (r >= self.w.rows) return null;
        const n = if (self.w.page == null) self.w.rows else @min(blockRows(self.w), self.w.rows - r);
        self.r += n;
        return .{ .w = if (self.w.page == null) self.w else load(self.w, r, n), .r = r };
    }
};

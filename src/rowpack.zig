//! Row memory for a session's data sets: the live row heap, and the packed form
//! a data set has while no step reads it.
//!
//! A live cell is a 24-byte `Value` plus its text, and a program keeps every
//! WORK data set until it ends. A wide 400,000-row program with ten steps held
//! 19 GB that way. So before a step starts, when the heap is over its limit,
//! `Heap.park` packs every data set of the library by column and frees the heap.
//! A column of repeated texts keeps each distinct text once, plus a 1/2/4-byte
//! id per row. `Heap.unpark` makes the rows again when a step looks the data set
//! up. A data set that a step only read keeps its pack.
//!
//! The packed form is exact: every bit of a number (special missings live in
//! the NaN payload) and every byte of a text come back.
//!
//! A parked data set keeps its row COUNT, but its row pointer is invalid on
//! purpose: code that reads rows without `Library.find` crashes, and never
//! reads a wrong value.

const std = @import("std");
const Value = @import("value.zig").Value;
const ds_mod = @import("dataset.zig");
const Dataset = ds_mod.Dataset;
const Row = []const Value;

/// Live row memory above which the data sets are packed at the next step.
pub const default_limit: usize = 256 << 20;

/// Columns handled per pass over the rows: neighbours share cache lines, and
/// only this many columns need working memory at one time.
const group = 8;

/// Rows handled at a time, one column after the other: few enough to stay in
/// the cache.
const block = 128;

/// A text column gets no ids once it has this many distinct texts and they
/// repeat less than `min_repeats` times: finding them again costs more than
/// their bytes.
const max_unrepeated = 4096;
const min_repeats = 4;

const Ids = union(enum) { b1: []const u8, b2: []const u16, b4: []const u32 };

const Column = union(enum) {
    /// Every row holds this value.
    same: Value,
    num: []const f64,
    text: struct { distinct: []const []const u8, ids: Ids },
    /// Row `i` holds the bytes from the end of row `i - 1` to `ends[i]`.
    plain: struct { bytes: []const u8, ends: []const usize },
    /// Numbers and texts in one column (a type the schema does not promise).
    mixed: []const Value,
};

pub const Pack = struct {
    arena: std.heap.ArenaAllocator,
    nrows: usize,
    columns: []const Column = &.{},
    /// Rows of unequal width, kept as they are.
    ragged: ?[]const Row = null,
    /// Where `rowsIn` put the cells, until the heap is freed.
    made: ?[*]const Value = null,

    /// Pack `rows`. `backing` supplies the pack and the working memory.
    pub fn create(backing: std.mem.Allocator, rows: []const Row) !*Pack {
        std.debug.assert(rows.len > 0);
        const self = try backing.create(Pack);
        self.* = .{ .arena = .init(backing), .nrows = rows.len };
        errdefer self.destroy();
        const a = self.arena.allocator();

        const width = rows[0].len;
        for (rows) |r| if (r.len != width) {
            const copy = try a.alloc(Row, rows.len);
            for (rows, copy) |from, *to| {
                const cells = try a.alloc(Value, from.len);
                for (from, cells) |v, *c| c.* = try own(a, v);
                to.* = cells;
            }
            self.ragged = copy;
            return self;
        };

        const columns = try a.alloc(Column, width);
        var work: std.heap.ArenaAllocator = .init(backing);
        defer work.deinit();
        var at: usize = 0;
        while (at < width) : (at += group) {
            const end = @min(at + group, width);
            try packColumns(a, work.allocator(), rows, at, columns[at..end]);
            _ = work.reset(.retain_capacity);
        }
        self.columns = columns;
        return self;
    }

    pub fn destroy(self: *Pack) void {
        const backing = self.arena.child_allocator;
        self.arena.deinit();
        backing.destroy(self);
    }

    /// The rows again, in `a`. Texts point into the pack.
    fn rowsIn(self: *Pack, a: std.mem.Allocator) ![]Row {
        const rows = try a.alloc(Row, self.nrows);
        if (self.ragged) |r| {
            @memcpy(rows, r);
            return rows;
        }
        const width = self.columns.len;
        const cells = try a.alloc(Value, self.nrows * width);
        for (rows, 0..) |*r, i| r.* = cells[i * width ..][0..width];
        var from: usize = 0;
        while (from < self.nrows) : (from += block) {
            const to = @min(from + block, self.nrows);
            for (self.columns, 0..) |*c, j| {
                switch (c.*) {
                    .same => |v| for (from..to) |i| {
                        cells[i * width + j] = v;
                    },
                    .num => |n| for (from..to) |i| {
                        cells[i * width + j] = .{ .num = n[i] };
                    },
                    .text => |t| switch (t.ids) {
                        inline else => |ids| for (from..to) |i| {
                            cells[i * width + j] = .{ .str = t.distinct[ids[i]] };
                        },
                    },
                    .plain, .mixed => for (from..to) |i| {
                        cells[i * width + j] = valueAt(c, i);
                    },
                }
            }
        }
        self.made = cells.ptr;
        return rows;
    }

    /// Whether `rows` are still what `rowsIn` made. A cell never changes in its
    /// place, so the address of each row tells it.
    fn holds(self: *const Pack, rows: []const Row) bool {
        if (rows.len != self.nrows) return false;
        if (self.ragged) |kept| {
            for (kept, rows) |k, r| if (k.ptr != r.ptr or k.len != r.len) return false;
            return true;
        }
        const width = self.columns.len;
        const made = self.made orelse return false;
        for (rows, 0..) |r, i| if (r.len != width or r.ptr != made + i * width) return false;
        if (std.debug.runtime_safety) for (rows, 0..) |r, i| {
            for (self.columns, r) |*c, v| std.debug.assert(identical(valueAt(c, i), v));
        };
        return true;
    }
};

fn own(a: std.mem.Allocator, v: Value) !Value {
    return switch (v) {
        .num => v,
        .str => |s| .{ .str = try a.dupe(u8, s) },
    };
}

fn bits(x: f64) u64 {
    return @bitCast(x);
}

fn identical(x: Value, y: Value) bool {
    return switch (x) {
        .num => |n| y == .num and bits(n) == bits(y.num),
        .str => |s| y == .str and s.len == y.str.len and (s.len == 0 or s.ptr == y.str.ptr),
    };
}

fn valueAt(c: *const Column, i: usize) Value {
    return switch (c.*) {
        .same => |v| v,
        .num => |n| .{ .num = n[i] },
        .text => |t| .{ .str = t.distinct[
            switch (t.ids) {
                inline else => |ids| @as(usize, ids[i]),
            }
        ] },
        .plain => |t| .{ .str = t.bytes[if (i == 0) 0 else t.ends[i - 1]..t.ends[i]] },
        .mixed => |m| m[i],
    };
}

/// One column while it is packed. `plain` and `mixed` are only a verdict:
/// `finish` reads the column again.
const Builder = union(enum) {
    num: struct { all: []f64, same: bool = true },
    text: Texts,
    plain,
    mixed,

    fn init(work: std.mem.Allocator, first: Value, n: usize) !Builder {
        return switch (first) {
            .num => .{ .num = .{ .all = try work.alloc(f64, n) } },
            .str => .{ .text = .{ .ids = try work.alloc(u32, n) } },
        };
    }

    /// Take column `j` of the rows from `from` on.
    fn add(self: *Builder, work: std.mem.Allocator, rows: []const Row, from: usize, j: usize) !void {
        switch (self.*) {
            .num => |*b| for (rows, from..) |r, i| switch (r[j]) {
                .num => |x| {
                    b.all[i] = x;
                    if (bits(x) != bits(b.all[0])) b.same = false;
                },
                .str => {
                    self.* = .mixed;
                    return;
                },
            },
            .text => |*b| {
                for (rows, from..) |r, i| switch (r[j]) {
                    .str => |s| b.ids[i] = try b.idOf(work, s),
                    .num => {
                        self.* = .mixed;
                        return;
                    },
                };
                const distinct = b.distinct.items.len;
                if (distinct > max_unrepeated and distinct * min_repeats > from + rows.len) self.* = .plain;
            },
            .plain, .mixed => {},
        }
    }

    fn finish(self: *const Builder, a: std.mem.Allocator, rows: []const Row, j: usize) !Column {
        switch (self.*) {
            .num => |b| return if (b.same) .{ .same = .{ .num = b.all[0] } } else .{ .num = try a.dupe(f64, b.all) },
            .text => |b| {
                const distinct = try a.alloc([]const u8, b.distinct.items.len);
                for (b.distinct.items, distinct) |from, *to| to.* = try a.dupe(u8, from);
                if (distinct.len == 1) return .{ .same = .{ .str = distinct[0] } };
                return .{ .text = .{
                    .distinct = distinct,
                    .ids = if (distinct.len <= 1 << 8)
                        .{ .b1 = try narrow(u8, a, b.ids) }
                    else if (distinct.len <= 1 << 16)
                        .{ .b2 = try narrow(u16, a, b.ids) }
                    else
                        .{ .b4 = try a.dupe(u32, b.ids) },
                } };
            },
            .plain => {
                const ends = try a.alloc(usize, rows.len);
                var end: usize = 0;
                for (rows, ends) |r, *e| {
                    if (r[j] != .str) return mixedColumn(a, rows, j);
                    end += r[j].str.len;
                    e.* = end;
                }
                const bytes = try a.alloc(u8, end);
                for (rows, ends) |r, e| @memcpy(bytes[e - r[j].str.len .. e], r[j].str);
                return .{ .plain = .{ .bytes = bytes, .ends = ends } };
            },
            .mixed => return mixedColumn(a, rows, j),
        }
    }
};

const Texts = struct {
    ids: []u32,
    seen: std.StringHashMapUnmanaged(u32) = .empty,
    distinct: std.ArrayList([]const u8) = .empty,
    last: u32 = 0,

    fn idOf(self: *Texts, work: std.mem.Allocator, s: []const u8) !u32 {
        if (self.distinct.items.len > 0) {
            const above = self.distinct.items[self.last];
            if (above.len == s.len and (above.ptr == s.ptr or std.mem.eql(u8, above, s))) return self.last;
        }
        const slot = try self.seen.getOrPut(work, s);
        if (!slot.found_existing) {
            slot.value_ptr.* = @intCast(self.distinct.items.len);
            try self.distinct.append(work, s);
        }
        self.last = slot.value_ptr.*;
        return self.last;
    }
};

fn mixedColumn(a: std.mem.Allocator, rows: []const Row, j: usize) !Column {
    const cells = try a.alloc(Value, rows.len);
    for (rows, cells) |r, *c| c.* = try own(a, r[j]);
    return .{ .mixed = cells };
}

fn narrow(comptime T: type, a: std.mem.Allocator, ids: []const u32) ![]const T {
    const out = try a.alloc(T, ids.len);
    for (ids, out) |id, *o| o.* = @intCast(id);
    return out;
}

fn packColumns(a: std.mem.Allocator, work: std.mem.Allocator, rows: []const Row, first: usize, out: []Column) !void {
    std.debug.assert(rows.len <= std.math.maxInt(u32));
    var builders: [group]Builder = undefined;
    for (builders[0..out.len], rows[0][first..][0..out.len]) |*b, v| b.* = try .init(work, v, rows.len);
    var from: usize = 0;
    while (from < rows.len) : (from += block) {
        const some = rows[from..@min(from + block, rows.len)];
        for (builders[0..out.len], first..) |*b, j| try b.add(work, some, from, j);
    }
    for (builders[0..out.len], out, first..) |*b, *c, j| c.* = try b.finish(a, rows, j);
}

/// The session's live rows and packs. One per run, owned by `main.interpret`.
pub const Heap = struct {
    live: std.heap.ArenaAllocator,
    packs: std.ArrayList(*Pack) = .empty,
    limit: usize = default_limit,

    pub fn init(backing: std.mem.Allocator) Heap {
        return .{ .live = .init(backing) };
    }

    pub fn deinit(self: *Heap) void {
        for (self.packs.items) |p| p.destroy();
        self.packs.deinit(self.live.child_allocator);
        self.live.deinit();
    }

    /// For rows, and for what only the current step needs.
    pub fn allocator(self: *Heap) std.mem.Allocator {
        return self.live.allocator();
    }

    pub fn overLimit(self: *const Heap) bool {
        return self.live.queryCapacity() > self.limit;
    }

    /// Pack every data set in `sets`, then free all live rows. Call it only
    /// between steps, when nothing else points at a row or at a text of one.
    /// `a` is the run arena, which takes the schema texts that a step may have
    /// taken from a row (a TRANSPOSE label, a file's column name).
    pub fn park(self: *Heap, a: std.mem.Allocator, sets: []const *Dataset) !void {
        const backing = self.live.child_allocator;
        for (sets) |ds| {
            if (ds.parked) continue;
            try ownSchema(a, ds);
            const rows = ds.rows.items;
            if (rows.len == 0) {
                ds.rows = .empty;
                ds.pack = null;
                continue;
            }
            if (ds.pack == null or !ds.pack.?.holds(rows)) {
                try self.packs.ensureUnusedCapacity(backing, 1);
                ds.pack = try .create(backing, rows);
                self.packs.appendAssumeCapacity(ds.pack.?);
            }
            ds.rows = .{ .items = invalidRows(rows.len), .capacity = rows.len };
            ds.parked = true;
        }
        var kept: usize = 0;
        for (self.packs.items) |p| {
            const used = for (sets) |ds| {
                if (ds.pack == p) break true;
            } else false;
            if (used) {
                p.made = null; // new rows may get the same address
                self.packs.items[kept] = p;
                kept += 1;
            } else p.destroy();
        }
        self.packs.items.len = kept;
        _ = self.live.reset(.free_all);
    }

    pub fn unpark(self: *Heap, ds: *Dataset) !void {
        if (!ds.parked) return;
        const rows = try ds.pack.?.rowsIn(self.allocator());
        ds.rows = .{ .items = rows, .capacity = rows.len };
        ds.parked = false;
    }
};

/// `n` rows at an address that no process can read.
fn invalidRows(n: usize) []Row {
    const address: usize = if (@sizeOf(usize) == 8) 0x00f0 << 48 else 0xf000_0000;
    return @as([*]Row, @ptrFromInt(address))[0..n];
}

fn ownSchema(a: std.mem.Allocator, ds: *Dataset) !void {
    ds.name = try a.dupe(u8, ds.name);
    ds.label = try ownText(a, ds.label);
    ds.ds_type = try ownText(a, ds.ds_type);
    const columns = try a.dupe(ds_mod.Column, ds.columns.items);
    for (columns) |*c| {
        c.name = try a.dupe(u8, c.name);
        c.format = try ownText(a, c.format);
        c.informat = try ownText(a, c.informat);
        c.label = try ownText(a, c.label);
    }
    ds.columns = .{ .items = columns, .capacity = columns.len };
    if (ds.sorted_by) |keys| {
        const copy = try a.dupe(ds_mod.SortedKey, keys);
        for (copy) |*k| k.name = try a.dupe(u8, k.name);
        ds.sorted_by = copy;
    }
}

/// A data set read from a file in row memory, as a member that outlives it:
/// the rows stay where they are, all else moves to `a`.
pub fn keep(a: std.mem.Allocator, loaded: *const Dataset) !*Dataset {
    const ds = try a.create(Dataset);
    ds.* = loaded.*;
    ds.arena = a;
    try ownSchema(a, ds);
    return ds;
}

fn ownText(a: std.mem.Allocator, text: ?[]const u8) !?[]const u8 {
    return if (text) |t| try a.dupe(u8, t) else null;
}

const testing = std.testing;

fn expectSameRows(want: []const Row, got: []const Row) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqual(w.len, g.len);
        for (w, g) |x, y| switch (x) {
            .num => |n| try testing.expectEqual(bits(n), bits(y.num)),
            .str => |s| try testing.expectEqualStrings(s, y.str),
        };
    }
}

test "pack and unpack give every bit back: missings, wide dictionaries, mixed and constant columns" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Column 2 has 1-byte ids, column 4 has 2-byte ids, and column 3 has none,
    // because its texts never repeat.
    const n = 70_000;
    const rows = try a.alloc(Row, n);
    for (rows, 0..) |*r, i| {
        const cells = try a.alloc(Value, 10);
        cells[0] = .{ .str = "same" };
        cells[1] = .{ .num = -0.0 };
        cells[2] = .{ .str = if (i % 3 == 0) "" else "x " };
        cells[3] = .{ .str = try std.fmt.allocPrint(a, "id{d}", .{i}) };
        cells[4] = .{ .str = try std.fmt.allocPrint(a, "{d}", .{i % 300}) };
        cells[5] = switch (i % 3) {
            0 => Value.missing,
            1 => Value.specialMissing('B'),
            else => .{ .num = @floatFromInt(i) },
        };
        cells[6] = if (i % 2 == 0) .{ .num = 0 } else .{ .str = "t" };
        cells[7] = if (i == 0) .{ .str = "first" } else .{ .num = 1 };
        cells[8] = if (i == n - 1) .{ .str = "last" } else .{ .num = 1 };
        cells[9] = .{ .num = if (i == n - 1) 0.0 else -0.0 };
        r.* = cells;
    }
    const pack = try Pack.create(testing.allocator, rows);
    defer pack.destroy();
    try testing.expect(pack.columns[3] == .plain);
    try testing.expect(pack.columns[4].text.ids == .b2);
    const back = try pack.rowsIn(a);
    try expectSameRows(rows, back);
    try testing.expect(pack.holds(back));
    try testing.expect(!pack.holds(rows)); // equal texts elsewhere: packed again, never trusted
    std.mem.swap(Row, &back[0], &back[1]);
    try testing.expect(!pack.holds(back));
}

test "a column with over 65,536 texts that repeat has 4-byte ids" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = try a.alloc(Row, min_repeats * 66_000);
    for (rows, 0..) |*r, i| {
        const cells = try a.alloc(Value, 1);
        cells[0] = .{ .str = try std.fmt.allocPrint(a, "{d}", .{i / min_repeats}) };
        r.* = cells;
    }
    const pack = try Pack.create(testing.allocator, rows);
    defer pack.destroy();
    try testing.expect(pack.columns[0].text.ids == .b4);
    try expectSameRows(rows, try pack.rowsIn(a));
}

test "rows of unequal width survive" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const rows = [_]Row{ &.{.{ .num = 1 }}, &.{ .{ .num = 2 }, .{ .str = "b" } } };
    const pack = try Pack.create(testing.allocator, &rows);
    defer pack.destroy();
    try expectSameRows(&rows, try pack.rowsIn(arena.allocator()));
}

test "park frees the live rows, keeps the count, and drops the pack of a replaced data set" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var heap = Heap.init(testing.allocator);
    defer heap.deinit();
    var ds = Dataset.init(a, "x");
    ds.row_arena = heap.allocator();
    _ = try ds.addColumn("s", .char);
    ds.setLabel("s", try heap.allocator().dupe(u8, "a label taken from a row"));
    for (0..100) |_| try ds.appendRow(&.{.{ .str = "abc" }});

    try heap.park(a, &.{&ds});
    try testing.expectEqual(@as(usize, 100), ds.rowCount());
    try testing.expectEqual(@as(usize, 0), heap.live.queryCapacity());
    try testing.expectEqualStrings("a label taken from a row", ds.columns.items[0].label.?);
    const first = ds.pack.?;

    // only read: the same pack serves again
    try heap.unpark(&ds);
    try testing.expectEqualStrings("abc", ds.row(99)[0].str);
    try heap.park(a, &.{&ds});
    try testing.expectEqual(first, ds.pack.?);

    // changed: a new pack, and the old one is gone
    try heap.unpark(&ds);
    try ds.appendRow(&.{.{ .str = "new" }});
    try heap.park(a, &.{&ds});
    try testing.expectEqual(@as(usize, 1), heap.packs.items.len);
    try heap.unpark(&ds);
    try testing.expectEqual(@as(usize, 101), ds.rowCount());
    try testing.expectEqualStrings("new", ds.row(100)[0].str);
}

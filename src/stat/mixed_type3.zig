//! Type III hypotheses from estimable functions, SAS/STAT "The Four Types of
//! Estimable Functions". Unlike mixed_design.type3 this accepts covariate by
//! CLASS effects and designs with missing cells.
const std = @import("std");
const proc = @import("../proc.zig");
const diag = @import("../diag.zig");
const model = @import("mixed_model.zig");
const coded = @import("design_matrix.zig");
const Contrast = @import("mixed_design.zig").Contrast;
const A = std.mem.Allocator;
const tolerance = 1e-8;

/// E1 is contained in E2 when both have the same continuous part and every
/// CLASS variable of E1 is in E2.
fn contains(outer: coded.Normalized, inner: coded.Normalized) bool {
    if (!std.mem.eql(usize, outer.continuous, inner.continuous)) return false;
    for (inner.crossed) |ci| if (std.mem.indexOfScalar(usize, outer.crossed, ci) == null) return false;
    return outer.crossed.len > inner.crossed.len;
}
/// Orthonormal basis (rows) of the vectors v of length k with rows * v = 0,
/// where `rows` holds constraints of length k.
fn nullSpace(a: A, rows: []const []const f64, k: usize) ![]const []f64 {
    const reduced = try orthonormal(a, rows, k, &.{});
    var basis: std.ArrayList([]f64) = .empty;
    for (0..k) |j| {
        const unit = try a.alloc(f64, k);
        @memset(unit, 0);
        unit[j] = 1;
        try basis.append(a, unit);
    }
    const units = try basis.toOwnedSlice(a);
    return orthonormal(a, units, k, reduced);
}
/// Orthonormal basis of span(rows) after removing the span of the orthonormal
/// `against`. Pivoting on the largest remainder keeps the rank decision stable.
fn orthonormal(a: A, rows: []const []const f64, k: usize, against: []const []const f64) ![]const []f64 {
    const work = try a.alloc([]f64, rows.len);
    const scale = try a.alloc(f64, rows.len);
    for (rows, work, scale) |row, *w, *s| {
        w.* = try a.dupe(f64, row);
        s.* = norm(row);
        for (0..2) |_| for (against) |b| subtract(w.*, b);
    }
    var out: std.ArrayList([]f64) = .empty;
    while (out.items.len < k) {
        var best: ?usize = null;
        var largest: f64 = tolerance;
        for (work, scale, 0..) |w, s, i| if (s > 0 and norm(w) / s > largest) {
            largest = norm(w) / s;
            best = i;
        };
        const pick = try a.dupe(f64, work[best orelse break]);
        for (0..2) |_| {
            for (against) |b| subtract(pick, b);
            for (out.items) |b| subtract(pick, b);
        }
        const length = norm(pick);
        for (pick) |*v| v.* /= length;
        try out.append(a, pick);
        for (work) |w| subtract(w, pick);
    }
    return out.items;
}
fn dot(x: []const f64, y: []const f64) f64 {
    var sum: f64 = 0;
    for (x, y) |u, v| sum += u * v;
    return sum;
}
fn norm(x: []const f64) f64 {
    return @sqrt(dot(x, x));
}
fn subtract(x: []f64, unit: []const f64) void {
    const c = dot(x, unit);
    for (x, unit) |*v, u| v.* -= c * u;
}
/// Estimable functions that involve only the effects marked in `free`, as full
/// coefficient vectors. Row j of `aliases` expresses column j in the kept ones.
fn estimable(a: A, x: coded.Design, aliases: []const f64, kept: []const usize, free: []const bool) ![]const []f64 {
    var constraints: std.ArrayList([]const f64) = .empty;
    for (x.columns, 0..) |column, j| {
        if (if (column.effect_index) |e| free[e] else false) continue;
        const row = try a.alloc(f64, kept.len);
        for (row, kept) |*v, k| v.* = aliases[j * x.p + k];
        if (norm(row) > tolerance) try constraints.append(a, row);
    }
    const combinations = try nullSpace(a, constraints.items, kept.len);
    const out = try a.alloc([]f64, combinations.len);
    for (combinations, out) |c, *full| {
        full.* = try a.alloc(f64, x.p);
        for (full.*, 0..) |*v, j| {
            v.* = 0;
            for (c, kept) |w, k| v.* += w * aliases[j * x.p + k];
        }
    }
    return out;
}
pub fn hypothesis(cx: proc.ProcCtx, m: model.Spec, x: coded.Design, aliases: []const f64, kept: []const usize, effect_index: usize) diag.Error!Contrast {
    const a = cx.arena;
    const names = try a.alloc(coded.Normalized, m.matrix.effects.len);
    for (m.matrix.effects, names) |effect, *n| {
        n.* = try coded.normalize(a, m.source, m.matrix.classes, effect);
        if (n.nested.len > 0) return proc.failGap(cx.diags, m.line, "PROC MIXED: Type III nested-effect contrasts are not implemented", .{});
    }
    const outer = try a.alloc(bool, names.len);
    for (names, outer) |n, *o| o.* = contains(n, names[effect_index]);
    const higher = try orthonormal(a, try estimable(a, x, aliases, kept, outer), x.p, &.{});
    outer[effect_index] = true;
    const rows = try orthonormal(a, try estimable(a, x, aliases, kept, outer), x.p, higher);
    const flat = try a.alloc(f64, rows.len * x.p);
    for (rows, 0..) |row, i| @memcpy(flat[i * x.p ..][0..x.p], row);
    return .{ .coefficients = flat, .rows = rows.len, .name = names[effect_index].name };
}

test "Type III estimable functions reproduce the equal-margin contrasts of a complete design" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lex = @import("../lexer.zig");
    var ds = @import("../dataset.zig").Dataset.init(a, "cells");
    for ([_][]const u8{ "A", "B", "z", "y" }) |name| _ = try ds.addColumn(name, .num);
    for (0..24) |i| {
        const f: f64 = @floatFromInt(i);
        // Unequal cell counts: A has three levels and B has two.
        try ds.appendRow(&.{ .{ .num = @floatFromInt(i % 3) }, .{ .num = @floatFromInt(if (i < 9) i % 2 else (i / 5) % 2) }, .{ .num = @mod(f * 7, 11) }, .{ .num = @mod(f * 5, 13) } });
    }
    var lib = @import("../exec.zig").Library.init(a);
    var d = diag.Diagnostics.init(a);
    const cx: proc.ProcCtx = .{ .arena = a, .lib = &lib, .diags = &d };
    const class = try lex.tokenize(a, "A B", &d);
    const body = try lex.tokenize(a, "y = A B A*B z", &d);
    const m = try model.parse(cx, &ds, &[_]model.Statement{ .{ .kind = .class, .tokens = class[0 .. class.len - 1], .line = 1 }, .{ .kind = .model, .tokens = body[0 .. body.len - 1], .line = 2 } }, .formatted, 0.05);
    const fixed = @import("mixed_design.zig");
    const x = try fixed.build(cx, m, try @import("data_selection.zig").View.init(a, .{ .ds = &ds }, .{}));
    const math = @import("mixed_fit.zig");
    const fitted = try math.fit(a, .{ .x = x.matrix.x, .y = x.y, .n = x.matrix.n, .p = x.matrix.p, .has_intercept = true }, .{});
    for (0..4) |e| {
        const expected_l = try fixed.type3(cx, m, x, e);
        const actual_l = try hypothesis(cx, m, x.matrix, fitted.alias_coefficients, fitted.independent, e);
        try std.testing.expectEqual(expected_l.rows, actual_l.rows);
        const expected = try math.testContrast(a, fitted, expected_l.coefficients, expected_l.rows, fitted.df_error);
        const actual = try math.testContrast(a, fitted, actual_l.coefficients, actual_l.rows, fitted.df_error);
        try std.testing.expectApproxEqRel(expected.f, actual.f, 1e-9);
    }
}

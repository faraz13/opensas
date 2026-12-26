//! MIXED listing boundaries for real LSMean and difference records.
const std = @import("std");
const proc = @import("../proc.zig");
const diag = @import("../diag.zig");
const model = @import("mixed_model.zig");
const fixed = @import("mixed_design.zig");
const ls = @import("mixed_lsmeans.zig");
const format = @import("../format.zig");
const dfText = @import("mixed_render.zig").dfText;
const b = @import("ods_table.zig");
const Value = @import("../value.zig").Value;
fn number(a: std.mem.Allocator, v: ?f64, spec: []const u8) ![]const u8 {
    return if (v) |value| std.mem.trim(u8, try format.apply(a, .{ .num = value }, spec), " ") else ".";
}
fn levels(cx: proc.ProcCtx, out: *std.ArrayList(u8), x: fixed.Design, row: ls.Mean, used: []const usize) !void {
    for (used) |ci| if (row.levels[ci]) |value| try out.print(cx.arena, " {s}", .{x.matrix.classes[ci].map.levels[value].label});
}
fn optional(v: ?f64) Value {
    return if (v) |x| b.n(x) else Value.missing;
}
/// CLASS columns keep the type, length, format and value of the input variable.
fn classColumns(table: *b.Builder, a: std.mem.Allocator, m: model.Spec, x: fixed.Design, used: []const usize, prefix: []const u8) !void {
    for (used) |k| {
        var column = m.source.columns.items[x.matrix.classes[k].column];
        column.name = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, column.name });
        column.informat = null;
        _ = try table.ds.addColumnLike(column.name, column);
    }
}
fn classCells(cells: *std.ArrayList(Value), a: std.mem.Allocator, m: model.Spec, x: fixed.Design, used: []const usize, row: ls.Mean) !void {
    for (used) |k| {
        const class = x.matrix.classes[k];
        try cells.append(a, if (row.levels[k]) |level| class.map.levels[level].value else if (m.source.columns.items[class.column].type == .num) Value.missing else b.s(""));
    }
}
fn statisticColumns(table: *b.Builder, any_cl: bool, adjusted: bool) !void {
    for ([_][2][]const u8{ .{ "Estimate", "12.4" }, .{ "StdErr", "12.4" }, .{ "DF", "8." }, .{ "tValue", "8.2" }, .{ "Probt", "PVALUE6.4" } }) |c| try table.num(c[0], c[1]);
    if (adjusted) {
        try table.char("Adjustment", 12);
        try table.num("AdjP", "PVALUE6.4");
    }
    if (any_cl) for ([_][2][]const u8{ .{ "Alpha", "8.3" }, .{ "Lower", "12.4" }, .{ "Upper", "12.4" } }) |c| try table.num(c[0], c[1]);
}
fn adjustmentName(request: ls.Request) []const u8 {
    return switch (request.adjust) {
        .none => "None",
        .bon => "Bonferroni",
        .sidak => "Sidak",
        .tukey => "Tukey-Kramer",
    };
}
/// ponytail: the Margins column that OM adds to both data sets is left out; its
/// SAS metadata is not verified. Every other column has its documented name.
fn capture(cx: proc.ProcCtx, m: model.Spec, x: fixed.Design, result: ls.Result, requests: []const ls.Request) diag.Error!void {
    const target = cx.capture orelse return;
    const a = cx.arena;
    var any_cl = false;
    var adjusted = false;
    for (requests) |r| {
        any_cl = any_cl or r.cl;
        adjusted = adjusted or r.adjust != .none;
    }
    if (target.wants("LSMeans")) {
        var table = try b.Builder.init(a, m.source, &.{}, null);
        table.ds.label = "Least Squares Means";
        try table.char("Effect", 20);
        try classColumns(&table, a, m, x, result.used_classes, "");
        try statisticColumns(&table, any_cl, false);
        for (result.means) |mean| {
            var cells: std.ArrayList(Value) = .empty;
            try cells.append(a, b.s(mean.name));
            try classCells(&cells, a, m, x, result.used_classes, mean);
            const v = mean.inference;
            try cells.appendSlice(a, &.{ optional(v.estimate), optional(v.se), if (v.estimable) b.n(v.df) else Value.missing, optional(v.t), optional(v.p) });
            const request = requests[mean.request];
            if (any_cl) try cells.appendSlice(a, &.{ if (request.cl) b.n(request.alpha) else Value.missing, if (request.cl) optional(v.lower) else Value.missing, if (request.cl) optional(v.upper) else Value.missing });
            try table.row(cells.items);
        }
        try target.publish(a, cx.diags, "LSMeans", &table.ds);
    }
    if (result.differences.len > 0 and target.wants("Diffs")) {
        var table = try b.Builder.init(a, m.source, &.{}, null);
        table.ds.label = "Differences of Least Squares Means";
        try table.char("Effect", 20);
        try classColumns(&table, a, m, x, result.used_classes, "");
        try classColumns(&table, a, m, x, result.used_classes, "_");
        try statisticColumns(&table, any_cl, adjusted);
        for (result.differences) |difference| {
            const left = result.means[difference.left];
            const request = requests[difference.request];
            const v = difference.inference;
            var cells: std.ArrayList(Value) = .empty;
            try cells.append(a, b.s(left.name));
            try classCells(&cells, a, m, x, result.used_classes, left);
            try classCells(&cells, a, m, x, result.used_classes, result.means[difference.right]);
            try cells.appendSlice(a, &.{ optional(v.estimate), optional(v.se), if (v.estimable) b.n(v.df) else Value.missing, optional(v.t), optional(v.p) });
            if (adjusted) try cells.appendSlice(a, &.{ b.s(adjustmentName(request)), optional(difference.adjusted_p) });
            if (any_cl) try cells.appendSlice(a, &.{ if (request.cl) b.n(request.alpha) else Value.missing, if (request.cl) optional(difference.lower) else Value.missing, if (request.cl) optional(difference.upper) else Value.missing });
            try table.row(cells.items);
        }
        try target.publish(a, cx.diags, "Diffs", &table.ds);
    }
}
pub fn render(cx: proc.ProcCtx, out: *std.ArrayList(u8), m: model.Spec, x: fixed.Design, result: ls.Result, requests: []const ls.Request, route: ?*@import("mixed_ods_route.zig").Router) diag.Error!void {
    if (requests.len == 0) return;
    try capture(cx, m, x, result, requests);
    var any_cl = false;
    for (requests) |r| any_cl = any_cl or r.cl;
    const start = out.items.len;
    try out.appendSlice(cx.arena, "\nLeast Squares Means\n\nStandard\nEffect");
    for (result.used_classes) |ci| try out.print(cx.arena, " {s}", .{m.source.columns.items[x.matrix.classes[ci].column].name});
    try out.appendSlice(cx.arena, " Estimate Error DF t Value Pr > |t|");
    if (any_cl) try out.appendSlice(cx.arena, " Alpha Lower Upper");
    try out.appendSlice(cx.arena, "\n\n");
    for (result.means) |mean| {
        try out.appendSlice(cx.arena, mean.name);
        try levels(cx, out, x, mean, result.used_classes);
        const value = mean.inference;
        if (!value.estimable) try out.appendSlice(cx.arena, " Non-est . . . .") else try out.print(cx.arena, " {s} {s} {s} {s} {s}", .{ try number(cx.arena, value.estimate, "12.4"), try number(cx.arena, value.se, "12.4"), try dfText(cx.arena, value.df), try number(cx.arena, value.t, "12.2"), try number(cx.arena, value.p, "pvalue6.4") });
        if (any_cl) {
            const r = requests[mean.request];
            try out.print(cx.arena, " {s} {s} {s}", .{ if (r.cl) try std.fmt.allocPrint(cx.arena, "{d}", .{r.alpha}) else ".", if (r.cl) try number(cx.arena, value.lower, "12.4") else ".", if (r.cl) try number(cx.arena, value.upper, "12.4") else "." });
        }
        try out.append(cx.arena, '\n');
    }
    if (route) |routed| try routed.finish(cx.arena, out, start, "LSMeans");
    if (result.differences.len > 0) {
        const first = out.items.len;
        var adjusted = false;
        for (requests) |r| adjusted = adjusted or r.adjust != .none;
        try out.appendSlice(cx.arena, "\nDifferences of Least Squares Means\n\nStandard\nEffect");
        for (result.used_classes) |ci| try out.print(cx.arena, " {s}", .{m.source.columns.items[x.matrix.classes[ci].column].name});
        for (result.used_classes) |ci| try out.print(cx.arena, " _{s}", .{m.source.columns.items[x.matrix.classes[ci].column].name});
        try out.appendSlice(cx.arena, " Estimate Error DF t Value Pr > |t|");
        if (adjusted) try out.appendSlice(cx.arena, " Adjustment Adj P");
        if (any_cl) try out.appendSlice(cx.arena, " Alpha Lower Upper");
        try out.appendSlice(cx.arena, "\n\n");
        for (result.differences) |difference| {
            const left = result.means[difference.left];
            const right = result.means[difference.right];
            const value = difference.inference;
            const request = requests[difference.request];
            try out.appendSlice(cx.arena, left.name);
            try levels(cx, out, x, left, result.used_classes);
            try levels(cx, out, x, right, result.used_classes);
            if (!value.estimable) try out.appendSlice(cx.arena, " Non-est . . . .") else try out.print(cx.arena, " {s} {s} {s} {s} {s}", .{ try number(cx.arena, value.estimate, "12.4"), try number(cx.arena, value.se, "12.4"), try dfText(cx.arena, value.df), try number(cx.arena, value.t, "12.2"), try number(cx.arena, value.p, "pvalue6.4") });
            if (adjusted) try out.print(cx.arena, " {s} {s}", .{ adjustmentName(request), try number(cx.arena, difference.adjusted_p, "pvalue6.4") });
            if (any_cl) try out.print(cx.arena, " {s} {s} {s}", .{ if (request.cl) try std.fmt.allocPrint(cx.arena, "{d}", .{request.alpha}) else ".", if (request.cl) try number(cx.arena, difference.lower, "12.4") else ".", if (request.cl) try number(cx.arena, difference.upper, "12.4") else "." });
            try out.append(cx.arena, '\n');
        }
        if (route) |routed| try routed.finish(cx.arena, out, first, "Diffs");
    }
}

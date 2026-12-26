//! GENMOD LSMEANS for the binomial-logit model with CLASS main effects.
//! Wald z inference on the logit scale (S154 ch.51 "LSMEANS Statement" and
//! ch.19 "LSMEANS Statement": the statement is shared with other procedures).
//! ponytail: one CLASS variable for each effect, balanced margins, DIFF and
//! EXP without multiplicity adjustment. All other options are loud gaps. The
//! column widths of the listing are not verified against SAS.
const std = @import("std");
const proc = @import("../proc.zig");
const diag = @import("../diag.zig");
const lex = @import("../lexer.zig");
const Value = @import("../value.zig").Value;
const genmod = @import("genmod.zig");
const logit = @import("genmod_logit.zig");
const kernel = @import("genmod_binomial.zig");
const marking = @import("genmod_ods.zig");
const b = @import("ods_table.zig");
const functions = @import("../functions.zig");
const format = @import("../format.zig");
const eq = std.ascii.eqlIgnoreCase;
const Out = std.ArrayList(u8);

const Control = struct { label: []const u8 };
const Request = struct { effects: []const usize, line: usize, diff: bool = false, control: ?Control = null, exp: bool = false, cl: bool = false, alpha: f64 = 0.05 };
const Estimate = struct { value: f64, se: f64, z: f64, p: f64, lower: f64, upper: f64 };
const Row = struct { left: usize, right: ?usize = null, estimate: Estimate };

fn is(t: []const lex.Token, i: usize, tag: lex.Tag) bool {
    return i < t.len and t[i].tag == tag;
}
/// `t` holds the statement from the word LSMEANS to the last token before `;`.
fn parse(cx: proc.ProcCtx, s: genmod.Spec, t: []const lex.Token) diag.Error!Request {
    const line = t[0].line;
    var effects: std.ArrayList(usize) = .empty;
    var i: usize = 1;
    while (i < t.len and !is(t, i, .slash)) : (i += 1) {
        if (!is(t, i, .name)) return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS: only CLASS main effects are implemented", .{});
        const ci = s.input.ds.indexOf(t[i].text) orelse return cx.diags.fail(error.ParseError, line, "PROC GENMOD LSMEANS: variable {s} not found", .{t[i].text});
        if (std.mem.indexOfScalar(usize, s.class, ci) == null) return cx.diags.fail(error.ParseError, line, "PROC GENMOD LSMEANS: {s} is not a CLASS variable", .{t[i].text});
        if (std.mem.indexOfScalar(usize, s.effects, ci) == null) return cx.diags.fail(error.ParseError, line, "PROC GENMOD LSMEANS: effect {s} is not in the MODEL statement", .{t[i].text});
        try effects.append(cx.arena, ci);
    }
    if (effects.items.len == 0) return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS without an effect is not implemented", .{});
    var r: Request = .{ .effects = effects.items, .line = line };
    i += 1;
    while (i < t.len) {
        const word = t[i].text;
        i += 1;
        if (eq(word, "exp")) r.exp = true else if (eq(word, "cl")) r.cl = true else if (eq(word, "diff") or eq(word, "pdiff")) {
            r.diff = true;
            if (!is(t, i, .eq)) continue;
            if (is(t, i + 1, .name) and eq(t[i + 1].text, "all")) {
                i += 2;
                continue;
            }
            if (!is(t, i + 1, .name) or !eq(t[i + 1].text, "control")) return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS: this DIFF= type is not implemented", .{});
            i += 2;
            if (!is(t, i, .lparen)) return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS: DIFF=CONTROL without a level is not implemented", .{});
            if (!is(t, i + 1, .string) or !is(t, i + 2, .rparen) or r.effects.len > 1) return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS: DIFF=CONTROL needs one quoted level", .{});
            r.control = .{ .label = std.mem.trim(u8, t[i + 1].text, " ") };
            i += 3;
        } else if (eq(word, "alpha") and is(t, i, .eq) and is(t, i + 1, .number)) {
            r.alpha = std.fmt.parseFloat(f64, t[i + 1].text) catch 0;
            if (!(r.alpha > 0 and r.alpha < 1)) return cx.diags.fail(error.ParseError, line, "PROC GENMOD LSMEANS: ALPHA= must be between 0 and 1", .{});
            r.cl = true;
            i += 2;
        } else return proc.failGap(cx.diags, line, "PROC GENMOD LSMEANS: option {s} is not implemented", .{word});
    }
    return r;
}
fn wald(f: kernel.Fit, l: []const f64, alpha: f64) Estimate {
    var value: f64 = 0;
    var variance: f64 = 0;
    for (l, f.beta, 0..) |v, beta, i| {
        value += v * beta;
        for (l, 0..) |u, j| variance += v * u * f.cov[i * f.q + j];
    }
    const se = @sqrt(variance);
    const z = value / se;
    const critical = @import("seqdesign.zig").normQuantile(1 - alpha / 2);
    return .{ .value = value, .se = se, .z = z, .p = 1 - functions.gammaP(0.5, z * z / 2), .lower = value - critical * se, .upper = value + critical * se };
}
/// Coefficients over the estimated columns: CLASS effects that are averaged
/// get equal weights, covariates their mean over the used observations.
fn margin(a: std.mem.Allocator, s: genmod.Spec, sel: genmod.Selection, d: logit.Design, alias: []const bool, ci: usize, level: usize) ![]f64 {
    var l: std.ArrayList(f64) = .empty;
    for (alias, 0..) |skip, j| {
        if (skip) continue;
        if (j == 0) {
            try l.append(a, 1);
            continue;
        }
        const column = d.columns[j - 1];
        const variable = s.effects[column.effect];
        if (column.level) |k| {
            const levels = sel.levels[std.mem.indexOfScalar(usize, s.class, variable).?].levels.len;
            try l.append(a, if (variable == ci) (if (k == level) 1 else 0) else 1 / @as(f64, @floatFromInt(levels)));
        } else {
            var sum: f64 = 0;
            for (0..sel.used) |i| sum += d.x[i * d.p + j];
            try l.append(a, sum / @as(f64, @floatFromInt(sel.used)));
        }
    }
    return l.items;
}
fn cells(a: std.mem.Allocator, out: *std.ArrayList(Value), r: Request, any: Request, e: Estimate) !void {
    try out.appendSlice(a, &.{ b.n(e.value), b.n(e.se), b.n(e.z), b.n(e.p) });
    if (any.cl) try out.appendSlice(a, if (r.cl) &.{ b.n(r.alpha), b.n(e.lower), b.n(e.upper) } else &.{ Value.missing, Value.missing, Value.missing });
    if (any.exp) {
        try out.append(a, if (r.exp) b.n(@exp(e.value)) else Value.missing);
        if (any.cl) try out.appendSlice(a, if (r.exp and r.cl) &.{ b.n(@exp(e.lower)), b.n(@exp(e.upper)) } else &.{ Value.missing, Value.missing });
    }
}
const Table = struct { name: []const u8, title: []const u8, rows: []const Row };
fn publish(cx: proc.ProcCtx, out: *Out, s: genmod.Spec, sel: genmod.Selection, r: Request, ci: usize, table: Table) diag.Error!void {
    const a = cx.arena;
    const levels = sel.levels[std.mem.indexOfScalar(usize, s.class, ci).?].levels;
    const pairs = table.rows.len > 0 and table.rows[0].right != null;
    var made = try b.Builder.init(a, s.input.ds, &.{}, null);
    made.ds.label = table.title;
    try made.char("Effect", s.namelen);
    for ([_][]const u8{ "", "_" }, 0..) |prefix, k| if (k == 0 or pairs) {
        var column = s.input.ds.columns.items[ci];
        column.name = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, column.name });
        column.informat = null;
        _ = try made.ds.addColumnLike(column.name, column);
    };
    for ([_][2][]const u8{ .{ "Estimate", "12.4" }, .{ "StdErr", "12.4" }, .{ "zValue", "8.2" }, .{ "Probz", "PVALUE6.4" } }) |c| try made.num(c[0], c[1]);
    if (r.cl) for ([_][2][]const u8{ .{ "Alpha", "8.3" }, .{ "Lower", "12.4" }, .{ "Upper", "12.4" } }) |c| try made.num(c[0], c[1]);
    if (r.exp) {
        try made.num("ExpEstimate", "12.4");
        if (r.cl) for ([_][]const u8{ "LowerExp", "UpperExp" }) |name| try made.num(name, "12.4");
    }
    try out.print(a, "\n\n{s}\n\n", .{table.title});
    for (made.ds.columns.items[1..], 0..) |c, k| try out.print(a, "{s}{s}", .{ if (k == 0) "" else "  ", c.name });
    try out.append(a, '\n');
    for (table.rows) |row| {
        var values: std.ArrayList(Value) = .empty;
        try values.appendSlice(a, &.{ b.s(s.input.ds.columns.items[ci].name), levels[row.left].value });
        if (row.right) |right| try values.append(a, levels[right].value);
        try cells(a, &values, r, r, row.estimate);
        try made.row(values.items);
        try out.appendSlice(a, std.mem.trim(u8, levels[row.left].label, " "));
        if (row.right) |right| try out.print(a, "  {s}", .{std.mem.trim(u8, levels[right].label, " ")});
        const first: usize = if (pairs) 3 else 2;
        for (made.ds.columns.items[first..], values.items[first..]) |c, v| try out.print(a, "  {s}", .{std.mem.trim(u8, try format.apply(a, v, c.format.?), " ")});
        try out.append(a, '\n');
    }
    if (cx.capture) |capture| try capture.publish(a, cx.diags, table.name, &made.ds);
}
pub fn run(cx: proc.ProcCtx, out: *Out, s: genmod.Spec, sel: genmod.Selection, d: logit.Design, alias: []const bool, f: kernel.Fit, marks: *marking.Marks) diag.Error!void {
    const a = cx.arena;
    const requests = try a.alloc(Request, s.lsmeans.len);
    for (s.lsmeans, requests) |t, *r| r.* = try parse(cx, s, t);
    if (requests.len > 0 and (s.noint or sel.refs.len > 0 and for (sel.refs) |ref| {
        if (ref != null) break true;
    } else false)) return proc.failGap(cx.diags, requests[0].line, "PROC GENMOD LSMEANS: NOINT or a full-rank PARAM= is not implemented", .{});
    for (sel.codings) |coding| if (requests.len > 0 and coding != null) return proc.failGap(cx.diags, requests[0].line, "PROC GENMOD LSMEANS: this PARAM= is not implemented", .{});
    for (requests) |r| for (r.effects) |ci| {
        const name = s.input.ds.columns.items[ci].name;
        const levels = sel.levels[std.mem.indexOfScalar(usize, s.class, ci).?].levels;
        const l = try a.alloc([]f64, levels.len);
        const means = try a.alloc(Row, levels.len);
        for (l, means, 0..) |*v, *row, k| {
            v.* = try margin(a, s, sel, d, alias, ci, k);
            row.* = .{ .left = k, .estimate = wald(f, v.*, r.alpha) };
        }
        try marks.mark(a, out, "LSMeans");
        try publish(cx, out, s, sel, r, ci, .{ .name = "LSMeans", .title = try std.fmt.allocPrint(a, "{s} Least Squares Means", .{name}), .rows = means });
        if (!r.diff) continue;
        const control: ?usize = if (r.control) |c| for (levels, 0..) |level, k| {
            if (std.mem.eql(u8, std.mem.trim(u8, level.label, " "), c.label)) break k;
        } else return cx.diags.fail(error.ParseError, r.line, "PROC GENMOD LSMEANS: the control level {s} is not a level of {s}", .{ c.label, name }) else null;
        var rows: std.ArrayList(Row) = .empty;
        for (0..levels.len) |i| for (0..levels.len) |j| {
            if (if (control) |c| j != c or i == c else j <= i) continue;
            const difference = try a.alloc(f64, f.q);
            for (difference, l[i], l[j]) |*v, u, w| v.* = u - w;
            try rows.append(a, .{ .left = i, .right = j, .estimate = wald(f, difference, r.alpha) });
        };
        if (rows.items.len == 0) continue;
        try marks.mark(a, out, "Diffs");
        try publish(cx, out, s, sel, r, ci, .{ .name = "Diffs", .title = try std.fmt.allocPrint(a, "Differences of {s} Least Squares Means", .{name}), .rows = rows.items });
    };
}
/// Status and Reason of the converged fit; a failed fit is a gap before this.
pub fn publishStatus(cx: proc.ProcCtx, s: genmod.Spec) diag.Error!void {
    const capture = cx.capture orelse return;
    if (!capture.wants("ConvergenceStatus")) return;
    var table = try b.Builder.init(cx.arena, s.input.ds, &.{}, null);
    table.ds.label = "Convergence Status";
    try table.char("Reason", 200);
    try table.num("Status", "8.");
    try table.row(&.{ b.s("Algorithm converged."), b.n(0) });
    try capture.publish(cx.arena, cx.diags, "ConvergenceStatus", &table.ds);
}

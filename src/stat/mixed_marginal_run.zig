//! PROC MIXED with a REPEATED statement and a residual covariance that has one
//! variance per repeated level: TYPE=UN, TOEPH and ARH(1), METHOD=REML,
//! DDFM=KENWARDROGER. The other structures and DF methods stay gaps in mixed.zig.
const std = @import("std");
const proc = @import("../proc.zig");
const diag = @import("../diag.zig");
const declarations = @import("mixed_parse.zig");
const model = @import("mixed_model.zig");
const fixed = @import("mixed_design.zig");
const random = @import("mixed_random.zig");
const input = @import("mixed_input.zig");
const math = @import("mixed_fit.zig");
const marginal = @import("mixed_marginal.zig");
const repeated = @import("mixed_repeated.zig");
const rendering = @import("mixed_render.zig");
const info = @import("mixed_info.zig");
const lsmeans = @import("mixed_lsmeans.zig");
const routing = @import("mixed_ods_route.zig");

/// The fixed-effect results that LSMEANS needs, over all columns of X.
pub const Inference = struct {
    coefficients: []const f64,
    covariance: []const f64,
    alias_coefficients: []const f64,
    df_error: usize,
    independent: []const usize,
    small: marginal.Small,
    /// Kenward-Roger DF of one estimable function of the full parameters.
    pub fn contrastDF(self: Inference, a: std.mem.Allocator, l: []const f64) !f64 {
        return marginal.contrastDF(a, self.small, try keep(a, l, 1, self.coefficients.len, self.independent));
    }
};
fn keep(a: std.mem.Allocator, l: []const f64, rows: usize, p: usize, independent: []const usize) ![]f64 {
    const out = try a.alloc(f64, rows * independent.len);
    for (0..rows) |i| for (independent, 0..) |j, k| {
        out[i * independent.len + k] = l[i * p + j];
    };
    return out;
}
pub fn supports(kind: repeated.Kind, ddfm: @FieldType(model.Options, "ddfm")) bool {
    return ddfm == .kenward_roger and switch (kind) {
        .un, .toeph, .arh1 => true,
        .vc, .cs, .ar1, .toep => false,
    };
}
fn gap(cx: proc.ProcCtx, line: usize, comptime text: []const u8) diag.Error {
    return proc.failGap(cx.diags, line, "PROC MIXED REPEATED: " ++ text ++ " with estimated residual covariance is not implemented", .{});
}
fn validate(cx: proc.ProcCtx, s: declarations.Spec, m: model.Spec, rs: repeated.Spec, layout: repeated.Layout) diag.Error!void {
    for (s.statements) |statement| switch (statement.kind) {
        .random => return gap(cx, statement.line, "RANDOM"),
        .parms => return gap(cx, statement.line, "PARMS"),
        .contrast, .estimate => return gap(cx, statement.line, "CONTRAST/ESTIMATE"),
        .slice => return gap(cx, statement.line, "SLICE"),
        .lsmestimate => return gap(cx, statement.line, "LSMESTIMATE"),
        else => {},
    };
    if (rs.group.len > 0) return gap(cx, rs.line, "GROUP=");
    if (rs.band != null) return gap(cx, rs.line, "a banded structure");
    if (s.options.criterion != .hessian) return gap(cx, s.line, "CONVF/CONVG");
    if (m.options.residual or m.options.influence != null) return gap(cx, m.line, "RESIDUAL/INFLUENCE");
    if (!m.matrix.intercept) return gap(cx, m.line, "NOINT");
    for (layout.weights) |w| if (w != 1) return gap(cx, s.line, "WEIGHT");
}
fn parameterNames(a: std.mem.Allocator, kind: repeated.Kind, dimension: usize) ![]const []const u8 {
    const names = try a.alloc([]const u8, marginal.parameterCount(kind, dimension));
    for (names, 0..) |*name, k| {
        if (kind == .un) {
            const e = marginal.unElement(k);
            name.* = try std.fmt.allocPrint(a, "UN({d},{d})", .{ e[0] + 1, e[1] + 1 });
        } else if (k < dimension) {
            name.* = try std.fmt.allocPrint(a, "Var({d})", .{k + 1});
        } else name.* = if (kind == .toeph) try std.fmt.allocPrint(a, "TOEPH({d})", .{k - dimension + 1}) else "ARH(1)";
    }
    return names;
}
fn subjectLabel(a: std.mem.Allocator, rs: repeated.Spec) ![]const u8 {
    if (rs.subject_intercept) return "Intercept";
    var text: std.ArrayList(u8) = .empty;
    for (rs.subject, 0..) |ci, i| {
        if (i > 0) try text.append(a, '*');
        try text.appendSlice(a, rs.source.columns.items[ci].name);
    }
    return text.items;
}
fn structure(kind: repeated.Kind) []const u8 {
    return switch (kind) {
        .un => "Unstructured",
        .toeph => "Heterogeneous Toeplitz",
        .arh1 => "Heterogeneous Autoregressive",
        else => unreachable,
    };
}
const Prepared = struct { problem: marginal.Problem, independent: []const usize, aliases: []const f64 };
/// Rows grouped by subject, columns reduced to the linearly independent ones.
fn prepare(cx: proc.ProcCtx, m: model.Spec, x: fixed.Design, layout: repeated.Layout) diag.Error!Prepared {
    const a = cx.arena;
    const n = x.matrix.n;
    const p = x.matrix.p;
    const ranked = try @import("reg_diagnostics.zig").fit(a, x.matrix.x, x.y, n, p, null, true, m.options.singular);
    var independent: std.ArrayList(usize) = .empty;
    for (ranked.fit.aliased, 0..) |alias, j| if (!alias) try independent.append(a, j);
    const order = try a.alloc(usize, n);
    for (order, 0..) |*v, i| v.* = i;
    std.mem.sort(usize, order, layout.subjects, struct {
        fn less(subjects: []const usize, l: usize, r: usize) bool {
            return subjects[l] < subjects[r];
        }
    }.less);
    const xs = try a.alloc(f64, n * independent.items.len);
    const ys = try a.alloc(f64, n);
    const positions = try a.alloc(usize, n);
    var starts: std.ArrayList(usize) = .empty;
    for (order, 0..) |row, i| {
        if (i == 0 or layout.subjects[row] != layout.subjects[order[i - 1]]) try starts.append(a, i);
        ys[i] = x.y[row];
        positions[i] = layout.positions[row];
        for (independent.items, 0..) |j, k| xs[i * independent.items.len + k] = x.matrix.x[row * p + j];
    }
    try starts.append(a, n);
    return .{
        .problem = .{ .x = xs, .y = ys, .n = n, .p = independent.items.len, .starts = starts.items, .positions = positions, .dimension = layout.dimension, .kind = layout.spec.kind },
        .independent = independent.items,
        .aliases = ranked.alias_coefficients,
    };
}
/// Full p by p matrix with zeros for the aliased columns.
fn scatter(a: std.mem.Allocator, m: []const f64, independent: []const usize, p: usize) ![]f64 {
    const out = try a.alloc(f64, p * p);
    @memset(out, 0);
    for (independent, 0..) |i, r| for (independent, 0..) |j, c| {
        out[i * p + j] = m[r * independent.len + c];
    };
    return out;
}
fn describe(cx: proc.ProcCtx, x: fixed.Design, prepared: Prepared, f: marginal.Fit) !math.Fit {
    const a = cx.arena;
    const p = x.matrix.p;
    const coefficients = try a.alloc(f64, p);
    @memset(coefficients, 0);
    for (prepared.independent, f.beta) |j, v| coefficients[j] = v;
    const iterations = try a.alloc(math.Iteration, f.iterations.len);
    for (f.iterations, iterations, 0..) |row, *out, i| out.* = .{ .iteration = i, .evaluations = row.evaluations, .objective = row.objective, .criterion = row.criterion, .parameters = &.{} };
    // S154 physical p.6630: n* = N - rank(X), and BIC uses the subject count.
    const q: f64 = @floatFromInt(f.theta.len);
    const error_df = x.matrix.n - prepared.independent.len;
    const denominator = @max(@as(f64, @floatFromInt(error_df)), q + 2) - q - 1;
    const subjects: f64 = @floatFromInt(prepared.problem.starts.len - 1);
    return .{
        .n = x.matrix.n,
        .p = p,
        .rank = prepared.independent.len,
        .independent = try a.dupe(usize, prepared.independent),
        .coefficients = coefficients,
        .covariance = try scatter(a, f.phi, prepared.independent, p),
        .alias_coefficients = try a.dupe(f64, prepared.aliases),
        .variances = f.theta,
        .residual_variance = std.math.nan(f64),
        .minus2loglik = f.objective,
        .aic = f.objective + 2 * q,
        .aicc = f.objective + 2 * q + 2 * q * (q + 1) / denominator,
        .bic = f.objective + q * @log(subjects),
        .iterations = iterations,
        .converged = f.status == .converged,
        .status = switch (f.status) {
            .converged => .converged,
            .max_iterations => .max_iterations,
            .max_evaluations => .max_evaluations,
            .line_search_failed => .line_search_failed,
        },
        .method = .reml,
        .df_error = error_df,
        .pd_h = f.pd_h,
    };
}
pub fn run(cx: proc.ProcCtx, out: *std.ArrayList(u8), s: declarations.Spec, m: model.Spec, r: random.Spec, rs: repeated.Spec, group: input.Group, layout: repeated.Layout, route: *routing.Router) diag.Error!void {
    const a = cx.arena;
    try validate(cx, s, m, rs, layout);
    const x = try fixed.build(cx, m, group.selected);
    if (x.matrix.n != layout.n) return error.ExecError;
    const requests = try lsmeans.parse(cx, m, s.statements);
    try lsmeans.validateMargins(cx, m, group, requests);
    const prepared = try prepare(cx, m, x, layout);
    const fitted = marginal.fit(a, prepared.problem, .{ .maxiter = s.options.maxiter, .maxfunc = s.options.maxfunc, .convergence = s.options.convergence, .absolute = s.options.absolute }) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else proc.failGap(cx.diags, rs.line, "PROC MIXED REPEATED: this TYPE={s} estimation boundary is not implemented ({t})", .{ repeated.structureName(rs.kind), err });
    var fit = try describe(cx, x, prepared, fitted);
    var tests: std.ArrayList(rendering.NamedTest) = .empty;
    var inference: ?Inference = null;
    var lrt: ?rendering.LikelihoodRatio = null;
    if (fit.converged) {
        const small = marginal.small(a, prepared.problem, fitted) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else proc.failGap(cx.diags, rs.line, "PROC MIXED: this Kenward-Roger boundary is not implemented ({t})", .{err});
        fit.covariance = try scatter(a, small.adjusted, prepared.independent, x.matrix.p);
        inference = .{ .coefficients = fit.coefficients, .covariance = fit.covariance, .alias_coefficients = fit.alias_coefficients, .df_error = fit.df_error, .independent = prepared.independent, .small = small };
        const df = fitted.theta.len - 1;
        const statistic = @max(0, fitted.null_objective - fitted.objective);
        if (df > 0) lrt = .{ .df = df, .statistic = statistic, .p = 1 - @import("../functions.zig").gammaP(@as(f64, @floatFromInt(df)) / 2, statistic / 2) };
        if (!m.options.notest) for (0..m.matrix.effects.len) |ei| {
            const contrast = try @import("mixed_type3.zig").hypothesis(cx, m, x.matrix, prepared.aliases, prepared.independent, ei);
            if (contrast.rows == 0) return proc.failGap(cx.diags, m.line, "PROC MIXED: Type III test of {s} without estimable hypotheses is not implemented", .{contrast.name});
            const result = marginal.kenwardRoger(a, small, try keep(a, contrast.coefficients, contrast.rows, x.matrix.p, prepared.independent), contrast.rows, fitted.beta) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else proc.failGap(cx.diags, m.line, "PROC MIXED: Kenward-Roger test boundary is not implemented ({t})", .{err});
            const rows: f64 = @floatFromInt(result.rows);
            try tests.append(a, .{ .name = contrast.name, .num_df = result.rows, .den_df = result.df, .f = result.f, .p = @import("../functions.zig").betaI(result.df / (result.df + rows * result.f), result.df / 2, rows / 2) });
        };
    } else try cx.diags.warnStatus(0, "Convergence criteria not met: {s} Last covariance estimates are retained; fixed-effect inference is not produced.", .{math.statusReason(fit.status)});
    var subjects_used: usize = 0;
    var largest: usize = 0;
    for (prepared.problem.starts[1..], prepared.problem.starts[0 .. prepared.problem.starts.len - 1]) |end, start| {
        subjects_used += 1;
        largest = @max(largest, end - start);
    }
    const residual: info.Residual = .{ .structure = structure(rs.kind), .subject = try subjectLabel(a, rs), .parameters = fitted.theta.len, .subjects = subjects_used, .max_obs = largest };
    const z = try random.build(cx, r, group.selected);
    const names = try parameterNames(a, rs.kind, layout.dimension);
    try @import("mixed_ods.zig").publishResidual(cx, s, m, group, x, z, r, fit, names, tests.items, residual, lrt);
    route.converged = fit.converged;
    if (s.roles.by.len > 0) try @import("by_groups.zig").appendLine(a, out, s.input.ds, group.raw.observations[0].cells, s.roles.by);
    try info.renderResidual(a, out, s, m, group, x, z, route, residual);
    rendering.render(a, out, fit, names, tests.items, .{ .noitprint = s.options.noitprint, .notest = m.options.notest or !fit.converged, .nofit = !fit.converged, .parms_lrt = lrt, .lrt_title = "Null Model Likelihood Ratio Test", .subject = residual.subject, .route = route }) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else proc.failGap(cx.diags, s.line, "PROC MIXED: numerical table rendering failed ({t})", .{err});
    if (inference) |usable| try lsmeans.publishRouted(cx, out, m, r, x, z, usable, requests, route);
}

//! Numerical MIXED tables; input/model metadata belongs to the frontend.
const std = @import("std");
const math = @import("mixed_fit.zig");
const fmt = @import("../format.zig");
pub const NamedTest = struct { name: []const u8, num_df: usize, den_df: f64, f: f64, p: f64 };
pub const LikelihoodRatio = struct { df: usize, statistic: f64, p: f64 };
pub const Options = struct { noitprint: bool = false, notest: bool = false, nofit: bool = false, parms_lrt: ?LikelihoodRatio = null, lrt_title: []const u8 = "PARMS Model Likelihood Ratio Test", subject: ?[]const u8 = null, route: ?*@import("mixed_ods_route.zig").Router = null };
/// Integer DF print as integers, fractional DF with three significant digits.
pub fn dfText(a: std.mem.Allocator, df: f64) ![]const u8 {
    if (df == @floor(df) or df >= 99.95) return std.fmt.allocPrint(a, "{d:.0}", .{df});
    return if (df >= 9.995) std.fmt.allocPrint(a, "{d:.1}", .{df}) else std.fmt.allocPrint(a, "{d:.2}", .{df});
}
pub fn render(a: std.mem.Allocator, out: *std.ArrayList(u8), fitted: math.Fit, covariance_names: []const []const u8, tests: []const NamedTest, options: Options) !void {
    if (covariance_names.len != fitted.variances.len) return error.InvalidInput;
    const iterative = fitted.variances.len > 1 and fitted.status != .evaluated;
    var start = out.items.len;
    if (iterative and fitted.iterations.len > 0 and !options.noitprint) {
        try out.appendSlice(a, "\nIteration History\n\nIteration Evaluations ");
        try out.appendSlice(a, if (fitted.method == .reml) "-2 Res Log Like Criterion\n" else "-2 Log Like Criterion\n");
        for (fitted.iterations) |row| {
            try out.print(a, "{d} {d} {d:.8}", .{ row.iteration, row.evaluations, row.objective });
            if (row.criterion) |criterion| try out.print(a, " {d:.8}", .{criterion}) else if (row.iteration > 0) try out.appendSlice(a, " .");
            try out.append(a, '\n');
        }
        if (options.route) |r| try r.finish(a, out, start, "IterHistory");
    }
    if (iterative) {
        start = out.items.len;
        if (fitted.converged) try out.appendSlice(a, "\nConvergence criteria met.\n") else try out.print(a, "\nConvergence criteria not met: {s}\n", .{math.statusReason(fitted.status)});
    }
    if (iterative) if (options.route) |r| try r.finish(a, out, start, "ConvergenceStatus");
    start = out.items.len;
    try out.appendSlice(a, "\nCovariance Parameter Estimates\n\nCov Parm ");
    try out.appendSlice(a, if (options.subject != null) "Subject Estimate\n" else "Estimate\n");
    for (covariance_names, fitted.variances) |name, value| {
        try out.print(a, "{s} ", .{name});
        if (options.subject) |subject| try out.print(a, "{s} ", .{subject});
        try out.print(a, "{d:.4}\n", .{value});
    }
    if (options.route) |r| try r.finish(a, out, start, "CovParms");
    if (!options.nofit) {
        start = out.items.len;
        try out.appendSlice(a, "\nFit Statistics\n\n");
        try out.appendSlice(a, if (fitted.method == .reml) "-2 Res Log Likelihood " else "-2 Log Likelihood ");
        try out.print(a, "{d:.1}\nAIC (Smaller is Better) {d:.1}\nAICC (Smaller is Better) ", .{ fitted.minus2loglik, fitted.aic });
        if (fitted.aicc) |v| try out.print(a, "{d:.1}\n", .{v}) else try out.appendSlice(a, ".\n");
        try out.appendSlice(a, "BIC (Smaller is Better) ");
        if (fitted.bic) |v| try out.print(a, "{d:.1}\n", .{v}) else try out.appendSlice(a, ".\n");
    }
    if (!options.nofit) if (options.route) |r| try r.finish(a, out, start, "FitStatistics");
    if (options.parms_lrt) |lrt| {
        start = out.items.len;
        try out.print(a, "\n{s}\n\nDF Chi-Square Pr > ChiSq\n{d} {d:.2} {s}\n", .{ options.lrt_title, lrt.df, lrt.statistic, std.mem.trim(u8, try fmt.apply(a, .{ .num = lrt.p }, "pvalue6.4"), " ") });
    }
    if (options.parms_lrt != null) if (options.route) |r| try r.finish(a, out, start, "LRT");
    if (!options.notest and tests.len > 0) {
        start = out.items.len;
        try out.appendSlice(a, "\nType 3 Tests of Fixed Effects\n\nNum Den\nEffect DF DF F Value Pr > F\n");
        for (tests) |test_result| try out.print(a, "{s} {d} {s} {d:.2} {s}\n", .{ test_result.name, test_result.num_df, try dfText(a, test_result.den_df), test_result.f, std.mem.trim(u8, try fmt.apply(a, .{ .num = test_result.p }, "pvalue6.4"), " ") });
    }
    if (!options.notest and tests.len > 0) if (options.route) |r| try r.finish(a, out, start, "Tests3");
}

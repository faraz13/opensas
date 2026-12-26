//! PROC MI imputation by data augmentation for continuous variables with an
//! arbitrary missing pattern (MCMC statement), SAS/STAT 15.4 "MCMC Method for
//! Arbitrary Missing Multivariate Normal Data". One chain with the Jeffreys
//! prior: the I step draws the missing values given the current mean and
//! covariance, the P step draws Sigma ~ inverse Wishart(n-1, CSSCP) and
//! mu | Sigma ~ N(ybar, Sigma/n).
//! ponytail: the draws come from the MT19937 generator of the RAND function,
//! not from the unpublished PROC MI stream. Results follow the same
//! distribution but no imputed value equals the one of SAS, so every run logs a
//! WARNING. The chain starts at the EM maximum likelihood estimates, not at the
//! posterior mode; the burn-in iterations remove the difference.
//! ponytail: CHAIN=MULTIPLE, other priors, IMPUTE=MONOTONE, BY, FREQ and the
//! printed tables are gaps.
const std = @import("std");
const proc = @import("../proc.zig");
const diag = @import("../diag.zig");
const lex = @import("../lexer.zig");
const fns = @import("../functions.zig");
const mi = @import("mi.zig");
const lists = @import("variable_lists.zig");
const Dataset = @import("../dataset.zig").Dataset;
const Value = @import("../value.zig").Value;
const A = std.mem.Allocator;
const eq = std.ascii.eqlIgnoreCase;

pub const Options = struct { burn_in: usize = 200, between: usize = 100, outest: ?[]const u8 = null };

fn gap(cx: proc.ProcCtx, line: usize, comptime text: []const u8, args: anytype) diag.Error {
    return proc.failGap(cx.diags, line, "PROC MI: " ++ text, args);
}

/// Reads `name`, or `lib.name`, at `i` and moves past it; null when no name is there.
pub fn memberName(a: A, t: []const lex.Token, i: *usize) !?[]const u8 {
    if (i.* >= t.len or t[i.*].tag != .name) return null;
    const first = t[i.*].text;
    i.* += 1;
    if (i.* + 1 >= t.len or t[i.*].tag != .dot or t[i.* + 1].tag != .name) return first;
    i.* += 2;
    return try std.fmt.allocPrint(a, "{s}.{s}", .{ first, t[i.* - 1].text });
}

/// Options of an MCMC statement; `t` holds the tokens between MCMC and `;`.
pub fn parse(cx: proc.ProcCtx, t: []const lex.Token) diag.Error!Options {
    var o: Options = .{};
    var i: usize = 0;
    while (i < t.len) {
        const word = t[i];
        const valued = i + 2 < t.len and word.tag == .name and t[i + 1].tag == .eq;
        if (valued and eq(word.text, "chain") and eq(t[i + 2].text, "single")) {
            i += 3;
        } else if (valued and eq(word.text, "impute") and eq(t[i + 2].text, "full")) {
            i += 3;
        } else if (valued and eq(word.text, "prior") and eq(t[i + 2].text, "jeffreys")) {
            i += 3;
        } else if (valued and (eq(word.text, "nbiter") or eq(word.text, "niter"))) {
            const x = if (t[i + 2].tag == .number) std.fmt.parseFloat(f64, t[i + 2].text) catch 0 else 0;
            if (x != @trunc(x) or x < 1 or x > 1e9) return cx.diags.fail(error.ParseError, word.line, "PROC MI: {s}= must be a positive integer", .{word.text});
            if (eq(word.text, "nbiter")) o.burn_in = @intFromFloat(x) else o.between = @intFromFloat(x);
            i += 3;
        } else if (valued and eq(word.text, "outest")) {
            i += 2;
            o.outest = try memberName(cx.arena, t, &i) orelse return cx.diags.fail(error.ParseError, word.line, "PROC MI: OUTEST= requires a data set name", .{});
            if (i < t.len and t[i].tag == .lparen) return gap(cx, word.line, "OUTEST= data set options are not implemented", .{});
        } else return gap(cx, word.line, "MCMC statement option {s} is not implemented", .{word.text});
    }
    return o;
}

pub const Random = struct {
    mt: [fns.MT_N]u32 = undefined,
    index: usize = fns.MT_N,

    pub fn init(seed: u32) Random {
        var r: Random = .{};
        fns.mtSeed(&r.mt, seed);
        return r;
    }
    fn uniform(self: *Random) f64 {
        return (@as(f64, @floatFromInt(fns.mtNext(&self.mt, &self.index))) + 0.5) / 4294967296.0;
    }
    pub fn normal(self: *Random) f64 {
        const radius = @sqrt(-2 * @log(self.uniform()));
        return radius * @cos(2 * std.math.pi * self.uniform());
    }
    /// Chi-square with `df` > 2, by Marsaglia and Tsang (2000).
    pub fn chiSquare(self: *Random, df: f64) f64 {
        const d = df / 2 - 1.0 / 3.0;
        const c = 1 / @sqrt(9 * d);
        while (true) {
            const z = self.normal();
            const root = 1 + c * z;
            if (root <= 0) continue;
            const v = root * root * root;
            if (@log(self.uniform()) < 0.5 * z * z + d - d * v + d * @log(v)) return 2 * d * v;
        }
    }
};

/// Lower Cholesky factor of the k*k matrix `m`, in place.
fn cholesky(m: []f64, k: usize) error{Singular}!void {
    for (0..k) |j| {
        const diagonal = m[j * k + j];
        var d = diagonal;
        for (0..j) |c| d -= m[j * k + c] * m[j * k + c];
        if (!(d > 1e-12 * diagonal)) return error.Singular;
        const root = @sqrt(d);
        m[j * k + j] = root;
        for (j + 1..k) |r| {
            var s = m[r * k + j];
            for (0..j) |c| s -= m[r * k + c] * m[j * k + c];
            m[r * k + j] = s / root;
        }
        for (0..j) |r| m[r * k + j] = 0;
    }
}

const Group = struct { observed: []const usize, missing: []const usize, rows: []const usize };

/// Data augmentation chain. `x` holds the completed data, `n` rows of `p` values.
pub const Chain = struct {
    p: usize,
    n: usize,
    x: []f64,
    groups: []const Group,
    mean: []f64,
    cov: []f64,
    random: Random,
    // Work areas
    swept: []f64,
    factor: []f64,
    bartlett: []f64,
    scaled: []f64,
    average: []f64,
    z: []f64,

    pub fn init(a: A, p: usize, rows: []const []const f64, mean: []const f64, cov: []const f64, seed: u32) !Chain {
        const x = try a.alloc(f64, rows.len * p);
        for (rows, 0..) |row, r| @memcpy(x[r * p ..][0..p], row);
        var groups: std.ArrayList(Group) = .empty;
        const done = try a.alloc(bool, rows.len);
        @memset(done, false);
        for (rows, 0..) |row, r| {
            if (done[r]) continue;
            var members: std.ArrayList(usize) = .empty;
            for (rows[r..], r..) |other, k| {
                const same = for (row, other) |u, v| {
                    if (std.math.isNan(u) != std.math.isNan(v)) break false;
                } else true;
                if (!same) continue;
                done[k] = true;
                try members.append(a, k);
            }
            var observed: std.ArrayList(usize) = .empty;
            var missing: std.ArrayList(usize) = .empty;
            for (row, 0..) |v, j| try (if (std.math.isNan(v)) &missing else &observed).append(a, j);
            if (missing.items.len > 0) try groups.append(a, .{ .observed = observed.items, .missing = missing.items, .rows = members.items });
        }
        return .{
            .p = p,
            .n = rows.len,
            .x = x,
            .groups = groups.items,
            .mean = try a.dupe(f64, mean),
            .cov = try a.dupe(f64, cov),
            .random = .init(seed),
            .swept = try a.alloc(f64, p * p),
            .factor = try a.alloc(f64, p * p),
            .bartlett = try a.alloc(f64, p * p),
            .scaled = try a.alloc(f64, p * p),
            .average = try a.alloc(f64, p),
            .z = try a.alloc(f64, p),
        };
    }

    /// I step: the missing values given the observed ones and the parameters.
    pub fn impute(self: *Chain) error{Singular}!void {
        const p = self.p;
        const m = self.swept;
        for (self.groups) |g| {
            // Sweeping the observed variables leaves the regression
            // coefficients in m[missing, observed] and the residual covariance
            // in m[missing, missing].
            @memcpy(m, self.cov);
            for (g.observed) |k| {
                const pivot = m[k * p + k];
                if (!(pivot > 1e-12 * self.cov[k * p + k])) return error.Singular;
                for (0..p) |i| if (i != k) {
                    const f = m[i * p + k] / pivot;
                    for (0..p) |j| if (j != k) {
                        m[i * p + j] -= f * m[k * p + j];
                    };
                    m[i * p + k] = f;
                };
                for (0..p) |j| if (j != k) {
                    m[k * p + j] /= pivot;
                };
                m[k * p + k] = -1 / pivot;
            }
            const q = g.missing.len;
            const l = self.factor[0 .. q * q];
            for (g.missing, 0..) |i, r| for (g.missing, 0..) |j, c| {
                l[r * q + c] = m[i * p + j];
            };
            try cholesky(l, q);
            for (g.rows) |row| {
                const values = self.x[row * p ..][0..p];
                for (0..q) |r| self.z[r] = self.random.normal();
                for (g.missing, 0..) |i, r| {
                    var v = self.mean[i];
                    for (g.observed) |k| v += m[i * p + k] * (values[k] - self.mean[k]);
                    for (0..r + 1) |c| v += l[r * q + c] * self.z[c];
                    values[i] = v;
                }
            }
        }
    }

    /// P step: the parameters given the completed data. With CSSCP = L L' and
    /// the Bartlett factor B of a Wishart(n-1, I) matrix, M = L inv(B)' gives
    /// Sigma = M M'.
    pub fn draw(self: *Chain) error{Singular}!void {
        const p = self.p;
        const n: f64 = @floatFromInt(self.n);
        @memset(self.average, 0);
        for (0..self.n) |r| for (self.average, self.x[r * p ..][0..p]) |*s, v| {
            s.* += v;
        };
        for (self.average) |*s| s.* /= n;
        const l = self.factor;
        @memset(l, 0);
        for (0..self.n) |r| {
            const row = self.x[r * p ..][0..p];
            for (0..p) |i| for (0..i + 1) |j| {
                l[i * p + j] += (row[i] - self.average[i]) * (row[j] - self.average[j]);
            };
        }
        try cholesky(l, p);
        const b = self.bartlett;
        for (0..p) |i| {
            for (0..i) |j| b[i * p + j] = self.random.normal();
            b[i * p + i] = @sqrt(self.random.chiSquare(n - 1 - @as(f64, @floatFromInt(i))));
        }
        // M B' = L, solved row by row.
        const m = self.scaled;
        for (0..p) |r| for (0..p) |c| {
            var s: f64 = if (c <= r) l[r * p + c] else 0;
            for (0..c) |k| s -= m[r * p + k] * b[c * p + k];
            m[r * p + c] = s / b[c * p + c];
        };
        for (self.z) |*z| z.* = self.random.normal();
        for (0..p) |i| {
            var shift: f64 = 0;
            for (0..p) |k| shift += m[i * p + k] * self.z[k];
            self.mean[i] = self.average[i] + shift / @sqrt(n);
            for (0..p) |j| {
                var s: f64 = 0;
                for (0..p) |k| s += m[i * p + k] * m[j * p + k];
                self.cov[i * p + j] = s;
            }
        }
    }
};

fn member(cx: proc.ProcCtx, name: []const u8, ty: ?[]const u8) !*Dataset {
    const ds = try cx.arena.create(Dataset);
    ds.* = Dataset.init(cx.arena, name);
    ds.ds_type = ty;
    const c = try ds.addColumn("_Imputation_", .num);
    ds.columns.items[c].label = "Imputation Number";
    return ds;
}

fn publish(cx: proc.ProcCtx, ds: *Dataset) !void {
    try cx.lib.put(ds.name, ds);
    try cx.diags.note(0, "The data set {s} has {d} observations and {d} variables.", .{ try lists.datasetName(cx.arena, ds), ds.rows.items.len, ds.columns.items.len });
}

fn parameterRows(a: A, ds: *Dataset, names: []const []const u8, imputation: Value, chain: Chain) !void {
    const p = chain.p;
    for (0..p + 1) |r| {
        const row = try a.alloc(Value, p + 3);
        row[0] = imputation;
        row[1] = .{ .str = if (r == 0) "PARM" else "COV" };
        row[2] = .{ .str = if (r == 0) "" else names[r - 1] };
        for (row[3..], 0..) |*v, j| v.* = .{ .num = if (r == 0) chain.mean[j] else chain.cov[(r - 1) * p + j] };
        try ds.appendRow(row);
    }
}

/// Imputes `nimpute` data sets and writes OUT= and OUTEST=.
pub fn run(cx: proc.ProcCtx, s: mi.Spec, options: Options, nimpute: usize, seed: u32) diag.Error!void {
    const a = cx.arena;
    const source = s.input.ds;
    if (!s.noprint) return gap(cx, 0, "the printed tables of an imputation are not implemented; use NOPRINT", .{});
    if (s.by_cols.len > 0 or s.frequency != null) return gap(cx, 0, "imputation with BY or FREQ is not implemented", .{});
    if (s.simple or s.em != null) return gap(cx, 0, "imputation with SIMPLE or an EM statement is not implemented", .{});
    const out_name = s.out orelse return gap(cx, 0, "imputation without OUT= is not implemented", .{});
    for ([_][]const u8{ "_Imputation_", "_TYPE_", "_NAME_" }) |name| if (source.indexOf(name) != null) return gap(cx, 0, "imputation of a data set with a variable named {s} is not verified", .{name});

    const selected = try mi.select(a, s, source.rows.items);
    if (selected.empty > 0) return gap(cx, 0, "imputation with an observation that has every analysis variable missing is not implemented", .{});
    const p = s.vars.len;
    if (selected.x.len < p + 3) return cx.diags.fail(error.ExecError, 0, "PROC MI: too few observations ({d}) to impute {d} variables", .{ selected.x.len, p });
    const start = mi.em(a, p, selected, start_iterations, 1e-4) catch |err| return singular(cx, err);
    if (!start.converged) return gap(cx, 0, "an EM algorithm that does not converge for the initial estimates is not implemented", .{});
    try cx.diags.warn(0, "PROC MI: the imputed values are random draws from the OpenSAS generator. They follow the MCMC method but are not the values that SAS draws from the same SEED=.", .{});

    const out = try member(cx, out_name, null);
    for (source.columns.items) |c| _ = try out.addColumnLike(c.name, c);
    const names = try a.alloc([]const u8, p);
    for (s.vars, names) |c, *name| name.* = source.columns.items[c].name;
    const est: ?*Dataset = if (options.outest) |name| try member(cx, name, "EST") else null;
    if (est) |ds| {
        for ([_][]const u8{ "_TYPE_", "_NAME_" }, [_]usize{ 8, 32 }) |name, len| {
            const c = try ds.addColumn(name, .char);
            ds.columns.items[c].len = len;
        }
        for (s.vars) |c| _ = try ds.addColumnLike(source.columns.items[c].name, source.columns.items[c]);
    }

    var chain = try Chain.init(a, p, selected.x, start.mean, start.cov, seed);
    for (0..nimpute) |number| {
        for (0..if (number == 0) options.burn_in else options.between) |_| {
            chain.impute() catch |err| return singular(cx, err);
            chain.draw() catch |err| return singular(cx, err);
        }
        chain.impute() catch |err| return singular(cx, err);
        const imputation: Value = .{ .num = @floatFromInt(number + 1) };
        for (source.rows.items, 0..) |row, r| {
            const copy = try a.alloc(Value, row.len + 1);
            copy[0] = imputation;
            @memcpy(copy[1..], row);
            for (s.vars, 0..) |c, j| copy[c + 1] = .{ .num = chain.x[r * p + j] };
            try out.appendRow(copy);
        }
        if (est) |ds| try parameterRows(a, ds, names, imputation, chain);
    }
    try publish(cx, out);
    if (est) |ds| try publish(cx, ds);
}

const start_iterations: usize = 200;

fn singular(cx: proc.ProcCtx, err: anyerror) diag.Error {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    return cx.diags.fail(error.ExecError, 0, "PROC MI: the covariance matrix of the analysis variables is singular", .{});
}

/// Completed data of an invented bivariate sample: y = 2 + 3x + e, with every
/// third y missing.
fn sampleRows(a: A, n: usize) ![]const []const f64 {
    var r: Random = .init(7);
    const rows = try a.alloc([]const f64, n);
    for (rows, 0..) |*row, i| {
        const v = try a.alloc(f64, 2);
        v[0] = r.normal();
        v[1] = if (i % 3 == 0) std.math.nan(f64) else 2 + 3 * v[0] + 0.5 * r.normal();
        row.* = v;
    }
    return rows;
}

test "chi-square draws have the mean and variance of the distribution" {
    var r: Random = .init(11);
    const count = 40000;
    var sum: f64 = 0;
    var squares: f64 = 0;
    for (0..count) |_| {
        const v = r.chiSquare(9);
        sum += v;
        squares += v * v;
    }
    const mean = sum / count;
    try std.testing.expectApproxEqAbs(9, mean, 0.1);
    try std.testing.expectApproxEqAbs(18, squares / count - mean * mean, 0.8);
}

test "the posterior of the chain has the regression, mean and spread of the data" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = 60;
    const rows = try sampleRows(a, n);
    const ones = try a.alloc(f64, n);
    @memset(ones, 1);
    const fit = try mi.em(a, 2, .{ .x = rows, .w = ones, .empty = 0 }, 200, 1e-8);
    var chain = try Chain.init(a, 2, rows, fit.mean, fit.cov, 42);
    const draws = 6000;
    var mean: [2]f64 = .{ 0, 0 };
    var square: f64 = 0;
    var slope: f64 = 0;
    var variance: f64 = 0;
    for (0..draws) |_| {
        try chain.impute();
        try chain.draw();
        for (&mean, chain.mean) |*s, v| s.* += v / draws;
        square += chain.mean[0] * chain.mean[0] / draws;
        slope += chain.cov[2] / chain.cov[0] / draws;
        variance += chain.cov[0] / draws;
    }
    try std.testing.expectApproxEqAbs(fit.mean[0], mean[0], 0.02);
    try std.testing.expectApproxEqAbs(fit.mean[1], mean[1], 0.05);
    try std.testing.expectApproxEqAbs(fit.cov[2] / fit.cov[0], slope, 0.02);
    // x is complete: Sigma_xx ~ CSS / chi-square(n - 2), with mean CSS / (n - 4), and
    // mu_x has variance E(Sigma_xx) / n.
    const css = fit.cov[0] * n;
    const expected = css / (n - 4);
    try std.testing.expectApproxEqRel(expected, variance, 0.03);
    try std.testing.expectApproxEqRel(expected / n, square - mean[0] * mean[0], 0.08);
    // Observed values never change.
    for (rows, 0..) |row, r| {
        try std.testing.expectEqual(row[0], chain.x[r * 2]);
        if (!std.math.isNan(row[1])) try std.testing.expectEqual(row[1], chain.x[r * 2 + 1]);
    }
}

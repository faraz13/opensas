//! Marginal Gaussian REML for REPEATED R-side structures: y = X b + e with one
//! covariance block per subject. S154 pp.6629,6694-6705 (likelihood, Newton
//! steps, CONVH) and Kenward & Roger (1997) for the adjusted covariance and
//! denominator DF. Blocks never exceed the repeated dimension, so the cost is
//! linear in subjects; no n by n matrix is formed.
//!
//! TYPE=UN is linear in its parameters. TOEPH and ARH(1) are not, so both the
//! Hessian and the Kenward-Roger bias term carry their second derivatives.
const std = @import("std");
const A = std.mem.Allocator;
const matrix = @import("mixed_fit_matrix.zig");
const Kind = @import("mixed_repeated.zig").Kind;

pub const Problem = struct {
    /// Row-major n by p, full column rank, rows grouped by subject.
    x: []const f64,
    y: []const f64,
    n: usize,
    p: usize,
    /// Row offsets of the subjects: subject i owns rows starts[i]..starts[i+1].
    starts: []const usize,
    /// Repeated position of each row, distinct within a subject.
    positions: []const usize,
    dimension: usize,
    kind: Kind,
};
pub const Options = struct { maxiter: usize = 50, maxfunc: usize = 150, convergence: f64 = 1e-8, absolute: bool = false };
pub const Status = enum { converged, max_iterations, max_evaluations, line_search_failed };
pub const Iteration = struct { evaluations: usize, objective: f64, criterion: ?f64 };
pub const Fit = struct {
    theta: []f64,
    beta: []f64,
    /// (X'V^-1 X)^-1
    phi: []f64,
    objective: f64,
    null_objective: f64,
    iterations: []const Iteration,
    status: Status,
    pd_h: bool,
    /// Asymptotic covariance of theta: twice the inverse observed Hessian.
    w: []f64,
};

pub fn parameterCount(kind: Kind, t: usize) usize {
    return switch (kind) {
        .un => t * (t + 1) / 2,
        .toeph => 2 * t - 1,
        .arh1 => if (t > 1) t + 1 else 1,
        else => unreachable,
    };
}
/// Row and column of packed lower-triangle element k, SAS order UN(1,1), UN(2,1)...
pub fn unElement(k: usize) [2]usize {
    var i: usize = 0;
    var first: usize = 0;
    while (first + i + 1 <= k) {
        first += i + 1;
        i += 1;
    }
    return .{ i, k - first };
}
fn correlation(kind: Kind, theta: []const f64, t: usize, lag: usize) f64 {
    if (lag == 0) return 1;
    return if (kind == .toeph) theta[t + lag - 1] else std.math.pow(f64, theta[t], @floatFromInt(lag));
}
fn element(kind: Kind, theta: []const f64, t: usize, i: usize, j: usize) f64 {
    const hi = @max(i, j);
    const lo = @min(i, j);
    if (kind == .un) return theta[hi * (hi + 1) / 2 + lo];
    return @sqrt(theta[i] * theta[j]) * correlation(kind, theta, t, hi - lo);
}
fn sigma(a: A, kind: Kind, theta: []const f64, t: usize) ![]f64 {
    const s = try a.alloc(f64, t * t);
    if (kind != .un) for (theta[0..t]) |v| if (!(v > 0)) return error.NotPositiveDefinite;
    for (0..t) |i| for (0..t) |j| {
        s[i * t + j] = element(kind, theta, t, i, j);
    };
    return s;
}
/// d Sigma / d theta_k, dense t by t.
fn firstDerivative(a: A, kind: Kind, theta: []const f64, t: usize, k: usize) ![]f64 {
    const d = try a.alloc(f64, t * t);
    @memset(d, 0);
    if (kind == .un) {
        const e = unElement(k);
        d[e[0] * t + e[1]] = 1;
        d[e[1] * t + e[0]] = 1;
        return d;
    }
    for (0..t) |i| for (0..t) |j| {
        const lag = @max(i, j) - @min(i, j);
        const scale = @sqrt(theta[i] * theta[j]);
        if (k < t) {
            d[i * t + j] = element(kind, theta, t, i, j) * touches(i, j, k) / (2 * theta[k]);
        } else if (kind == .toeph) {
            if (lag == k - t + 1) d[i * t + j] = scale;
        } else if (lag > 0) {
            const l: f64 = @floatFromInt(lag);
            d[i * t + j] = scale * l * std.math.pow(f64, theta[t], l - 1);
        }
    };
    return d;
}
fn touches(i: usize, j: usize, k: usize) f64 {
    return @as(f64, if (i == k) 1 else 0) + @as(f64, if (j == k) 1 else 0);
}
/// d2 Sigma / d theta_k d theta_l for the structures that are not linear.
fn secondDerivative(a: A, kind: Kind, theta: []const f64, t: usize, k: usize, l: usize, first: []const []const f64) ![]f64 {
    const d = try a.alloc(f64, t * t);
    @memset(d, 0);
    for (0..t) |i| for (0..t) |j| {
        const at = i * t + j;
        if (k < t and l < t) {
            const s = element(kind, theta, t, i, j);
            d[at] = s * touches(i, j, k) * touches(i, j, l) / (4 * theta[k] * theta[l]);
            if (k == l) d[at] -= s * touches(i, j, k) / (2 * theta[k] * theta[k]);
        } else if (k < t or l < t) {
            const variance = @min(k, l);
            d[at] = first[@max(k, l)][at] * touches(i, j, variance) / (2 * theta[variance]);
        } else if (kind == .arh1) {
            const lag: f64 = @floatFromInt(@max(i, j) - @min(i, j));
            if (lag >= 2) d[at] = @sqrt(theta[i] * theta[j]) * lag * (lag - 1) * std.math.pow(f64, theta[t], lag - 2);
        }
    };
    return d;
}

/// out(r by c) += left(r by m) * right(m by c)
fn addProduct(out: []f64, left: []const f64, right: []const f64, r: usize, m: usize, c: usize) void {
    for (0..r) |i| for (0..m) |k| {
        const v = left[i * m + k];
        if (v == 0) continue;
        for (out[i * c ..][0..c], right[k * c ..][0..c]) |*o, w| o.* += v * w;
    };
}
fn product(a: A, left: []const f64, right: []const f64, r: usize, m: usize, c: usize) ![]f64 {
    const out = try a.alloc(f64, r * c);
    @memset(out, 0);
    addProduct(out, left, right, r, m, c);
    return out;
}
fn restrict(a: A, full: []const f64, t: usize, positions: []const usize) ![]f64 {
    const m = positions.len;
    const out = try a.alloc(f64, m * m);
    for (positions, 0..) |r, i| for (positions, 0..) |c, j| {
        out[i * m + j] = full[r * t + c];
    };
    return out;
}

const Block = struct {
    first: usize,
    m: usize,
    vinv: []const f64, // m by m
    vix: []const f64, // V^-1 X, m by p
    e: []const f64, // V^-1 (y - X b)
};
const State = struct { objective: f64, beta: []f64, phi: []f64, blocks: []Block };

fn evaluate(a: A, pr: Problem, theta: []const f64) !State {
    const p = pr.p;
    const s = try sigma(a, pr.kind, theta, pr.dimension);
    _ = try matrix.inverse(a, s, pr.dimension); // the whole matrix must be positive definite
    const blocks = try a.alloc(Block, pr.starts.len - 1);
    const gram = try a.alloc(f64, p * p);
    @memset(gram, 0);
    const rhs = try a.alloc(f64, p);
    @memset(rhs, 0);
    var logdet: f64 = 0;
    for (blocks, pr.starts[0 .. pr.starts.len - 1], pr.starts[1..]) |*block, first, last| {
        const m = last - first;
        const v = try matrix.inverse(a, try restrict(a, s, pr.dimension, pr.positions[first..last]), m);
        logdet += v.logdet;
        const xi = pr.x[first * p .. last * p];
        const vix = try product(a, v.values, xi, m, m, p);
        for (0..m) |r| {
            for (0..p) |j| {
                const w = xi[r * p + j];
                if (w == 0) continue;
                for (gram[j * p ..][0..p], vix[r * p ..][0..p]) |*g, u| g.* += w * u;
            }
            for (rhs, vix[r * p ..][0..p]) |*g, u| g.* += u * pr.y[first + r];
        }
        block.* = .{ .first = first, .m = m, .vinv = v.values, .vix = vix, .e = undefined };
    }
    symmetrize(gram, p);
    const g = try matrix.inverse(a, gram, p);
    const beta = try matrix.vector(a, g.values, rhs, p);
    var quadratic: f64 = 0;
    for (blocks) |*block| {
        const r = try a.alloc(f64, block.m);
        for (r, 0..) |*v, i| {
            const row = block.first + i;
            v.* = pr.y[row] - matrix.dot(pr.x[row * p ..][0..p], beta);
        }
        block.e = try matrix.vector(a, block.vinv, r, block.m);
        quadratic += matrix.dot(r, block.e);
    }
    const df: f64 = @floatFromInt(pr.n - p);
    return .{ .objective = df * @log(2 * std.math.pi) + logdet + g.logdet + quadratic, .beta = beta, .phi = g.values, .blocks = blocks };
}
fn symmetrize(m: []f64, n: usize) void {
    for (0..n) |i| for (0..i) |j| {
        const v = (m[i * n + j] + m[j * n + i]) / 2;
        m[i * n + j] = v;
        m[j * n + i] = v;
    };
}

/// First derivatives of Sigma, and the second ones unless the structure is linear.
const Slopes = struct { first: []const []const f64, second: ?[]const []const f64 };
fn slopes(a: A, pr: Problem, theta: []const f64) !Slopes {
    const q = theta.len;
    const first = try a.alloc([]const f64, q);
    for (first, 0..) |*d, k| d.* = try firstDerivative(a, pr.kind, theta, pr.dimension, k);
    if (pr.kind == .un) return .{ .first = first, .second = null };
    const second = try a.alloc([]const f64, q * q);
    for (0..q) |k| for (0..q) |l| {
        second[k * q + l] = try secondDerivative(a, pr.kind, theta, pr.dimension, k, l, first);
    };
    return .{ .first = first, .second = second };
}
const Derivatives = struct { gradient: []f64, hessian: []f64 };
/// Gradient and observed Hessian of the -2 restricted log likelihood.
fn derivatives(a: A, pr: Problem, s: State, d: Slopes) !Derivatives {
    const q = d.first.len;
    const p = pr.p;
    const gradient = try a.alloc(f64, q);
    @memset(gradient, 0);
    const hessian = try a.alloc(f64, q * q);
    @memset(hessian, 0);
    // S_k = X'V^-1 V_k V^-1 X and u_k = X'V^-1 V_k V^-1 r, summed over subjects.
    const sk = try a.alloc([]f64, q);
    const uk = try a.alloc([]f64, q);
    for (sk, uk) |*m, *v| {
        m.* = try a.alloc(f64, p * p);
        @memset(m.*, 0);
        v.* = try a.alloc(f64, p);
        @memset(v.*, 0);
    }
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    for (s.blocks) |b| {
        _ = scratch.reset(.retain_capacity);
        const t = scratch.allocator();
        const m = b.m;
        const position = pr.positions[b.first..][0..m];
        // hat = V^-1 X Phi X' V^-1, the part of V^-1 that P removes.
        const half = try product(t, b.vix, s.phi, m, p, p);
        const hat = try t.alloc(f64, m * m);
        for (0..m) |i| for (0..m) |j| {
            hat[i * m + j] = matrix.dot(half[i * p ..][0..p], b.vix[j * p ..][0..p]);
        };
        const vc = try t.alloc([]f64, q); // V_k V^-1
        const vh = try t.alloc([]f64, q); // V_k hat
        const ve = try t.alloc([]f64, q); // V_k e
        const cve = try t.alloc([]f64, q); // V^-1 V_k e
        for (0..q) |k| {
            const v = try restrict(t, d.first[k], pr.dimension, position);
            vc[k] = try product(t, v, b.vinv, m, m, m);
            vh[k] = try product(t, v, hat, m, m, m);
            ve[k] = try matrix.vector(t, v, b.e, m);
            cve[k] = try matrix.vector(t, b.vinv, ve[k], m);
            for (0..m) |i| gradient[k] += vc[k][i * m + i] - vh[k][i * m + i];
            gradient[k] -= matrix.dot(b.e, ve[k]);
            const vx = try product(t, v, b.vix, m, m, p);
            for (0..m) |i| for (0..p) |c| {
                const w = b.vix[i * p + c];
                if (w == 0) continue;
                for (sk[k][c * p ..][0..p], vx[i * p ..][0..p]) |*o, u| o.* += w * u;
            };
            for (0..m) |i| for (uk[k], b.vix[i * p ..][0..p]) |*o, u| {
                o.* += u * ve[k][i];
            };
        }
        for (0..q) |k| for (0..k + 1) |l| {
            var v = -matrix.traceProduct(vc[k], vc[l], m) + 2 * matrix.traceProduct(vc[k], vh[l], m);
            v += 2 * matrix.dot(ve[k], cve[l]);
            if (d.second) |second| {
                const vkl = try restrict(t, second[k * q + l], pr.dimension, position);
                v += matrix.traceProduct(vkl, b.vinv, m) - matrix.traceProduct(vkl, hat, m);
                v -= matrix.dot(b.e, try matrix.vector(t, vkl, b.e, m));
            }
            hessian[k * q + l] += v;
        };
    }
    const ps = try a.alloc([]f64, q);
    for (ps, sk) |*o, m| o.* = try matrix.multiply(a, s.phi, m, p);
    for (0..q) |k| for (0..k + 1) |l| {
        const u = try matrix.vector(a, s.phi, uk[l], p);
        hessian[k * q + l] += -matrix.traceProduct(ps[k], ps[l], p) - 2 * matrix.dot(uk[k], u);
        hessian[l * q + k] = hessian[k * q + l];
    };
    return .{ .gradient = gradient, .hessian = hessian };
}

/// MIVQUE(0) for the unstructured parameters: one scoring step from V = I.
/// TOEPH and ARH(1) start from its variances and mean correlations by lag.
/// ponytail: SAS documents MIVQUE0 starts only for structures linear in theta,
/// so the iteration history of TOEPH and ARH(1) can differ from SAS; the
/// converged estimates cannot.
fn starting(a: A, pr: Problem) !struct { theta: []f64, objective: f64 } {
    const t = pr.dimension;
    const p = pr.p;
    const q = t * (t + 1) / 2;
    const identity = try a.alloc(f64, q);
    @memset(identity, 0);
    for (0..t) |i| identity[i * (i + 1) / 2 + i] = 1;
    var unstructured = pr;
    unstructured.kind = .un;
    const ols = try evaluate(a, unstructured, identity);
    const df: f64 = @floatFromInt(pr.n - p);
    var sse: f64 = 0;
    for (ols.blocks) |b| sse += matrix.dot(b.e, b.e);
    if (!(sse > 0)) return error.DegenerateResponse;
    // -2 REML of the independent-errors model, the row for iteration zero.
    const at_one = ols.objective - sse;
    const objective = at_one + df + df * @log(sse / df);
    const d = try derivatives(a, unstructured, ols, try slopes(a, unstructured, identity));
    // At V = I: gradient = tr(M V_k) - r'V_k r. Rebuild the expected
    // information tr(M V_k M V_l) and r'V_k r from the same sufficient sums.
    const info = try a.alloc(f64, q * q);
    const rhs = try a.alloc(f64, q);
    @memset(rhs, 0);
    const quad = try a.alloc(f64, q * q);
    @memset(quad, 0);
    const uk = try a.alloc([]f64, q);
    for (uk) |*u| {
        u.* = try a.alloc(f64, p);
        @memset(u.*, 0);
    }
    for (ols.blocks) |b| {
        const place = pr.positions[b.first..][0..b.m];
        for (0..q) |k| {
            const e = unElement(k);
            const i = std.mem.indexOfScalar(usize, place, e[0]) orelse continue;
            const j = std.mem.indexOfScalar(usize, place, e[1]) orelse continue;
            const twice: f64 = if (i == j) 1 else 2;
            rhs[k] += twice * b.e[i] * b.e[j];
            for (uk[k], b.vix[i * p ..][0..p], b.vix[j * p ..][0..p]) |*u, xi, xj| {
                u.* += xi * b.e[j] + if (i == j) @as(f64, 0) else xj * b.e[i];
            }
        }
        for (0..q) |k| for (0..q) |l| {
            // e'V_k V_l e at V = I
            const ek = unElement(k);
            const el = unElement(l);
            quad[k * q + l] += crossQuadratic(place, b.e, ek, el);
        };
    }
    for (0..q) |k| for (0..q) |l| {
        const u = try matrix.vector(a, ols.phi, uk[l], p);
        // hessian = -E + 2 (quad - u_k' Phi u_l), so E is its remainder.
        info[k * q + l] = -d.hessian[k * q + l] + 2 * (quad[k * q + l] - matrix.dot(uk[k], u));
    };
    symmetrize(info, q);
    const inverse = matrix.inverse(a, info, q) catch |err| return switch (err) {
        // Two repeated positions that no subject has together.
        error.NotPositiveDefinite => error.UnidentifiedCovariance,
        else => err,
    };
    const un = try matrix.vector(a, inverse.values, rhs, q);
    for (0..t) |i| {
        const v = &un[i * (i + 1) / 2 + i];
        if (!(v.* > 0)) v.* = sse / df;
    }
    // Shrink the covariances until the start is feasible.
    for (0..60) |_| {
        if (matrix.inverse(a, try sigma(a, .un, un, t), t)) |_| break else |err| if (err != error.NotPositiveDefinite) return err;
        for (un, 0..) |*v, k| {
            const e = unElement(k);
            if (e[0] != e[1]) v.* *= 0.9;
        }
    }
    if (pr.kind == .un) return .{ .theta = un, .objective = objective };
    const theta = try a.alloc(f64, parameterCount(pr.kind, t));
    for (0..t) |i| theta[i] = un[i * (i + 1) / 2 + i];
    var lag: usize = 1;
    while (t + lag - 1 < theta.len) : (lag += 1) {
        var sum: f64 = 0;
        for (lag..t) |i| sum += un[i * (i + 1) / 2 + i - lag] / @sqrt(theta[i] * theta[i - lag]);
        theta[t + lag - 1] = sum / @as(f64, @floatFromInt(t - lag));
    }
    for (0..60) |_| {
        if (matrix.inverse(a, try sigma(a, pr.kind, theta, t), t)) |_| break else |err| if (err != error.NotPositiveDefinite) return err;
        for (theta[t..]) |*r| r.* *= 0.9;
    }
    return .{ .theta = theta, .objective = objective };
}
fn crossQuadratic(place: []const usize, e: []const f64, k: [2]usize, l: [2]usize) f64 {
    // V_k e has e[j] at i and e[i] at j; the product pairs equal positions.
    var sum: f64 = 0;
    const ki = std.mem.indexOfScalar(usize, place, k[0]) orelse return 0;
    const kj = std.mem.indexOfScalar(usize, place, k[1]) orelse return 0;
    const li = std.mem.indexOfScalar(usize, place, l[0]) orelse return 0;
    const lj = std.mem.indexOfScalar(usize, place, l[1]) orelse return 0;
    const left = [2][2]usize{ .{ ki, kj }, .{ kj, ki } };
    const right = [2][2]usize{ .{ li, lj }, .{ lj, li } };
    for (left[0..if (ki == kj) 1 else 2]) |u| for (right[0..if (li == lj) 1 else 2]) |v| {
        if (u[0] == v[0]) sum += e[u[1]] * e[v[1]];
    };
    return sum;
}

pub fn fit(a: A, pr: Problem, options: Options) !Fit {
    if (pr.n <= pr.p or pr.p == 0 or pr.x.len != pr.n * pr.p or pr.y.len != pr.n or pr.positions.len != pr.n or pr.starts.len < 2) return error.InvalidInput;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const start = try starting(arena.allocator(), pr);
    const q = start.theta.len;
    const theta = try a.dupe(f64, start.theta);
    var history: std.ArrayList(Iteration) = .empty;
    try history.append(a, .{ .evaluations = 1, .objective = start.objective, .criterion = null });
    const null_objective = start.objective;
    var state_arena = std.heap.ArenaAllocator.init(a);
    defer state_arena.deinit();
    var current = try evaluate(state_arena.allocator(), pr, theta);
    const constant = @as(f64, @floatFromInt(pr.n - pr.p)) * @log(2 * std.math.pi);
    var evaluations: usize = 1; // since the last history row
    var total: usize = 2;
    var status: Status = .max_iterations;
    var pd_h = false;
    var w: []f64 = &.{};
    var iteration: usize = 1;
    while (true) : (iteration += 1) {
        _ = arena.reset(.retain_capacity);
        const t = arena.allocator();
        const d = try derivatives(t, pr, current, try slopes(t, pr, theta));
        const inverse: ?matrix.Inverse = matrix.inverse(t, d.hessian, q) catch |err| switch (err) {
            error.NotPositiveDefinite => null,
            else => return err,
        };
        pd_h = inverse != null;
        const decrement = if (inverse) |inv| matrix.dot(d.gradient, try matrix.vector(t, inv.values, d.gradient, q)) else matrix.dot(d.gradient, d.gradient);
        const criterion = decrement / if (options.absolute) @as(f64, 1) else @max(1e-100, @abs(current.objective - constant));
        try history.append(a, .{ .evaluations = evaluations, .objective = current.objective, .criterion = criterion });
        evaluations = 0;
        if (pd_h and criterion < options.convergence) {
            status = .converged;
            w = try a.alloc(f64, q * q);
            for (w, inverse.?.values) |*o, v| o.* = 2 * v;
            break;
        }
        if (iteration > options.maxiter) break;
        const direction = if (inverse) |inv| try matrix.vector(t, inv.values, d.gradient, q) else try ridgeStep(t, d, q);
        var length: f64 = 1;
        const trial = try t.alloc(f64, q);
        const accepted = for (0..40) |_| {
            if (total >= options.maxfunc) break false;
            for (trial, theta, direction) |*v, old, s| v.* = old - length * s;
            length /= 2;
            var trial_arena = std.heap.ArenaAllocator.init(a);
            evaluations += 1;
            total += 1;
            const candidate = evaluate(trial_arena.allocator(), pr, trial) catch |err| {
                trial_arena.deinit();
                if (err == error.NotPositiveDefinite) continue;
                return err;
            };
            if (candidate.objective <= current.objective) {
                state_arena.deinit();
                state_arena = trial_arena;
                current = candidate;
                @memcpy(theta, trial);
                break true;
            }
            trial_arena.deinit();
        } else false;
        if (!accepted) {
            status = if (total >= options.maxfunc) .max_evaluations else .line_search_failed;
            break;
        }
    }
    return .{ .theta = theta, .beta = try a.dupe(f64, current.beta), .phi = try a.dupe(f64, current.phi), .objective = current.objective, .null_objective = null_objective, .iterations = history.items, .status = status, .pd_h = pd_h, .w = w };
}
/// Newton direction with the smallest tried ridge that makes the Hessian
/// positive definite. The ridge is relative to each parameter's own curvature.
fn ridgeStep(a: A, d: Derivatives, q: usize) ![]f64 {
    var ridge: f64 = 1e-3;
    for (0..40) |_| {
        const h = try a.dupe(f64, d.hessian);
        for (0..q) |k| h[k * q + k] += ridge * @max(1e-12, @abs(d.hessian[k * q + k]));
        if (matrix.inverse(a, h, q)) |inv| return matrix.vector(a, inv.values, d.gradient, q) else |err| if (err != error.NotPositiveDefinite) return err;
        ridge *= 4;
    }
    return error.NotPositiveDefinite;
}

/// Quantities for denominator DF and the Kenward-Roger covariance.
pub const Small = struct {
    p: usize,
    q: usize,
    phi: []const f64,
    /// Phi_A, equation (5) of Kenward and Roger.
    adjusted: []const f64,
    w: []const f64,
    /// Phi S_k Phi for each covariance parameter: -d Phi / d theta_k reversed in sign.
    slopes: []const []const f64,
};
pub fn small(a: A, pr: Problem, f: Fit) !Small {
    if (f.status != .converged) return error.InvalidInput;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const p = pr.p;
    const q = f.theta.len;
    const s = try evaluate(t, pr, f.theta);
    const d = try slopes(t, pr, f.theta);
    const sk = try t.alloc([]f64, q);
    for (sk) |*m| {
        m.* = try t.alloc(f64, p * p);
        @memset(m.*, 0);
    }
    const lambda = try t.alloc(f64, p * p); // sum W_kl (Q_kl - P_k Phi P_l - R_kl / 4)
    @memset(lambda, 0);
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    for (s.blocks) |b| {
        _ = scratch.reset(.retain_capacity);
        const c = scratch.allocator();
        const m = b.m;
        const position = pr.positions[b.first..][0..m];
        const v = try c.alloc([]f64, q);
        for (v, 0..) |*o, k| {
            o.* = try restrict(c, d.first[k], pr.dimension, position);
            addCongruence(sk[k], b.vix, try product(c, o.*, b.vix, m, m, p), m, p);
        }
        // Everything between X'V^-1 and V^-1 X is m by m, so sum over k,l there.
        const middle = try c.alloc(f64, m * m);
        @memset(middle, 0);
        for (0..q) |k| {
            const mixed = try c.alloc(f64, m * m);
            @memset(mixed, 0);
            for (0..q) |l| for (mixed, v[l]) |*o, u| {
                o.* += f.w[k * q + l] * u;
            };
            addProduct(middle, try product(c, v[k], b.vinv, m, m, m), mixed, m, m, m);
            if (d.second) |second| for (0..q) |l| for (middle, try restrict(c, second[k * q + l], pr.dimension, position)) |*o, u| {
                o.* -= f.w[k * q + l] * u / 4;
            };
        }
        addCongruence(lambda, b.vix, try product(c, middle, b.vix, m, m, p), m, p);
    }
    const out = try a.alloc([]const f64, q);
    for (sk, out) |m, *o| o.* = try matrix.multiply(a, try matrix.multiply(t, s.phi, m, p), s.phi, p);
    // Phi_A = Phi + 2 Phi Lambda Phi, with Phi P_k Phi P_l Phi from the slopes.
    const adjusted = try a.alloc(f64, p * p);
    const correction = try matrix.multiply(t, try matrix.multiply(t, s.phi, lambda, p), s.phi, p);
    for (adjusted, s.phi, correction) |*o, u, v| o.* = u + 2 * v;
    for (0..q) |k| {
        const mixed = try t.alloc(f64, p * p);
        @memset(mixed, 0);
        for (0..q) |l| for (mixed, sk[l]) |*o, u| {
            o.* += f.w[k * q + l] * u;
        };
        const term = try matrix.multiply(t, try matrix.multiply(t, out[k], mixed, p), s.phi, p);
        for (adjusted, term) |*o, u| o.* -= 2 * u;
    }
    symmetrize(adjusted, p);
    return .{ .p = p, .q = q, .phi = try a.dupe(f64, s.phi), .adjusted = adjusted, .w = f.w, .slopes = out };
}
/// out += left' * right for m by p factors.
fn addCongruence(out: []f64, left: []const f64, right: []const f64, m: usize, p: usize) void {
    for (0..m) |i| for (0..p) |c| {
        const w = left[i * p + c];
        if (w == 0) continue;
        for (out[c * p ..][0..p], right[i * p ..][0..p]) |*o, u| o.* += w * u;
    };
}
fn quadraticForm(m: []const f64, l: []const f64, p: usize) f64 {
    var sum: f64 = 0;
    for (l, 0..) |v, i| {
        if (v != 0) sum += v * matrix.dot(m[i * p ..][0..p], l);
    }
    return sum;
}
/// Satterthwaite DF of one contrast; Kenward-Roger gives the same value, with
/// F scale one, when the hypothesis has a single row.
pub fn contrastDF(a: A, s: Small, l: []const f64) !f64 {
    const variance = quadraticForm(s.phi, l, s.p);
    const g = try a.alloc(f64, s.q);
    defer a.free(g);
    for (g, s.slopes) |*v, m| v.* = quadraticForm(m, l, s.p);
    const spread = quadraticForm(s.w, g, s.q);
    if (!(variance > 0) or !(spread > 0)) return error.NumericalDomain;
    return 2 * variance * variance / spread;
}
pub const Test = struct { rows: usize, df: f64, f: f64 };
/// Kenward-Roger F for full-row-rank L (rows by p) against zero.
pub fn kenwardRoger(a: A, s: Small, l: []const f64, rows: usize, beta: []const f64) !Test {
    const p = s.p;
    const lp = try product(a, l, s.phi, rows, p, p);
    const inner = try a.alloc(f64, rows * rows);
    const adjusted = try a.alloc(f64, rows * rows);
    const la = try product(a, l, s.adjusted, rows, p, p);
    for (0..rows) |i| for (0..rows) |j| {
        inner[i * rows + j] = matrix.dot(lp[i * p ..][0..p], l[j * p ..][0..p]);
        adjusted[i * rows + j] = matrix.dot(la[i * p ..][0..p], l[j * p ..][0..p]);
    };
    symmetrize(inner, rows);
    symmetrize(adjusted, rows);
    const inv = try matrix.inverse(a, inner, rows);
    const m = try a.alloc([]f64, s.q);
    const trace = try a.alloc(f64, s.q);
    for (m, trace, s.slopes) |*o, *tr, slope| {
        const ls = try product(a, l, slope, rows, p, p);
        const lsl = try a.alloc(f64, rows * rows);
        for (0..rows) |i| for (0..rows) |j| {
            lsl[i * rows + j] = matrix.dot(ls[i * p ..][0..p], l[j * p ..][0..p]);
        };
        o.* = try matrix.multiply(a, inv.values, lsl, rows);
        tr.* = 0;
        for (0..rows) |i| tr.* += o.*[i * rows + i];
    }
    var a1: f64 = 0;
    var a2: f64 = 0;
    for (0..s.q) |k| for (0..s.q) |h| {
        a1 += s.w[k * s.q + h] * trace[k] * trace[h];
        a2 += s.w[k * s.q + h] * matrix.traceProduct(m[k], m[h], rows);
    };
    const effect = try a.alloc(f64, rows);
    for (effect, 0..) |*v, i| v.* = matrix.dot(l[i * p ..][0..p], beta);
    const wald = matrix.dot(effect, try matrix.vector(a, (try matrix.inverse(a, adjusted, rows)).values, effect, rows));
    const n: f64 = @floatFromInt(rows);
    const b = (a1 + 6 * a2) / (2 * n);
    const g = ((n + 1) * a1 - (n + 4) * a2) / ((n + 2) * a2);
    const scale = 3 * n + 2 * (1 - g);
    const c1 = g / scale;
    const c2 = (n - g) / scale;
    const c3 = (n + 2 - g) / scale;
    const mean = 1 / (1 - a2 / n);
    const variance = (2 / n) * (1 + c1 * b) / ((1 - c2 * b) * (1 - c2 * b) * (1 - c3 * b));
    const rho = variance / (2 * mean * mean);
    const df = 4 + (n + 2) / (n * rho - 1);
    const lambda = df / (mean * (df - 2));
    if (!std.math.isFinite(df) or !(df > 0) or !std.math.isFinite(lambda)) return error.NumericalDomain;
    return .{ .rows = rows, .df = df, .f = lambda * wald / n };
}

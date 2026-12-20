include("batch.jl")

# Interpolate the continuation derivative, never extrapolate a truncated policy.
function marginal(grid, nextq, k)
    first(grid) <= k <= last(grid) || error("capital outside grid")
    j = min(searchsortedlast(grid, k), length(grid)-1)
    w = (k-grid[j])/(grid[j+1]-grid[j])
    return (1-w)*nextq[j]+w*nextq[j+1]
end

function policy(p, grid, nextq, k)
    operating = k*(p.a-p.b*k/2)
    base = p.decay*k
    # Solve I + phi*I^2/2 <= operating + limit, avoiding cancellation.
    funds = operating + p.limit
    ceiling = isinf(funds) ? Inf : 2*funds/(1+sqrt(1+2*p.phi*funds))
    lo, hi = 0., min(ceiling, last(grid)-base)
    future(x) = p.beta*marginal(grid, nextq, base+x)
    iterations = 0
    if future(lo) <= 1
        x = 0.
    elseif future(hi) >= 1+p.phi*hi
        hi == ceiling || error("artificial capital boundary binds")
        x = hi
    else
        while hi-lo > p.tol
            iterations += 1
            iterations <= p.maxiter || error("failed investment root")
            mid = (lo+hi)/2
            if future(mid) > 1+p.phi*mid
                lo = mid
            else
                hi = mid
            end
        end
        x = (lo+hi)/2
    end
    r = future(x)
    λ = x == ceiling ? max(0., r/(1+p.phi*x)-1) : 0.
    μ = x == 0 ? max(0., 1-r) : 0.
    q = (1+λ)*(p.a-p.b*k)+p.decay*r
    adjustment = p.phi*x^2/2
    net = x == ceiling ? -p.limit : operating-x-adjustment
    err = max(abs(r+μ-(1+λ)*(1+p.phi*x)), -net-p.limit,
              λ == 0 ? 0. : abs(λ*(net+p.limit)))
    return (; x, endk=base+x, q, λ, μ, operating, adjustment, net, iterations, err)
end

function path(p, grid, k)
    n = p.years
    # Bellman envelope equations backward, actual financing and investment forward.
    q = fill(p.salvage, length(grid), n+1)
    maxiter, grid_error = 0, 0.
    for t in n:-1:1
        nextq = view(q, :, t+1)
        for j in eachindex(grid)
            u = policy(p, grid, nextq, grid[j])
            q[j,t] = u.q
            maxiter = max(maxiter, u.iterations)
            grid_error = max(grid_error, u.err)
        end
        issorted(view(q, :, t), rev=true) || error("lost concavity")
    end
    rows = zeros(n, 12)
    for t in 1:n
        u = policy(p, grid, view(q, :, t+1), k)
        maxiter = max(maxiter, u.iterations)
        grid_error = max(grid_error, u.err)
        rows[t,:] .= (t-1, k, u.x, u.endk, u.operating, u.adjustment, max(u.net,0.),
                      max(-u.net,0.), u.net, u.q, u.λ, u.μ)
        k = u.endk
    end
    v = p.salvage*k
    for t in n:-1:1
        v = rows[t,9]+p.beta*v
        rows[t,9] = v
    end
    return (; maxiter, grid_error, path=collect(eachrow(rows)))
end

function solve(p)
    out = []
    for c in p.cases, n in p.intervals
        params = (; a=Float64(c.productivity), b=Float64(p.curvature), decay=1-Float64(p.depreciation),
                   phi=Float64(p.adjustment), beta=Float64(p.beta), salvage=Float64(p.salvage),
                   limit=isnothing(c.limit) ? Inf : Float64(c.limit), years=Int(p.years),
                   tol=Float64(p.root_tol), maxiter=Int(p.max_iter))
        # Young firms have rapidly changing liquidity premia at low capital.
        grid = Float64(p.max_capital) .* range(0., 1., length=n+1).^Int(p.grid_power)
        result = path(params, grid, Float64(c.capital))
        push!(out, (; name=c.name, intervals=n, result...))
    end
    return out
end

batch(solve, "ce.investment.v1")

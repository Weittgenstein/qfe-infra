include("batch.jl")

# Rows are asset nodes and columns are current labor states.
function vfi(a, cash, β, P, tol)
    n = length(a)
    v = zeros(n, 2)
    policy = similar(v)
    next = similar(v)
    for it in 1:3000
        ev = β .* (v * P')
        for z in 1:2
            j = 1
            for i in 1:n
                # Concavity and increasing differences permit a monotone search.
                best = log(cash[i,z]-a[j]) + ev[j,z]
                while j < n && a[j+1] < cash[i,z]
                    alt = log(cash[i,z]-a[j+1]) + ev[j+1,z]
                    alt <= best && break
                    j += 1
                    best = alt
                end
                policy[i,z] = a[j]
                next[i,z] = best
            end
        end
        maximum(abs, next-v) < tol && return policy, next, it
        v, next = next, v
    end
    error("VFI failed")
end

function egm(a, cash, β, R, P, tol)
    c = cash .- a[1]
    next = similar(c)
    for it in 1:3000
        # Invert marginal utility at tomorrow's asset nodes to obtain today's resources.
        resources = a .+ 1 ./ (β*R .* ((1 ./ c) * P'))
        for z in 1:2
            j = 1
            for i in eachindex(a)
                x = cash[i,z]
                while j < length(a) && resources[j+1,z] <= x
                    j += 1
                end
                saving = a[j]
                if j < length(a) && x > resources[j,z]
                    weight = (x-resources[j,z])/(resources[j+1,z]-resources[j,z])
                    saving += weight*(a[j+1]-a[j])
                end
                next[i,z] = x-saving
            end
        end
        maximum(abs, next-c) < tol && return clamp.(cash-next, a[1], a[end]), it
        c, next = next, c
    end
    error("EGM failed")
end

function lottery(a, policy)
    lo = clamp.(searchsortedlast.(Ref(a), policy), 1, length(a)-1)
    w = (policy .- a[lo]) ./ (a[lo .+ 1] .- a[lo])
    lo, w
end

function stationary(lo, w, P, tol)
    mass = fill(1/length(lo), size(lo))
    next = similar(mass)
    for it in 1:20000
        fill!(next, 0.)
        for z in 1:2, i in axes(lo,1), y in 1:2
            flow = mass[i,z]*P[z,y]
            j = lo[i,z]
            next[j,y] += flow*(1-w[i,z])
            next[j+1,y] += flow*w[i,z]
        end
        sum(abs, next-mass) < tol && return next, it
        mass, next = next, mass
    end
    error("stationary iteration failed")
end

function evaluate(c, lo, w, β, P, tol)
    u = log.(c)
    v = copy(u)
    next = similar(v)
    for it in 1:3000
        ev = β .* (v * P')
        for z in 1:2, i in axes(v,1)
            j = lo[i,z]
            next[i,z] = u[i,z] + (1-w[i,z])*ev[j,z] + w[i,z]*ev[j+1,z]
        end
        maximum(abs, next-v) < tol && return next
        v, next = next, v
    end
    error("policy evaluation failed")
end

function equilibrium(p, grid, method)
    a = Float64.(grid.assets)
    z = Float64.(grid.efficiency)
    P = [Float64(p.transition[i][j]) for i in 1:2, j in 1:2]
    α, β, δ = p.alpha, p.beta, p.delta
    function household(k, report=false)
        r = α*k^(α-1) - δ
        wage = (1-α)*k^α
        cash = (1+r).*a .+ wage.*z'
        if method == "vfi"
            policy, v, it = vfi(a, cash, β, P, p.tol)
        else
            policy, it = egm(a, cash, β, 1+r, P, p.tol)
        end
        lo, w = lottery(a, policy)
        mass, steps = stationary(lo, w, P, p.mass_tol)
        supply = sum(mass .* a)
        report || return supply-k
        if method == "egm"
            v = evaluate(cash-policy, lo, w, β, P, p.tol)
        end
        rows = [(i, j, policy[i,j], v[i,j], mass[i,j]) for i in eachindex(a) for j in 1:2]
        (; k, r, wage, supply, rows, iterations=it, mass_iterations=steps)
    end
    low, high = p.bracket
    gl, gh = household(low), household(high)
    gl > 0 > gh || error("missing capital bracket")
    for it in 1:60
        k = (low+high)/2
        g = household(k)
        if g > 0
            low, gl = k, g
        else
            high, gh = k, g
        end
        if high-low < p.root_tol
            best = abs(gl) < abs(gh) ? low : high
            return (; grid=grid.name, method, low, high, gl, gh, root_steps=it, household(best, true)...)
        end
    end
    error("market clearing failed")
end

function solve(p)
    [equilibrium(p, g, m) for g in p.grids for m in g.methods]
end

batch(solve, "ce.households.v1")

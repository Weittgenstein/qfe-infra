include("batch.jl")

# All actions specify observable next capital, face and liquidity. A lender
# advances the discounted expected recovery under next year's optimal policy.
function backward(states, z, transition, width, years, β, decay, φ, b, salvage, fixed, taxrate, fee, exit, haircut, limit, step)
    count, regimes = length(states), length(z)
    value, paid, proceeds = (zeros(count, regimes, years) for _ in 1:3)
    decision = fill(-1, count, regimes, years)
    for t in years:-1:1, j in 1:regimes
        future = zeros(count)
        if t < years
            for r in 1:regimes
                future .+= β*transition[j,r] .* view(value, :, r, t+1)
                proceeds[:,j,t] .+= β*transition[j,r] .* view(paid, :, r, t+1)
            end
        end
        for (idx, (k, debt, cash)) in enumerate(states)
            op = k*(z[j]-b*k/2)-fixed
            funds = cash+op-taxrate*max(0.,op)-debt
            best = exit ? max(haircut*k+cash-debt, 0.) : -Inf
            choice = -1
            if t == years
                # With no further operation, one extra unit costs at least
                # one today and is worth only beta * salvage tomorrow.
                v = funds+β*salvage*decay*k
                if funds >= -limit-1e-12 && v > best
                    best, choice = v, 0
                end
            else
                first = max(0, ceil(Int, (decay*k-1e-12)/step))*width+1
                for y in first:count
                    nk, face, save = states[y]
                    inv = max(0., nk-decay*k)
                    net = funds+proceeds[y,j,t]-save-fee*face-inv*(1+φ*inv/2)
                    if net >= -limit-1e-12 && net+future[y] > best
                        best, choice = net+future[y], y
                    end
                end
            end
            isfinite(best) || error("No feasible action")
            value[idx,j,t] = best
            paid[idx,j,t] = choice < 0 ? min(haircut*k+cash, debt) : debt
            decision[idx,j,t] = choice
        end
    end

    return value, paid, proceeds, decision
end

function solve_grid(p, c, n)
    β, decay = Float64(p.beta), 1-Float64(p.depreciation)
    φ, b, salvage = Float64(p.adjustment), Float64(p.curvature), Float64(p.salvage)
    fixed, taxrate, fee = Float64(c.fixed), Float64(c.tax), Float64(c.fee)
    exit, haircut, limit = Bool(c.exit), Float64(c.recovery), Float64(c.limit)
    k0, step = Float64(p.capital), Float64(p.upper)/n
    years = Int(c.years)
    z = Float64.(c.productivity)
    regimes = length(z)
    transition = reduce(vcat, [permutedims(Float64.(row)) for row in c.transition])
    states = NTuple{3, Float64}[(i*step, debt, cash) for i in 0:n for debt in Float64.(c.debt) for cash in Float64.(c.cash)]
    width = length(c.debt)*length(c.cash)
    value, paid, proceeds, decision = backward(states, z, transition, width, years, β, decay, φ, b, salvage, fixed, taxrate, fee, exit, haircut, limit, step)

    rows = Vector{Float64}[]
    function emit(t, path, idx, j)
        k, debt, cash = states[idx]
        y = decision[idx,j,t]
        op = y < 0 ? 0. : k*(z[j]-b*k/2)-fixed
        tax = taxrate*max(op, 0.)
        nk, face, save = y > 0 ? states[y] : (decay*k, 0., 0.)
        loan = y > 0 ? proceeds[y,j,t] : 0.
        inv = max(0., nk-decay*k)
        net = y < 0 ? max(haircut*k+cash-debt, 0.) :
              cash+op-tax-debt+loan-fee*face-save-inv*(1+φ*inv/2)
        terminal = y == 0 ? salvage*nk : 0.
        push!(rows, [t-1, path, j-1, k, cash, debt, y < 0, paid[idx,j,t], op, tax, inv,
                     save, face, loan, net, terminal, value[idx,j,t]])
        if y > 0
            for r in 1:regimes
                emit(t+1, regimes*path+r-1, y, r)
            end
        end
    end
    emit(1, 1, only(findall(==((k0,0.,0.)), states)), 1)
    if hasproperty(p, :credit_schedule) && p.credit_schedule
        # Low initial regime. Include hypothetical next states outside
        # the initial firm's budget so the caller can identify that subset.
        loans = [[k, face, reserve, proceeds[i,1,1], paid[i,1,2], paid[i,2,2]]
                 for (i, (k, face, reserve)) in enumerate(states)]
        return (; c.name, intervals=n, rows, loans)
    end
    return (; c.name, intervals=n, rows)
end

solve(p) = [solve_grid(p,c,n) for c in p.cases for n in c.grids]
batch(solve, "ce.dynamic_firm.v1")

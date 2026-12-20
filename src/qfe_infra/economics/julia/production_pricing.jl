include("batch.jl")
using LinearAlgebra

# The household consumes its endowment and the distribution on one share.
# Prices are ex-distribution. A unit bond pays in every immediate successor.
function economy(p, c)
    β, decay, γ = Float64(p.beta), 1-Float64(p.depreciation), Float64(p.risk_aversion)
    φ, b = Float64(p.adjustment), Float64(p.curvature)
    z, endowment = Float64.(c.productivity), Float64.(c.endowment)
    parent, probability = Int.(p.parent) .+ 1, Float64.(p.probability)
    N = length(parent)
    children = [findall(==(i), parent) for i in 1:N]

    function evaluate(x)
        investment = [x; zeros(N-3)]
        capital = fill(Float64(p.capital), N)
        for i in 2:N
            j = parent[i]
            capital[i] = decay*capital[j]+investment[j]
        end
        distribution = z .* capital - (b/2).*capital.^2 - investment - (φ/2).*investment.^2
        distribution[8:end] = p.salvage .* capital[8:end]
        consumption = endowment + distribution
        minimum(consumption) > 0 || error("Nonpositive consumption")
        sdf = ones(N)
        for i in 2:N
            sdf[i] = β*(consumption[parent[i]]/consumption[i])^γ
        end
        q = fill(Float64(p.salvage), N)
        stock, bond, residual = zeros(N), zeros(N), zeros(3)
        for j in 7:-1:1
            future = 0.
            for i in children[j]
                weight = probability[i]*sdf[i]
                bond[j] += weight
                stock[j] += weight*(distribution[i]+stock[i])
                future += weight*q[i]
            end
            q[j] = z[j]-b*capital[j]+decay*future
            if j <= 3
                residual[j] = future-1-φ*investment[j]
            else
                future <= 1 || error("Positive investment at the terminal operating date")
            end
        end
        return (; investment, capital, distribution, consumption, sdf, stock, bond, residual)
    end

    x = fill(0.15, 3)
    for iteration in 1:p.max_iter
        point = evaluate(x)
        if maximum(abs, point.residual) <= p.tol
            minimum(x) > 0 || error("Investment boundary")
            # Introduce the unused claim only after solving for production and prices.
            payment, claim = zeros(N), zeros(N)
            payment[4:7] = max.(point.distribution[4:7] .- p.strike, 0.)
            for j in 3:-1:1
                claim[j] = sum(probability[i]*point.sdf[i]*(payment[i]+claim[i]) for i in children[j])
            end
            rows = [[i-1, point.capital[i], point.investment[i], point.distribution[i],
                     point.consumption[i], point.sdf[i], point.bond[i], point.stock[i],
                     payment[i], claim[i]] for i in 1:N]
            return (; c.name, iteration, rows)
        end
        J = zeros(3,3)
        for i in 1:3
            h = zeros(3)
            h[i] = p.step
            J[:,i] = (evaluate(x+h).residual-evaluate(x-h).residual)/(2*p.step)
        end
        x -= J \ point.residual
    end
    error("Equilibrium iteration exhausted")
end

solve(p) = [economy(p, case) for case in p.cases]
batch(solve, "ce.production_pricing.v1")

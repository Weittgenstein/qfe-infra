include("batch.jl")
using LinearAlgebra

# x is log price relative to the observed pre-flow price. Different investors
# have different CES exponents. Cash is an outside good with unit price.
function clear_market(p, scenario)
    base, supply = Float64.(p.price), Float64.(p.supply)
    W = Float64.(p.budgets)
    budget = W .+ sum(W) .* Float64.(scenario.flow)
    η = Float64.(scenario.elasticity)
    weights = reduce(vcat, [permutedims(Float64.(row)) for row in p.weights])
    outside = 1 .- vec(sum(weights, dims=2))
    minimum(η) >= 1 && min(minimum(weights), minimum(budget), minimum(outside)) > 0 ||
        error("Invalid demand domain")
    change = zeros(length(base))
    if scenario.relax
        for (j, key) in enumerate(p.firm_index)
            firm = p.firms[key+1]
            change[j] = log(firm.relaxed / firm.value)
        end
    end

    function evaluate(x)
        price = base .* exp.(x)
        u = weights .* exp.((1 .- η) * transpose(x - change))
        denominator = outside + vec(sum(u, dims=2))
        w = u ./ denominator
        cash = budget .* outside ./ denominator
        excess = price .* supply - transpose(w) * budget
        residual = maximum(abs, excess ./ (price .* supply))
        (; price, w, cash, excess, residual)
    end

    x = zeros(length(base))
    for iteration in 1:p.max_iter
        point = evaluate(x)
        if point.residual <= p.tol
            quantities = [budget[i] .* point.w[i,:] ./ point.price for i in eachindex(budget)]
            return (; name=scenario.name, iteration, residual=point.residual, assets=p.assets,
                    investors=p.investors, price=point.price, cash=point.cash, quantities)
        end
        # Derivative of market value minus demanded dollars with respect to x.
        H = diagm(point.price .* supply)
        for i in eachindex(budget)
            row = point.w[i,:]
            H .+= (η[i]-1) * budget[i] .* (Diagonal(row) - row * transpose(row))
        end
        step = cholesky(Symmetric(H)) \ point.excess
        scale = 1.
        while evaluate(x - scale*step).residual >= point.residual
            scale /= 2
            scale >= 2.0^-20 || error("Line search failed")
        end
        x .-= scale .* step
    end
    error("Demand system failed to clear")
end

solve(p) = [clear_market(p, scenario) for scenario in p.cases]
batch(solve, "ce.asset_demand.v1")

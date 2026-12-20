include("batch.jl")
using LinearAlgebra

function clear(p, case)
    a, c = p.alpha, Float64.(case.costs)
    v = Float64.(case.quality)
    same = [i == j for i in p.owners, j in p.owners]
    price = c .+ 1/a
    for iterations in 1:p.max_iter
        e = exp.(v - a*price)
        outside = 1/(1+sum(e))
        s = e*outside
        target = c .+ 1 ./ (a .* (1 .- same*s))
        if maximum(abs, price-target) <= p.tol
            d = a*(s*s'-Diagonal(s))
            products = [[price[j], s[j], case.size*s[j], case.size*s[j]*(price[j]-c[j])] for j in eachindex(c)]
            return (; case.region, case.name, iterations, outside, products, derivative=collect(eachrow(d)))
        end
        price = (price + target)/2
    end
    error("Bertrand iteration failed")
end

function entry(stream, discount)
    threshold, operated = 0., 0
    for t in reverse(eachindex(stream))
        next = discount*(stream[t]+threshold)
        if next <= 0
            threshold, operated = 0., 0
        else
            threshold, operated = next, operated+1
        end
    end
    enter = [threshold > cost for cost in (threshold-1, threshold, threshold+1)]
    return (; threshold, operated, enter)
end

function solve(p)
    s = p.single
    single = map((s.cost, s.cost+p.shock)) do c
        price = c*s.elasticity/(s.elasticity-1)
        [price, s.scale*price^(-s.elasticity)]
    end
    return (; markets=[clear(p, case) for case in p.cases], single,
            entry=[entry(stream, p.entry.discount) for stream in p.entry.streams])
end

batch(solve, "ce.product_market.v1")

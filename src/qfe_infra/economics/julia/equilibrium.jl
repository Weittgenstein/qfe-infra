include("batch.jl")
using LinearAlgebra

# The state today forecasts growth. News about tomorrow's state and the
# transitory growth shock are independent given today's state.
function tree(p, case)
    β, γ, ψ, ρ = p.beta, case.gamma, case.psi, case.rho
    θ = (1-γ)/(1-1/ψ)
    states = [-1., 1.]
    prob = [(1+ρ*i*j)/2 for i in states, j in states]
    g = [exp(p.mu+ρ*p.signal*i+p.sigma*e) for i in states, e in states]
    # Ratio of ex-dividend wealth to consumption.
    z = ones(2)
    for it in 1:p.max_iter
        future = prob * ((1 .+ z).^θ)
        growth = vec(sum(g.^(1-γ), dims=2))/2
        next = β .* (future .* growth).^(1/θ)
        all(isfinite, next) || error("nonfinite consumption claim")
        if maximum(abs, next-z) < p.tol
            rows = []
            for i in 1:2, j in 1:2, e in 1:2
                r = g[i,e]*(1+z[j])/z[i]
                m = β^θ * g[i,e]^(-θ/ψ) * r^(θ-1)
                push!(rows, (i,j,e,prob[i,j]/2,g[i,e],r,m))
            end
            return (; name=case.name, iterations=it, ratio=z, rows)
        end
        z = next
    end
    error("tree failed to converge")
end

solve(p) = [tree(p, case) for case in p.cases]
batch(solve, "ce.equilibrium.v1")

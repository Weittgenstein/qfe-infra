include("batch.jl")
using LinearAlgebra, SparseArrays

# Asset varies fastest within each of two Poisson earnings states.
function controls(v, y, da, γ, λ)
    n = size(v, 1)
    slopes = diff(v, dims=1) / da
    minimum(slopes) > 0 || error("nonmonotone value")
    implied = slopes .^ (-1/γ)
    forward = vcat(implied, y[end:end,:])
    backward = vcat(y[1:1,:], implied)
    up = forward .< y
    down = backward .> y
    # A policy iterate can temporarily lose concavity. Compare both feasible maxima.
    if any(up .& down)
        H(c) = c .^ (1-γ) ./ (1-γ) .+ (y-c) .* c .^ (-γ)
        up .&= .!down .| (H(forward) .>= H(backward))
    end
    c = ifelse.(up, forward, ifelse.(down, backward, y))
    s = vec(y-c) / da
    A = spdiagm(-n => fill(λ,n), -1 => max.(-s[2:end], 0.),
                0 => -abs.(s) .- λ, 1 => max.(s[1:end-1], 0.), n => fill(λ,n))
    return c, A
end

function household(p, model, a, r)
    production = model.name == "aiyagari"
    k = production ? (p.alpha / (r+p.delta))^(1/(1-p.alpha)) : 0.
    wage = production ? (1-p.alpha)*k^p.alpha : 1.
    y = r .* a .+ wage .* Float64.(model.efficiency)'
    minimum(y) > 0 || error("infeasible state constraint")
    utility(c) = c .^ (1-p.gamma) ./ (1-p.gamma)
    v = utility(y .+ (p.rho-r) .* (a .- first(a))) / p.rho
    n = length(a)
    for it in 1:200
        c, A = controls(v, y, step(a), p.gamma, p.intensity)
        rhs = vec(utility(c) + v / p.pseudo_step)
        updated = reshape(((p.rho + 1/p.pseudo_step)*I - A) \ rhs, n, 2)
        if maximum(abs, updated-v) < p.value_tol
            c, A = controls(updated, y, step(a), p.gamma, p.intensity)
            # Anchor the low-income borrowing node, then normalize the null vector.
            B = sparse(transpose(A))
            m = [1.; -(B[2:end,2:end] \ Vector(B[2:end,1]))]
            m ./= sum(m)
            minimum(m) >= -p.mass_tol || error("negative stationary mass")
            m = max.(m, 0.)
            m ./= sum(m)
            gap = dot(repeat(a, 2), m) - k
            return (; gap, c, v=updated, m, A, it)
        end
        v = updated
    end
    error("HJB did not converge")
end

function transition(p, A, n, steps)
    m = zeros(2n)
    m[1] = m[n+1] = .5
    implicit = lu(I - (p.horizon/steps)*transpose(A))
    path = Vector{Float64}[]
    for t in 1:steps
        m = implicit \ m
        push!(path, m)
    end
    return (; steps, path)
end

function equilibrium(p, model, n)
    a = range(model.bounds[1], model.bounds[2], length=n)
    lo, hi = model.bracket
    household(p, model, a, lo).gap < 0 < household(p, model, a, hi).gap ||
        error("failed to bracket clearing rate")
    for j in 1:70
        rate = (lo+hi)/2
        h = household(p, model, a, rate)
        if abs(h.gap) < p.clearing_tol
            rows = [(i,z,h.c[i,z],h.v[i,z],h.m[i+(z-1)*n]) for i in 1:n for z in 1:2]
            paths = n == last(p.nodes) ? [transition(p,h.A,n,t) for t in p.steps] : []
            return (; name=model.name, n, rate, rows, paths, hjb_iterations=h.it, bisections=j)
        end
        h.gap < 0 ? (lo=rate) : (hi=rate)
    end
    error("asset market did not clear")
end

solve(p) = [equilibrium(p, model, n) for model in p.models for n in p.nodes]
batch(solve, "ce.continuous.v1")

include("batch.jl")
using LinearAlgebra

# Given an anticipated population flow, solve the individual's quadratic
# continuation problem backward and move the initial atoms forward.
function game(p, n, α)
    dt = 1 / n
    η = p.eta
    weights = Float64.(p.mass)
    flow = zeros(n)
    slope, intercept, realized = similar(flow), similar(flow), similar(flow)
    q = zeros(length(weights), n + 1)
    q[:,1] .= p.initial
    speed = zeros(length(weights), n)
    for iteration in 1:p.max_iter
        # Continuation cost a*q^2 + b*q + constant. Control is signed speed.
        a, b = p.terminal, 0.
        for t in n:-1:1
            a += p.phi * dt
            b -= α * dt * flow[t]
            denom = η + dt * a
            slope[t], intercept[t] = -a / denom, -b / (2 * denom)
            a, b = η * a / denom, η * b / denom
        end
        for t in 1:n
            @views speed[:,t] .= slope[t] .* q[:,t] .+ intercept[t]
            @views q[:,t+1] .= q[:,t] .+ dt .* speed[:,t]
            realized[t] = dot(weights, view(speed,:,t))
        end
        if maximum(abs, flow - realized) <= p.tol
            mid = p.spot .+ α * dt .* [0.; cumsum(realized)]
            market = [(t-1, flow[t], mid[t], mid[t+1], slope[t], intercept[t]) for t in 1:n]
            trades = [(t-1, i-1, q[i,t], speed[i,t], q[i,t+1]) for t in 1:n for i in eachindex(weights)]
            return (; steps=n, impact=α, iteration, market, trades)
        end
        flow .= realized
    end
    error("Population flow failed to converge")
end

solve(p) = [game(p, n, α) for α in (0., p.impact) for n in p.steps]
batch(solve, "ce.crowding.v1")

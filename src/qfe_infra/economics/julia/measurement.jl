include("batch.jl")
using LinearAlgebra

# Iterate on the consumption rule c_t = ck*k_t + cz*z_t. Expectations
# integrate over next quarter's innovation before solving for k_{t+1}.
function policy(p, ρ::Float64)
    α, β, δ = p.alpha, p.beta, p.delta
    yk = (1/β-1+δ)/α
    B = 1/(yk-δ)
    A, D, η = B/β, B*yk, β*α*yk
    ck, cz = 1., 0.
    for it in 1:p.max_iter
        den = B+ck+η*(1-α)
        a, b = A/den, (D-ρ*(cz-η))/den
        next_k, next_z = A-B*a, D-B*b
        residual = max(abs(next_k-ck), abs(next_z-cz))
        if residual < p.tol
            abs(a) < 1 && abs(ρ) < 1 || error("unstable policy")
            # State order: current predetermined capital, TFP, previous output.
            F = [a b 0.; 0. ρ 0.; α 1. 0.]
            Q = Diagonal([0., 1., 0.])
            P = reshape((I-kron(F,F)) \ vec(Q), 3, 3)
            rows(M) = [collect(row) for row in eachrow(M)]
            return (; rho=ρ, iterations=it, residual, transition=rows(F),
                    stationary=rows(P), design=400 .* [α, 1., -1.])
        end
        ck, cz = next_k, next_z
    end
    error("consumption policy did not converge")
end

solve(p) = [policy(p, Float64(ρ)) for ρ in p.rhos]
batch(solve, "ce.measurement.v1")

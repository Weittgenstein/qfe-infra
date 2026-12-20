include("batch.jl")
using LinearAlgebra

# Fixed labor, Cobb-Douglas production. Unknowns are log K[1:H-1].
function rbc(p, shock, linear)
    α, β, δ = p.alpha, p.beta, p.delta
    K = (α/(1/β-1+δ))^(1/(1-α))
    Y = K^α
    C = Y-δ*K
    H = length(shock)
    k = zeros(H+1)
    for it in 1:20
        now, next = k[1:H], k[2:end]
        if linear
            output = shock + α*now
            a = fill(K/(β*C), H)
            b = fill(-K/C, H)
            c = a.*now + b.*next + Y/C*shock
            η = β*α*Y/K
            returns = η*(shock+(α-1)*now)
            dr = fill(η*(α-1), H)
        else
            capital = K*exp.(now)
            tomorrow = K*exp.(next)
            output = shock + α*now
            y = Y*exp.(output)
            cons = y + (1-δ)*capital - tomorrow
            mpk = α*y ./ capital
            gross = mpk .+ (1-δ)
            c = log.(cons ./ C)
            returns = log.(β*gross)
            a = gross .* capital ./ cons
            b = -tomorrow ./ cons
            dr = (α-1)*mpk ./ gross
        end
        errors = c[1:end-1] - c[2:end] + returns[2:end]
        if maximum(abs, errors) < p.tol
            return (; iterations=it, rows=[(i-1, shock[i], now[i], output[i], c[i], returns[i]) for i in 1:H])
        end
        jac = Tridiagonal(a[2:end-1], b[1:end-1]-a[2:end]+dr[2:end], -b[2:end-1])
        k[2:H] .-= jac \ errors
    end
    error("RBC failed")
end

# Rotemberg adjustment costs in goods. Solve the two forward-looking equations backwards.
function nk(p, shock, linear)
    β, σ, ν, cost = p.beta, p.sigma, p.frisch_inverse, p.cost
    slope = (p.elasticity-1)/cost
    A = [σ+p.phi_y p.phi_pi; -slope*(σ+ν) 1.]
    B = [σ 1.; 0. β]
    minimum(abs, eigvals(B \ A)) > 1+1e-8 || error("indeterminate rule")
    H = length(shock)
    y, c, inflation, rate = (zeros(H+1) for _ in 1:4)
    iterations = 0
    for i in H:-1:1
        j = i+1
        x = A \ (B*[y[j], inflation[j]] - [shock[i], 0.])
        if !linear
            function equations(v)
                gap, π = v
                consumption = gap + log1p(-cost/2*expm1(π)^2)
                rule = p.phi_pi*π + p.phi_y*gap + shock[i]
                m = exp(σ*(consumption-c[j])+y[j]-gap)
                [σ*(consumption-c[j])+rule-inflation[j],
                 exp(π)*expm1(π)-slope*expm1(σ*consumption+ν*gap)-
                    β*m*exp(inflation[j])*expm1(inflation[j])]
            end
            for step in 1:12
                residual = equations(x)
                iterations += 1
                maximum(abs, residual) < p.tol && break
                step == 12 && error("NK failed")
                h = 1e-6
                jac = hcat([(equations(x+d)-equations(x-d))/(2*h) for d in ([h,0.], [0.,h])]...)
                x -= jac \ residual
            end
        end
        y[i], inflation[i] = x
        c[i] = linear ? y[i] : y[i]+log1p(-cost/2*expm1(inflation[i])^2)
        rate[i] = p.phi_pi*inflation[i]+p.phi_y*y[i]+shock[i]
    end
    (; iterations, rows=[(i-1, shock[i], y[i], c[i], inflation[i], rate[i]) for i in 1:H])
end

function solve(p)
    K = (p.alpha/(1/p.beta-1+p.delta))^(1/(1-p.alpha))
    steady = (; capital=K, output=K^p.alpha, consumption=K^p.alpha-p.delta*K, gross=1/p.beta)
    paths = []
    for (name, solver, size, ρ) in (("rbc", rbc, p.tfp, p.rho_z), ("nk", nk, p.monetary, p.rho_m))
        for scale in (1., .5), linear in (true, false)
            shock = [size*scale*ρ^i for i in 0:p.horizon-1]
            push!(paths, (; name, scale, linear, solver(p, shock, linear)...))
        end
    end
    (; steady, paths)
end

batch(solve, "ce.dsge.v1")

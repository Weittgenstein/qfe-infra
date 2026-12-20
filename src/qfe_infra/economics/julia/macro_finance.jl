include("hank.jl")

function scenario(p, ss, F, case)
    n = length(p.beta)
    exposure = Float64.(case.exposure)
    length(exposure) == n && abs(sum(exposure)) < p.solve_tol || error("Unbalanced contracts")
    shock = case.impulse .* p.persistence .^ (0:p.periods-1)
    # Reuse the CE5 factorization as a chord step. Each residual uses the current
    # policy rate and solves each household's portfolio after cash settlement.
    eq = case.design == "fixed" ? equilibrium(p, 2, ss, F, shock) :
                                   equilibrium(p, 2, ss, F, shock; exposure)
    ledger = Tuple{Int,Int,Float64,Float64,Float64,Float64}[]
    for t in 1:p.periods, i in 1:n
        _, _, y, _, nominal, r, _, q, _ = eq.path[t]
        b, h = t == 1 ? (ss.start[i].b, ss.start[i].h) : eq.agents[(t-2)*n+i][3:4]
        old = p.old[i]*(1-p.dividend)*y + r*b + (q+p.dividend*y)*h
        cash = exposure[i]*(nominal-p.gross)
        push!(ledger, (t, i, b, h, old, cash))
    end
    return (; case.design, case.shock, ledger, eq...)
end

function macro_finance(p)
    ss = steady(p, 2)
    jac = sequences(p, 2, ss)
    paths = [scenario(p, ss, jac.F, case) for case in p.cases]
    return (; debt=ss.debt, price=ss.price, paths)
end

batch(macro_finance, "ce.macro_finance.v1")

include("batch.jl")
using LinearAlgebra

# Columns of x are realized real bond return, earnings, taxes, stock price and dividend.
function inputs(p, assets, debt, price, z, shock)
    T = length(shock)
    inflation = zeros(T+1)
    for t in T:-1:1
        inflation[t] = p.slope*z[t] + p.beta_price*inflation[t+1]
    end
    output = exp.([z[1:T]; 0.])
    policy = p.phi_pi .* inflation[1:T] + p.phi_y .* z[1:T] + shock
    rate = p.gross .* exp.([0.; policy] - inflation)
    tax = p.spending .+ (rate .- 1) .* debt
    d = assets == 2 ? p.dividend : 0.
    q = assets == 2 ? price .* exp.([z[T+1:end]; 0.]) : ones(T+1)
    x = hcat(rate, (1-d)*output, tax, q, d*output)
    return (; x, output, inflation, nominal=p.gross .* exp.(policy))
end

# Young choose expenditures on bonds and, if present, a risky equity claim.
# Idiosyncratic earnings and resale shocks are independent and equiprobable.
function portfolio(p, assets, i, x, t, transfer=0.)
    β = p.beta[i]
    cash = p.young[i]*x[t,2] - x[t,3] + transfer
    η, σ = p.income_risk, p.equity_risk
    pension = p.old[i]*x[t+1,2] .* [1-η,1-η,1+η,1+η]
    resale = x[t+1,4] .* [1-σ,1+σ,1-σ,1+σ] .+ x[t+1,5]
    returns = hcat(fill(x[t+1,1],4), resale ./ x[t,4])[:,1:assets]
    a = zeros(assets)
    for it in 1:40
        c = cash - sum(a)
        old = pension + returns*a
        min(c, minimum(old)) > 0 || error("nonpositive consumption")
        grad = 1/c .- (β/4) .* (returns' * (1 ./ old))
        if maximum(abs, min.(a, grad)) < p.solve_tol
            return (; b=a[1], h=assets == 2 ? a[2]/x[t,4] : 0., c, old)
        end
        free = (a .> 0) .| (grad .< 0)
        H = 1/c^2 .+ (β/4) .* (returns' * (returns ./ old.^2))
        Δ = H[free,free] \ grad[free]
        a[free] = max.(0., a[free] - Δ)
    end
    error("household KKT iteration failed")
end

function steady(p, assets)
    function residual(u)
        x = inputs(p, assets, u[1], u[end], zeros(assets), [0.]).x
        portfolios = [portfolio(p,assets,i,x,1) for i in eachindex(p.beta)]
        bonds = sum(a.b for a in portfolios)/length(portfolios)
        stock = sum(a.h for a in portfolios)/length(portfolios)
        return [bonds-u[1], stock-1][1:assets]
    end
    u = [.1,.06][1:assets]
    for it in 1:20
        err = residual(u)
        if norm(err,Inf) < p.solve_tol
            price = assets == 2 ? u[2] : 1.
            x = inputs(p,assets,u[1],price,zeros(assets),[0.]).x
            start = [portfolio(p,assets,i,x,1) for i in eachindex(p.beta)]
            return (; debt=u[1], price, start)
        end
        u -= jacobian(residual,u,p.difference) \ err
    end
    error("steady state did not clear")
end

function households(p, assets, ss, x, transfers=nothing)
    T, n = size(x,1)-1, length(p.beta)
    choices = [portfolio(p, assets, i, x, t, isnothing(transfers) ? 0. : transfers[t,i])
               for i in 1:n, t in 1:T]
    gap = zeros(T,assets)
    consumption = zeros(T)
    for t in 1:T
        gap[t,1] = sum(a.b for a in choices[:,t])/n - ss.debt
        if assets == 2
            gap[t,2] = sum(a.h for a in choices[:,t])/n - 1
        end
        past = t == 1 ? ss.start : choices[:,t-1]
        old = sum(p.old)*x[t,2] + sum(a.b*x[t,1] + a.h*(x[t,4]+x[t,5]) for a in past)
        consumption[t] = (sum(a.c for a in choices[:,t]) + old)/n
    end
    return (; choices, gap=vec(gap), consumption)
end

function jacobian(f, x, h)
    J = zeros(length(f(x)),length(x))
    for i in eachindex(x)
        plus, minus = copy(x), copy(x)
        plus[i] += h
        minus[i] -= h
        J[:,i] = (f(plus)-f(minus))/(2h)
    end
    return J
end

rows(A) = [collect(row) for row in eachrow(A)]

function sequences(p, assets, ss)
    T = p.periods
    N = T*assets
    function macroblock(u)
        m = inputs(p,assets,ss.debt,ss.price,u[1:N],u[N+1:end])
        return [vec(m.x); m.inflation[1:T]]
    end
    function microblock(v)
        h = households(p,assets,ss,reshape(v,T+1,5))
        return [h.gap; h.consumption]
    end
    u = zeros(N+T)
    M = jacobian(macroblock,u,p.difference)
    H = jacobian(microblock,macroblock(u)[1:end-T],p.difference)
    G = H[1:N,:] * M[1:end-T,:]
    F = lu(G[:,1:N])
    Z = -(F \ G[:,N+1:end])
    X = M * [Z; I(T)]
    channels = Matrix{Float64}[]
    for j in 1:5
        ix = (j-1)*(T+1)+1:j*(T+1)
        push!(channels, H[N+1:end,ix] * X[ix,:])
    end
    direct = p.gross .* H[N+1:end,2:T+1]
    response = (; output=rows(Z[1:T,:]), log_price=rows(assets == 1 ? zeros(T,T) : Z[T+1:end,:]),
                inflation=rows(X[end-T+1:end,:]), consumption=rows(sum(channels)),
                direct_rate=rows(direct), rate_feedback=rows(channels[1]-direct),
                earnings=rows(channels[2]), fiscal=rows(channels[3]),
                repricing=rows(channels[4]), dividend=rows(channels[5]))
    return (; response, F)
end

function equilibrium(p, assets, ss, F, shock; exposure=nothing)
    T = p.periods
    z = zeros(assets*T)
    for it in 1:30
        m = inputs(p,assets,ss.debt,ss.price,z,shock)
        transfers = isnothing(exposure) ? nothing : (m.nominal .- p.gross) * exposure'
        h = households(p,assets,ss,m.x,transfers)
        if norm(h.gap,Inf) < p.solve_tol
            path = [(t,shock[t],m.output[t],m.inflation[t],m.nominal[t],m.x[t,1],m.x[t,3],
                     m.x[t,4],h.consumption[t]) for t in 1:T]
            agents = [(t,i,a.b,a.h,a.c,a.old...) for t in 1:T for i in eachindex(p.beta)
                      for a in (h.choices[i,t],)]
            return (; path, agents, iterations=it)
        end
        z -= F \ h.gap
    end
    error("nonlinear HANK equilibrium failed")
end

function economy(p, assets)
    ss = steady(p,assets)
    jac = sequences(p,assets,ss)
    shock = p.shock .* p.persistence .^ (0:p.periods-1)
    news = zeros(p.periods)
    news[div(p.periods,2)+1] = p.shock
    paths = [equilibrium(p,assets,ss,jac.F,m) for m in
             (zero(shock),shock,-shock,shock/2,-shock/2,news,-news)]
    return (; assets, debt=ss.debt, price=ss.price, jacobian=jac.response, paths)
end

solve(p) = [economy(p, a) for a in p.assets]
if abspath(PROGRAM_FILE) == @__FILE__
    batch(solve, "ce.hank.v1")
end

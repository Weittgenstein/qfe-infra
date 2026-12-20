include("batch.jl")
using LinearAlgebra

# Two households, one tree and a zero net supply bond. Eliminate the
# second portfolio by clearing, then solve an active set at a time.
function equilibrium(p, floor)
    d = Float64.(p.dividend)
    prob = Float64.(p.probability)
    function accounts(x)
        h,b,S,B = x
        map(1:2) do i
            stock, bond = i == 1 ? (h,b) : (1-h,-b)
            now = p.income[i]+S*(.5-stock)-B*bond
            future = Float64.(p.future[i]) + stock*d .+ bond
            min(now, minimum(future)) > 0 || error("nonpositive consumption")
            weights = prob .* p.beta[i] .* (now ./ future).^p.gamma[i]
            (; stock, bond, now, future, tree_error=S-dot(weights,d), wedge=B-sum(weights))
        end
    end
    x = [.5, -.5, .6, .8]
    total = 0
    # Only the initially low-income household can hit the floor in this calibration.
    for binding in (false, true)
        function residual(v)
            a,b = accounts(v)
            [a.tree_error, b.tree_error, binding ? v[2]-floor : a.wedge, b.wedge]
        end
        for it in 1:30
            total += 1
            err = residual(x)
            if norm(err,Inf) < p.tol
                if !binding && x[2] < floor
                    break
                end
                agents = accounts(x)
                minimum(a.wedge for a in agents) >= -p.tol || error("negative multiplier")
                minimum(a.bond for a in agents) >= floor-p.tol || error("infeasible debt")
                return (; floor, binding, iterations=total, stock_price=x[3], bond_price=x[4], agents)
            end
            h = 1e-6
            J = hcat([(residual(x+δ)-residual(x-δ))/(2h) for δ in eachcol(h*I(4))]...)
            x -= J \ err
        end
    end
    error("exchange failed")
end

solve(p) = [equilibrium(p, floor) for floor in p.floors]
batch(solve, "ce.exchange.v1")

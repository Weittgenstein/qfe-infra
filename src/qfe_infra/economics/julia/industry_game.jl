include("batch.jl")

# Zero means absent. Positive actions index the firm's price menu.
function profit(p, regime, prior, actions)
    active = actions .> 0
    prices = [active[i] ? p.menu[i][actions[i]] : 0. for i in 1:2]
    volume = zeros(2)
    for h in eachindex(p.weights)
        utility = [active[i] ? exp(p.quality[i] - p.sensitivity[h] * prices[i]) : 0. for i in 1:2]
        weight = p.size[regime] * p.weights[h] / (exp(p.outside[h]) + sum(utility))
        volume .+= weight .* utility
    end
    return [active[i] ? volume[i]*(prices[i]-p.cost[i]) - p.fixed[i] -
            (iszero(prior & (1 << (i-1))) ? p.entry[i] : 0.) : 0. for i in 1:2]
end

function solve(p)
    n, m = length.(p.menu)
    regimes = eachindex(p.size)
    next = zeros(2, 4, length(regimes))
    policy = NamedTuple[]
    for t in p.periods:-1:1
        current = similar(next)
        for prior in 0:3, z in regimes
            payoff = zeros(2,n+1,m+1)
            for i in 0:n, j in 0:m
                earned = profit(p, z, prior, (i,j))
                code = (i > 0) + 2*(j > 0)
                continuation = next[:,code+1,:]*Float64.(p.transition[z])
                payoff[:,i+1,j+1] = p.discount*(earned + continuation)
            end
            # Lexicographic selection among pure equilibria, including off-path subgames.
            equilibria = [(i,j) for i in 0:n for j in 0:m if
                          payoff[1,i+1,j+1]+p.tol >= maximum(payoff[1,:,j+1]) &&
                          payoff[2,i+1,j+1]+p.tol >= maximum(payoff[2,i+1,:])]
            isempty(equilibria) && error("no pure equilibrium")
            i,j = first(equilibria)
            current[:,prior+1,z] = payoff[:,i+1,j+1]
            push!(policy, (; period=t, prior, regime=z-1, actions=[i,j],
                          values=current[:,prior+1,z], count=length(equilibria)))
        end
        next = current
    end
    return policy
end

batch(solve, "ce.industry_game.v1")

include("batch.jl")

# Four independent arrivals conditional on a common, unobserved high or low payoff.
# Classify noisy reported signs by the majority of the first three and the fourth.
function categories(a, flip)
    prob = zeros(4)
    for value in (-1, 1)
        function branch(t, imbalance, weight)
            for direction in (-1, 1)
                raw = (1-a)/2 + a*(direction == value)
                mass = weight*(raw*(1-flip) + (1-raw)*flip)
                net = imbalance + direction
                if t < 4
                    branch(t+1, net, mass)
                else
                    k = net == 0 ? 1 : abs(net) == 4 ? 4 : direction*imbalance < 0 ? 2 : 3
                    prob[k] += mass
                end
            end
        end
        branch(1, 0, .5)
    end
    prob
end

function solve(p)
    panels = [Float64.(row) for row in p.uniforms]
    n = p.markets
    all(length(u) == n && issorted(u) && 0 < u[1] <= u[end] < 1 for u in panels) ||
        error("Invalid simulation panel")
    rows = NamedTuple[]
    for flip in p.flips, a in p.grid
        prob = categories(a, flip)
        cut = cumsum(prob)
        pairs, auxiliary = 0., 0.
        for u in panels
            # Inverse CDF with common draws across candidates, sorted within each panel.
            split = searchsortedlast(u, cut[1])
            wrong = searchsortedlast(u, cut[2])
            unanimous = n - searchsortedlast(u, cut[3])
            pairs += (unanimous - split/3)/n
            auxiliary += log((n-wrong+.5)/(wrong+.5))
        end
        push!(rows, (; flip, alpha=a, split=prob[1], dissent=prob[2], agree=prob[3],
                      unanimous=prob[4], smm=pairs/length(panels), indirect=auxiliary/length(panels)))
    end
    rows
end

batch(solve, "ce.structural_inference.v1")

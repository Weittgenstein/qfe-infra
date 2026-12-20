include("batch.jl")

# Columns carry joint mass for the two hidden payoffs, indexed by prior buys.
# A quote is posted before observing the current order or its source.
function quotes(p, s)
    a, c = s.informed, s.cost
    noise = (1-a)/2
    value = [s.low, s.high]
    buy = [noise, noise+a]
    sell = reverse(buy)
    mass = reshape([1-s.prior, s.prior], 1, 2)
    rows = NamedTuple[]
    for t in 1:p.orders
        next = zeros(t+1, 2)
        for i in 1:t
            joint = mass[i,:]
            reach = sum(joint)
            state = joint/reach
            buys, sells = joint .* buy, joint .* sell
            next[i+1,:] .+= buys
            next[i,:] .+= sells
            ask = sum(value .* buys)/sum(buys) + c
            bid = sum(value .* sells)/sum(sells) - c
            a == 0 || (s.low <= bid && ask <= s.high) || error("informed abstention")
            # Dealer's net loss on informed arrivals and net gain on random flow,
            # both weighted by arrival probabilities per incoming order.
            informed_profit = a * (state[1]*(bid-s.low) + state[2]*(s.high-ask))
            noise_loss = noise * sum(state .* ((ask .- value) .+ (value .- bid)))
            loss = informed_profit + a*c
            gain = noise_loss - 2noise*c
            push!(rows, (; name=s.name, order=t, buys=i-1, reach, prior=state[2],
                  value=sum(state .* value), buy_probability=sum(buys)/reach, bid, ask,
                  spread=ask-bid, information=ask-bid-2c, processing=2c, informed_profit,
                  noise_loss, dealer_loss=loss, dealer_gain=gain))
        end
        mass = next
    end
    rows
end

# Single auction. Match the insider's best response to the conditional
# projection of value on total flow, on the strictly positive branch.
function auction(p, s)
    v, u = s.value_sd, s.noise_sd
    β, λ, it = 0., 0., 0
    if s.insider
        lo, hi = 0., 1.5v/u
        for k in 1:p.max_iter
            λ = (lo+hi)/2
            β = 1/(2λ)
            projected = β*v^2 / (β^2*v^2 + u^2)
            it = k
            abs(projected/λ-1) <= p.root_tol && break
            if projected > λ
                lo = λ
            else
                hi = λ
            end
        end
        abs(β*v^2/(β^2*v^2+u^2)/λ-1) <= p.root_tol || error("no auction equilibrium")
    end
    profit = β*(1-λ*β)*v^2
    (; name=s.name, beta=β, impact=λ, iterations=it, insider_profit=profit,
       noise_loss=λ*u^2, posterior_variance=(1-λ*β)^2*v^2 + λ^2*u^2)
end

solve(p) = (; nodes=reduce(vcat, [quotes(p,s) for s in p.quotes]),
              auctions=[auction(p,s) for s in p.auctions])
batch(solve, "ce.liquidity.v1")

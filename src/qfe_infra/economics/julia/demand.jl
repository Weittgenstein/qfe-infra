using Dates, JSON, SHA

# Exactly identified IV on a balanced panel.
function solve(data)
    n, periods, pairs = size(data)
    sums = sum(data, dims=2) ./ periods
    means = sum(data, dims=3) ./ pairs
    within = data .- sums .- means .+ sum(data, dims=(2,3)) ./ (periods*pairs)
    y, x, z = eachslice(within, dims=1)
    denom = sum(z .* x)
    abs(denom) > 1e-12 * sqrt(sum(abs2,z) * sum(abs2,x)) || error("unidentified")
    beta = sum(z .* y) / denom
    residual = sum(z .* (y .- beta .* x)) / length(z)
    beta, residual, within
end

function run(path)
    raw = read(path)
    req = JSON.parse(String(copy(raw)))
    req.schema == "ce.demand.v1" || error("schema")
    req.units == ["shares","USD/share","standardized shock"] || error("units")
    dates = Date.(req.periods)
    issorted(dates) && allunique(dates) && allunique(req.pairs) || error("keys")
    panel = fill(NaN, 3, length(dates), length(req.pairs))
    for (t, i, known, quantity, price, shift) in req.rows
        known <= req.cutoff_ns || error("future")
        isnan(panel[1,t,i]) || error("duplicate")
        panel[:,t,i] .= (log(quantity), log(price), shift)
    end
    all(isfinite, panel) || error("incomplete")
    first = @timed solve(panel)
    repeat = @timed solve(panel)
    beta, residual, within = repeat.value
    rows = [(t,i,within[:,t,i]...) for t in axes(panel,2) for i in axes(panel,3)]
    JSON.json((; schema=req.schema, request_id=req.request_id, cutoff_ns=req.cutoff_ns,
        units=req.units, snapshot_sha256=req.snapshot_sha256,
        input_sha256=bytes2hex(sha256(raw)), status="ok",
        julia=string(VERSION), json_version=string(pkgversion(JSON)), beta, residual, rows,
        peak_rss_bytes=Sys.maxrss(), first_seconds=first.time, repeat_seconds=repeat.time, repeat_bytes=repeat.bytes))
end

print(run(only(ARGS)))

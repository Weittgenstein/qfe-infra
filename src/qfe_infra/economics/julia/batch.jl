using JSON, SHA

function batch(solve, schema)
    raw = read(only(ARGS))
    req = JSON.parse(String(copy(raw)))
    req.schema == schema || error("invalid schema")
    first = @timed solve(req.parameters)
    repeat = @timed solve(req.parameters)
    first.value == repeat.value || error("non-reproducible solve")
    print(JSON.json((; schema, request_id=req.request_id, units=req.units,
        input_sha256=bytes2hex(sha256(raw)), status="ok", result=repeat.value,
        julia=string(VERSION), json_version=string(pkgversion(JSON)), peak_rss_bytes=Sys.maxrss(),
        first_seconds=first.time, repeat_seconds=repeat.time, repeat_bytes=repeat.bytes)))
end

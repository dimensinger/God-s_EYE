#!/usr/bin/env julia

# 在同一 Julia 进程内复用一个系统的全根，对其余系统执行 start-target 同伦。
# 这是半解析求解器的性能探针，不是最终生产后端。

using HomotopyContinuation

length(ARGS) >= 2 || error("usage: cube_pnp_homotopy_batch.jl START.txt TARGET.txt...")

@var z[1:8]

function read_system(path)
    polynomials = [0 * z[1] for _ in 1:8]
    for raw_line in eachline(path)
        line = strip(raw_line)
        if isempty(line) || startswith(line, "#")
            continue
        end
        fields = split(line)
        kind = fields[1]
        equation = parse(Int, fields[2])
        if kind == "Q"
            i = parse(Int, fields[3])
            j = parse(Int, fields[4])
            polynomials[equation] += parse(Float64, fields[5]) * z[i] * z[j]
        elseif kind == "L"
            i = parse(Int, fields[3])
            polynomials[equation] += parse(Float64, fields[4]) * z[i]
        elseif kind == "C"
            polynomials[equation] += parse(Float64, fields[3])
        else
            error("unknown sparse term kind: $kind")
        end
    end
    System(polynomials)
end

start_system = read_system(ARGS[1])
initial_elapsed = @elapsed initial_result = solve(
    start_system;
    start_system=:polyhedral,
    seed=UInt32(0x00c0ffee),
    show_progress=false,
)
start_roots = solutions(initial_result; only_nonsingular=false)
println("CUBE_PNP_BATCH_INITIAL ", initial_elapsed, " ", length(start_roots), " ", nfailed(initial_result))

for (index, path) in enumerate(ARGS[2:end])
    target_system = read_system(path)
    elapsed = @elapsed result = solve(
        start_system,
        target_system,
        start_roots;
        seed=UInt32(0x00c0ffee + index),
        show_progress=false,
    )
    roots = solutions(result; only_nonsingular=false)
    println(
        "CUBE_PNP_BATCH_TARGET ", index, " ", elapsed, " ",
        length(roots), " ", nfailed(result), " ", length(at_infinity(result)),
    )
end


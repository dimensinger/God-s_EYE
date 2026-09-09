#!/usr/bin/env julia

# 用 HomotopyContinuation.jl 追踪四点 Cube-PnP 方形系统的全部复根。
# 输入为 cube_pnp_polynomial.py::write_sparse_text 产生的稀疏单项式文本。

using HomotopyContinuation
using LinearAlgebra

if !(length(ARGS) in (1, 2))
    error("usage: julia cube_pnp_homotopy.jl SYSTEM.txt [SEED_UINT32]")
end

seed = length(ARGS) == 2 ? parse(UInt32, ARGS[2]) : UInt32(0x00c0ffee)

@var z[1:8]
polynomials = [0 * z[1] for _ in 1:8]

for raw_line in eachline(ARGS[1])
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
        coefficient = parse(Float64, fields[5])
        polynomials[equation] += coefficient * z[i] * z[j]
    elseif kind == "L"
        i = parse(Int, fields[3])
        coefficient = parse(Float64, fields[4])
        polynomials[equation] += coefficient * z[i]
    elseif kind == "C"
        coefficient = parse(Float64, fields[3])
        polynomials[equation] += coefficient
    else
        error("unknown sparse term kind: $kind")
    end
end

system = System(polynomials)
result = solve(
    system;
    start_system=:polyhedral,
    seed=seed,
    endgame_options=EndgameOptions(
        max_endgame_steps=10000,
        max_endgame_extended_steps=2000,
    ),
    show_progress=true,
)
roots = solutions(result; only_nonsingular=false)

println("CUBE_PNP_PATHS_TRACKED ", ntracked(result))
println("CUBE_PNP_PATHS_FAILED ", nfailed(result))
println("CUBE_PNP_PATHS_INFINITY ", length(at_infinity(result)))
println("CUBE_PNP_SINGULAR_ROOTS ", nsingular(result))
println("CUBE_PNP_NONSINGULAR_ROOTS ", nnonsingular(result))
println("CUBE_PNP_ROOT_COUNT ", length(roots))
for path_result in failed(result)
    println("CUBE_PNP_FAILED_PATH ", sprint(show, path_result))
end
for (root_index, root) in enumerate(roots)
    fields = String[]
    for value in root
        push!(fields, string(real(value)))
        push!(fields, string(imag(value)))
    end
    println("CUBE_PNP_ROOT ", root_index, " ", join(fields, " "))
end
println("CUBE_PNP_RESULT_BEGIN")
show(stdout, MIME("text/plain"), result)
println()
println("CUBE_PNP_RESULT_END")

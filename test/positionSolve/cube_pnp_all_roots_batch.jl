#!/usr/bin/env julia

# 单进程内逐系统执行 polyhedral homotopy，批量输出原二角系统全部根。

using HomotopyContinuation
using Printf

isempty(ARGS) && error("usage: cube_pnp_all_roots_batch.jl SYSTEM.txt...")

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

function emit_case(case_index, elapsed, result)
    roots = solutions(result; only_nonsingular=false)
    println(
        "CUBE_PNP_BATCH_CASE ", case_index, " ", elapsed, " ", ntracked(result), " ",
        nfailed(result), " ", length(at_infinity(result)), " ", nsingular(result), " ",
        nnonsingular(result), " ", length(roots),
    )
    for root in roots
        print("CUBE_PNP_BATCH_ROOT ", case_index)
        for value in root
            @printf(" %.17g %.17g", real(value), imag(value))
        end
        println()
    end
    roots
end

for (case_index, path) in enumerate(ARGS)
    system = read_system(path)
    elapsed = @elapsed result = solve(
        system;
        start_system=:polyhedral,
        seed=UInt32(0x00c0ffee + case_index - 1),
        endgame_options=EndgameOptions(
            max_endgame_steps=10000,
            max_endgame_extended_steps=2000,
        ),
        show_progress=false,
    )
    emit_case(case_index, elapsed, result)
end

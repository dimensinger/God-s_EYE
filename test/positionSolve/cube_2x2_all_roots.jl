#!/usr/bin/env julia

# 批量追踪一角度四角点系统的全部复根，供二步法参考 oracle 使用。

using HomotopyContinuation
using Printf

isempty(ARGS) && error("usage: cube_2x2_all_roots.jl SYSTEM.txt...")

@var z[1:6]

function read_polynomials(path)
    polynomials = [0 * z[1] for _ in 1:7]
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
    polynomials
end

for (case_index, path) in enumerate(ARGS)
    polynomials = read_polynomials(path)
    # 固定省略第一条距离式；完整七式在 Python 侧统一回代。
    system = System(polynomials[2:7])
    elapsed = @elapsed result = solve(
        system;
        start_system=:polyhedral,
        seed=UInt32(0x2cbe0000 + case_index),
        show_progress=false,
    )
    roots = solutions(result; only_nonsingular=false)
    println(
        "CUBE_2X2_CASE ", case_index, " ", elapsed, " ", ntracked(result), " ",
        nfailed(result), " ", length(at_infinity(result)), " ", nsingular(result), " ",
        nnonsingular(result), " ", length(roots),
    )
    for root in roots
        print("CUBE_2X2_ROOT ", case_index)
        for value in root
            @printf(" %.17g %.17g", real(value), imag(value))
        end
        println()
    end
end

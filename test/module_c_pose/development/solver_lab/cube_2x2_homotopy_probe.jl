#!/usr/bin/env julia

# 测量一角度 6×6 方程子集的 polyhedral 路径数和有限根数。

using HomotopyContinuation

isempty(ARGS) && error("usage: cube_2x2_homotopy_probe.jl SYSTEM.txt...")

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

for (path_index, path) in enumerate(ARGS)
    polynomials = read_polynomials(path)
    full_system = System(polynomials)
    square_input = haskey(ENV, "CUBE_2X2_SQUARE_INPUT")
    omissions = square_input ? [0] :
        (haskey(ENV, "CUBE_2X2_OMIT_ONLY") ? [parse(Int, ENV["CUBE_2X2_OMIT_ONLY"])] : 1:6)
    for omitted in omissions
        keep = square_input ? collect(1:6) : [index for index in 1:7 if index != omitted]
        system = System(polynomials[keep])
        volume = mixed_volume(system)
        println("CUBE_2X2_BKK ", basename(path), " ", omitted, " ", volume)
        elapsed = @elapsed result = solve(
            system;
            start_system=:polyhedral,
            seed=UInt32(0x2cbe0000 + 6 * (path_index - 1) + omitted),
            show_progress=false,
        )
        roots = solutions(result; only_nonsingular=false)
        valid = square_input ? roots :
            filter(root -> maximum(abs.(evaluate(full_system, root))) < 1e-7, roots)
        valid_real = filter(root -> maximum(abs.(imag.(root))) < 1e-8, valid)
        positive = filter(root -> all(real.(root[1:4]) .> 0.0), valid_real)
        physical = filter(
            root -> abs(atan(real(root[6]), real(root[5]))) <= pi / 2 + 1e-8,
            positive,
        )
        println(
            "CUBE_2X2_PROBE ", basename(path), " ", omitted, " ", elapsed, " ",
            ntracked(result), " ", length(roots), " ", length(valid), " ",
            length(valid_real), " ", length(positive), " ", length(physical), " ",
            nfailed(result), " ", length(at_infinity(result)), " ",
            nsingular(result), " ", nnonsingular(result),
        )
    end
end

# Minimal .npy I/O for Float64 arrays: Julia (nx, N) column-major is numpy (N, nx) in C order.

function write_npy(path::AbstractString, a::AbstractArray{Float64})
    shape = reverse(size(a))
    shp = length(shape) == 1 ? "($(shape[1]),)" : "(" * join(shape, ", ") * ")"
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': $shp, }"
    pad = 64 - (10 + length(header) + 1) % 64
    header *= " "^pad * "\n"
    open(path, "w") do io
        write(io, UInt8[0x93], "NUMPY", UInt8[1, 0], UInt16(length(header)), header)
        write(io, collect(a))
    end
    return path
end

function read_npy(path::AbstractString)
    open(path) do io
        magic = read(io, 6)
        magic[2:6] == Vector{UInt8}("NUMPY") || error("not an npy file: $path")
        major = read(io, UInt8); read(io, UInt8)
        hlen = major == 1 ? Int(read(io, UInt16)) : Int(read(io, UInt32))
        header = String(read(io, hlen))
        occursin("'<f8'", header) || error("only <f8 supported: $header")
        occursin("'fortran_order': False", header) || error("fortran order not supported")
        dims = [parse(Int, s) for s in split(match(r"'shape': \(([^)]*)\)", header)[1], ",") if !isempty(strip(s))]
        data = Vector{Float64}(undef, prod(dims; init=1))
        read!(io, data)
        return isempty(dims) ? data[1] : (length(dims) == 1 ? data : reshape(data, reverse(dims)...))
    end
end

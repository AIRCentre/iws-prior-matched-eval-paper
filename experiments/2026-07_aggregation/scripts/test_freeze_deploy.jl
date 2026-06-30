# test_freeze_deploy.jl - the hash underneath the freeze record. A wrong digest would let
# the deployed bytes and the lockbox-read bytes diverge unnoticed, so file_sha256 is pinned
# against the canonical SHA-256 test vectors and against coreutils on real bytes, the two
# independent checks that catch a byte-order or encoding slip before the freeze is trusted.

using Test, SHA
include(joinpath(@__DIR__, "freeze_deploy.jl"))

@testset "file_sha256 known vectors" begin
    # canonical SHA-256: empty input, and "abc" (FIPS 180-4 examples)
    mktemp() do path, io
        close(io)
        write(path, "")
        @test file_sha256(path) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    end
    mktemp() do path, io
        close(io)
        write(path, "abc")
        @test file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    end
end

@testset "file_sha256 matches coreutils" begin
    # the generator's hash must equal sha256sum on the same bytes, byte-for-byte
    mktemp() do path, io
        close(io)
        write(path, rand(UInt8, 4096))
        ours = file_sha256(path)
        theirs = split(readchomp(`sha256sum $path`))[1]
        @test ours == theirs
    end
end

using HDF5, NIfTI
import MedEye3d.ShadersAndVerticiesForSupervoxels: populateNiftiWithH5, processVerticesAndIndicesForSv, getCurrentSupervoxelSlice

@testset "HDF5 and supervoxel helpers" begin
    dir = mktempdir()

    @testset "populateNiftiWithH5 swaps the voxels of a NIfTI file" begin
        inputPath, h5Path, outputPath = joinpath(dir, "in.nii"), joinpath(dir, "volume.h5"), joinpath(dir, "out.nii")
        niwrite(inputPath, NIVolume(zeros(Float32, 4, 5, 6); voxel_size=(1.0f0, 1.0f0, 1.0f0)))
        replacement = Float32[i + 10j + 100k for i in 1:4, j in 1:5, k in 1:6]
        h5open(h5Path, "w") do file
            group = create_group(file, "study")      # the first dataset is found inside groups too
            group["volume"] = replacement
        end
        @test_logs (:info, r"Successfully created new NIfTI file") populateNiftiWithH5(inputPath, h5Path, outputPath)
        written = niread(outputPath)
        @test size(written) == (4, 5, 6)
        @test Array(written.raw) == replacement
        @test Array(niread(inputPath).raw) == zeros(Float32, 4, 5, 6)     # the input file is left as it was
        # no spacing attribute in the HDF5 file: 1 mm voxels
        @test written.header.pixdim[2:4] == (1.0f0, 1.0f0, 1.0f0)

        emptyPath = joinpath(dir, "empty.h5")
        h5open(file -> create_group(file, "nothing_here"), emptyPath, "w")
        @test_throws ErrorException populateNiftiWithH5(inputPath, emptyPath, joinpath(dir, "never.nii"))
    end

    @testset "supervoxel outlines per axis and slice" begin
        # one triangle; the first point of each entry is the supervoxel centre, which is not drawn
        points = Float64[9 9 9; 0 0 0; 2.5 0.5 0.25; 1.25 2.5 2.75]
        triangles = zeros(Float64, 1, 4, 3, 1)
        triangles[1, :, :, 1] = points
        h5Path = joinpath(dir, "supervoxels.h5")
        h5open(file -> (file["tetr_dat"] = triangles), h5Path, "w")

        outlines = processVerticesAndIndicesForSv(h5Path, "tetr_dat")
        @test sort(collect(keys(outlines))) == [1, 2, 3]
        for axis in 1:3
            slices = outlines[axis]
            # the triangle spans 0 to 2.5 or 2.75 along every axis: planes at 0, 1 and 2
            @test sort(collect(keys(slices))) == [1, 2, 3]
            @test [slices[n]["slice_position"] for n in 1:3] == [0.0, 1.0, 2.0]
            # the plane through the lowest corner cuts nothing
            @test isempty(slices[1]["supervoxel_vertices"]) && isempty(slices[1]["supervoxel_indices"])
            for n in 2:3
                vertices, indices = slices[n]["supervoxel_vertices"], slices[n]["supervoxel_indices"]
                # a plane through a triangle gives one line: two points of three coordinates
                @test length(vertices) == 6 && eltype(vertices) == Float32
                @test indices == UInt32[0, 1]
                @test all(isfinite, vertices) && all(v -> -1 <= v <= 1, vertices)
            end
        end
    end

    @testset "getCurrentSupervoxelSlice picks the nearest stored slice" begin
        entry(position) = Dict{String,Any}("supervoxel_vertices" => Float32[position], "supervoxel_indices" => UInt32[0], "slice_position" => position)
        outlines = Dict{Int,Dict{Int,Dict{String,Any}}}(3 => Dict(1 => entry(1.0), 2 => entry(2.0), 3 => entry(5.0)))
        @test getCurrentSupervoxelSlice(outlines, 3, 1)["slice_position"] == 1.0
        @test getCurrentSupervoxelSlice(outlines, 3, 4)["slice_position"] == 5.0
        @test getCurrentSupervoxelSlice(outlines, 3, Int32(40))["slice_position"] == 5.0
        # no outlines for this axis: an empty slice
        missingAxis = @test_logs (:warn, r"No supervoxels available for axis 1") getCurrentSupervoxelSlice(outlines, 1, 2)
        @test isempty(missingAxis["supervoxel_vertices"]) && missingAxis["slice_position"] == 2.0
        emptyAxis = Dict{Int,Dict{Int,Dict{String,Any}}}(2 => Dict{Int,Dict{String,Any}}())
        @test isempty(getCurrentSupervoxelSlice(emptyAxis, 2, 1)["supervoxel_indices"])
    end
end

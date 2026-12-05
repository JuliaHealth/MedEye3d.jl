using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs, MedEye3d.StructsManag
using .HeadlessHelpers

@testset "slices and voxel coordinates" begin
    volume = small_volume()                      # value = 100i + 10j + k, size 6 x 5 x 4
    raw = ThreeDimRawDat{Float32}(Float32, "ct", copy(volume))

    @testset "threeToTwoDimm takes the slice along the chosen dimension" begin
        axial = threeToTwoDimm(Float32, 3, 3, raw)
        @test axial isa TwoDimRawDat{Float32} && axial.name == "ct"
        @test axial.dat == volume[:, :, 3] && size(axial.dat) == (6, 5)
        @test axial.dat[2, 4] == 243              # i = 2, j = 4, k = 3
        @test threeToTwoDimm(Float32, 2, 1, raw).dat == volume[2, :, :]
        @test threeToTwoDimm(Float32, 5, 2, raw).dat == volume[:, 5, :]
        # a slice number past the end shows the last slice
        @test threeToTwoDimm(Float32, 99, 3, raw).dat == volume[:, :, 4]
        # the slice is a view: writing to it writes to the volume
        axial.dat[1, 1] = -1
        @test raw.dat[1, 1, 3] == -1
    end

    @testset "modSlice! and modifySliceFull!" begin
        slice = TwoDimRawDat{Float32}(Float32, "mask", zeros(Float32, 4, 4))
        coords = [CartesianIndex(1, 2), CartesianIndex(3, 4)]
        @test modSlice!(slice, coords, 7.0f0) === slice
        @test slice.dat[1, 2] == 7 && slice.dat[3, 4] == 7 && sum(slice.dat) == 14

        for (dim, index) in ((3, (2, 3, 4)), (2, (2, 4, 3)), (1, (4, 2, 3)))
            scroll = headless_scroll_data(dimensionToScroll=dim)
            modifySliceFull!(scroll, 4, [CartesianIndex(2, 3)], "manualModif", 1.0f0)
            mask = scroll.dataToScroll[2].dat
            @test findall(!iszero, mask) == [CartesianIndex(index)]
            @test all(iszero, scroll.dataToScroll[1].dat .- small_volume())   # the CT is untouched
        end
        scroll = headless_scroll_data()
        @test_throws DomainError modifySliceFull!(scroll, 1, [CartesianIndex(1, 1)], "manualModif", 1)   # Int into a Float32 volume
    end

    @testset "getSlicesNumber and getThreeDims" begin
        @test getSlicesNumber(headless_scroll_data(dimensionToScroll=1)) == 6
        @test getSlicesNumber(headless_scroll_data(dimensionToScroll=2)) == 5
        @test getSlicesNumber(headless_scroll_data(dimensionToScroll=3)) == 4
        dims = getThreeDims([("a", zeros(Float32, 2, 2, 2)), ("b", ones(UInt8, 1, 2, 3))])
        @test dims[1] isa ThreeDimRawDat{Float32} && dims[1].name == "a"
        @test dims[2] isa ThreeDimRawDat{UInt8} && dims[2].type == UInt8 && size(dims[2].dat) == (1, 2, 3)
    end

    @testset "cartTwoToThree puts the slice number on the scrolled dimension" begin
        at(dim) = cartTwoToThree(DataToScrollDims(dimensionToScroll=dim), 7, CartesianIndex(3, 5))
        @test at(3) == CartesianIndex(3, 5, 7)
        @test at(2) == CartesianIndex(3, 7, 5)
        @test at(1) == CartesianIndex(7, 3, 5)
    end

    @testset "getHeightToWidthRatio reads texture size and voxel aspect from the plane" begin
        base = CalcDimsStruct(windowWidth=600, windowHeight=480, fractionOfMainIm=0.8f0)
        plane(dim) = getHeightToWidthRatio(base, DataToScrollDims(imageSize=(24, 32, 40), voxelSize=(1.0, 2.0, 5.0), dimensionToScroll=dim))
        axial, coronal, sagittal = plane(3), plane(2), plane(1)
        @test (axial.imageTextureWidth, axial.imageTextureHeight, axial.heightToWithRatio) == (24, 32, 2.0f0)       # dims 1, 2
        @test (coronal.imageTextureWidth, coronal.imageTextureHeight, coronal.heightToWithRatio) == (24, 40, 5.0f0)  # dims 1, 3
        @test (sagittal.imageTextureWidth, sagittal.imageTextureHeight, sagittal.heightToWithRatio) == (32, 40, 2.5f0) # dims 2, 3
        @test axial.windowWidth == 600 && axial.windowHeight == 480
    end

    @testset "undo vector keeps the newest entries" begin
        state = StateDataFields(textDispObj=quiet_words(), maxLengthOfForUndoVector=3)
        for n in 1:5
            addToforUndoVector(state, () -> n)
        end
        @test length(state.forUndoVector) == 3
        @test [f() for f in state.forUndoVector] == [3, 4, 5]
    end
end

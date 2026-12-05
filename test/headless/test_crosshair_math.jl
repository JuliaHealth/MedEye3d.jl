using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs, MedEye3d.StructsManag
import MedEye3d.ShadersAndVerticiesForLine: realSpacePoint, passiveTexPoint, passiveTexToWindLeftX, passiveTexToWindRightX, passiveTexToWindY, skipSlice, line_vertices, line_indices
import MedEye3d.ReactOnMouseClickAndDrag: getNewY
using .HeadlessHelpers

@testset "crosshair coordinates" begin
    @testset "texture position to physical position (axial plane)" begin
        spacing, origin = [(2.0, 3.0, 4.0)], [(10.0, 20.0, 30.0)]
        point = realSpacePoint(3.0, 4.0, 5, 3, spacing, origin)
        @test length(point) == 3
        # one step along an axis moves the point by the spacing of that axis
        @test realSpacePoint(4.0, 4.0, 5, 3, spacing, origin) - point ≈ [2.0, 0.0, 0.0]
        @test realSpacePoint(3.0, 5.0, 5, 3, spacing, origin) - point ≈ [0.0, 3.0, 0.0]
        @test realSpacePoint(3.0, 4.0, 6, 3, spacing, origin) - point ≈ [0.0, 0.0, 4.0]
        # moving the origin moves the point by the same vector
        @test realSpacePoint(3.0, 4.0, 5, 3, spacing, [(11.0, 18.0, 30.5)]) - point ≈ [1.0, -2.0, 0.5]
    end

    @testset "physical position to the other image's texture position" begin
        # same geometry: the position maps onto itself
        spacing, origin = [(1.5, 1.5, 2.0)], [(10.0, -20.0, 30.0)]
        @test passiveTexPoint(realSpacePoint(7.0, 9.0, 11, 3, spacing, origin), spacing, origin) ≈ [7.0, 9.0, 11.0]
        # an origin shift of one voxel moves the index by one
        shifted = [(11.5, -20.0, 30.0)]
        @test passiveTexPoint(realSpacePoint(7.0, 9.0, 11, 3, spacing, origin), spacing, shifted) ≈ [6.0, 9.0, 11.0]
        # in an image with half the spacing, two points are twice as many voxels apart
        fine = [(0.75, 0.75, 1.0)]
        apart = passiveTexPoint(realSpacePoint(9.0, 12.0, 14, 3, spacing, origin), fine, origin) -
                passiveTexPoint(realSpacePoint(7.0, 9.0, 11, 3, spacing, origin), fine, origin)
        @test apart ≈ [4.0, 6.0, 6.0]
    end

    @testset "texture position to window position" begin
        calc = CalcDimsStruct(windowWidth=600, windowHeight=480, fractionOfMainIm=0.8f0)
        calc = getHeightToWidthRatio(calc, DataToScrollDims(imageSize=(24, 32, 40), voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3))
        left = getMainVerticies(calc, MultiImage, 1)
        right = getMainVerticies(calc, MultiImage, 2)
        # the right image starts half the image strip (240 px) after the left one
        for texel in (1.0, 6.0, 12.0, 24.0)
            @test passiveTexToWindRightX(texel, right) - passiveTexToWindLeftX(texel, left) ≈ 240 atol = 1
        end
        # columns are spread evenly: 24 texels cover the same width on either side
        widthLeft = passiveTexToWindLeftX(24.0, left) - passiveTexToWindLeftX(0.0, left)
        widthRight = passiveTexToWindRightX(24.0, right) - passiveTexToWindRightX(0.0, right)
        @test widthLeft == widthRight && 0 < widthLeft <= 240
        @test issorted([passiveTexToWindLeftX(Float64(t), left) for t in 0:24])
        # rows: texture row 0 is the bottom of the window, row 32 the top
        @test passiveTexToWindY(0.0, left) == 480
        @test passiveTexToWindY(32.0, left) == 0
        @test passiveTexToWindY(16.0, left) == 240
        # passiveTexToWindY inverts the mouse mapping getNewY
        for row in 1:32
            @test getNewY(passiveTexToWindY(Float64(row), left), left) == row
        end
    end

    @testset "crosshair template" begin
        @test length(line_vertices) == 12 && eltype(line_vertices) == Float32
        @test line_indices == UInt32[0, 1, 2, 3]
    end

    @testset "skipSlice moves a state to a slice without drawing" begin
        state = headless_state()                 # 6 x 5 x 4 volume scrolled along dimension 3
        skipSlice(state, 3)
        @test state.currentDisplayedSlice == 3 && state.isSliceChanged
        @test state.currentlyDispDat.sliceNumber == 3
        @test state.currentlyDispDat.listOfDataAndImageNames[1].dat == small_volume()[:, :, 3]
        @test state.lastRecordedMousePosition == CartesianIndex(1, 1, 3)
        @test [line.text for line in state.currentlyDispDat.textToDisp] == ["main", "slice 3"]
        skipSlice(state, 99)
        @test state.currentDisplayedSlice == 4   # clamped to the last slice
        skipSlice(state, -5)
        @test state.currentDisplayedSlice == 1   # and to the first

        sagittal = headless_state(dimensionToScroll=1)
        skipSlice(sagittal, 5)
        @test sagittal.currentlyDispDat.listOfDataAndImageNames[1].dat == small_volume()[5, :, :]
        @test sagittal.lastRecordedMousePosition == CartesianIndex(5, 1, 1)
    end
end

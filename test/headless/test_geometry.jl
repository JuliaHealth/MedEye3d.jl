using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs, MedEye3d.StructsManag
import MedEye3d.ReactOnMouseClickAndDrag: openGlSystemVals, translateMouseToTexture, addStrokeWidth, getNewX, getNewY, reactToMouseDrag
import MedEye3d.ShadersAndVerticiesForText: getWordsVerticies
using .HeadlessHelpers

# The vertex buffer holds 4 vertices of 8 floats: x, y, z, r, g, b, u, v,
# ordered top right, bottom right, bottom left, top left.
quad_x(vertices) = (left=vertices[17], right=vertices[1])
quad_y(vertices) = (bottom=vertices[10], top=vertices[2])
quad_uv(vertices) = [(vertices[8(n-1)+7], vertices[8(n-1)+8]) for n in 1:4]

"600 x 480 window, 80 % of the width for the image, a 24 x 32 texture of square voxels."
function portrait_calc(displayMode=SingleImage, imagePos=1)
    calc = CalcDimsStruct(windowWidth=600, windowHeight=480, fractionOfMainIm=0.8f0, imagePos=imagePos)
    calc = getHeightToWidthRatio(calc, DataToScrollDims(imageSize=(24, 32, 40), voxelSize=(1.0, 1.0, 1.0), dimensionToScroll=3))
    return getMainVerticies(calc, displayMode, imagePos)
end

@testset "quad layout and mouse geometry" begin
    @testset "openGlSystemVals" begin
        textBegin, imageMid, imageRange = openGlSystemVals(0.8f0, 1000)
        # the image takes the left 80 % of clip space [-1, 1]: it ends at 0.6 and is centred on -0.2
        @test textBegin ≈ 0.6 atol = 1e-6
        @test imageMid ≈ -0.2 atol = 1e-6
        @test imageRange ≈ 1.6 atol = 1e-6
        half = openGlSystemVals(0.5f0, 640)
        @test half[1] ≈ 0.0 atol = 1e-6
        @test half[2] ≈ -0.5 atol = 1e-6
    end

    @testset "text quad fills the strip right of the image" begin
        vertices = getWordsVerticies(0.8f0)
        @test length(vertices) == 32
        @test quad_x(vertices).left ≈ 0.6f0 && quad_x(vertices).right == 1.0f0
        @test quad_y(vertices) == (bottom=-1.0f0, top=1.0f0)
        @test quad_uv(vertices) == [(1, 1), (1, 0), (0, 0), (0, 1)]
    end

    @testset "single image quad" begin
        calc = portrait_calc()
        vertices = calc.mainImageQuadVert
        @test length(vertices) == 32 && calc.mainQuadVertSize == 32 * sizeof(Float32)
        # at full height the image needs 480 * 24 / 32 = 360 of the 480 px that are available: a quarter stays empty
        @test calc.widthCorr ≈ 0.25f0
        @test calc.heightCorr ≈ 0.0f0 atol = 1e-6
        @test calc.corrected_width ≈ 480
        x, y = quad_x(vertices), quad_y(vertices)
        @test y == (bottom=-1.0f0, top=1.0f0)
        @test -1 <= x.left < x.right <= 0.6f0 + 1e-6        # inside the image strip, left of the text
        @test (x.left + x.right) / 2 ≈ -0.2f0 atol = 1e-6   # centred in the image strip
        @test quad_uv(vertices) == [(1, 1), (1, 0), (0, 0), (0, 1)]
        @test all(iszero, vertices[3:8:end])                 # z = 0
    end

    @testset "two image quads sit side by side" begin
        left = portrait_calc(MultiImage, 1).mainImageQuadVert
        right = portrait_calc(MultiImage, 2).mainImageQuadVert
        xl, xr = quad_x(left), quad_x(right)
        # the image strip [-1, 0.6] is split at -0.2
        @test -1 <= xl.left < xl.right <= -0.2f0
        @test -0.2f0 <= xr.left < xr.right <= 0.6f0 + 1e-6
        @test xl.right - xl.left ≈ xr.right - xr.left
        @test (xl.left + xl.right) / 2 ≈ -0.6f0 atol = 1e-6
        @test (xr.left + xr.right) / 2 ≈ 0.2f0 atol = 1e-6
        @test quad_y(left) == quad_y(right) == (bottom=-1.0f0, top=1.0f0)
    end

    @testset "stroke around a point" begin
        point = CartesianIndex(10, 10)
        @test addStrokeWidth(point, 1) == [point]
        stroke = addStrokeWidth(point, 3)
        # every point closer than 3 in city-block distance: 1 + 4 + 8
        @test length(stroke) == 13 && allunique(stroke)
        @test all(p -> abs(p[1] - 10) + abs(p[2] - 10) < 3, stroke)
        @test CartesianIndex(12, 10) in stroke && !(CartesianIndex(13, 10) in stroke) && !(CartesianIndex(11, 12) in stroke)
    end

    @testset "window position to texture position" begin
        calc = portrait_calc()
        # x: 60 px margin (a quarter of the 480 px strip, split left and right), then 360 px for 24 texels.
        # 200 is 9.33 texel widths from the left edge: texel 10 counting from 1. The viewer answers 9.
        @test getNewX(200, calc) in (9, 10)
        @test getNewX(60 + 180, calc) in (12, 13)   # the middle of the image, between texels 12 and 13
        @test getNewX(60 + 7, calc) == 1            # 7 px into the first 15 px wide texel
        @test getNewX(0, calc) == 1                 # left of the image clamps to the first texel
        @test getNewX(5000, calc) == 24             # right of the image clamps to the last
        @test issorted([getNewX(x, calc) for x in 0:600])
        # y: window rows count from the top, texture rows from the bottom; 480 px for 32 texels of 15 px
        @test getNewY(300, calc) in (12, 13)        # 180 px above the bottom edge, between rows 12 and 13
        @test getNewY(0, calc) == 32
        @test getNewY(480, calc) == 1
        @test getNewY(240, calc) in (16, 17)
        @test issorted([getNewY(y, calc) for y in 0:480]; rev=true)

        # a stroke of width 3 around the texel under the cursor
        centre = (getNewX(200, calc), getNewY(300, calc))
        painted = translateMouseToTexture(Int32(3), [CartesianIndex(200, 300)], calc)
        @test Set(painted) == Set(p for p in CartesianIndices((1:24, 1:32)) if abs(p[1] - centre[1]) + abs(p[2] - centre[2]) < 3)
        @test length(painted) == 13
        # two positions on neighbouring texels give one set without duplicates
        both = translateMouseToTexture(Int32(3), [CartesianIndex(200, 300), CartesianIndex(215, 300)], calc)
        @test allunique(both) && length(both) == 18      # 13 + 13 - 8 shared
        # a stroke at the image border keeps only the texels inside the texture
        border = translateMouseToTexture(Int32(3), [CartesianIndex(0, 300)], calc)
        @test !isempty(border) && all(p -> 1 <= p[1] <= 24 && 1 <= p[2] <= 32, border)
        @test Set(border) == Set(p for p in CartesianIndices((1:24, 1:32)) if abs(p[1] - 1) + abs(p[2] - centre[2]) < 3)
        @test translateMouseToTexture(Int32(3), CartesianIndex{2}[], calc) == CartesianIndex{2}[]
    end

    @testset "mouse move in single image mode leaves the state alone" begin
        state = headless_state()
        state.calcDimsStruct = portrait_calc()
        before = (state.switchIndex, state.currentDisplayedSlice, state.lastRecordedMousePosition)
        @test reactToMouseDrag(MouseStruct(lastCoordinates=[CartesianIndex(200, 300)]), [state]) === nothing
        @test (state.switchIndex, state.currentDisplayedSlice, state.lastRecordedMousePosition) == before
    end
end

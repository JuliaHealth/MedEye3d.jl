using GLFW, Statistics
using MedEye3d.ForDisplayStructs
import MedEye3d.DisplayDataManag: getDisplayedData, setDisplayedData
using .SyntheticData, .DisplayHarness

# Sample areas inside the image, as fractions from the left and from the bottom.
# The CT pattern is 50 brighter in its right half and 20 brighter in its top quarter.
const LOWER_LEFT = ((0.08, 0.42), (0.08, 0.68))
const LOWER_RIGHT = ((0.58, 0.92), (0.08, 0.68))
const TOP_LEFT = ((0.08, 0.42), (0.82, 0.95))
gray(pixels, region) = mean_rgb(pixels, region)[1]

@testset "single CT image" begin
    viewer = open_viewer((write_ct(mktempdir()), "CT"))
    try
        slice() = probe(states -> states[1].currentDisplayedSlice, viewer)

        @testset "state after opening" begin
            @test viewer.instance.displayMode == SingleImage
            @test viewer.instance.voxelArrayShapes == [CT_SIZE, CT_SIZE]          # the CT and the mask painted on it
            @test viewer.instance.voxelArrayTypes == [Float32, Float32]
            info = probe(viewer) do states
                state = states[1]
                (count=length(states), slice=state.currentDisplayedSlice, dimension=state.onScrollData.dimensionToScroll,
                    slices=state.onScrollData.slicesNumber, spacing=state.spacingsValue, origin=state.originValue,
                    imageSize=state.onScrollData.dataToScrollDims.imageSize, voxelSize=state.onScrollData.dataToScrollDims.voxelSize,
                    texture=(state.calcDimsStruct.imageTextureWidth, state.calcDimsStruct.imageTextureHeight),
                    names=[t.name for t in state.mainForDisplayObjects.listOfTextSpecifications],
                    editable=[t.name for t in state.textureToModifyVec])
            end
            @test info.count == 1
            @test (info.slice, info.dimension, info.slices) == (1, 3, CT_SIZE[3])
            # spatial metadata of the NIfTI file as the viewer stores it
            @test collect(info.spacing) ≈ collect(CT_SPACING)
            @test collect(info.origin) ≈ collect(CT_ORIGIN)
            @test info.imageSize == CT_SIZE
            @test collect(info.voxelSize) ≈ collect(CT_SPACING)
            @test info.texture == (CT_SIZE[1], CT_SIZE[2])
            @test info.names == ["CTIm", "manualModif"]
            @test info.editable == ["manualModif"]
        end

        opening = frame(viewer)
        image = image_region(viewer, opening)

        @testset "first frame shows slice 1" begin
            @test size(opening, 1) == 4
            @test size(opening, 2) / size(opening, 3) ≈ 600 / 480
            @test any(!iszero, @view opening[1:3, image.x, image.y])                # not blank
            # the image is a quad left of the text strip, with black around it
            @test last(image.x) < first(text_region(viewer, opening).x)
            @test all(iszero, @view opening[1:3, 1:(first(image.x)-3), :])
            # CT values of slice 1: 3, 53 in the brighter half, 23 in the brighter top quarter
            @test gray(opening, part(image, LOWER_LEFT...)) ≈ expected_gray(3) atol = 3
            @test gray(opening, part(image, LOWER_RIGHT...)) ≈ expected_gray(53) atol = 3
            @test gray(opening, part(image, TOP_LEFT...)) ≈ expected_gray(23) atol = 3
            # the second voxel dimension points down on screen: its low end is the top quarter
            @test gray(opening, part(image, TOP_LEFT...)) > gray(opening, part(image, LOWER_LEFT...)) + 10
            @test gray(opening, part(image, LOWER_RIGHT...)) > gray(opening, part(image, LOWER_LEFT...)) + 40
            # a CT is drawn in grey
            sample = @view opening[1:3, part(image, LOWER_RIGHT...).x, part(image, LOWER_RIGHT...).y]
            @test maximum(abs.(Int.(sample[1, :, :]) .- Int.(sample[3, :, :]))) <= 1
            # text is drawn dark on a light strip
            text = @view opening[1, text_region(viewer, opening).x, :]
            @test mean(text) > 128
            @test count(<(100), text) > 20
        end

        @testset "scrolling" begin
            scroll(viewer, 1)
            second = frame(viewer)
            @test slice() == 2
            @test second != opening
            # one slice up is 3 more in CT value
            @test gray(second, part(image, LOWER_LEFT...)) - gray(opening, part(image, LOWER_LEFT...)) ≈ expected_gray(3) atol = 1.5
            # the text strip names the slice, so it changes too
            text = text_region(viewer, opening)
            @test (@view second[:, text.x, text.y]) != (@view opening[:, text.x, text.y])

            scroll(viewer, 18)
            twentieth = frame(viewer)
            @test slice() == 20
            # 60 and, in the top quarter, 80: both inside the window 0 to 100
            @test gray(twentieth, part(image, LOWER_LEFT...)) ≈ expected_gray(60) atol = 3
            @test gray(twentieth, part(image, TOP_LEFT...)) ≈ expected_gray(80) atol = 3
            @test probe(states -> states[1].lastRecordedMousePosition[3], viewer) == 20

            scroll(viewer, 100)
            @test slice() == CT_SIZE[3]                                            # stops at the last slice
            scroll(viewer, -100)
            @test slice() == 1                                                     # and at the first
            again = frame(viewer)
            @test (@view again[:, image.x, image.y]) == (@view opening[:, image.x, image.y])

            tap(viewer, GLFW.KEY_F)                                                # fast: 10 slices per step
            scroll(viewer, 1)
            @test slice() == 11
            tap(viewer, GLFW.KEY_S)                                                # slow again
            scroll(viewer, 1)
            @test slice() == 12
            scroll(viewer, 8)
            @test slice() == 20
        end

        @testset "window keys change the displayed range" begin
            texture() = probe(states -> (name=states[1].textureToModifyVec[1].name, range=copy(states[1].textureToModifyVec[1].minAndMaxValue)), viewer)
            default = frame(viewer)                                                # slice 20, window 0 to 100
            left, right = part(image, LOWER_LEFT...), part(image, LOWER_RIGHT...)  # CT values 60 and 110
            # 50 apart in CT value: this share of full brightness when both values are inside a window `width` wide
            contrast(pixels) = gray(pixels, right) - gray(pixels, left)
            expected_contrast(width) = expected_gray(50; range=width)
            chord(viewer, GLFW.KEY_LEFT_ALT, GLFW.KEY_1)                           # the window keys act on texture 1
            @test texture().name == "CTIm"

            tap(viewer, GLFW.KEY_F2)                                               # the CT preset of F2: -40 to 350
            soft = frame(viewer)
            @test texture().range == Float32[-40, 350]
            # a window 390 wide instead of 100 makes the same values darker and flattens the contrast
            @test gray(soft, left) < gray(default, left) - 20
            @test gray(soft, right) < gray(default, right) - 40
            @test contrast(soft) ≈ expected_contrast(390) atol = 1.5

            tap(viewer, GLFW.KEY_F6)                                               # upper bound down by 20 % of the width
            narrower = frame(viewer)
            @test texture().range ≈ Float32[-40, 272]
            @test gray(narrower, right) > gray(soft, right) + 3
            @test contrast(narrower) ≈ expected_contrast(312) atol = 1.5

            tap(viewer, GLFW.KEY_F7)                                               # upper bound up by 20 % of the width
            wider = frame(viewer)
            @test texture().range ≈ Float32[-40, 334.4]
            @test gray(wider, right) < gray(narrower, right) - 3
            @test contrast(wider) ≈ expected_contrast(374.4) atol = 1.5

            tap(viewer, GLFW.KEY_F4)                                               # lower bound down by 20 % of the width
            lower = frame(viewer)
            @test texture().range ≈ Float32[-114.88, 334.4]
            @test contrast(lower) ≈ expected_contrast(449.28) atol = 1.5
            # the wider the window, the flatter the contrast; left stays darker than right
            @test contrast(narrower) > contrast(wider) > contrast(lower) > 0
            @test all(pixels -> gray(pixels, left) < gray(pixels, right), (soft, narrower, wider, lower))
        end

        @testset "hiding and showing a texture" begin
            shown = frame(viewer)
            chord(viewer, GLFW.KEY_LEFT_CONTROL, GLFW.KEY_1)
            hidden = frame(viewer)
            @test all(iszero, @view hidden[1:3, image.x, image.y])
            chord(viewer, GLFW.KEY_LEFT_SHIFT, GLFW.KEY_1)
            @test (@view frame(viewer)[:, image.x, image.y]) == (@view shown[:, image.x, image.y])
        end

        @testset "painting on the mask" begin
            chord(viewer, GLFW.KEY_LEFT_ALT, GLFW.KEY_2)                           # the mouse paints on texture 2
            @test probe(states -> states[1].textureToModifyVec[1].name, viewer) == "manualModif"
            before = frame(viewer)
            clickX, clickY = 200, 300                                              # window coordinates
            paint(viewer, clickX, clickY)
            after = frame(viewer)

            mask = probe(states -> copy(states[1].onScrollData.dataToScroll[2].dat), viewer)
            painted = findall(!iszero, mask)
            # stroke width 3: the 13 voxels closer than 3 to the centre, all on the displayed slice
            @test length(painted) == 13
            @test all(p -> p[3] == 20, painted) && all(p -> mask[p] == 1, painted)
            centre = (mean(p[1] for p in painted), mean(p[2] for p in painted))
            @test all(p -> abs(p[1] - centre[1]) + abs(p[2] - centre[2]) < 3, painted)
            # the centre is the texel under the cursor, give or take 1.5 texels
            frameX, frameY = window_to_frame(viewer, after, clickX, clickY)
            texelWidth, texelHeight = length(image.x) / CT_SIZE[1], length(image.y) / CT_SIZE[2]
            underCursor = ((frameX - first(image.x)) / texelWidth + 0.5, (frameY - first(image.y)) / texelHeight + 0.5)
            @test abs(centre[1] - underCursor[1]) <= 1.5
            @test abs(centre[2] - underCursor[2]) <= 1.5

            # on screen: more green around the cursor, nothing else changes
            change = Int.(after[1:3, image.x, image.y]) .- Int.(before[1:3, image.x, image.y])
            @test all(iszero, change[1, :, :]) && all(iszero, change[3, :, :])
            @test all(>=(0), change[2, :, :]) && maximum(change[2, :, :]) > 30
            greener = findall(>(30), change[2, :, :])
            reach = 4.5                                                            # texels: stroke radius 3 and the 1.5 above
            @test all(p -> abs(p[1] + first(image.x) - 1 - frameX) <= reach * texelWidth, greener)
            @test all(p -> abs(p[2] + first(image.y) - 1 - frameY) <= reach * texelHeight, greener)
            # 13 texels of the 24 x 32 on screen
            @test length(greener) / (length(image.x) * length(image.y)) ≈ 13 / (CT_SIZE[1] * CT_SIZE[2]) rtol = 0.2

            # the mask belongs to slice 20: it is gone one slice up and back on return
            scroll(viewer, 1)
            above = frame(viewer)
            @test maximum(Int.(above[2, image.x, image.y]) .- Int.(above[1, image.x, image.y])) <= 1
            scroll(viewer, -1)
            @test (@view frame(viewer)[:, image.x, image.y]) == (@view after[:, image.x, image.y])
        end

        @testset "reading and replacing the displayed voxels" begin
            ct, mask = getDisplayedData(viewer.instance, Int32[1, 2])
            @test ct == reverse(ct_volume(), dims=2)                               # as loaded: second dimension reversed
            @test count(!iszero, mask) == 13
            @test getDisplayedData(viewer.instance, Int32(1)) == ct

            # a new mask: the half of every slice with the smaller first index
            newMask = zeros(Float32, CT_SIZE)
            newMask[1:(CT_SIZE[1]÷2), :, :] .= 1
            setDisplayedData(viewer.instance, [ct, newMask])
            scroll(viewer, 1); scroll(viewer, -1)                                  # redraw slice 20
            replaced = frame(viewer)
            green(region) = (rgb = mean_rgb(replaced, region); rgb[2] - rgb[1])
            # mask value 1 at half weight adds 0.5 to green
            @test green(part(image, LOWER_LEFT...)) ≈ 127.5 atol = 4
            @test green(part(image, LOWER_RIGHT...)) ≈ 0 atol = 1
            @test getDisplayedData(viewer.instance, Int32(2)) == newMask
            setDisplayedData(viewer.instance, [ct, zeros(Float32, CT_SIZE)])       # clean mask for the next tests
            scroll(viewer, 1); scroll(viewer, -1)
        end

        @testset "changing the slicing plane" begin
            axial = frame(viewer)
            # the CT window set by the window keys above, 449.28 wide, stays in force
            window = probe(states -> only(diff(states[1].mainForDisplayObjects.listOfTextSpecifications[1].minAndMaxValue)), viewer)
            @test window ≈ 334.4 + 114.88
            plane() = probe(viewer) do states
                state = states[1]
                (dimension=state.onScrollData.dimensionToScroll, slices=state.onScrollData.slicesNumber, slice=state.currentDisplayedSlice,
                    texture=(state.calcDimsStruct.imageTextureWidth, state.calcDimsStruct.imageTextureHeight),
                    scrollDims=state.onScrollData.dataToScrollDims.dimensionToScroll)
            end

            chord(viewer, GLFW.KEY_SPACE, GLFW.KEY_1)                              # slices along the first dimension
            @test plane() == (dimension=1, slices=CT_SIZE[1], slice=1, texture=(CT_SIZE[2], CT_SIZE[3]), scrollDims=1)
            sagittal = frame(viewer)
            region = image_region(viewer, sagittal)
            @test length(region.x) < length(region.y)
            # slice 1 of dimension 1: the value is 3k, with k up the screen, and 20 more where the second dimension is low.
            # That end is on the right, because the loader reverses the second dimension.
            low, high = gray(sagittal, part(region, (0.1, 0.6), (0.05, 0.15))), gray(sagittal, part(region, (0.1, 0.6), (0.85, 0.95)))
            @test high - low ≈ expected_gray(3 * 0.8 * CT_SIZE[3]; range=window) atol = 3
            band = gray(sagittal, part(region, (0.80, 0.95), (0.45, 0.55))) - gray(sagittal, part(region, (0.1, 0.6), (0.45, 0.55)))
            @test band ≈ expected_gray(20; range=window) atol = 1.5
            scroll(viewer, 15)                                                     # into the half that is 50 brighter
            @test plane().slice == 16
            @test gray(frame(viewer), part(region, (0.1, 0.6), (0.05, 0.15))) - low ≈ expected_gray(50; range=window) atol = 1.5

            chord(viewer, GLFW.KEY_SPACE, GLFW.KEY_2)                              # slices along the second dimension
            @test plane().dimension == 2 && plane().slices == CT_SIZE[2] && plane().texture == (CT_SIZE[1], CT_SIZE[3])
            coronal = frame(viewer)
            region = image_region(viewer, coronal)
            # left half and right half differ by 50, as in the axial plane
            @test gray(coronal, part(region, (0.6, 0.9), (0.45, 0.55))) - gray(coronal, part(region, (0.1, 0.4), (0.45, 0.55))) ≈ expected_gray(50; range=window) atol = 1.5

            chord(viewer, GLFW.KEY_SPACE, GLFW.KEY_3)                              # back to the third dimension
            @test plane().dimension == 3 && plane().slices == CT_SIZE[3] && plane().texture == (CT_SIZE[1], CT_SIZE[2])
            @test plane().slice == 20                                              # the slice shown before the plane changes
            @test (@view frame(viewer)[:, image.x, image.y]) == (@view axial[:, image.x, image.y])
        end
    finally
        close_viewer(viewer)
    end
end

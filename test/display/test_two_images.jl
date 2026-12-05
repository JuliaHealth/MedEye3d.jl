using Statistics
using MedEye3d.ForDisplayStructs
using .SyntheticData, .DisplayHarness

@testset "two images side by side" begin
    dir = mktempdir()
    # left: the CT; right: the same pattern at half the resolution and twice the spacing
    viewer = open_viewer([[(write_ct(dir), "CT")], [(write_coarse_ct(dir), "CT")]])
    try
        slices() = probe(states -> (states[1].currentDisplayedSlice, states[2].currentDisplayedSlice), viewer)
        active() = probe(states -> states[1].switchIndex, viewer)
        lowerLeft(pixels, region) = mean_rgb(pixels, part(region, (0.08, 0.42), (0.08, 0.68)))[1]
        centroid(points) = (mean(p[1] for p in points), mean(p[2] for p in points))

        @testset "state after opening" begin
            @test viewer.instance.displayMode == MultiImage
            info = probe(viewer) do states
                [(position=s.imagePosition, slices=s.onScrollData.slicesNumber, spacing=s.spacingsValue, origin=s.originValue,
                    imageSize=s.onScrollData.dataToScrollDims.imageSize, voxelSize=s.onScrollData.dataToScrollDims.voxelSize,
                    texture=(s.calcDimsStruct.imageTextureWidth, s.calcDimsStruct.imageTextureHeight)) for s in states]
            end
            @test length(info) == 2
            @test [i.position for i in info] == [1, 2]
            @test [i.slices for i in info] == [CT_SIZE[3], PET_SIZE[3]]
            # every image keeps the spacing and the origin of its own file
            @test collect(only(info[1].spacing)) ≈ collect(CT_SPACING)
            @test collect(only(info[2].spacing)) ≈ collect(PET_SPACING)
            @test collect(only(info[1].origin)) ≈ collect(CT_ORIGIN)
            @test collect(only(info[2].origin)) ≈ collect(CT_ORIGIN)
            @test (info[1].imageSize, info[2].imageSize) == (CT_SIZE, PET_SIZE)
            @test collect(info[2].voxelSize) ≈ collect(PET_SPACING)
            @test (info[1].texture, info[2].texture) == ((CT_SIZE[1], CT_SIZE[2]), (PET_SIZE[1], PET_SIZE[2]))
            @test slices() == (1, 1)
        end

        opening = frame(viewer)
        left, right = image_region(viewer, opening; image=1), image_region(viewer, opening; image=2)
        # on screen, one voxel of the right image covers this many pixels
        texelWidth, texelHeight = length(right.x) / PET_SIZE[1], length(right.y) / PET_SIZE[2]

        @testset "layout" begin
            @test last(left.x) < first(right.x)
            @test last(right.x) < first(text_region(viewer, opening).x)
            @test length(left.x) == length(right.x) && left.y == right.y
            # the right image shows slice 1 of the coarse volume: CT values 6 and 56
            @test lowerLeft(opening, right) ≈ expected_gray(ct_value(2, CT_SIZE[2], 2)) atol = 3
            @test mean_rgb(opening, part(right, (0.58, 0.92), (0.08, 0.68)))[1] ≈ expected_gray(ct_value(24, CT_SIZE[2], 2)) atol = 3
        end

        @testset "cursor over the right image" begin
            fx, fy = 0.45, 0.5
            move_mouse(viewer, window_point(viewer, opening, right, fx, fy)...)
            over = frame(viewer)
            @test active() == 2
            # the left image shows the slice at the same height: coarse slice k is CT slice 2k - 1 to 2k
            @test slices()[2] == 1 && slices()[1] in (1, 2)
            @test lowerLeft(over, left) ≈ expected_gray(3 * slices()[1]) atol = 3
            @test (@view over[:, right.x, right.y]) == (@view opening[:, right.x, right.y])
            # The crosshair marks the same point in the left image. It snaps to the voxel grid of the
            # right image. Sideways the viewer adds an error of up to 1.1 of those voxels:
            # passiveTexToWindLeftX spreads the image over 240 window units from the window edge,
            # and the quad is 202.5 units wide and starts 18.75 units in. So: two voxels across, one down.
            cross = yellow_pixels(over, left)
            @test 20 < length(cross) < 0.01 * length(left.x) * length(left.y)
            # No crosshair inside the right image. The outermost row and column are left out:
            # on Mesa llvmpipe (hosted run of pull request 38) six yellow pixels appear in the top
            # row of the window at the corner of the right image, x = 260 to 265. An Apple GPU
            # draws none there.
            @test isempty(yellow_pixels(over, Region(right.x[2:end-1], right.y[2:end-1])))
            @test centroid(cross)[1] ≈ first(left.x) + fx * length(left.x) atol = 2 * texelWidth + 2
            @test centroid(cross)[2] ≈ first(left.y) + fy * length(left.y) atol = texelHeight + 2

            # the crosshair follows the cursor: right and down on screen
            fx2, fy2 = 0.75, 0.25
            move_mouse(viewer, window_point(viewer, opening, right, fx2, fy2)...)
            moved = yellow_pixels(frame(viewer), left)
            @test length(moved) ≈ length(cross) rtol = 0.2
            @test centroid(moved)[1] > centroid(cross)[1] && centroid(moved)[2] < centroid(cross)[2]
            @test centroid(moved)[1] - centroid(cross)[1] ≈ (fx2 - fx) * length(left.x) atol = 2 * texelWidth + 2
            @test centroid(moved)[2] - centroid(cross)[2] ≈ (fy2 - fy) * length(left.y) atol = texelHeight + 2
        end

        @testset "scrolling moves the image under the cursor, the other one follows" begin
            leftBefore = slices()[1]
            scroll(viewer, 4)
            scrolled = frame(viewer)
            @test slices() == (leftBefore, 5)
            @test lowerLeft(scrolled, right) ≈ expected_gray(ct_value(2, CT_SIZE[2], 10)) atol = 3
            # the left image moves to the same height when the cursor moves next
            move_mouse(viewer, window_point(viewer, opening, right, 0.5, 0.5)...)
            followed = frame(viewer)
            @test slices()[2] == 5 && slices()[1] in (9, 10)
            @test lowerLeft(followed, left) ≈ expected_gray(3 * slices()[1]) atol = 3
            @test lowerLeft(followed, left) ≈ lowerLeft(followed, right) atol = expected_gray(3) + 2
        end

        @testset "cursor over the left image" begin
            fx, fy = 0.65, 0.8
            move_mouse(viewer, window_point(viewer, opening, left, fx, fy)...)
            over = frame(viewer)
            @test active() == 1
            cross = yellow_pixels(over, right)
            @test 20 < length(cross) < 0.01 * length(right.x) * length(right.y)
            @test centroid(cross)[1] ≈ first(right.x) + fx * length(right.x) atol = 2 * texelWidth + 2
            @test centroid(cross)[2] ≈ first(right.y) + fy * length(right.y) atol = texelHeight + 2

            leftBefore, rightBefore = slices()
            scroll(viewer, 6)
            @test slices() == (leftBefore + 6, rightBefore)
            @test lowerLeft(frame(viewer), left) ≈ expected_gray(3 * (leftBefore + 6)) atol = 3
            move_mouse(viewer, window_point(viewer, opening, left, fx, fy - 0.01)...)
            followed = frame(viewer)
            # CT slice 2k - 1 or 2k is coarse slice k
            @test slices()[1] == leftBefore + 6 && slices()[2] in (cld(leftBefore + 6, 2), cld(leftBefore + 7, 2))
            @test lowerLeft(followed, right) ≈ expected_gray(ct_value(2, CT_SIZE[2], 2 * slices()[2])) atol = 3
        end
    finally
        close_viewer(viewer)
    end
end

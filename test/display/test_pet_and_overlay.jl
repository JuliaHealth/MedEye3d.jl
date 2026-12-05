using GLFW, Statistics
using MedEye3d.ForDisplayStructs
using .SyntheticData, .DisplayHarness

# The PET block covers voxels 4:9 of 12 and 6:11 of 16 in slices 5:16 of 20: on screen, with
# the second dimension pointing down, fractions 0.25 to 0.75 from the left and 0.31 to 0.69 from the bottom.
const INSIDE_BLOCK = ((0.35, 0.65), (0.40, 0.60))
const OUTSIDE_BLOCK = ((0.04, 0.16), (0.04, 0.20))

@testset "PET image" begin
    viewer = open_viewer((write_pet(mktempdir()), "PET"))
    try
        info = probe(viewer) do states
            state = states[1]
            (slices=state.onScrollData.slicesNumber, spacing=state.spacingsValue, origin=state.originValue,
                textures=[(t.name, Int(t.numb), copy(t.minAndMaxValue)) for t in state.mainForDisplayObjects.listOfTextSpecifications])
        end
        @test viewer.instance.displayMode == SingleImage
        @test viewer.instance.voxelArrayShapes == [PET_SIZE, PET_SIZE]
        @test info.slices == PET_SIZE[3]
        @test collect(info.spacing) ≈ collect(PET_SPACING)
        @test collect(info.origin) ≈ collect(CT_ORIGIN)
        @test [(t[1], t[2]) for t in info.textures] == [("PET", 1), ("manualModif", 2)]
        # the PET window is set from the voxels: median - std / 2 to median + 2 std
        pet = pet_volume()
        @test info.textures[1][3] ≈ [median(pet) - std(pet) / 2, median(pet) + 2 * std(pet)] rtol = 1e-4

        lowest = frame(viewer)                                              # slice 1 lies below the block
        image = image_region(viewer, lowest)
        scroll(viewer, 9)
        tenth = frame(viewer)                                              # slice 10 cuts through it
        @test probe(states -> states[1].currentDisplayedSlice, viewer) == 10
        block, background = part(image, INSIDE_BLOCK...), part(image, OUTSIDE_BLOCK...)
        # a PET is drawn in a warm colour scale: the block is orange, never grey
        red, green, blue = mean_rgb(tenth, block)
        @test red > 200 && blue < 50 && red > green + 50 > blue + 50
        @test sum(mean_rgb(tenth, background)) < sum(mean_rgb(tenth, block)) - 150
        # the block is absent from slice 1 and from the background of slice 10
        @test mean_rgb(lowest, block) ≈ mean_rgb(lowest, background) atol = 2
        @test mean_rgb(tenth, background) ≈ mean_rgb(lowest, background) atol = 2
        # the warm area has the size of the block: 6 x 6 of 12 x 16 voxels
        warm = count(c -> tenth[1, c] > 200 && tenth[3, c] < 50, CartesianIndices((image.x, image.y)))
        @test warm / (length(image.x) * length(image.y)) ≈ (6 * 6) / (PET_SIZE[1] * PET_SIZE[2]) rtol = 0.1
    finally
        close_viewer(viewer)
    end
end

@testset "PET over CT" begin
    if simpleitk() === nothing
        @test_skip "SimpleITK is not installed"
    else
        dir = mktempdir()
        viewer = open_viewer([(write_ct(dir), "CT"), (write_pet(dir), "PET")])
        try
            info = probe(viewer) do states
                state = states[1]
                (count=length(states), slices=state.onScrollData.slicesNumber, spacing=state.spacingsValue, origin=state.originValue,
                    textures=[(t.name, Int(t.numb)) for t in state.mainForDisplayObjects.listOfTextSpecifications],
                    sizes=[size(d.dat) for d in state.onScrollData.dataToScroll])
            end
            @test viewer.instance.displayMode == SingleImage
            @test info.count == 1
            @test info.textures == [("CTIm", 1), ("manualModif", 2), ("PET", 3)]
            # the PET is resampled to the grid of the CT
            @test info.sizes == [CT_SIZE, CT_SIZE, CT_SIZE]
            @test viewer.instance.voxelArrayShapes == [CT_SIZE, CT_SIZE, CT_SIZE]
            @test info.slices == CT_SIZE[3]
            @test collect(info.spacing) ≈ collect(CT_SPACING)
            @test collect(info.origin) ≈ collect(CT_ORIGIN)

            scroll(viewer, 19)                                             # CT slice 20 cuts through the block
            pixels = frame(viewer)
            image = image_region(viewer, pixels)
            block, background = part(image, INSIDE_BLOCK...), part(image, OUTSIDE_BLOCK...)
            # the CT is grey where the PET is at its background, and coloured inside the block
            red, green, blue = mean_rgb(pixels, background)
            @test red ≈ green atol = 2
            @test red ≈ blue atol = 2
            # three textures share the image: CT value 60 of slice 20, in the half with the smaller first index
            @test red ≈ expected_gray(ct_value(1, CT_SIZE[2], 20); textures=3) atol = 3
            red, green, blue = mean_rgb(pixels, block)
            @test abs(blue - red) > 30

            # with the PET (texture 3) hidden the block is grey, and two textures share the image
            chord(viewer, GLFW.KEY_LEFT_CONTROL, GLFW.KEY_3)
            hidden = frame(viewer)
            red, green, blue = mean_rgb(hidden, block)
            @test red ≈ blue atol = 2
            @test mean_rgb(hidden, background)[1] ≈ expected_gray(ct_value(1, CT_SIZE[2], 20); textures=2) atol = 3
        finally
            close_viewer(viewer)
        end
    end
end

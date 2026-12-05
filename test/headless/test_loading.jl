using ColorTypes, Dates, PyCall, Statistics
using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.SegmentationDisplay: loadRegisteredImages, loadRegisteredImages_ITK_Style, toDisplayOrientation,
    getDefaultTexture, getDisplayMode, passDataForScrolling, permuteAndReverse, createMedImageFromITK
using .SyntheticData, .HeadlessHelpers

const CT_TYPE = MedImages.MedImage_data_struct.CT_type
const PET_TYPE = MedImages.MedImage_data_struct.PET_type

@testset "image loading" begin
    dir = mktempdir()
    ctPath, petPath = write_ct(dir), write_pet(dir)
    ct, pet = ct_volume(), pet_volume()

    @testset "toDisplayOrientation builds a new image" begin
        source = MedImages.load_image(ctPath, "CT")
        original = copy(source.voxel_data)
        shown = toDisplayOrientation(source)
        @test shown isa MedImages.MedImage
        @test shown.voxel_data == reverse(original, dims=2)
        @test eltype(shown.voxel_data) == Float32
        @test source.voxel_data == original                          # the input is not modified
        @test (shown.spacing, shown.origin, shown.direction) == (source.spacing, source.origin, source.direction)
        @test shown.image_type == source.image_type && shown.patient_id == source.patient_id
        # integer voxels are converted
        ints = MedImages.update_voxel_data(source, round.(Int16, original))
        @test eltype(toDisplayOrientation(ints).voxel_data) == Float32
        @test toDisplayOrientation(ints).voxel_data == reverse(original, dims=2)
    end

    @testset "single image" begin
        images = loadRegisteredImages((ctPath, "CT"))
        @test images isa Vector{MedImages.MedImage} && length(images) == 1
        image = images[1]
        @test size(image.voxel_data) == CT_SIZE
        @test image.voxel_data isa Array{Float32,3}
        # the second dimension is reversed for display, the values are unchanged
        @test image.voxel_data == reverse(ct, dims=2)
        @test image.voxel_data[3, 1, 7] == ct_value(3, CT_SIZE[2], 7)
        @test collect(image.spacing) ≈ collect(CT_SPACING)
        @test collect(image.origin) ≈ collect(CT_ORIGIN)
        @test collect(image.direction) ≈ collect(IDENTITY_DIRECTION)
        @test image.image_type == CT_TYPE
        petImage = only(loadRegisteredImages((petPath, "PET")))
        @test petImage.image_type == PET_TYPE
        @test petImage.voxel_data == reverse(pet, dims=2)
        @test collect(petImage.spacing) ≈ collect(PET_SPACING)
    end

    @testset "list of images and two image groups" begin
        list = loadRegisteredImages([(ctPath, "CT")])
        @test list isa Vector{MedImages.MedImage} && only(list).voxel_data == reverse(ct, dims=2)
        groups = loadRegisteredImages([[(ctPath, "CT")], [(petPath, "PET")]])
        @test groups isa Vector{Vector{MedImages.MedImage}} && length.(groups) == [1, 1]
        @test groups[1][1].voxel_data == reverse(ct, dims=2) && groups[1][1].image_type == CT_TYPE
        @test groups[2][1].voxel_data == reverse(pet, dims=2) && groups[2][1].image_type == PET_TYPE
        @test collect(groups[2][1].spacing) ≈ collect(PET_SPACING)
        # a single path takes the same route through the SimpleITK-style loader
        @test only(loadRegisteredImages_ITK_Style((ctPath, "CT"))).voxel_data == reverse(ct, dims=2)
    end

    @testset "permuteAndReverse" begin
        # numpy order (z, y, x) becomes (x, y, z) with the second dimension reversed
        array = reshape(collect(Float32, 1:24), 2, 3, 4)
        result = permuteAndReverse(copy(array))
        @test size(result) == (4, 3, 2)
        @test all(result[i, j, k] == array[k, 4 - j, i] for i in 1:4, j in 1:3, k in 1:2)
    end

    @testset "CT and PET overlay is resampled onto the CT grid" begin
        sitk = simpleitk()
        if sitk === nothing
            @test_skip "SimpleITK"
        else
            images = loadRegisteredImages_ITK_Style([(ctPath, "CT"), (petPath, "PET")])
            @test images isa Vector{MedImages.MedImage} && length(images) == 2
            ctImage, petImage = images
            @test ctImage.image_type == CT_TYPE && petImage.image_type == PET_TYPE
            # both loaders show the CT the same way
            @test ctImage.voxel_data == only(loadRegisteredImages((ctPath, "CT"))).voxel_data
            @test collect(ctImage.spacing) ≈ collect(CT_SPACING) && collect(ctImage.origin) ≈ collect(CT_ORIGIN)
            # the PET has the CT's grid
            @test size(petImage.voxel_data) == CT_SIZE
            @test collect(petImage.spacing) ≈ collect(CT_SPACING) && collect(petImage.origin) ≈ collect(CT_ORIGIN)
            @test petImage.voxel_data isa Array{Float32,3}
            # PET voxel p is centred on CT voxel 2p - 1; the block 4:9, 6:11, 5:16 starts at CT voxel 7, 11, 9
            shown(i, j, k) = petImage.voxel_data[i, CT_SIZE[2] + 1 - j, k]
            @test shown(1, 1, 1) ≈ 100                                   # background
            @test shown(9, 13, 11) ≈ pet_value(5, 7, 6)                  # inside the block, on a PET voxel centre
            @test shown(11, 17, 21) ≈ pet_value(6, 9, 11)
            @test shown(23, 31, 39) ≈ 100
            @test maximum(petImage.voxel_data) ≈ maximum(pet)
        end
    end

    @testset "createMedImageFromITK" begin
        sitk = simpleitk()
        if sitk === nothing
            @test_skip "SimpleITK"
        else
            sitkImage = sitk.ReadImage(ctPath)
            pixels = permuteAndReverse(sitk.GetArrayFromImage(sitkImage))
            image = createMedImageFromITK(pixels, sitkImage, "PET", ctPath)
            @test image.image_type == PET_TYPE && image.image_subtype == MedImages.MedImage_data_struct.FDG_subtype
            @test collect(image.spacing) ≈ collect(CT_SPACING) && collect(image.origin) ≈ collect(CT_ORIGIN)
            @test image.voxel_data == reverse(ct, dims=2)
            @test createMedImageFromITK(pixels, sitkImage, "CT", ctPath).image_type == CT_TYPE
        end
    end

    @testset "default textures" begin
        ctTexture = getDefaultTexture(CT_TYPE, Int32(1))
        @test ctTexture isa TextureSpec{Float32}
        @test (ctTexture.name, ctTexture.studyType, ctTexture.numb) == ("CTIm", "CT", 1)
        @test ctTexture.minAndMaxValue == Float32[0, 100] && ctTexture.color == RGB(1.0, 1.0, 1.0)
        @test !ctTexture.isEditable && !ctTexture.isContinuusMask
        petTexture = getDefaultTexture(PET_TYPE, Int32(3))
        @test (petTexture.name, petTexture.studyType, petTexture.numb) == ("PET", "PET", 3)
        @test petTexture.isContinuusMask && length(petTexture.colorSet) == 5 && petTexture.minAndMaxValue == Float32[200, 8000]
        maskTexture = getDefaultTexture("ManualModif", Int32(7))
        # the mask always has number 2, whatever index is passed
        @test (maskTexture.name, maskTexture.numb, maskTexture.isEditable) == ("manualModif", 2, true)
        @test maskTexture.color == RGB(0.0, 1.0, 0.0) && maskTexture.minAndMaxValue == Float32[0, 1]
        @test getDefaultTexture("anything else", Int32(1)).name == "default"
    end

    @testset "display mode follows the nesting of the texture list" begin
        @test getDisplayMode(TextureSpec[getDefaultTexture(CT_TYPE, Int32(1))]) == SingleImage
        @test getDisplayMode(Vector{TextureSpec}[TextureSpec[getDefaultTexture(CT_TYPE, Int32(1))], TextureSpec[getDefaultTexture(CT_TYPE, Int32(1))]]) == MultiImage
    end

    @testset "passDataForScrolling queues the scroll data" begin
        viewer = MainMedEye3d(channel=Channel{Any}(4), textDispObj=quiet_words())
        single = headless_scroll_data()
        passDataForScrolling(viewer, single)
        @test take!(viewer.channel) === single
        pair = [headless_scroll_data(), headless_scroll_data()]
        passDataForScrolling(viewer, pair)
        first, second = take!(viewer.channel), take!(viewer.channel)
        @test first === pair[1] && second === pair[2]
        # the position tells the viewer which image the data belongs to
        @test (first.imagePos, second.imagePos) == (1, 2)
        @test !isready(viewer.channel)
    end
end

using TOML

@testset "package" begin
    @testset "module layout" begin
        for name in (:SegmentationDisplay, :ForDisplayStructs, :DataStructs, :StructsManag, :DisplayDataManag,
            :OpenGLDisplayUtils, :ShadersAndVerticiesForSupervoxels)
            @test isdefined(MedEye3d, name)
            @test getfield(MedEye3d, name) isa Module
        end
        for name in (:displayImage, :loadRegisteredImages, :coordinateDisplay, :passDataForScrolling)
            @test name in names(MedEye3d.SegmentationDisplay)
        end
        for name in (:getDisplayedData, :setDisplayedData)
            @test name in names(MedEye3d.DisplayDataManag)
        end
    end

    @testset "MedImages compatibility" begin
        project = TOML.parsefile(joinpath(pkgdir(MedEye3d), "Project.toml"))
        # MedEye3d reads MedImages.MedImage_data_struct, which the registered MedImages 0.1.0 does not have
        @test haskey(project["compat"], "MedImages")
        @test pkgversion(MedImages) >= v"2"
        @test isdefined(MedImages, :MedImage_data_struct)
        @test MedImages.MedImage_data_struct.CT_type isa MedImages.MedImage_data_struct.Image_type
        @test MedImages.MedImage_data_struct.PET_type isa MedImages.MedImage_data_struct.Image_type
    end
end

using ColorTypes
using MedEye3d.ForDisplayStructs
import MedEye3d.CustomFragShad: createCustomFramgentShader, addSamplerStr, addTypeStr, addMasksStrings, setMaskInfluence, getMultiColorMaskFunctions, initialStrings
import MedEye3d.SegmentationDisplay: getDefaultTexture
import MedEye3d.ShadersAndVerticiesForLine: fragShaderLineSrc
import MedEye3d.ShadersAndVerticiesForSupervoxels: fragShaderSupervoxelLineSrc

count_of(needle, haystack) = length(findall(needle, haystack))

@testset "generated fragment shader source" begin
    ct = getDefaultTexture(MedImages.MedImage_data_struct.CT_type, Int32(1))
    mask = getDefaultTexture("ManualModif", Int32(2))
    pet = getDefaultTexture(MedImages.MedImage_data_struct.PET_type, Int32(3))

    @testset "per texture declarations" begin
        @test addSamplerStr(ct, "CTIm") == "sampler2D CTIm"
        @test addTypeStr(ct) == "float"
        declarations = addMasksStrings(ct, 2)
        @test occursin("uniform sampler2D CTIm;", declarations)
        @test occursin("uniform vec4 CTImColorMask", declarations)
        @test occursin("uniform int CTImisVisible= 0;", declarations)
        # the window of the default CT texture is 0 to 100
        @test occursin("uniform float  CTImminValue= 0.0;", declarations)
        @test occursin("uniform float  CTImmaxValue= 100.0;", declarations)
        @test occursin("uniform float  CTImValueRange= 100.0;", declarations)
        # two textures share the output equally
        @test occursin("uniform float  CTImmaskContribution=0.5;", declarations)
        @test occursin("texture(CTIm, TexCoord0).r * CTImisVisible*CTImmaskContribution", setMaskInfluence(ct))
    end

    @testset "CT with a mask" begin
        source = createCustomFramgentShader(TextureSpec{Float32}[ct, mask], "green")
        @test occursin(initialStrings(), source)
        @test occursin("out vec4 FragColor;", source)
        @test count_of("void main()", source) == 1
        for name in ("CTIm", "manualModif")
            @test count_of("uniform sampler2D $(name);", source) == 1
            for uniform in ("ColorMask", "isVisible", "minValue", "maxValue", "ValueRange", "maskContribution")
                @test occursin("$(name)$(uniform)", source)
            end
            @test occursin("float $(name)Res = texture($(name), TexCoord0).r", source)
        end
        # one clip per colour channel and single-colour texture, plus the definition
        @test count_of("changeClip(", source) == 2 * 3 + 1
        @test !occursin("getColorForMultiColor", source)
        @test count_of("{", source) == count_of("}", source)
        @test count_of("(", source) == count_of(")", source)
    end

    @testset "PET uses a colour ramp" begin
        @test getMultiColorMaskFunctions(TextureSpec{Float32}[]) == ""
        ramp = getMultiColorMaskFunctions(TextureSpec{Float32}[pet])
        for channel in ("r", "g", "b")
            @test count_of("float $(channel)PETgetColorForMultiColor(float innertexelRes)", ramp) == 1
        end
        # the 5 colours of the default PET texture, with one leading entry
        @test count_of("float[6] colorFloats", ramp) == 3
        source = createCustomFramgentShader(TextureSpec{Float32}[ct, mask, pet], "green")
        @test occursin("rPETgetColorForMultiColor(PETRes)", source)
        @test occursin("uniform float  PETmaskContribution=$(1 / 3);", source)
        @test count_of("{", source) == count_of("}", source)
        # a continuous texture is not clipped as a single colour
        @test !occursin("changeClip(PETminValue", source)
    end

    @testset "line shaders draw yellow" begin
        for source in (fragShaderLineSrc(), fragShaderSupervoxelLineSrc())
            @test occursin("#version 330 core", source)
            @test occursin("FragColor = vec4(1.0, 1.0, 0.0, 1.0);", source)
        end
    end
end

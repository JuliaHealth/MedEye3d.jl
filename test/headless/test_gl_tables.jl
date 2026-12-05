using ModernGL
using MedEye3d.ForDisplayStructs
import MedEye3d.TextureManag: setProperOpenGlTypes, getProperGL_TEXTURE
import MedEye3d.Uniforms
import MedEye3d.ModernGlUtil

@testset "OpenGL constant tables" begin
    @testset "texture formats per element type" begin
        # sized internal format and pixel type, from the OpenGL 4 glTexImage2D tables
        expected = [
            (Float16, 0x822D, 0x140B),   # GL_R16F, GL_HALF_FLOAT
            (Float32, 0x822E, 0x1406),   # GL_R32F, GL_FLOAT
            (Int8, 0x8231, 0x1400),      # GL_R8I, GL_BYTE
            (UInt8, 0x8232, 0x1401),     # GL_R8UI, GL_UNSIGNED_BYTE
            (Int16, 0x8233, 0x1402),     # GL_R16I, GL_SHORT
            (UInt16, 0x8234, 0x1403),    # GL_R16UI, GL_UNSIGNED_SHORT
            (Int32, 0x8235, 0x1404),     # GL_R32I, GL_INT
            (UInt32, 0x8236, 0x1405)]    # GL_R32UI, GL_UNSIGNED_INT
        for (T, internalFormat, pixelType) in expected
            spec = setProperOpenGlTypes(TextureSpec{T}(name="t"))
            @test spec isa TextureSpec{T}
            @test (spec.GL_Rtype, spec.OpGlType) == (internalFormat, pixelType)
            @test spec.name == "t"
        end
        @test_throws DomainError setProperOpenGlTypes(TextureSpec{Float64}())
    end

    @testset "texture units" begin
        @test getProperGL_TEXTURE(0) == 0x84C0 == GL_TEXTURE0
        @test getProperGL_TEXTURE(5) == 0x84C5
        @test getProperGL_TEXTURE(3) - getProperGL_TEXTURE(0) == 3
    end

    @testset "uniform helpers" begin
        # glUniform suffix per Julia type: i for bool and signed, ui for unsigned, f for float
        @test Uniforms._type_suffix(Bool) == "i"
        @test Uniforms._type_suffix(Int32) == "i"
        @test Uniforms._type_suffix(UInt8) == "ui"
        @test Uniforms._type_suffix(Float32) == "f"
        @test Uniforms.gbool(true) == GL_TRUE && Uniforms.gbool(false) == GL_FALSE
        @test Uniforms.gbool(GL_TRUE) === true && Uniforms.gbool(GL_FALSE) === false
        @test Uniforms.genumof(Cint) == GL_INT && Uniforms.genumof(Cfloat) == GL_FLOAT && Uniforms.genumof(Cuchar) == GL_UNSIGNED_BYTE
        @test Uniforms.GL_ENUM_TYPE[:GLfloat] == GL_FLOAT && Uniforms.GL_ENUM_TYPE[:GLuint] == GL_UNSIGNED_INT
    end

    @testset "GLSL version needs a context" begin
        # no window has been opened in the headless tier
        if isempty(ModernGlUtil.GLSL_VERSION)
            @test_throws ErrorException ModernGlUtil.get_glsl_version_string()
        end
    end
end

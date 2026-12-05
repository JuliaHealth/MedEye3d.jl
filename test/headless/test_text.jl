using FreeTypeAbstraction, ModernGL
using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.DisplayWords: textLinesFromStrings, getTextForCurrentSlice, renderSingleLineOfText, createTextureForWords
using .HeadlessHelpers

@testset "text layout" begin
    @testset "lines from strings" begin
        lines = textLinesFromStrings(["first", "second"])
        @test [l.text for l in lines] == ["first", "second"]
        @test all(l -> l.fontSize == 120 && l.extraLineSpace == 1, lines)
        @test isempty(textLinesFromStrings(String[]))
    end

    @testset "text for a slice" begin
        scroll = headless_scroll_data()          # 4 slices, each with one line, plus one main line
        @test [l.text for l in getTextForCurrentSlice(scroll, Int32(2))] == ["main", "slice 2"]
        @test [l.text for l in getTextForCurrentSlice(scroll, Int32(4))] == ["main", "slice 4"]
        # no text is stored for slice 5: only the main lines are shown
        @test [l.text for l in getTextForCurrentSlice(scroll, Int32(5))] == ["main"]
        # the result is a copy
        push!(getTextForCurrentSlice(scroll, Int32(1)), SimpleLineTextStruct(text="extra"))
        @test length(scroll.mainTextToDisp) == 1
    end

    @testset "line height without a font" begin
        # a line is twice the font size high, with the size held between 8 and 200
        blank(size, space=1) = renderSingleLineOfText(SimpleLineTextStruct(text="x", fontSize=size, extraLineSpace=space), Int32(64), nothing)
        @test size(blank(120)) == (64, 240) && all(iszero, blank(120))
        @test size(blank(500)) == (64, 400)
        @test size(blank(2)) == (64, 16)
        @test size(blank(50, 2)) == (64, 200)
        @test eltype(blank(120)) == UInt8
    end

    @testset "rendering with the bundled font" begin
        # the font file the viewer loads in prepareForDispStruct
        font = FTFont(joinpath(dirname(dirname(pathof(FreeTypeAbstraction))), "test", "hack_regular.ttf"))
        render(text; fontSize=40) = renderSingleLineOfText(SimpleLineTextStruct(text=text, fontSize=fontSize), Int32(400), font)
        short, long, empty = render("Hi"), render("Hi there, slice"), render("")
        @test size(short) == size(long) == (400, 80)      # texture width x two font sizes
        @test eltype(short) == UInt8
        @test all(iszero, empty)
        @test 0 < count(!iszero, short) < count(!iszero, long)
        # text starts at the left edge: a short string leaves the right half of the line empty
        @test all(iszero, short[201:400, :])
        @test any(!iszero, long[101:400, :])
        @test size(render("Hi"; fontSize=20)) == (400, 40)
    end

    @testset "text texture specification" begin
        spec = createTextureForWords(2, Int32(100), Int32(200), GL_TEXTURE3)
        @test spec isa TextureSpec{UInt8}
        @test spec.name == "textText" && spec.actTextrureNumb == GL_TEXTURE3 && spec.OpGlType == GL_UNSIGNED_BYTE
    end
end

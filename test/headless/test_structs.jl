using ColorTypes, Dictionaries, GLFW
using MedEye3d.BasicStructs, MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.DataStructs: getLocationDict

@testset "data structures" begin
    @testset "BasicStructs" begin
        constants = ImageConstants(mvspx=1.0, mvspy=2.0, mvspz=3.0, isZConst=true, ZPositions=[0.0, 3.0], numberOfVox=8)
        @test (constants.mvspx, constants.mvspy, constants.mvspz) == (1.0, 2.0, 3.0)
        @test constants.numberOfVox == 8
        @test ConfigurtationStruct().anyFuzzy == false
        metrics = ResultMetrics()
        # a metric that was not calculated is -1
        @test all(getfield(metrics, f) == -1.0 for f in fieldnames(ResultMetrics))
        @test ResultMetrics(dice=0.5).dice == 0.5
    end

    @testset "raw data wrappers" begin
        two = TwoDimRawDat{UInt8}()
        @test two.type == UInt8 && two.name == "" && size(two.dat) == (2, 2)
        three = ThreeDimRawDat{Float32}(Float32, "ct", zeros(Float32, 2, 3, 4))
        @test three.name == "ct" && size(three.dat) == (2, 3, 4)
        @test ThreeDimRawDat{UInt8}().dat == ones(UInt8, 2, 2, 2)
        entries = [ThreeDimRawDat{Float32}(Float32, "a", zeros(Float32, 1, 1, 1)), ThreeDimRawDat{Float32}(Float32, "b", zeros(Float32, 1, 1, 1))]
        @test getLocationDict(entries) == Dictionary(["a", "b"], [1, 2])
    end

    @testset "scroll data" begin
        dims = DataToScrollDims()
        @test dims.imageSize == (1, 1, 1) && dims.voxelSize == (1.0, 1.0, 1.0) && dims.dimensionToScroll == 3
        scroll = FullScrollableDat(dataToScroll=[
            ThreeDimRawDat{Float32}(Float32, "ct", zeros(Float32, 2, 3, 4)),
            ThreeDimRawDat{Float32}(Float32, "mask", zeros(Float32, 2, 3, 4))])
        @test scroll.nameIndexes["ct"] == 1 && scroll.nameIndexes["mask"] == 2
        @test scroll.dimensionToScroll == 3 && scroll.slicesNumber == 1 && scroll.imagePos == 1
        single = SingleSliceDat(listOfDataAndImageNames=[TwoDimRawDat{Float32}(Float32, "ct", zeros(Float32, 2, 2))], sliceNumber=7)
        @test single.nameIndexes["ct"] == 1 && single.sliceNumber == 7
    end

    @testset "text, window and annotation structs" begin
        line = SimpleLineTextStruct(text="abc")
        @test line.fontSize == 110 && line.extraLineSpace == 1
        toSet = valueForMasToSetStruct(value=5)
        @test toSet.value == 5 && toSet.text.text == "value of mask to set is  5"
        window = WindowControlStruct()
        @test window.letterCode == "F2" && window.min_shown_white == 400 && window.max_shown_black == -200
        @test !window.toIncrease && !window.toDecrease && !window.upper && !window.lower && !window.maskContributionToChange
        @test AnnotationStruct().strokeWidthChange == 0
        @test AnnotationStruct(2).strokeWidthChange == 2
    end

    @testset "CalcDimsStruct derived defaults" begin
        calc = CalcDimsStruct(windowWidth=1000, windowHeight=800, fractionOfMainIm=0.8f0, textTexturewidthh=Int32(20), textTextureheightt=Int32(30))
        # 80 % of a 1000 px window is left for the image
        @test calc.avWindWidtForMain == 800
        @test calc.avWindHeightForMain == 800
        @test calc.avMainImRatio == 1.0f0
        @test size(calc.textTextureZeros) == (20, 30) && all(iszero, calc.textTextureZeros)
        @test calc.imagePos == 1
    end

    @testset "TextureSpec" begin
        spec = TextureSpec{Float32}(name="ct", numb=Int32(1))
        @test parameter_type(spec) == Float32
        @test parameter_type(TextureSpec{UInt8}) == UInt8
        @test spec.isVisible && !spec.isEditable && !spec.isMainImage && spec.strokeWidth == 3
        @test spec.maskContribution == 1.0f0 && spec.uniforms isa MaskTextureUniforms
        @test ForDisplayStructs.getLocationDict([spec, TextureSpec{Float32}(name="mask")]) == Dictionary(["ct", "mask"], [1, 2])
        mask = Mask{UInt8}(path="/m", maskId=1, maskName="liver", maskArrayObs=ForDisplayStructs.Observable(zeros(UInt8, 2, 2, 2)), colorRGBA=RGBA(1.0, 0.0, 0.0, 1.0))
        @test mask.maskName == "liver"
    end

    @testset "input and state structs" begin
        key = KeyInputFields(scancode=Int32(GLFW.KEY_F1), action=GLFW.PRESS)
        @test key.scancode == 290 && key.action == GLFW.PRESS
        mouse = MouseStruct()
        @test !mouse.isLeftButtonDown && !mouse.isRightButtonDown && isempty(mouse.lastCoordinates)
        keyboard = KeyboardStruct()
        @test all(!getfield(keyboard, f) for f in fieldnames(KeyboardStruct) if fieldtype(KeyboardStruct, f) == Bool)
        @test isempty(keyboard.lastKeysPressed)

        @test Int(SingleImage) == 0 && Int(MultiImage) == 1
        state = StateDataFields(textDispObj=ForWordsDispStruct(fontFace=nothing))
        @test state.currentDisplayedSlice == 1 && state.displayMode == SingleImage
        @test state.imagePosition == 1 && state.switchIndex == 1
        @test state.spacingsValue == [(1.0, 1.0, 1.0)] && state.originValue == [(1.0, 1.0, 1.0)]
        @test state.maxLengthOfForUndoVector == 15 && isempty(state.forUndoVector)
        @test state.lastRecordedMousePosition == CartesianIndex(1, 1, 1)

        words = ForWordsDispStruct(fontFace=nothing)
        @test words.fontFace === nothing && words.textureSpec isa TextureSpec{UInt8}

        viewer = MainMedEye3d(channel=Channel{Any}(1), textDispObj=words)
        @test viewer.displayMode == SingleImage && isempty(viewer.states) && isempty(viewer.voxelArrayShapes)

        @test DisplayedVoxels().activeNumb == Int32(1) && isempty(DisplayedVoxels().voxelData)
        @test isempty(CustomDisplayedVoxels().voxelData)
        @test GlShaderAndBufferFields().shaderProgram == UInt32(1)
    end

    @testset "saved colour lists" begin
        colours = MedEye3d.distinctColorsSaved
        for list in (colours.listOfColors, colours.longColorList)
            @test all(c -> length(c) == 3 && all(v -> 0 <= v <= 255, c), list)
        end
        @test length(colours.listOfColors) >= 18      # the docstring promises 18 colours
        @test allunique(colours.listOfColors)
    end
end

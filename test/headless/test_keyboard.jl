using DataTypesBasic, GLFW
using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.ReactOnKeyboard: parseString, findTextureBasedOnNumb, reactToKeyInput, processKeysInfo
import MedEye3d.WindowControll: primaryModificationsOfWindContr, getNewTresholdChangeValue
import MedEye3d.OtherKeyboardActions
using .HeadlessHelpers

key_down(state, key) = reactToKeyInput(KeyInputFields(scancode=Int32(key), action=GLFW.PRESS), [state])
key_up(state, key) = reactToKeyInput(KeyInputFields(scancode=Int32(key), action=GLFW.RELEASE), [state])
"Press the modifier, type the key, release the modifier: the order GLFW reports a shortcut in."
function shortcut(state, modifier, key)
    key_down(state, modifier); key_down(state, key); key_up(state, key); key_up(state, modifier)
end
pressed_flags(keyboard) = [f for f in fieldnames(KeyboardStruct) if fieldtype(KeyboardStruct, f) == Bool && getfield(keyboard, f)]

@testset "keyboard shortcuts" begin
    @testset "parseString: what a key sequence means" begin
        state = headless_state()
        parse_with(keys; flags...) = parseString(keys, state, KeyboardStruct(; flags...))

        @test parse_with(String[]) == Const(nothing)
        @test parse_with(["ctrl"]) == Const(nothing)              # no number: nothing to do

        # F1 to F9 select a window action
        for n in 1:9
            result = parse_with(["f$(n)"]; Dict(Symbol("isF$(n)Pressed") => true)...)
            @test result isa Identity{WindowControlStruct} && result.value.letterCode == "F$(n)"
        end
        @test parse_with(["z"]; isZPressed=true) == Identity(true)                 # undo
        @test parse_with(["f"]; isFPressed=true) == Identity((true, false))        # fast scroll
        @test parse_with(["s"]; isSPressed=true) == Identity((false, true))        # slow scroll
        @test parse_with(["tab", "+"]; isTAbPressed=true, isPlusPressed=true).value.strokeWidthChange == 1
        @test parse_with(["tab", "-"]; isTAbPressed=true, isMinusPressed=true).value.strokeWidthChange == -1

        # tab + number: the value painted into the mask
        @test parse_with(["tab", "7"]; isTAbPressed=true) == Identity(7)
        @test parse_with(["tab", "1", "2"]; isTAbPressed=true) == Identity(12)

        # space + 1, 2 or 3: the dimension to scroll along
        for dim in 1:3
            result = parse_with(["space", "$(dim)"]; isSpacePressed=true)
            @test result isa Identity{DataToScrollDims}
            @test result.value.dimensionToScroll == dim
            @test result.value.imageSize == (6, 5, 4) && result.value.voxelSize == (1.0, 2.0, 4.0)
        end

        # a number alone, or with ctrl, shift or alt: the texture with that number
        @test parse_with(["alt", "1"]; isAltPressed=true).value.name == "CTIm"
        @test parse_with(["shift", "2"]; isShiftPressed=true).value.name == "manualModif"
        @test (@test_logs (:info, r"no texture associated") parse_with(["ctrl", "9"]; isCtrlPressed=true)) == Const(nothing)

        # two numbers around "m": a pair of textures
        pair = parse_with(["shift", "1", "m", "2"]; isShiftPressed=true)
        @test pair.value[1].value.name == "CTIm" && pair.value[2].value.name == "manualModif"
        @test parse_with(["shift", "1", "m"]; isShiftPressed=true) == Const(nothing)
    end

    @testset "findTextureBasedOnNumb" begin
        state = headless_state()
        textures = state.mainForDisplayObjects.listOfTextSpecifications
        lookup = state.mainForDisplayObjects.numIndexes
        @test findTextureBasedOnNumb(textures, Int32(2), lookup).value === textures[2]
        @test (@test_logs (:info,) findTextureBasedOnNumb(textures, Int32(5), lookup)) == Const(nothing)
    end

    @testset "key events update the keyboard state" begin
        state = headless_state()
        keyboard = state.fieldKeyboardStruct
        key_down(state, GLFW.KEY_LEFT_CONTROL)
        @test keyboard.lastKeysPressed == ["ctrl"]
        @test isempty(pressed_flags(keyboard))
        key_up(state, GLFW.KEY_LEFT_CONTROL)
        @test pressed_flags(keyboard) == [:isCtrlPressed]
        # each key is reported under its name, left and right variants alike
        names = [
            (GLFW.KEY_RIGHT_CONTROL, :isCtrlPressed), (GLFW.KEY_LEFT_SHIFT, :isShiftPressed), (GLFW.KEY_RIGHT_SHIFT, :isShiftPressed),
            (GLFW.KEY_LEFT_ALT, :isAltPressed), (GLFW.KEY_RIGHT_ALT, :isAltPressed), (GLFW.KEY_ENTER, :isEnterPressed),
            (GLFW.KEY_KP_ADD, :isPlusPressed), (GLFW.KEY_EQUAL, :isPlusPressed), (GLFW.KEY_KP_SUBTRACT, :isMinusPressed), (GLFW.KEY_MINUS, :isMinusPressed)]
        for (key, flag) in names
            fresh = headless_state()
            key_up(fresh, key)
            @test pressed_flags(fresh.fieldKeyboardStruct) == [flag]
        end
        # a key without a shortcut sets no flag, and a repeat event is ignored
        fresh = headless_state()
        key_up(fresh, GLFW.KEY_Q)
        @test isempty(pressed_flags(fresh.fieldKeyboardStruct))
        history = copy(fresh.fieldKeyboardStruct.lastKeysPressed)
        reactToKeyInput(KeyInputFields(scancode=Int32(GLFW.KEY_LEFT_ALT), action=GLFW.REPEAT), [fresh])
        @test fresh.fieldKeyboardStruct.lastKeysPressed == history && isempty(pressed_flags(fresh.fieldKeyboardStruct))
    end

    @testset "alt + number selects the texture the mouse and the window keys act on" begin
        state = headless_state()
        @test [t.name for t in state.textureToModifyVec] == ["manualModif"]
        @test_logs (:info, r"manual modifications to  CTIm") shortcut(state, GLFW.KEY_LEFT_ALT, GLFW.KEY_1)
        @test [t.name for t in state.textureToModifyVec] == ["CTIm"]
        @test_logs (:info, r"manual modifications to  manualModif") shortcut(state, GLFW.KEY_RIGHT_ALT, GLFW.KEY_2)
        @test [t.name for t in state.textureToModifyVec] == ["manualModif"]
    end

    @testset "f and s switch fast scrolling" begin
        state = headless_state()
        @test !state.mainForDisplayObjects.isFastScroll
        key_down(state, GLFW.KEY_F); key_up(state, GLFW.KEY_F)
        @test state.mainForDisplayObjects.isFastScroll
        key_down(state, GLFW.KEY_S); key_up(state, GLFW.KEY_S)
        @test !state.mainForDisplayObjects.isFastScroll
    end

    @testset "z runs the newest undo action" begin
        state = headless_state()
        log = Int[]
        push!(state.forUndoVector, () -> push!(log, 1), () -> push!(log, 2))
        key_down(state, GLFW.KEY_Z); key_up(state, GLFW.KEY_Z)
        @test log == [2] && length(state.forUndoVector) == 1
        key_down(state, GLFW.KEY_Z); key_up(state, GLFW.KEY_Z)
        @test log == [2, 1] && isempty(state.forUndoVector)
        key_down(state, GLFW.KEY_Z); key_up(state, GLFW.KEY_Z)     # nothing left to undo
        @test log == [2, 1]
    end

    @testset "stroke width action" begin
        state = headless_state()
        texture = state.textureToModifyVec[1]
        @test texture.strokeWidth == 3
        processKeysInfo(Option(AnnotationStruct(1)), state, KeyboardStruct())
        @test texture.strokeWidth == 4
        processKeysInfo(Option(AnnotationStruct(-2)), state, KeyboardStruct())
        @test texture.strokeWidth == 2
        state.textureToModifyVec = TextureSpec[]
        @test processKeysInfo(Option(AnnotationStruct(1)), state, KeyboardStruct()) === nothing
    end

    @testset "empty and unmatched parse results do nothing" begin
        state = headless_state()
        @test processKeysInfo(Option(), state, KeyboardStruct()) == ""
        texture = state.mainForDisplayObjects.listOfTextSpecifications[1]
        @test processKeysInfo(Option((Option(), Option(texture))), state, KeyboardStruct()) == ""
        @test processKeysInfo(Option((Option(texture), Option())), state, KeyboardStruct()) == ""
        @test processKeysInfo(Option((Option(), Option())), state, KeyboardStruct()) == ""
    end

    @testset "window presets" begin
        keyboard = KeyboardStruct()
        preset(code) = primaryModificationsOfWindContr(WindowControlStruct(letterCode=code), keyboard)
        # F1 bone, F2 soft tissue, F3 lung: upper and lower bound of the displayed range
        @test (preset("F1").min_shown_white, preset("F1").max_shown_black) == (1000, -1000)
        @test (preset("F2").min_shown_white, preset("F2").max_shown_black) == (400, -200)
        @test (preset("F3").min_shown_white, preset("F3").max_shown_black) == (0, -1000)
        @test preset("F4").lower && !preset("F4").upper
        @test preset("F5").upper && !preset("F5").lower
        @test all(code -> preset(code).maskContributionToChange, ("F6", "F7", "F8", "F9"))
        plus = primaryModificationsOfWindContr(WindowControlStruct(letterCode="F4"), KeyboardStruct(isPlusPressed=true))
        @test plus.toIncrease && !plus.toDecrease
        other = WindowControlStruct(letterCode="X")
        @test primaryModificationsOfWindContr(other, keyboard) === other

        # a threshold step is a twentieth of the range, rounded up
        @test getNewTresholdChangeValue(TextureSpec{Float32}(minAndMaxValue=Float32[0, 100])) == 5
        @test getNewTresholdChangeValue(TextureSpec{Float32}(minAndMaxValue=Float32[0, 1])) == 1
        @test getNewTresholdChangeValue(TextureSpec{Float32}(minAndMaxValue=Float32[-200, 400])) == 30
    end
end

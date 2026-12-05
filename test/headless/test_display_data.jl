using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.DisplayDataManag: getDisplayedData, setDisplayedData, retrieveVoxelArray, depositVoxelArray
import MedEye3d.ReactingToInput: setUpMainDisplay, setUpCalcDimsStruct
using .HeadlessHelpers

@testset "reading and replacing the displayed voxels" begin
    volume = small_volume()

    @testset "retrieveVoxelArray copies the stored volumes" begin
        state = headless_state()
        state.onScrollData.dataToScroll[2].dat[2, 3, 4] = 1
        one = DisplayedVoxels(activeNumb=Int32(2), voxelData=[fill(-1.0f0, 6, 5, 4)])
        retrieveVoxelArray(one, [state])
        @test findall(!iszero, one.voxelData[1]) == [CartesianIndex(2, 3, 4)]
        both = DisplayedVoxels(activeNumb=Int32[1, 2], voxelData=[fill(-1.0f0, 6, 5, 4), fill(-1.0f0, 6, 5, 4)])
        retrieveVoxelArray(both, [state])
        @test both.voxelData[1] == volume
        @test both.voxelData[2] == one.voxelData[1]
        # a copy: later edits of the result do not reach the viewer
        both.voxelData[1][1, 1, 1] = 0
        @test state.onScrollData.dataToScroll[1].dat[1, 1, 1] == 111
    end

    @testset "depositVoxelArray replaces the stored volumes in order" begin
        state = headless_state()
        newCt, newMask = volume .+ 1, ones(Float32, 6, 5, 4)
        depositVoxelArray(CustomDisplayedVoxels(voxelData=[newCt, newMask]), [state])
        @test state.onScrollData.dataToScroll[1].dat === newCt
        @test state.onScrollData.dataToScroll[2].dat === newMask
        @test state.onScrollData.dataToScroll[1].name == "CTIm"
        # one array replaces the first volume only
        depositVoxelArray(CustomDisplayedVoxels(voxelData=[volume]), [state])
        @test state.onScrollData.dataToScroll[1].dat === volume
        @test state.onScrollData.dataToScroll[2].dat === newMask
    end

    @testset "setDisplayedData queues the voxels for the viewer" begin
        viewer = MainMedEye3d(channel=Channel{Any}(2), textDispObj=quiet_words())
        setDisplayedData(viewer, volume)
        message = take!(viewer.channel)
        @test message isa CustomDisplayedVoxels && message.voxelData == [volume]
        setDisplayedData(viewer, [volume, volume .* 2])
        @test length(take!(viewer.channel).voxelData) == 2
    end

    @testset "getDisplayedData asks the viewer and waits for the answer" begin
        state = headless_state()
        state.onScrollData.dataToScroll[2].dat[1, 1, 1] = 5
        viewer = MainMedEye3d(channel=Channel{Any}(2), textDispObj=quiet_words(),
            voxelArrayShapes=[(6, 5, 4), (6, 5, 4)], voxelArrayTypes=Any[Float32, Float32])
        # stands in for the viewer's event loop
        answering = @async retrieveVoxelArray(take!(viewer.channel), [state])
        ct = getDisplayedData(viewer, Int32(1))
        wait(answering)
        @test ct isa Array{Float32,3} && ct == volume
        answering = @async retrieveVoxelArray(take!(viewer.channel), [state])
        all = getDisplayedData(viewer, Int32[1, 2])
        wait(answering)
        @test all isa Vector{Array{Float32,3}} && all[1] == volume && all[2][1, 1, 1] == 5
    end

    @testset "set-up messages are stored on the active state" begin
        left = StateDataFields(textDispObj=quiet_words())
        right = StateDataFields(textDispObj=quiet_words(), imagePosition=2, switchIndex=0)
        calc = CalcDimsStruct(imageTextureWidth=Int32(24), imageTextureHeight=Int32(32))
        setUpCalcDimsStruct(calc, [left, right])
        @test left.calcDimsStruct === calc && right.calcDimsStruct !== calc
        left.switchIndex = 2                       # the first state says which one is active
        objects = forDisplayObjects(imagePos=2)
        setUpMainDisplay(objects, [left, right])
        @test right.mainForDisplayObjects === objects && left.mainForDisplayObjects !== objects
    end
end

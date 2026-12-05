# Builders shared by the headless tests. Nothing here needs an OpenGL context.
module HeadlessHelpers

using MedEye3d, MedImages, Dictionaries
using MedEye3d.DataStructs, MedEye3d.ForDisplayStructs
import MedEye3d.StructsManag: getThreeDims, getSlicesNumber
import MedEye3d.SegmentationDisplay: getDefaultTexture

export small_volume, headless_scroll_data, headless_state, quiet_words

"A 6 x 5 x 4 volume whose value encodes its own index: 100i + 10j + k."
small_volume(size=(6, 5, 4)) = Float32[100i + 10j + k for i in 1:size[1], j in 1:size[2], k in 1:size[3]]

"`ForWordsDispStruct()` tries `FTFont()` and logs a warning; the tests pass the font explicitly."
quiet_words() = ForWordsDispStruct(fontFace=nothing)

function headless_scroll_data(; size=(6, 5, 4), voxelSize=(1.0, 2.0, 4.0), dimensionToScroll=3)
    ct = small_volume(size)
    mask = zeros(Float32, size)
    scroll = FullScrollableDat(
        dataToScrollDims=DataToScrollDims(imageSize=size, voxelSize=voxelSize, dimensionToScroll=dimensionToScroll),
        dimensionToScroll=dimensionToScroll,
        dataToScroll=getThreeDims([("CTIm", ct), ("manualModif", mask)]),
        mainTextToDisp=[SimpleLineTextStruct(text="main")],
        sliceTextToDisp=[[SimpleLineTextStruct(text="slice $(s)")] for s in 1:size[dimensionToScroll]])
    scroll.slicesNumber = getSlicesNumber(scroll)
    return scroll
end

"A viewer state with a CT texture (number 1) and an editable mask (number 2), as `displayImage` builds it."
function headless_state(; kwargs...)
    textures = TextureSpec[
        getDefaultTexture(MedImages.MedImage_data_struct.CT_type, Int32(1)),
        getDefaultTexture("ManualModif", Int32(2))]
    display = forDisplayObjects(
        listOfTextSpecifications=textures,
        TextureIndexes=Dictionary(["CTIm", "manualModif"], [1, 2]),
        numIndexes=Dictionary(Int32[1, 2], [1, 2]))
    return StateDataFields(
        onScrollData=headless_scroll_data(; kwargs...),
        mainForDisplayObjects=display,
        textDispObj=quiet_words(),
        textureToModifyVec=[textures[2]])
end

end # module

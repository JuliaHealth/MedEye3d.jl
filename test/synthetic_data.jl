# Synthetic volumes for the test suite. Every file is written to a temporary
# directory by the tests themselves, so the suite needs no download.
module SyntheticData

using MedImages

export CT_SIZE, CT_SPACING, CT_ORIGIN, PET_SIZE, PET_SPACING, IDENTITY_DIRECTION
export ct_value, ct_volume, pet_value, pet_volume, coarse_ct_volume, write_nifti, write_ct, write_pet, write_coarse_ct

# The first voxel dimension is the shortest and the third the longest, in voxels and
# in millimetres. Every slicing plane is then taller than it is wide, which is the
# shape MedEye3d's quad layout handles.
const CT_SIZE = (24, 32, 40)
const CT_SPACING = (1.5, 1.5, 2.0)
const CT_ORIGIN = (10.0, -20.0, 30.0)
const IDENTITY_DIRECTION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

# Same physical extent as the CT at half the resolution.
const PET_SIZE = (12, 16, 20)
const PET_SPACING = (3.0, 3.0, 4.0)

"""
CT pattern: intensity grows by 3 per slice along the third dimension, the half with
the larger first index is 50 brighter, the quarter with the smallest second index is
20 brighter. The maximum is 3 * 40 + 50 + 20 = 190.
"""
ct_value(i, j, k; size=CT_SIZE) = Float32(3k + (i > size[1] ÷ 2 ? 50 : 0) + (j <= size[2] ÷ 4 ? 20 : 0))
ct_volume(; size=CT_SIZE) = Float32[ct_value(i, j, k; size=size) for i in 1:size[1], j in 1:size[2], k in 1:size[3]]

"The CT pattern sampled on the PET grid: voxel (i, j, k) holds the CT value of voxel (2i, 2j, 2k)."
coarse_ct_volume() = Float32[ct_value(2i, 2j, 2k) for i in 1:PET_SIZE[1], j in 1:PET_SIZE[2], k in 1:PET_SIZE[3]]

"PET pattern: background 100, and a block with 2000 + 100k in voxels 4:9, 6:11, 5:16."
in_hot_block(i, j, k) = 4 <= i <= 9 && 6 <= j <= 11 && 5 <= k <= 16
pet_value(i, j, k) = Float32(100 + (in_hot_block(i, j, k) ? 2000 + 100k : 0))
pet_volume() = Float32[pet_value(i, j, k) for i in 1:PET_SIZE[1], j in 1:PET_SIZE[2], k in 1:PET_SIZE[3]]

"Writes `voxels` as a NIfTI file through MedImages and returns the path."
function write_nifti(path::String, voxels::Array{Float32,3}; spacing, origin=CT_ORIGIN, pet::Bool=false)
    image = MedImages.MedImage(
        voxel_data=voxels,
        origin=origin,
        spacing=spacing,
        direction=IDENTITY_DIRECTION,
        image_type=pet ? MedImages.PET_type : MedImages.CT_type,
        image_subtype=pet ? MedImages.FDG_subtype : MedImages.CT_subtype,
        patient_id="synthetic")
    # ITK prints progress lines to the C stdout; they are not test output
    redirect_stdout(devnull) do
        MedImages.create_nii_from_medimage(image, path)
    end
    return path
end

write_ct(dir::String) = write_nifti(joinpath(dir, "ct.nii.gz"), ct_volume(); spacing=CT_SPACING)
write_pet(dir::String) = write_nifti(joinpath(dir, "pet.nii.gz"), pet_volume(); spacing=PET_SPACING, pet=true)
write_coarse_ct(dir::String) = write_nifti(joinpath(dir, "ct_coarse.nii.gz"), coarse_ct_volume(); spacing=PET_SPACING)

end # module

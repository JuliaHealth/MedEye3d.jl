#!/usr/bin/env julia
"""
End-to-end GPU tests for the two custom Vulkan shader extensions to Heat-GDT:
1. 3D GPU morphological dilation (`dilate_mask.comp`, radii 0, 1, 2, 3) covering strong lesion edges
   plus live `redilate_current_mask!` and `apply_box_mask_to_segvol!`.
2. Automatic strong PET edge detection (`detect_strong_pet_lesion_edges`).
3. 3-pass separable GPU Gaussian edge smoothing & gap bridging (`gaussian_smooth.comp`) and
   exact bit-for-bit reversibility back to `sigma = 0.0` without mutating CPU arrays or HDF5.
"""

using Test
using MedEye3d
using MedEye3d.VulkanBackend
using MedEye3d.VulkanBackend.VulkanContext
using MedEye3d.VulkanBackend.VulkanHeatDiffusion
using GLFW

println("=" ^ 70)
println("  Vulkan Heat-GDT Dilation & Reversible Gaussian Smoothing Test")
println("=" ^ 70)

GLFW.Init()
GLFW.WindowHint(GLFW.CLIENT_API, GLFW.NO_API)
GLFW.WindowHint(GLFW.VISIBLE, 0)
window = GLFW.CreateWindow(256, 256, "Vulkan Dilation & Smoothing Test")
ctx = init_vulkan_context(window, 256, 256)

try
    @testset "Vulkan Heat-GDT Dilation & Reversible Gaussian Smoothing" begin
        w, h, d = 64, 64, 64
        cx, cy, cz = 32, 32, 32
        strong_edge_D = Float32(exp(-10.095886 * 0.85))  # E = 0.85 strong barrier

        # ── 1 & 2. 3D GPU Dilation (0..3 vox) + Auto Strong PET Edge Detection ──
        @testset "3D GPU Dilation (0..3) & Strong PET Edge Detection" begin
            state = HeatDiffusionState()
            init_heat_diffusion!(state, ctx, w, h, d)
            @test state.is_initialized

            D = ones(Float32, w, h, d)
            shell_coords = CartesianIndex{3}[]
            for z in 1:d, y in 1:h, x in 1:w
                r = sqrt((x - cx)^2 + (y - cy)^2 + (z - cz)^2)
                if 8.5 <= r <= 10.5
                    D[x, y, z] = strong_edge_D
                    if 8.5 <= r <= 10.0
                        push!(shell_coords, CartesianIndex(x, y, z))
                    end
                end
            end

            upload_diffusivity!(state, ctx, D)
            seed_only!(state, ctx, cx, cy, cz; seed_radius=1)
            run_incremental_steps!(state, ctx, 40; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)

            mask0 = read_mask_to_cpu(state, ctx)
            v0 = count(mask0 .> 0.5f0)
            shell_cov0 = count(idx -> mask0[idx] > 0.5f0, shell_coords) / length(shell_coords)
            println("  Dilation=0 vox: count=$v0, shell_coverage=$(round(shell_cov0 * 100, digits=1))%")
            @test v0 > 0
            @test mask0[cx, cy, cz] > 0.5f0
            @test shell_cov0 < 0.75

            # Check PET edge detection using un-dilated staging box
            pet_strong = ones(Float32, w, h, d)
            for z in 1:d, y in 1:h, x in 1:w
                r = sqrt((x - cx)^2 + (y - cy)^2 + (z - cz)^2)
                if r <= 9.0
                    pet_strong[x, y, z] = 10.0f0
                end
            end
            @test detect_strong_pet_lesion_edges(state, D, pet_strong, cx, cy, cz, state.current_edge_params) == true

            pet_flat = ones(Float32, w, h, d)
            @test detect_strong_pet_lesion_edges(state, D, pet_flat, cx, cy, cz, state.current_edge_params) == false

            D_weak = fill(0.85f0, w, h, d)
            @test detect_strong_pet_lesion_edges(state, D_weak, pet_strong, cx, cy, cz, (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)) == false

            # Redilate to 1, 2, 3 and verify strictly monotonic growth + strong edge shell coverage at r=2
            counts = Int[v0]
            seg_vol = zeros(UInt16, w, h, d)
            for rad in 1:3
                redilate_current_mask!(state, ctx, rad; theta=0.001f0, copy_box_to_cpu=true)
                mask_r = read_mask_to_cpu(state, ctx)
                vr = count(mask_r .> 0.5f0)
                push!(counts, vr)

                fill!(seg_vol, UInt16(0))
                box_vr = VulkanHeatDiffusion.apply_box_mask_to_segvol!(state, seg_vol, UInt16(5); theta=0.001f0)
                @test box_vr == vr
                @test count(seg_vol .== UInt16(5)) == vr

                shell_cov_r = count(idx -> mask_r[idx] > 0.5f0, shell_coords) / length(shell_coords)
                println("  Dilation=$rad vox: count=$vr, shell_coverage=$(round(shell_cov_r * 100, digits=1))%")
                if rad == 2
                    @test shell_cov_r > 0.90
                end
            end
            @test counts[1] < counts[2] < counts[3] < counts[4]

            # Revert dilation back to 0 and confirm exact count v0
            redilate_current_mask!(state, ctx, 0; theta=0.001f0, copy_box_to_cpu=true)
            mask0_back = read_mask_to_cpu(state, ctx)
            @test count(mask0_back .> 0.5f0) == v0

            destroy_heat_diffusion!(state, ctx)
        end

        # ── 3. Reversible 3D Separable Gaussian Smoothing & Gap Bridging ──
        @testset "3-Pass GPU Gaussian Smoothing & Bit-for-Bit Reversibility" begin
            state = HeatDiffusionState()
            init_heat_diffusion!(state, ctx, w, h, d)

            D = fill(0.95f0, w, h, d)
            for z in 1:d, y in 1:h, x in 1:w
                r = sqrt((x - cx)^2 + (y - cy)^2 + (z - cz)^2)
                if 7.5 <= r <= 9.5
                    D[x, y, z] = strong_edge_D
                end
            end
            # Puncture a 2-voxel wide gap through the barrier at +X side
            D[38:43, 32:33, 32:33] .= 0.95f0
            D_cpu_backup = copy(D)

            upload_diffusivity!(state, ctx, D)

            # A. Unsmoothed (sigma = 0.0): expect heat leak into x > 42
            apply_gaussian_smoothing!(state, ctx, 0.0f0)
            seed_only!(state, ctx, cx, cy, cz; seed_radius=1)
            run_incremental_steps!(state, ctx, 60; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)
            mask_unsmoothed = read_mask_to_cpu(state, ctx)
            vox_unsmoothed = count(mask_unsmoothed .> 0.5f0)
            ext_unsmoothed = count(@view(mask_unsmoothed[43:w, :, :]) .> 0.5f0)
            println("  Unsmoothed (sigma=0.0): total=$vox_unsmoothed, exterior(x>=43)=$ext_unsmoothed")
            @test ext_unsmoothed > 0

            # B. Smoothed (sigma = 1.5): closes 2-voxel gap without mutating CPU array
            apply_gaussian_smoothing!(state, ctx, 1.5f0)
            @test D == D_cpu_backup
            seed_only!(state, ctx, cx, cy, cz; seed_radius=1)
            run_incremental_steps!(state, ctx, 60; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)
            mask_smoothed = read_mask_to_cpu(state, ctx)
            vox_smoothed = count(mask_smoothed .> 0.5f0)
            ext_smoothed = count(@view(mask_smoothed[43:w, :, :]) .> 0.5f0)
            println("  Smoothed   (sigma=1.5): total=$vox_smoothed, exterior(x>=43)=$ext_smoothed")
            @test vox_smoothed < vox_unsmoothed
            @test ext_smoothed < ext_unsmoothed

            # C. Reversed (sigma -> 0.0): restores img_diffusivity_raw bit-for-bit
            apply_gaussian_smoothing!(state, ctx, 0.0f0)
            seed_only!(state, ctx, cx, cy, cz; seed_radius=1)
            run_incremental_steps!(state, ctx, 60; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)
            mask_reverted = read_mask_to_cpu(state, ctx)
            vox_reverted = count(mask_reverted .> 0.5f0)
            println("  Reverted   (sigma=0.0): total=$vox_reverted (exact match=$(mask_reverted == mask_unsmoothed))")
            @test vox_reverted == vox_unsmoothed
            @test mask_reverted == mask_unsmoothed
            @test D == D_cpu_backup

            destroy_heat_diffusion!(state, ctx)
        end

        # ── 4. Vulkan GPU Intermediate Undo (img_u_undo + Staging Upload) ──
        @testset "Vulkan GPU Intermediate Undo (DMA Restore & Host-Staged Multi-Step Upload)" begin
            state = HeatDiffusionState()
            init_heat_diffusion!(state, ctx, w, h, d)
            @test state.is_initialized
            @test state.img_u_undo !== nothing

            D = fill(0.9f0, w, h, d)
            upload_diffusivity!(state, ctx, D)

            # Action 1: seed at (24, 32, 32) with K=30, dilation=1
            seed_only!(state, ctx, 24, 32, 32; seed_radius=1)
            run_incremental_steps!(state, ctx, 30; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=1)
            mask1 = read_mask_to_cpu(state, ctx)
            u1_box = read_heat_box_to_cpu(state, ctx)
            bmin1, bmax1 = state.current_box_min, state.current_box_max
            ep1 = state.current_edge_params
            sb1 = state.current_s_boost
            sp1 = state.spacing
            @test u1_box !== nothing
            @test count(mask1 .> 0.5f0) > 10

            # Snapshot GPU state into img_u_undo before overwriting with Action 2
            @test backup_heat_state_gpu!(state, ctx) == true
            @test state.has_gpu_undo_snapshot == true

            # Action 2: overwrite GPU ping/pong/mask at different seed (44, 32, 32), K=20, dilation=0
            seed_only!(state, ctx, 44, 32, 32; seed_radius=1)
            run_incremental_steps!(state, ctx, 20; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)
            mask2 = read_mask_to_cpu(state, ctx)
            @test mask2 != mask1
            @test state.seed_x == 44

            # Fast GPU DMA restore from img_u_undo -> exact Action 1 state
            @test restore_heat_state_gpu!(state, ctx; theta=0.001f0) == true
            @test state.has_gpu_undo_snapshot == false
            @test state.seed_x == 24
            @test state.seed_y == 32
            @test state.seed_z == 32
            @test state.current_dilation_radius == 1
            @test read_mask_to_cpu(state, ctx) == mask1
            @test read_heat_box_to_cpu(state, ctx) == u1_box

            # Multi-step fallback: overwrite again, then restore from host-staged u1_box
            seed_only!(state, ctx, 48, 28, 28; seed_radius=1)
            run_incremental_steps!(state, ctx, 15; theta=0.001f0, copy_box_to_cpu=true, dilation_radius=0)
            @test read_mask_to_cpu(state, ctx) != mask1

            @test upload_heat_box_to_gpu!(
                state, ctx, u1_box, bmin1, bmax1;
                seed_xyz=(24, 32, 32), seed_radius=1, spacing=sp1, s_boost=sb1,
                edge_params=ep1, dilation_radius=1, accumulated_steps=30, theta=0.001f0
            ) == true
            @test state.seed_x == 24
            @test state.current_dilation_radius == 1
            @test read_mask_to_cpu(state, ctx) == mask1
            @test read_heat_box_to_cpu(state, ctx) == u1_box

            destroy_heat_diffusion!(state, ctx)
        end

        # ── 5. Vulkan Shader Read-Modify-Write Slice Render & Box Mask Upload ──
        @testset "Vulkan Shader Read-Modify-Write Slice Render & Box Mask Upload" begin
            Vk = MedEye3d.VulkanBackend.VulkanTextures.Vulkan
            VT = MedEye3d.VulkanBackend.VulkanTextures
            VB = MedEye3d.VulkanBackend.VulkanBuffers

            state = HeatDiffusionState()
            init_heat_diffusion!(state, ctx, w, h, d)

            # Build initial 2D axial Mask texture at z=32:
            # - lesion ID 5 fills box region (26:38, 26:38)
            # - adjacent lesion ID 2 sits inside (39:42, 30:35) -> must NEVER be clobbered
            # - disconnected component of ID 5 sits outside box at (5, 5) -> must stay 5 when use_box=true
            tex_init = zeros(Int16, w, h)
            tex_init[26:38, 26:38] .= Int16(5)
            tex_init[39:42, 30:35] .= Int16(2)
            tex_init[5, 5] = Int16(5)
            vk_tex = VT.create_vulkan_texture(ctx, w, h, Vk.FORMAT_R16_SINT, tex_init; filter_mode=:nearest, name="Mask")

            # Upload smaller shrunk mask inside box (30:34, 30:34) for lesion 5
            seg_vol = zeros(Int16, w, h, d)
            seg_vol[30:34, 30:34, 30:34] .= Int16(5)
            seg_vol[39:42, 30:35, 32] .= Int16(2)
            bmin = (25, 25, 25)
            bmax = (43, 43, 43)

            @test upload_mask_box_to_gpu!(state, ctx, seg_vol, Int16(5), bmin, bmax) == true
            targets = [SliceRenderTarget(vk_tex, 3, 31)]  # axial z=32 (0-indexed = 31)
            @test render_slices_to_textures!(
                state, ctx, targets, UInt32(5);
                source=:mask, theta=0.5f0, dilation_radius=0,
                use_box=true, box_min=bmin, box_max=bmax
            ) == true

            # Read back vk_tex.image to verify shader cleared shrunk pixels & preserved ID 2 + out-of-box ID 5
            n_bytes = w * h * sizeof(Int16)
            rb_buf, rb_mem = VB.create_buffer(ctx, n_bytes,
                Vk.BUFFER_USAGE_TRANSFER_DST_BIT,
                Vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | Vk.MEMORY_PROPERTY_HOST_COHERENT_BIT)
            VulkanContext.one_time_submit!(ctx) do cmd
                VT.transition_image_layout!(cmd, vk_tex.image, Vk.IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, Vk.IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                reg = Vk.BufferImageCopy(0, 0, 0, Vk.ImageSubresourceLayers(Vk.IMAGE_ASPECT_COLOR_BIT, 0, 0, 1), Vk.Offset3D(0, 0, 0), Vk.Extent3D(w, h, 1))
                Vk.cmd_copy_image_to_buffer(cmd, vk_tex.image, Vk.IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, [reg])
                VT.transition_image_layout!(cmd, vk_tex.image, Vk.IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, Vk.IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            end
            ptr = Vk.unwrap(Vk.map_memory(ctx.device, rb_mem, 0, UInt64(n_bytes)))
            tex_out = Matrix{Int16}(undef, w, h)
            unsafe_copyto!(Ptr{Int16}(pointer(tex_out)), Ptr{Int16}(ptr), w * h)
            Vk.unmap_memory(ctx.device, rb_mem)

            @test all(==(Int16(5)), tex_out[30:34, 30:34])    # Shrunk core preserved
            @test tex_out[27, 27] == Int16(0)                 # Shrunk periphery cleared!
            @test tex_out[37, 37] == Int16(0)                 # Shrunk periphery cleared!
            @test all(==(Int16(2)), tex_out[39:42, 30:35])    # Adjacent lesion ID 2 untouched!
            @test tex_out[5, 5] == Int16(5)                   # Out-of-box pixel untouched!

            Vk.destroy_buffer(ctx.device, rb_buf)
            Vk.free_memory(ctx.device, rb_mem)
            VT.destroy_vulkan_texture!(ctx, vk_tex)
            destroy_heat_diffusion!(state, ctx)
        end
    end
finally
    try; destroy_vulkan_context!(ctx); catch; end
    GLFW.DestroyWindow(window)
    GLFW.Terminate()
end

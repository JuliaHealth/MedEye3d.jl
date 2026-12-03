"""
Main module controlling displaying segmentations image and data

"""
module SegmentationDisplay
export loadRegisteredImages, displayImage, coordinateDisplay, passDataForScrolling, close_window, set_window_title, resize_window, GLOBAL_OPENGL_LOCK, synchronized_makie_renderloop, _report_hide_flag, _report_screen_ref, _first_screen_ref, ensure_heatgdt_gpu!
using Dates
using ColorTypes, MedImages, GLFW, Dictionaries, Logging, Setfield, FreeTypeAbstraction, Statistics, Observables, FileIO
using ..ForDisplayStructs, ..distinctColorsSaved
using ..VulkanBackend: VulkanContext, VulkanPipeline, VulkanRender, VulkanTextures, VulkanScreenshot, VulkanShaders, VulkanBuffers, VulkanStaging, VulkanHeatDiffusion
using Vulkan
using ..ReactingToInput, ..ReactToScroll, ..DataStructs, ..StructsManag, ..Measurements
using ..ReactOnKeyboard, ..ReactOnMouseClickAndDrag, ..DisplayDataManag
using ..PrepareWindow, ..PrepareWindowHelpers, ..TextureManag, ..OpenGLDisplayUtils, ..Uniforms, ..DisplayWords
using ..MakieEvents
using ..InferenceClient
include("MakieEventHandlers.jl")
using .MakieEventHandlers

const GLOBAL_OPENGL_LOCK = ReentrantLock()
const glfw_call_queue = Channel{Function}(1000)
# Flag for safe cross-task report window hiding (set by EPSMAReportWindow, checked by renderloop)
const _report_hide_flag = Ref{Bool}(false)
const _report_screen_ref = Ref{Any}(nothing)
const _first_screen_ref = Ref{Any}(nothing)  # First renderloop = main window (self-registered)
const _m2_glfw_ref = Ref{Any}(nothing)
const _m2_vk_ref = Ref{Any}(nothing)
const _current_m2_mode = Ref("Pure PET (Current TP)")
const _vk_heat_uploaded = Ref(false)  # GPU heat diffusion init flag (module-level so MakieEventHandlers can read it)
const _heatgdt_warmed_up = Ref(false)  # Warmup flag to ensure Heat-GDT kernels are precompiled at startup
const _vk_uploaded_diff_id = Ref{UInt}(0)  # Tracks objectid(diff_vol) last uploaded to GPU VRAM

"""
    ensure_heatgdt_gpu!(vk_ctx; force_reload=false)::Bool

Ensure the GPU Heat-GDT pipeline is initialized and diffusivity tensor uploaded.
Dimensions are taken directly from `InferenceClient._heatgdt_diffusivity[]`.
Returns true if GPU is ready for diffusion, false otherwise.
"""
function ensure_heatgdt_gpu!(vk_ctx; force_reload=false)::Bool
    if vk_ctx === nothing
        return false
    end
    
    diff_vol = InferenceClient._heatgdt_diffusivity[]
    if diff_vol === nothing
        return false
    end
    
    w, h, d = size(diff_vol)
    if w <= 2 || h <= 2 || d <= 2
        return false
    end
    
    heat_state = MakieEventHandlers._vk_heat_state[]
    diff_obj_id = objectid(diff_vol)
    
    # If dimensions changed or re-upload requested, destroy old pipeline
    if heat_state !== nothing && heat_state.is_initialized
        if (heat_state.width, heat_state.height, heat_state.depth) != (w, h, d)
            println("[HeatDiffusion] Dimensions changed ($(heat_state.width)×$(heat_state.height)×$(heat_state.depth) → $(w)×$(h)×$(d)), recreating pipeline..."); flush(stdout)
            try
                VulkanHeatDiffusion.destroy_heat_diffusion!(heat_state, vk_ctx)
            catch e
                @warn "[HeatDiffusion] Error destroying old pipeline: $e"
            end
            heat_state = nothing
            MakieEventHandlers._vk_heat_state[] = nothing
            GC.gc(true)
            _vk_heat_uploaded[] = false
            _vk_uploaded_diff_id[] = UInt(0)
        elseif heat_state.diffusivity_uploaded && !force_reload && _vk_heat_uploaded[] && _vk_uploaded_diff_id[] == diff_obj_id && _heatgdt_warmed_up[]
            return true
        end
    end
    
    try
        if heat_state === nothing
            println("[HeatDiffusion INIT] Creating GPU pipeline ($(w)×$(h)×$(d))..."); flush(stdout)
            heat_state = VulkanHeatDiffusion.HeatDiffusionState()
            VulkanHeatDiffusion.init_heat_diffusion!(heat_state, vk_ctx, w, h, d)
            MakieEventHandlers._vk_heat_state[] = heat_state
            MakieEventHandlers._vk_heat_ctx[] = vk_ctx
            println("[HeatDiffusion INIT] Pipeline created OK"); flush(stdout)
        end
        
        if !heat_state.diffusivity_uploaded || force_reload || !_vk_heat_uploaded[] || _vk_uploaded_diff_id[] != diff_obj_id
            println("[HeatDiffusion INIT] Uploading diffusivity ($(size(diff_vol)))..."); flush(stdout)
            VulkanHeatDiffusion.upload_diffusivity!(heat_state, vk_ctx, diff_vol)
            _vk_heat_uploaded[] = true
            _vk_uploaded_diff_id[] = diff_obj_id
            println("[HeatDiffusion INIT] ✅ GPU fully ready — _vk_heat_uploaded=true"); flush(stdout)
        end

        # ── Startup Warmup & JIT Precompilation ──
        # Exercises all zero-copy fused Vulkan pipelines and prewarms MakieEventHandlers entrypoints
        # at startup so the very first click/hold has zero cold-start JIT or pipeline stall.
        if !_heatgdt_warmed_up[]
            dummy_tex = nothing
            try
                println("[HeatDiffusion WARMUP] Precompiling Heat-GDT kernels and GPU compute pipeline..."); flush(stdout)
                dummy_cx = clamp(div(w, 2), 1, w)
                dummy_cy = clamp(div(h, 2), 1, h)
                dummy_cz = clamp(div(d, 2), 1, d)
                dummy_spacing = (1.0, 1.0, 1.0)
                
                # Warm up edge analysis and contrast functions
                s_b = VulkanHeatDiffusion.compute_frontier_edge_scale(diff_vol, dummy_cx, dummy_cy, dummy_cz, 15.0, dummy_spacing; sensitivity=1.0f0)
                ep = VulkanHeatDiffusion.compute_directional_relative_edge_params(diff_vol, dummy_cx, dummy_cy, dummy_cz, 15.0, dummy_spacing; sensitivity=1.0f0)
                VulkanHeatDiffusion.compute_local_relative_edge_params(diff_vol, dummy_cx, dummy_cy, dummy_cz, 15.0, dummy_spacing; sensitivity=1.0f0)
                
                # Warm up legacy + fused zero-copy Vulkan compute & slice render pipelines
                VulkanHeatDiffusion.seed_only!(heat_state, vk_ctx, dummy_cx, dummy_cy, dummy_cz; seed_radius=1, spacing=dummy_spacing, s_boost=s_b, edge_params=ep)
                VulkanHeatDiffusion.run_incremental_steps!(heat_state, vk_ctx, 1; theta=0.001f0, copy_box_to_cpu=true, spacing=dummy_spacing, s_boost=s_b, edge_params=ep)

                dummy_tex = VulkanTextures.create_vulkan_texture(
                    vk_ctx, 8, 8, Vulkan.FORMAT_R16_SINT, zeros(Int16, 8, 8);
                    filter_mode=:nearest, name="Mask"
                )
                dummy_tgts = [VulkanHeatDiffusion.SliceRenderTarget(dummy_tex, 3, clamp(dummy_cz - 1, 0, d - 1))]
                VulkanHeatDiffusion.seed_and_step_and_render!(
                    heat_state, vk_ctx, dummy_cx, dummy_cy, dummy_cz, 2, dummy_tgts, UInt32(1);
                    seed_radius=1, theta=0.001f0, dilation_radius=0, spacing=dummy_spacing, s_boost=s_b, edge_params=ep
                )
                VulkanHeatDiffusion.step_and_render!(
                    heat_state, vk_ctx, 2, dummy_tgts, UInt32(1);
                    theta=0.001f0, dilation_radius=0, spacing=dummy_spacing, s_boost=s_b, edge_params=ep,
                    extra_seeds=[(dummy_cx, dummy_cy, dummy_cz)], seed_radius=1, union_current=true
                )
                VulkanHeatDiffusion.redilate_current_mask!(heat_state, vk_ctx, 1; theta=0.001f0, copy_box_to_cpu=true)
                VulkanHeatDiffusion.render_slices_to_textures!(
                    heat_state, vk_ctx, dummy_tgts, UInt32(1);
                    source=:mask, theta=0.5f0, dilation_radius=0,
                    use_box=true, box_min=heat_state.current_box_min, box_max=heat_state.current_box_max
                )
                VulkanHeatDiffusion.backup_heat_state_gpu!(heat_state, vk_ctx)
                VulkanHeatDiffusion.restore_heat_state_gpu!(heat_state, vk_ctx)
                VulkanHeatDiffusion.read_heat_box_to_cpu(heat_state, vk_ctx)
                VulkanHeatDiffusion.detect_strong_pet_lesion_edges(heat_state, diff_vol, nothing, dummy_cx, dummy_cy, dummy_cz, ep)

                MakieEventHandlers.prewarm_heatgdt!(heat_state, vk_ctx, diff_vol; dummy_tex=dummy_tex)
                # Reset logical step count while keeping has_dirty_box=true so first stroke clears warmup box
                heat_state.accumulated_steps = 0
                _heatgdt_warmed_up[] = true
                println("[HeatDiffusion WARMUP] ✅ Precompilation complete — first-click latency eliminated!"); flush(stdout)
            catch e
                @warn "[HeatDiffusion WARMUP] Warmup pass failed (non-fatal): $e"
            finally
                if dummy_tex !== nothing
                    try; VulkanTextures.destroy_vulkan_texture!(vk_ctx, dummy_tex); catch; end
                end
            end
        end

        return true
    catch e
        @warn "[HeatDiffusion] GPU init failed: $e" exception=(e, catch_backtrace())
        println("[HeatDiffusion INIT] ❌ FAILED: $e"); flush(stdout)
        _vk_heat_uploaded[] = false
        return false
    end
end

function synchronized_makie_renderloop(screen)
    # Find GLMakie from loaded modules — it may not be in Main scope
    # (e.g., when imported inside a submodule like LesionMetadataWindow)
    local GLMakie_mod = nothing
    if isdefined(Main, :GLMakie)
        GLMakie_mod = Main.GLMakie
    else
        for (k, v) in Base.loaded_modules
            if string(k.name) == "GLMakie"
                GLMakie_mod = v
                break
            end
        end
    end
    if GLMakie_mod === nothing
        @warn "synchronized_makie_renderloop: GLMakie not found in loaded modules, renderloop disabled"
        return
    end
    GLMakie = GLMakie_mod
    Makie = isdefined(GLMakie, :Makie) ? GLMakie.Makie : nothing
    if Makie === nothing
        @warn "synchronized_makie_renderloop: Makie not found via GLMakie"
        return
    end
    @info "synchronized_makie_renderloop: STARTED (GLMakie found via loaded_modules)"
    tick_state = Ref(Makie.UnknownTickState)
    loop_count = Ref(0)
    # Self-register: first renderloop to start = main window
    if _first_screen_ref[] === nothing
        _first_screen_ref[] = screen
        println("[RENDERLOOP] Main screen self-registered: $(objectid(screen))")
    else
        println("[RENDERLOOP] Secondary screen started: $(objectid(screen)), main=$(objectid(_first_screen_ref[]))")
    end
    while isopen(screen) && !screen.stop_renderloop[]
        try
            if isdefined(GLMakie, :GLAbstraction)
                lock(GLOBAL_OPENGL_LOCK) do
                    GLMakie.GLAbstraction.with_context(screen.glscreen) do
                        GLMakie.pollevents(screen, tick_state[])
                        GLMakie.poll_updates(screen)
                        if !screen.config.pause_renderloop && GLMakie.requires_update(screen)
                            tick_state[] = Makie.RegularRenderTick
                            GLMakie.render_frame(screen)
                            GLFW.SwapBuffers(GLMakie.to_native(screen))
                        else
                            tick_state[] = ifelse(screen.config.pause_renderloop, Makie.PausedRenderTick, Makie.SkippedRenderTick)
                        end
                    end
                end
            end
        catch e
            @debug "Makie renderloop tick error: $e"
        end
        loop_count[] += 1
        if loop_count[] % 600 == 0
            @info "RENDERLOOP alive: iteration $(loop_count[])"
        end
        GC.safepoint()
        sleep(screen.timer)
    end
    @info "synchronized_makie_renderloop: STOPPED"
end

# switch_gl_context! removed — Vulkan doesn't use GL context switching
function apply_m2_layout!(stateInstances::Vector{StateDataFields}, mode::String, tp_index::Int; load_data::Bool = true)
    is_resize_only = (_current_m2_mode[] == mode && !load_data)
    _current_m2_mode[] = mode
    
    # Sync GUI M2 mode dropdown without triggering feedback loop
    if !is_resize_only
        try
            LMW = MakieEventHandlers._get_lmw()
            if LMW !== nothing
                obs_dict = getfield(LMW, :_lmw_observables)
                if haskey(obs_dict, :menu_m2_mode)
                    menu = obs_dict[:menu_m2_mode]
                    idx = findfirst(==(mode), menu.options[])
                    if idx !== nothing && menu.i_selected[] != idx
                        sync_ref = get(obs_dict, :is_syncing_m2_from_backend, nothing)
                        if sync_ref !== nothing; sync_ref[] = true; end
                        try
                            menu.i_selected[] = idx
                        finally
                            if sync_ref !== nothing; sync_ref[] = false; end
                        end
                    end
                end
                _notify_makie_scene(obs_dict)
            end
        catch; end
    end
    
    # Always sync aspect ratio data BEFORE vertex calculation.
    # This ensures correct proportions on window resize/maximize (load_data=false).
    for i in 6:min(10, length(stateInstances))
        st = stateInstances[i]
        if !isempty(st.onScrollData.dataToScroll) && st.onScrollData.dataToScrollDims.imageSize[1] > 0
            st.calcDimsStruct = StructsManag.getHeightToWidthRatio(st.calcDimsStruct, st.onScrollData.dataToScrollDims)
        else
            target_ref = i - 5
            if target_ref > 1 && stateInstances[target_ref].currentDisplayedSlice <= 0
                target_ref = 1
            end
            st.calcDimsStruct.imageTextureWidth = stateInstances[target_ref].calcDimsStruct.imageTextureWidth
            st.calcDimsStruct.imageTextureHeight = stateInstances[target_ref].calcDimsStruct.imageTextureHeight
            st.calcDimsStruct.heightToWithRatio = stateInstances[target_ref].calcDimsStruct.heightToWithRatio
        end
    end
    
    if mode == "Pure PET (Current TP)"
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        if load_data
            entry = MakieEventHandlers.get_or_load_tp_data(tp_index)
            if entry !== nothing
                for i in 6:9
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry, i; tp_override=tp_index)
                end
            end
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
        
        # Force PET blend to 100% for these panels
        for i in 6:9
            for tex in stateInstances[i].mainForDisplayObjects.listOfTextSpecifications
                if tex.isNuclearMask && !tex.isMainImage
                    tex.maskContribution = 1.0f0
                end
            end
        end
        ReactToScroll._pet_blend_ref_w2[] = 1.0f0
    elseif mode == "Next TP (Quad View)"
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        if load_data
            tp_indices = sort(collect(keys(MakieEventHandlers.tp_labels)))
            next_tp = tp_index
            if !isempty(tp_indices)
                cur_pos = findfirst(==(tp_index), tp_indices)
                cur_pos = cur_pos === nothing ? 1 : cur_pos
                next_pos = mod1(cur_pos + 1, length(tp_indices))
                next_tp = tp_indices[next_pos]
            end
            entry_next = MakieEventHandlers.get_or_load_tp_data(next_tp)
            if entry_next !== nothing
                for i in 6:9
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry_next, i; tp_override=next_tp)
                end
            end
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
    elseif mode == "Left CT, Right PET" || mode == "Left CT, Right PET (Current TP)"
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = MultiImage
        end
        if load_data
            entry = MakieEventHandlers.get_or_load_tp_data(tp_index)
            if entry !== nothing
                MakieEventHandlers._load_tp_from_entry!(stateInstances, entry, 6; tp_override=tp_index) # CT/PET (Panel 1)
                MakieEventHandlers._load_tp_from_entry!(stateInstances, entry, 7; tp_override=tp_index) # PET only (Panel 2)
            end
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :LeftHalf)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :RightHalf)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :Hidden)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :Hidden)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
    elseif mode == "Compare Curr/Next TP"
        MakieEventHandlers.compare_mode[] = true
        # Reset M2 MRI multimodal mode — Compare replaces M2 panel data
        MakieEventHandlers.mri_compare_mode[] = false
        # M2 window shows a QUAD VIEW of the next (compare) TP
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        right_tp = MakieEventHandlers.compare_right_tp[]
        if right_tp < 0
            tp_indices = sort(collect(keys(MakieEventHandlers.tp_labels)))
            if !isempty(tp_indices)
                cur_pos = findfirst(==(tp_index), tp_indices)
                cur_pos = cur_pos === nothing ? 1 : cur_pos
                next_pos = mod1(cur_pos + 1, length(tp_indices))
                right_tp = tp_indices[next_pos]
                MakieEventHandlers.compare_right_tp[] = right_tp
            end
        end
        if load_data
            entry_right = MakieEventHandlers.get_or_load_tp_data(right_tp)
            if entry_right !== nothing
                for i in 6:9
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry_right, i; tp_override=right_tp)
                end
            end
        end
        # Quad layout: 4 panels for compare TP
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)

        right_mod = uppercase(get(MakieEventHandlers.tp_modalities, right_tp, "PET"))
        is_right_mri = right_mod in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
        if is_right_mri
            for i in 6:9
                for tex in stateInstances[i].mainForDisplayObjects.listOfTextSpecifications
                    if tex.name == "CT"
                        tex.isVisible = true
                    elseif tex.isNuclearMask && !tex.isMainImage
                        tex.maskContribution = 0.0f0
                        if i == 7
                            tex.isVisible = false
                        end
                    end
                end
            end
        else
            # Set default CT+PET blend for panels 6,8,9 and pure PET for panel 7 (TopRight)
            default_blend = 0.5f0
            for i in [6, 8, 9]
                for tex in stateInstances[i].mainForDisplayObjects.listOfTextSpecifications
                    if tex.isNuclearMask && !tex.isMainImage
                        tex.isVisible = true
                        tex.maskContribution = default_blend
                    end
                end
            end
            for tex in stateInstances[7].mainForDisplayObjects.listOfTextSpecifications
                if tex.isNuclearMask && !tex.isMainImage
                    tex.isVisible = true
                    tex.maskContribution = 1.0f0
                end
            end
            ReactToScroll._pet_blend_ref_w2[] = default_blend
        end
    elseif mode == "Flicker"
        # Reset M2 MRI multimodal mode — Flicker replaces M2 panel data
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        if load_data
            MakieEventHandlers.reactToToggleFlicker(MakieEvents.ToggleFlickerEvent(), stateInstances)
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
        
    elseif mode == "Overlay"
        # Reset M2 MRI multimodal mode — Overlay mode replaces M2 panel data
        # with CT+PET overlay, which conflicts with MRI quad data/permutations
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        if load_data
            right_tp = MakieEventHandlers.compare_right_tp[]
            if right_tp < 0
                tp_indices = sort(collect(keys(MakieEventHandlers.tp_labels)))
                if !isempty(tp_indices)
                    cur_pos = findfirst(==(tp_index), tp_indices)
                    cur_pos = cur_pos === nothing ? 1 : cur_pos
                    next_pos = mod1(cur_pos + 1, length(tp_indices))
                    right_tp = tp_indices[next_pos]
                    MakieEventHandlers.compare_right_tp[] = right_tp
                end
            end
            
            entry_curr = MakieEventHandlers.get_or_load_tp_data(tp_index)
            if entry_curr !== nothing
                for i in 6:9
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry_curr, i; tp_override=tp_index)
                end
            end
            
            entry_right = MakieEventHandlers.get_or_load_tp_data(right_tp)
            if entry_right !== nothing
                for i in 6:9
                    for dat in stateInstances[i].onScrollData.dataToScroll
                        if dat.name == "PET"
                            panel_idx_mapped = i > 5 ? i - 5 : i
                            if panel_idx_mapped == 3
                                dat.dat = PermutedDimsArray(entry_right.pet, (2,3,1))
                            elseif panel_idx_mapped == 4
                                dat.dat = PermutedDimsArray(entry_right.pet, (1,3,2))
                            elseif panel_idx_mapped == 2
                                dat.dat = PermutedDimsArray(entry_right.pet, (2,1,3))
                            else 
                                dat.dat = entry_right.pet
                            end
                        end
                    end
                end
            end
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
        
        default_blend = 0.5f0
        for i in [6, 8, 9]
            for tex in stateInstances[i].mainForDisplayObjects.listOfTextSpecifications
                if tex.isNuclearMask && !tex.isMainImage
                    tex.maskContribution = default_blend
                end
            end
        end
        for tex in stateInstances[7].mainForDisplayObjects.listOfTextSpecifications
            if tex.isNuclearMask && !tex.isMainImage
                tex.maskContribution = 1.0f0
            end
        end
        ReactToScroll._pet_blend_ref_w2[] = default_blend
    elseif mode == "MRI Comparison"
        MakieEventHandlers.mri_compare_mode[] = true
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        orig_ref_sl_m2 = stateInstances[1].currentDisplayedSlice
        if load_data
            mri_tps = MakieEventHandlers.get_mri_comparison_tps(tp_index)
            empty!(MakieEventHandlers.mri_compare_tps)
            append!(MakieEventHandlers.mri_compare_tps, mri_tps)
            plane_dim = MakieEventHandlers.mri_compare_plane[] > 0 ? MakieEventHandlers.mri_compare_plane[] : 3
            for slot_idx in 1:min(4, length(mri_tps))
                p_idx = slot_idx + 5
                tp_p = mri_tps[slot_idx]
                entry_mri = MakieEventHandlers.get_or_load_tp_data(tp_p)
                if entry_mri !== nothing
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry_mri, p_idx; force_unpermuted=true, tp_override=tp_p)
                end
            end

            base_vox_sz = stateInstances[6].onScrollData.dataToScrollDims.voxelSize
            for slot_idx in 1:4
                p = slot_idx + 5
                vol_sz = size(stateInstances[p].onScrollData.dataToScroll[1].dat)
                new_scroll_dims = DataToScrollDims(imageSize=vol_sz, voxelSize=base_vox_sz, dimensionToScroll=plane_dim)
                stateInstances[p].onScrollData.dataToScrollDims = new_scroll_dims
                stateInstances[p].onScrollData.dimensionToScroll = plane_dim
                stateInstances[p].onScrollData.slicesNumber = Int32(vol_sz[plane_dim])
                stateInstances[p].calcDimsStruct = StructsManag.getHeightToWidthRatio(stateInstances[p].calcDimsStruct, new_scroll_dims)
                stateInstances[p].displayMode = QuadImage

                for ts in stateInstances[p].mainForDisplayObjects.listOfTextSpecifications
                    if ts.name == "CT"
                        ts.isVisible = true
                        ts.maskContribution = 0.0f0
                    elseif ts.name == "PET" || ts.name == "SPECT"
                        ts.isVisible = (slot_idx != 2)
                        ts.maskContribution = 0.0f0
                    elseif ts.name == "Mask"
                        ts.isVisible = MakieEventHandlers._lesion_active[]
                    elseif ts.name == "Anatomy"
                        ts.isVisible = MakieEventHandlers._anatomy_active[]
                    end
                end
            end

            MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
            MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
            MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
            MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
            MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)

            for slot_idx in 1:min(4, length(mri_tps))
                p_idx = slot_idx + 5
                tp_panel = mri_tps[slot_idx]
                pmod = uppercase(get(MakieEventHandlers.tp_modalities, tp_panel, ""))
                win = if pmod in ("T2", "MRI", "MR")
                    get(MakieEventHandlers.current_windowing, "T2", Float32[0.0, 1000.0])
                elseif pmod == "ADC"
                    get(MakieEventHandlers.current_windowing, "ADC", Float32[0.0, 2200.0])
                elseif pmod == "DWI"
                    get(MakieEventHandlers.current_windowing, "DWI", Float32[0.0, 600.0])
                elseif pmod == "T1"
                    get(MakieEventHandlers.current_windowing, "T1", Float32[0.0, 700.0])
                elseif pmod in ("DCE", "DYNAMIC")
                    get(MakieEventHandlers.current_windowing, "DCE", Float32[0.0, 500.0])
                else
                    Float32[0.0, 1000.0]
                end
                for tex in stateInstances[p_idx].mainForDisplayObjects.listOfTextSpecifications
                    if tex.name == "CT" || tex.isMainImage
                        tex.minAndMaxValue = Float32.([win[1], win[2]])
                    end
                end
                if stateInstances[p_idx].mainForDisplayObjects.vulkanPipelineState !== nothing
                    stateInstances[p_idx].mainForDisplayObjects.vulkanPipelineState.ubo_dirty = true
                end
            end

            cur_lid = (MakieEventHandlers.current_active_lesion_id[] > 0) ? MakieEventHandlers.current_active_lesion_id[] : round(Int, stateInstances[6].valueForMasToSet.value)
            mri_vol = stateInstances[6].onScrollData.dataToScroll[1].dat
            mri_tp1 = !isempty(mri_tps) ? mri_tps[1] : tp_index
            ref_sl = MakieEventHandlers._find_valid_mri_slice(mri_vol, plane_dim, orig_ref_sl_m2, mri_tp1, cur_lid)
            for slot_idx in 1:4
                p = slot_idx + 5
                max_sl = max(1, Int(stateInstances[p].onScrollData.slicesNumber))
                stateInstances[p].currentDisplayedSlice = clamp(ref_sl, 1, max_sl)
                stateInstances[p].calcDimsStruct.zoom = stateInstances[1].calcDimsStruct.zoom
                stateInstances[p].calcDimsStruct.panX = stateInstances[1].calcDimsStruct.panX
                stateInstances[p].calcDimsStruct.panY = stateInstances[1].calcDimsStruct.panY
                stateInstances[p].isSliceChanged = true
                if stateInstances[p].calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, stateInstances[p].calcDimsStruct.mainImageQuadVert)
                    MakieEventHandlers._force_texture_upload!(stateInstances, p)
                end
            end
        else
            MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
            MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
            MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
            MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
            MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
        end
    else # "Quad View" or "Current TP (Quad View)"
        MakieEventHandlers.mri_compare_mode[] = false
        for i in 6:10
            stateInstances[i].displayMode = QuadImage
        end
        if load_data
            entry = MakieEventHandlers.get_or_load_tp_data(tp_index)
            if entry !== nothing
                for i in 6:9
                    MakieEventHandlers._load_tp_from_entry!(stateInstances, entry, i; tp_override=tp_index)
                end
            end
        end
        MakieEventHandlers.updateQuadVertices!(stateInstances[6], :TopLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[7], :TopRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[8], :BottomLeft)
        MakieEventHandlers.updateQuadVertices!(stateInstances[9], :BottomRight)
        MakieEventHandlers.updateQuadVertices!(stateInstances[10], :Hidden)
    end
    
    # Sync base coordinates with main window and upload textures
    if load_data
        if mode != "MRI Comparison"
            orig_sl_1 = stateInstances[1].currentDisplayedSlice
            cur_lid_sync = MakieEventHandlers.current_active_lesion_id[]
            for i in 6:10
                target_ref = i - 5
                if target_ref > 1 && stateInstances[target_ref].currentDisplayedSlice <= 0
                    target_ref = 1
                end
                stateInstances[i].onScrollData.dimensionToScroll = stateInstances[target_ref].onScrollData.dimensionToScroll
                panel_tp_i = stateInstances[i].onScrollData.currentTpIndex
                panel_mod_i = uppercase(get(MakieEventHandlers.tp_modalities, panel_tp_i, "PET"))
                is_mri_i = panel_mod_i in ("T2", "MRI", "MR", "T1", "ADC", "DWI", "DCE", "DYNAMIC", "PROSTATE")
                if i in (6, 7) && is_mri_i && !isempty(stateInstances[i].onScrollData.dataToScroll)
                    mri_vol_i = stateInstances[i].onScrollData.dataToScroll[1].dat
                    dim_i = Int(stateInstances[i].onScrollData.dimensionToScroll)
                    valid_sl = MakieEventHandlers._find_valid_mri_slice(mri_vol_i, dim_i, Int(orig_sl_1), panel_tp_i, cur_lid_sync)
                    stateInstances[i].onScrollData.slicesNumber = Int32(size(mri_vol_i, dim_i))
                    stateInstances[i].currentDisplayedSlice = clamp(valid_sl, 1, Int(stateInstances[i].onScrollData.slicesNumber))
                else
                    stateInstances[i].currentDisplayedSlice = stateInstances[target_ref].currentDisplayedSlice
                    stateInstances[i].onScrollData.slicesNumber = stateInstances[target_ref].onScrollData.slicesNumber
                end
                stateInstances[i].calcDimsStruct.zoom = stateInstances[target_ref].calcDimsStruct.zoom
                stateInstances[i].calcDimsStruct.panX = stateInstances[target_ref].calcDimsStruct.panX
                stateInstances[i].calcDimsStruct.panY = stateInstances[target_ref].calcDimsStruct.panY

                if stateInstances[i].calcDimsStruct.mainQuadVertSize > 0 && !all(iszero, stateInstances[i].calcDimsStruct.mainImageQuadVert)
                    MakieEventHandlers._force_texture_upload!(stateInstances, i)
                end
            end
        end
        
        # Re-apply differential opacity for M2 compare panels.
        # _load_tp_from_entry! does NOT set mask colorMask/allowedIDs/minAndMaxValue
        # for compare mode — that's done by reactToSyncLesion which must run AFTER
        # data loading so the Mask TextureSpecs get the right differential settings.
        if MakieEventHandlers.compare_mode[]
            cur_lid = MakieEventHandlers.current_active_lesion_id[] > 0 ? MakieEventHandlers.current_active_lesion_id[] : 1
            try
                MakieEventHandlers.reactToSyncLesion(
                    MakieEvents.SyncLesionEvent(cur_lid),
                    stateInstances
                )
            catch e
                @debug "[M2-LAYOUT] reactToSyncLesion after M2 load failed: $e"
            end
        end
    end
end

function reactToResizeWindow(data::ResizeWindowEvent, stateObjects::Vector{StateDataFields})
    if data.width > 0 && data.height > 0
        range_to_update = data.window_id == 2 ? (6:min(10, length(stateObjects))) : (1:min(5, length(stateObjects)))
        for idx in range_to_update
            state = stateObjects[idx]
            state.calcDimsStruct.windowWidth = Int64(data.width)
            state.calcDimsStruct.windowHeight = Int64(data.height)
            frac = (data.window_id == 2) ? 1.0f0 : state.calcDimsStruct.fractionOfMainIm
            state.calcDimsStruct.fractionOfMainIm = frac
            state.calcDimsStruct.avWindWidtForMain = Int32(round(data.width * frac))
            state.calcDimsStruct.avWindHeightForMain = Int32(data.height)
            state.calcDimsStruct.avMainImRatio = Float32(data.height / max(1, state.calcDimsStruct.avWindWidtForMain))
            
            pos = state.calcDimsStruct.imagePos
            if pos > 0
                try
                    state.calcDimsStruct = StructsManag.getMainVerticies(state.calcDimsStruct, state.displayMode, pos)
                catch e
                    @warn "Error updating quad vertices on window resize: $e"
                end
            end
        end
        if data.window_id == 2
            try
                cur_tp = MakieEventHandlers.current_tp_index[]
                apply_m2_layout!(stateObjects, _current_m2_mode[], cur_tp; load_data=false)
            catch e
                @warn "Error applying M2 layout on resize: $e"
            end
        end
        # Recreate Vulkan swapchain for Main Window ONLY
        # (M2 Window swapchain is recreated dynamically in the render loop if out of date)
        if data.window_id == 1
            try
                obj = stateObjects[1].mainForDisplayObjects
                if obj.vulkanCtx !== nothing
                    VulkanContext.recreate_swapchain!(obj.vulkanCtx, data.fb_width, data.fb_height)
                end
            catch e
                @warn "Error recreating Vulkan swapchain: $e"
            end
        elseif data.window_id == 2
            try
                if _m2_vk_ref[] !== nothing && data.fb_width > 0 && data.fb_height > 0
                    sec = _m2_vk_ref[]
                    if sec.swapchain_extent.width != UInt32(data.fb_width) || sec.swapchain_extent.height != UInt32(data.fb_height)
                        vk_ctx = stateObjects[1].mainForDisplayObjects.vulkanCtx
                        if vk_ctx !== nothing
                            VulkanContext.recreate_secondary_swapchain!(vk_ctx, sec, Int(data.fb_width), Int(data.fb_height))
                        end
                    end
                end
            catch e
                @warn "Error recreating secondary Vulkan swapchain: $e"
            end
        end
    end
end

function reactToSetWindowTitle(data::SetWindowTitleEvent, stateObjects::Vector{StateDataFields})
    if !isempty(stateObjects) && stateObjects[1].mainForDisplayObjects.window.handle != C_NULL
        win = stateObjects[1].mainForDisplayObjects.window
        put!(glfw_call_queue, () -> GLFW.SetWindowTitle(win, data.title))
    end
end

#  do not copy it into the consumer function
"""
configuring consumer function on_next! function using multiple dispatch mechanism in order to connect input to proper functions
"""
on_next!(stateObjects::Vector{StateDataFields}, data::ScrollEvent) = ReactToScroll.reactToScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ScrollZoomEvent) = ReactToScroll.reactToScrollZoom(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::BrushOrSphereScrollEvent) = ReactToScroll.reactToBrushOrSphereScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::LabelOpacityScrollEvent) = ReactToScroll.reactToLabelOpacityScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::PetWindowMaxScrollEvent) = ReactToScroll.reactToPetWindowMaxScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::forDisplayObjects) = setUpMainDisplay(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ForWordsDispStruct) = setUpWordsDisplay(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::CalcDimsStruct) = setUpCalcDimsStruct(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::valueForMasToSetStruct) = setUpvalueForMasToSet(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::FullScrollableDat) = setUpForScrollData(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SingleSliceDat) = updateSingleImagesDisplayedSetUp(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::Vector{MouseStruct}) = begin
    # println(">> [DEBUG] on_next! received Vector{MouseStruct}"); flush(stdout)
    react_to_draw(data, stateObjects)
end
on_next!(stateObjects::Vector{StateDataFields}, data::MouseStruct) = begin
    # println(">> [DEBUG] on_next! received MouseStruct"); flush(stdout)
    reactToMouseDrag(data, stateObjects)
end
on_next!(stateObjects::Vector{StateDataFields}, data::DoubleClickEvent) = reactToDoubleClick(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.RightCtrlSelectLesionEvent) = reactToRightCtrlSelectLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::KeyInputFields) = reactToKeyInput(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::DisplayedVoxels) = retrieveVoxelArray(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::CustomDisplayedVoxels) = depositVoxelArray(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ChangePlaneEvent) = reactToChangePlane(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::NextPhaseEvent) = reactToNextPhase(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::PrevPhaseEvent) = reactToPrevPhase(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SetPhaseEvent) = reactToSetPhase(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::CompareTimePointsEvent) = reactToCompareTimePoints(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ShowSingleLesionEvent) = reactToShowSingleLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleSingleMultiLesionEvent) = MakieEventHandlers.reactToToggleSingleMultiLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleSemanticFilterEvent) = MakieEventHandlers.reactToToggleSemanticFilter(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleMapModeEvent) = MakieEventHandlers.reactToToggleMapMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::WindowingEvent) = reactToWindowing(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::PaintValEvent) = reactToPaintVal(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ChangeBrushSizeEvent) = reactToChangeBrushSize(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SyncLesionEvent) = reactToSyncLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleFlickerEvent) = apply_m2_layout!(stateObjects, "Flicker", -1; load_data=true)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleOverlayEvent) = apply_m2_layout!(stateObjects, "Overlay", -1; load_data=true)
on_next!(stateObjects::Vector{StateDataFields}, data::ChangeTimePointEvent) = reactToChangeTimePoint(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SetTimePointEvent) = reactToSetTimePoint(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ToggleLesionEvent) = reactToToggleLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::PetBlendEvent) = reactToPetBlend(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::LabelOpacityEvent) = reactToLabelOpacity(data, stateObjects)

on_next!(stateObjects::Vector{StateDataFields}, data::RefreshListEvent) = reactToRefreshList(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::AddAutoPetEvent) = reactToAddAutoPet(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::HeatGDTHoldEvent) = reactToHeatGDTHold(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ToggleHeatGDTModeEvent) = reactToToggleHeatGDTMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::OneShotHeatGDTEvent) = reactToOneShotHeatGDT(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.SwitchHeatGDTEdgeModeEvent) = reactToSwitchHeatGDTEdgeMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.CycleHeatGDTEdgeModeEvent) = reactToCycleHeatGDTEdgeMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTStartEvent) = reactToHeatGDTStart(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTTickEvent) = reactToHeatGDTTick(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTStopEvent) = reactToHeatGDTStop(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTPosthocSizeEvent) = reactToHeatGDTPosthocSize(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTDilationChangeEvent) = reactToHeatGDTDilationChange(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTSliderScrollEvent) = MakieEventHandlers.reactToHeatGDTSliderScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.HeatGDTSmoothingChangeEvent) = reactToHeatGDTSmoothingChange(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::AIInferenceResultEvent) = reactToAIInferenceResult(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SyncMissingEvent) = reactToSyncMissing(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::GenManualEvent) = reactToGenManual(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MapLinkEvent) = reactToMapLink(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::AutoRunPreprocessEvent) = reactToAutoRunPreprocess(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::RunPreprocessEvent) = reactToRunPreprocess(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ShowBoneMaskEvent) = reactToShowBoneMask(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ShowMaskLayerEvent) = reactToShowMaskLayer(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::KeyboardToggleLayerEvent) = begin
    LMW = parentmodule(@__MODULE__).LesionMetadataWindow
    if data.layer == 1
        LMW._global_toggle_lesion_cb[]()
    elseif data.layer == 2
        LMW._global_toggle_surface_cb[]()
    elseif data.layer == 3
        LMW._global_toggle_marrow_cb[]()
    end
end
on_next!(stateObjects::Vector{StateDataFields}, data::SetM2ReferenceEvent) = reactToSetM2Reference(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SaveMRBEvent) = reactToSaveMRB(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::CloseWindowEvent) = nothing
on_next!(stateObjects::Vector{StateDataFields}, data::ResizeWindowEvent) = reactToResizeWindow(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::SetWindowTitleEvent) = reactToSetWindowTitle(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ToggleMoveLesionModeEvent) = reactToToggleMoveLesionMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::AIStatusUpdateEvent) = (MakieEventHandlers.ai_status_text[] = data.text)
on_next!(stateObjects::Vector{StateDataFields}, data::BoneSubsegResultEvent) = MakieEventHandlers.reactToBoneSubsegResult(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::ScreenshotEvent) = reactToScreenshot(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::LaunchM2Event) = nothing
on_next!(stateObjects::Vector{StateDataFields}, data::CloseSecondaryWindowEvent) = begin
    if m2_vk[] !== nothing
        vk_ctx = stateObjects[1].mainForDisplayObjects.vulkanCtx
        if vk_ctx !== nothing
            try
                VulkanContext.destroy_secondary_window!(vk_ctx, m2_vk[])
            catch e
                @warn "Failed to destroy secondary window cleanly: $e"
            end
        end
        m2_vk[] = nothing
    end
    m2_glfw[] = nothing
end

on_next!(stateObjects::Vector{StateDataFields}, data::SyncViewsEvent) = nothing
# --- Handlers for keyboard shortcut events that bridge to LesionMetadataWindow ---
# These trigger the same Observables that the GUI buttons use, ensuring full sync.

function _trigger_lmw_observable(key::Symbol, val=nothing)
    try
        LMW = MakieEventHandlers._get_lmw()
        LMW === nothing && return
        obs_dict = getfield(LMW, :_lmw_observables)
        if haskey(obs_dict, key)
            obs = obs_dict[key]
            if val !== nothing
                obs[] = val
            elseif obs isa Observables.Observable{Int}
                obs[] = obs[] + 1  # trigger by incrementing
            end
        end
        # Force Makie GUI redraw
        _notify_makie_scene(obs_dict)
    catch e
        @debug "Failed to trigger LMW observable $key: $e"
    end
end

"""Notify the Makie scene so GLMakie.requires_update() returns true on the next render tick."""
function _notify_makie_scene(obs_dict::Dict{Symbol,Any})
    if haskey(obs_dict, :redraw_trigger)
        obs_dict[:redraw_trigger][] = obs_dict[:redraw_trigger][] + 1
    elseif haskey(obs_dict, :fig)
        try notify(obs_dict[:fig].scene.px_area) catch; end
    end
end

on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.SetRegistrationQCEvent) = nothing
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.FlagRegistrationEvent) = _trigger_lmw_observable(:obs_flag_reg)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ValidateReportEvent) = nothing
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.CaseQCEvent) = nothing

# Accept/Reject/Uncertain/Resolved: trigger LMW button observables for GUI state update
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.AcceptLesionEvent) = _trigger_lmw_observable(:obs_accept)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.RejectLesionEvent) = _trigger_lmw_observable(:obs_reject)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.MarkUncertainEvent) = _trigger_lmw_observable(:obs_uncertain)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.MarkResolvedEvent) = _trigger_lmw_observable(:obs_resolved)

# Center lesion: trigger center observable
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.CenterLesionEvent) = _trigger_lmw_observable(:obs_center)

# Next/Prev lesion navigation: trigger LMW observables that update dropdown + sync lesion
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.NextLesionEvent) = _trigger_lmw_observable(:obs_next_lesion)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.PrevLesionEvent) = _trigger_lmw_observable(:obs_prev_lesion)

# Mask visibility toggle (Q hold/release)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleMaskVisibilityEvent) = MakieEventHandlers.reactToToggleMaskVisibility(data, stateObjects)

on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.RevertToAIEvent) = MakieEventHandlers.reactToRevertToAI(data, stateObjects)

on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ShowOnlyPETEvent) = MakieEventHandlers.reactToShowOnlyPET(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ShowOnlyCTEvent) = MakieEventHandlers.reactToShowOnlyCT(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleSyncScrollEvent) = MakieEventHandlers.reactToToggleSyncScroll(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleAnatomyEvent) = _trigger_lmw_observable(:obs_toggle_anatomy)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleCrosshairEvent) = _trigger_lmw_observable(:obs_toggle_crosshair)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.NewLesionEvent) = _trigger_lmw_observable(:obs_new_lesion)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.EraseModeEvent) = _trigger_lmw_observable(:obs_erase_mode)

# EditMode (E key): activate paint mode — same as Paint button click
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.EditModeEvent) = MakieEventHandlers.reactToEditMode(data, stateObjects)

# ViewMode (Esc key): deactivate paint, return to view — same as View button click
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ViewModeEvent) = MakieEventHandlers.reactToViewMode(data, stateObjects)

# SetTPFirst (Home key): jump to first TP
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.SetTPFirstEvent) = MakieEventHandlers.reactToSetTPFirst(data, stateObjects)

# SetTPLast (End key): jump to last TP
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.SetTPLastEvent) = MakieEventHandlers.reactToSetTPLast(data, stateObjects)

on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.JumpToMeasurementEvent) = MakieEventHandlers.reactToJumpToMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.JumpToLineMeasurementEvent) = MakieEventHandlers.reactToJumpToLineMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.DeleteMeasurementEvent) = MakieEventHandlers.reactToDeleteMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.DeleteLineMeasurementEvent) = MakieEventHandlers.reactToDeleteLineMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleMeasurementModeEvent) = MakieEventHandlers.reactToToggleMeasurementMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.CycleMeasurementSubModeEvent) = MakieEventHandlers.reactToCycleMeasurementSubMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.EditMeasurementEvent) = MakieEventHandlers.reactToEditMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.EditLineMeasurementEvent) = MakieEventHandlers.reactToEditLineMeasurement(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.SetLNValidationModeEvent) = MakieEventHandlers.reactToSetLNValidationMode(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ToggleMRIMultimodalEvent) = MakieEventHandlers.reactToToggleMRIMultimodal(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.DeleteLesionEvent) = MakieEventHandlers.reactToDeleteLesion(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.UndoEvent) = MakieEventHandlers.reactToUndo(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::MakieEvents.ZoomToFitEvent) = MakieEventHandlers.reactToZoomToFit(data, stateObjects)
on_next!(stateObjects::Vector{StateDataFields}, data::Any) = begin
    @warn "Unhandled channel event in on_next!: $(typeof(data))"
    nothing
end

on_error!(stateObjects::Vector{StateDataFields}, err) = error(err)
on_complete!(stateObjects::Vector{StateDataFields}) = ""

"""
    reactToScreenshot(event::ScreenshotEvent, stateObjects)

Captures the current OpenGL framebuffer and saves it as a PNG file.
Must be called on the GL thread (via on_next! dispatch) after rendering.
Signals event.done_channel when complete.
"""
function reactToScreenshot(event::ScreenshotEvent, stateObjects::Vector{StateDataFields})
    try
        obj = stateObjects[1].mainForDisplayObjects
        if obj.vulkanCtx !== nothing
            img = VulkanScreenshot.capture_screenshot(obj.vulkanCtx)
            mkpath(dirname(event.path))
            FileIO.save(event.path, img)
            println("Screenshot saved: $(event.path)")
            flush(stdout)
            put!(event.done_channel, true)
        else
            @warn "Screenshot failed: no Vulkan context"
            put!(event.done_channel, false)
        end
    catch e
        @warn "Screenshot failed: $e"
        put!(event.done_channel, false)
    end
end

"""
is used to pass into the actor data that will be used for scrolling
onScrollData - struct holding between others list of tuples where first is the name of the texture that we provided and second is associated data (3 dimensional array of appropriate type)
"""
function passDataForScrolling(
    mainMedEye3dInstance::MainMedEye3d,
    onScrollData::Union{FullScrollableDat,Vector{FullScrollableDat}}
)
    # """
    # put data onto the channel, matching types with on_next.

    # put the data in the onScrollData which screen need to be
    # """

    #modify here the data for passing onto the channel
    if typeof(onScrollData) == FullScrollableDat
        put!(mainMedEye3dInstance.channel, onScrollData)
    elseif typeof(onScrollData) == Vector{FullScrollableDat}
        foreach(enumerate(onScrollData)) do (index, onScrollDataInstance)
            onScrollDataInstance.imagePos = index
            put!(mainMedEye3dInstance.channel, onScrollDataInstance)
        end
    end

    #we can put the vector of onScrollData into the channel.
end



"""
is using the actor that is instantiated in this module and connects it to GLFW context
by invoking appropriate registering functions and passing to it to the main Actor controlling input
"""
function registerInteractions(
    window::GLFW.Window,
    mainMedEye3dInstance::MainMedEye3d,
    calcDimStruct::Union{CalcDimsStruct,Vector{CalcDimsStruct}}
)
    if typeof(calcDimStruct) == CalcDimsStruct
        subscribeGLFWtoActor(window, mainMedEye3dInstance, calcDimStruct)
    elseif typeof(calcDimStruct) == Vector{CalcDimsStruct}
        foreach(calcDimStruct) do currentCalcDim
            subscribeGLFWtoActor(window, mainMedEye3dInstance, currentCalcDim)
        end
    end
    # subscribeGLFWtoActor(window, mainMedEye3dInstance, calcDimStruct)
end

"""
Preparing ForWordsDispStruct that will be needed for proper displaying of texts
    numberOfActiveTextUnits - number of textures already used - so we we will know what is still free
    fragment_shader_words - reference to fragment shader used to display text
    vbo_words - vertex buffer object used to display words
    shader_program_words - shader program associated with displaying text
    widthh, heightt - size of the texture - the bigger the higher resolution, but higher computation cost

return prepared for displayStruct
"""
function prepareForDispStruct(
    numberOfActiveTextUnits::Int,
    fragment_shader_words::UInt32,
    vbo_words::Base.RefValue{UInt32},
    shader_program_words::UInt32,
    window,
    widthh::Int32=Int32(1),
    heightt::Int32=Int32(1),
    forDispObj::forDisplayObjects=forDisplayObjects()
)::ForWordsDispStruct

    res = ForWordsDispStruct(
        fontFace=FTFont(joinpath(dirname(dirname(pathof(FreeTypeAbstraction))), "test", "hack_regular.ttf")), textureSpec=createTextureForWords(numberOfActiveTextUnits, widthh, heightt, getProperGL_TEXTURE(numberOfActiveTextUnits + 1)), fragment_shader_words=fragment_shader_words, vbo_words=vbo_words, shader_program_words=shader_program_words
    )

    return res
end#prepereForDispStruct



"""
Returns the display mode of the visualizer
"""
function getDisplayMode(listOfTextSpecs::Union{Vector{TextureSpec},Vector{Vector{TextureSpec}}}, quadView::Bool=false)::DisplayMode
    if typeof(listOfTextSpecs) == Vector{TextureSpec}
        return SingleImage
    elseif typeof(listOfTextSpecs) == Vector{Vector{TextureSpec}}
        if length(listOfTextSpecs) == 1 && !quadView
            return SingleImage
        elseif length(listOfTextSpecs) >= 4 || quadView
            return QuadImage
        else
            return MultiImage
        end
    end
end



"""
Carries out the initialization of shader and buffers for
SuperVoxels — stub, OpenGL rendering removed.
"""
function initializeSupervoxels(vertex_shader, vao, ebo, vboVector, allSupervoxels)
    return (GlShaderAndBufferFields(), GlShaderAndBufferFields())
end


"""
Carries out the initialization of shader and buffers for
crosshair — stub, OpenGL rendering removed.
"""
function createCrosshairFields(vertex_shader)
    return GlShaderAndBufferFields()
end

function initializeCrosshair(vertex_shader, vao, ebo, vboVector, fragment_shader_words, vbo_words, shader_program_words)
    crosshairs = [GlShaderAndBufferFields() for _ in 1:length(vboVector)]
    mainRects = [GlShaderAndBufferFields() for _ in 1:length(vboVector)]
    textFields = GlShaderAndBufferFields()
    return (crosshairs, mainRects, textFields)
end


"""
coordinating displaying - sets needed constants that are storeds in  forDisplayConstants; and configures interactions from GLFW events
listOfTextSpecs - holds required data needed to initialize textures
keeps also references to needed ..Uniforms etc.
windowWidth::Int,windowHeight::Int - GLFW window dimensions
fractionOfMainIm - how much of width should be taken by the main image
heightToWithRatio - needed for proper display of main texture - so it would not be stretched ...
"""
function coordinateDisplay(
    listOfTextSpecsPrim::Union{Vector{TextureSpec},Vector{Vector{TextureSpec}}},
    fractionOfMainIm::Float32,
    dataToScrollDims::Union{DataToScrollDims,Vector{DataToScrollDims}}=DataToScrollDims(),
    spacing::Union{Vector{Tuple{Float64,Float64,Float64}},Vector{Vector{Tuple{Float64,Float64,Float64}}}}=Vector{Tuple{Float64,Float64,Float64}}(),
    origin::Union{Vector{Tuple{Float64,Float64,Float64}},Vector{Vector{Tuple{Float64,Float64,Float64}}}}=Vector{Tuple{Float64,Float64,Float64}}(),
    svVertAndInd::Dict{String,Vector}=Dict{String,Vector}("supervoxel_vertices" => [], "supervoxel_indices" => []),
    allSupervoxels::Dict{Int,Dict{Int, Dict{String, Any}}} = Dict{Int, Dict{Int, Dict{String, Any}}}(),
    windowWidth::Int=1200,
    windowHeight::Int=Int(round(windowWidth * fractionOfMainIm)),
    textTexturewidthh::Int32=Int32(2000),
    textTextureheightt::Int32= fractionOfMainIm >= 1.0 ? Int32(1) : Int32(round((windowHeight / (windowWidth * (1 - fractionOfMainIm)))) * textTexturewidthh),
    windowControlStruct::WindowControlStruct=WindowControlStruct();
    quadView::Bool=false
)


    displayMode = getDisplayMode(listOfTextSpecsPrim, quadView)
    #setting number to texture that will be needed in shader configuration
    #enumerate function returns index,value pair of each item in an array, here for the TextureSpecStruct, setting the whichCreated field to the current index
    listOfTextSpecs = begin
        if typeof(listOfTextSpecsPrim) == Vector{TextureSpec}
            # For single image mode with potential overlaid images
            counter = 1
            map(textSpec -> begin
                result = setproperties(textSpec, (whichCreated = counter))
                counter += 1
                result
            end, listOfTextSpecsPrim)
        else
            # For multi-image mode
            map(innerVector -> begin
                counter = 1
                map(textSpec -> begin
                    result = setproperties(textSpec, (whichCreated = counter))
                    counter += 1
                    result
                end, innerVector)
            end, listOfTextSpecsPrim)
        end
    end

    #calculations of necessary constants needed to calculate window size , mouse position ...

    #we need multiple calcDims if the current display mode is multi Image display, evident from the inner vectors
    calcDimStructs::Vector{CalcDimsStruct} = Vector{CalcDimsStruct}()


    if typeof(dataToScrollDims) == DataToScrollDims
        push!(calcDimStructs, CalcDimsStruct(
            windowWidth=windowWidth,
            windowHeight=windowHeight,
            fractionOfMainIm=fractionOfMainIm,
            wordsImageQuadVert=Float32[0,0,0,0,0,0,0,0],
            wordsQuadVertSize=0,
            textTexturewidthh=textTexturewidthh,
            textTextureheightt=textTextureheightt) |>
                              (calcDim) -> getHeightToWidthRatio(calcDim, dataToScrollDims) |>
                                           (calcDim) -> getMainVerticies(calcDim, displayMode, 1)) #passing Image index as 1 for Single Image display mode
    elseif typeof(dataToScrollDims) == Vector{DataToScrollDims}
        foreach(enumerate(dataToScrollDims)) do (imageIndex, scrollDims)
            push!(calcDimStructs, CalcDimsStruct(
                windowWidth=windowWidth,
                windowHeight=windowHeight,
                fractionOfMainIm=fractionOfMainIm,
                wordsImageQuadVert=Float32[0,0,0,0,0,0,0,0],
                wordsQuadVertSize=0,
                textTexturewidthh=textTexturewidthh,
                textTextureheightt=textTextureheightt,
                imagePos=imageIndex) |>
                                  (calcDim) -> getHeightToWidthRatio(calcDim, scrollDims) |>
                                               (calcDim) -> getMainVerticies(calcDim, displayMode, imageIndex))
        end
    end

    #    put!(mainMedEye3dInstance.channel, calcDimStruct)


    #creating window and event listening loop

    #we can pass the first calcDimStruct here, since we need to get the window height and width which is same across all the calcDims
    window, vertex_shader, vao, ebo, fragment_shader_words, vbo_words, shader_program_words, gslsStr, stopChannel = PrepareWindow.displayAll(calcDimStructs[1])

    # ═══ Vulkan Initialization ═══
    # Use FRAMEBUFFER size for Vulkan (actual GPU pixel dimensions).
    # Use WINDOW size for CalcDimsStruct (GLFW cursor coords are in window space).
    fb_w, fb_h = GLFW.GetFramebufferSize(window)
    win_w, win_h = GLFW.GetWindowSize(window)
    vk_ctx = VulkanContext.init_vulkan_context(window, Int(fb_w), Int(fb_h))
    vk_ctx.staging_pool = VulkanStaging.create_staging_pool(vk_ctx, 64)
    MakieEventHandlers._vk_heat_ctx[] = vk_ctx
    ensure_heatgdt_gpu!(vk_ctx)
    
    # Update CalcDimsStruct to use actual WINDOW size (may differ from requested due to WM/DPI)
    if Int(win_w) != calcDimStructs[1].windowWidth || Int(win_h) != calcDimStructs[1].windowHeight
        @info "Window size adjusted by WM/DPI: requested=$(calcDimStructs[1].windowWidth)x$(calcDimStructs[1].windowHeight) → window=$(win_w)x$(win_h), framebuffer=$(fb_w)x$(fb_h)"
        for (idx, cd) in enumerate(calcDimStructs)
            cd.windowWidth = Int64(win_w)
            cd.windowHeight = Int64(win_h)
            cd.avWindWidtForMain = Int32(round(Int(win_w) * cd.fractionOfMainIm))
            cd.avWindHeightForMain = Int32(win_h)
            cd.avMainImRatio = Float32(Int(win_h) / max(1, cd.avWindWidtForMain))
            try
                calcDimStructs[idx] = StructsManag.getMainVerticies(cd, displayMode, cd.imagePos)
            catch e
                @warn "Error updating quad vertices for panel $idx: $e"
            end
        end
    end

    # Determine texture list per panel
    listOfTextSpecsMapped::Vector{Vector{TextureSpec}} = if isa(listOfTextSpecs, Vector) && !isempty(listOfTextSpecs) && isa(listOfTextSpecs[1], TextureSpec)
        [listOfTextSpecs for _ in 1:length(calcDimStructs)]
    else
        listOfTextSpecs
    end

    # Build Vulkan pipeline and textures per panel
    initializedTextures::Vector{Vector{TextureSpec}} = []
    forDispObjs::Vector{forDisplayObjects} = Vector{forDisplayObjects}()

    # Find the maximum spatial dimension across all volumes so Vulkan textures
    # can accommodate any plane orientation (Axial 512x512, Coronal/Sagittal 512x284)
    # without dropping upper slice rows or vertically stretching lower-row panels in Quad MRI mode.
    max_tex_dim = 512
    if dataToScrollDims isa Vector{DataToScrollDims}
        for sd in dataToScrollDims
            max_tex_dim = max(max_tex_dim, maximum(sd.imageSize))
        end
    elseif dataToScrollDims isa DataToScrollDims
        max_tex_dim = max(max_tex_dim, maximum(dataToScrollDims.imageSize))
    end

    foreach(enumerate(calcDimStructs)) do (index, calcDimStruct)
        textSpecVec = listOfTextSpecsMapped[index]
        w = max(calcDimStruct.imageTextureWidth, Int32(max_tex_dim))
        h = max(calcDimStruct.imageTextureHeight, Int32(max_tex_dim))
        calcDimStruct.gpuTextureWidth = w
        calcDimStruct.gpuTextureHeight = h

        # Create Vulkan textures for this panel
        vk_textures = Any[]
        panel_text_specs = TextureSpec[]

        for (tex_idx, spec) in enumerate(textSpecVec)
            T = parameter_type(spec)
            
            filter_mode = (spec.isMultiDiscreteMask || spec.isEditable || spec.isIntegerTexture) ? :nearest : :linear
            
            # Determine Vulkan format from TextureSpec parameter type T
            # This is fully configurable — any modality (CT, PET, SPECT, MRI, dosemaps)
            # just needs the right T in TextureSpec{T} to get the optimal GPU format.
            local vk_format, initial_data
            if T == Int8
                vk_format = Vulkan.FORMAT_R8_SINT
                initial_data = zeros(Int8, Int(w), Int(h))
            elseif T == Int16
                vk_format = Vulkan.FORMAT_R16_SINT
                initial_data = zeros(Int16, Int(w), Int(h))
            elseif T == UInt8
                vk_format = Vulkan.FORMAT_R8_UINT
                initial_data = zeros(UInt8, Int(w), Int(h))
            elseif T == UInt16
                vk_format = Vulkan.FORMAT_R16_UINT
                initial_data = zeros(UInt16, Int(w), Int(h))
            else
                # Default: Float32 for continuous data (CT, PET, SPECT, dosemaps, etc.)
                vk_format = Vulkan.FORMAT_R32_SFLOAT
                initial_data = zeros(Float32, Int(w), Int(h))
            end

            vk_tex = VulkanTextures.create_vulkan_texture(
                vk_ctx, Int(w), Int(h),
                vk_format,
                initial_data;
                filter_mode=filter_mode,
                name=spec.name
            )
            push!(vk_textures, vk_tex)

            updated_spec = setproperties(spec, (
                associatedActiveNumer = tex_idx - 1,
                actTextrureNumb = UInt32(tex_idx - 1),
                ID = Ref(UInt32(tex_idx)),
                colorMask = RGBA(spec.color.r, spec.color.g, spec.color.b, 1.0)
            ))
            push!(panel_text_specs, updated_spec)
        end
        push!(initializedTextures, panel_text_specs)

        # Generate Vulkan shaders
        color = index == 1 ? "green" : "red"
        frag_src = VulkanShaders.generate_vulkan_fragment_shader(textSpecVec, color)
        vert_src = VulkanShaders.generate_vulkan_zerovbo_vertex_shader()

        # Create pipeline state
                vk_pipeline = VulkanPipeline.create_pipeline_state(

            vk_ctx, vert_src, frag_src, length(textSpecVec)
        )

        # Bind textures to descriptor set
        VulkanPipeline.update_descriptor_textures!(vk_ctx, vk_pipeline, VulkanTextures.VkTexture[vk_textures...])

        # Vector Pipeline
        vector_vert_src = VulkanShaders.generate_vulkan_vector_vertex_shader()
        vector_frag_src = VulkanShaders.generate_vulkan_vector_fragment_shader()
        vector_vert_spv = VulkanShaders.compile_glsl_to_spirv(:vert, vector_vert_src)
        vector_frag_spv = VulkanShaders.compile_glsl_to_spirv(:frag, vector_frag_src)
        vector_vert_mod = VulkanShaders.create_shader_module(vk_ctx.device, vector_vert_spv)
        vector_frag_mod = VulkanShaders.create_shader_module(vk_ctx.device, vector_frag_spv)
        vk_vector_pipeline = VulkanPipeline.create_vector_pipeline_state(vk_ctx, length(textSpecVec), vector_vert_mod, vector_frag_mod)
        # Pre-allocate vector VBO (64KB initial — grows as needed in render loop)
        vk_vector_vbo = VulkanRender.ensure_vector_vbo!(vk_ctx, nothing, 65536)


        # Initial UBO update
        VulkanPipeline.update_ubo!(vk_ctx, vk_pipeline, panel_text_specs)

        # Build numbDicts
        filteredTextures = filter(x -> x.numb >= 0, panel_text_specs)
        usedNumbers = Set{Int32}()
        fixedTextures = map(tex -> begin
            if tex.numb in usedNumbers
                newNumb = tex.numb
                while newNumb in usedNumbers
                    newNumb += 1
                end
                push!(usedNumbers, newNumb)
                setproperties(tex, (numb = newNumb))
            else
                push!(usedNumbers, tex.numb)
                tex
            end
        end, filteredTextures)
        numbDict = Dictionary(map(it -> it.numb, fixedTextures), collect(eachindex(fixedTextures)))

        push!(forDispObjs, forDisplayObjects(
            listOfTextSpecifications=panel_text_specs,
            window=window,
            TextureIndexes=Dictionary(map(it -> it.name, panel_text_specs), collect(eachindex(panel_text_specs))),
            numIndexes=numbDict,
            windowControlStruct=windowControlStruct,
            imagePos=index,
            renderBackend=VulkanBackend,
            vulkanCtx=vk_ctx,
            vulkanPipelineState=vk_pipeline,
            vulkanVectorPipelineState=vk_vector_pipeline,
            vulkanTextures=vk_textures,
            vulkanVectorVBO=vk_vector_vbo
        ))
    end

    #finding some texture that can be modifid and set as one active for modifications
    # put!(mainMedEye3dInstance.channel, forDispObj)
    #in order to clean up all resources while closing



    # Create minimal text display structs (text rendering removed for Vulkan)
    forTextDispStructs::Vector{ForWordsDispStruct} = [ForWordsDispStruct() for _ in 1:length(initializedTextures)]

    states = map(x -> StateDataFields(
            textDispObj=forTextDispStructs[x],
            mainForDisplayObjects=forDispObjs[typeof(dataToScrollDims) == Vector{DataToScrollDims} ? x : 1],
            calcDimsStruct=calcDimStructs[x],
            displayMode=displayMode,
            imagePosition=x,
            switchIndex=x,
            mainRectFields=GlShaderAndBufferFields(),
            crosshairFields=GlShaderAndBufferFields(),
            textFields=GlShaderAndBufferFields(),
            spacingsValue=spacing[x],
            originValue=origin[x],
            supervoxelFields=GlShaderAndBufferFields(),
            allSupervoxels=allSupervoxels
        ), 1:length(forDispObjs))

    stateInstances::Vector{StateDataFields} = states

    if (length(stateInstances) > 1)
        #we need to mark the crosshair for the first state as invisible
        # stateInstances[1].mainRectFields.isVisible = false
        for i in 2:length(stateInstances)
            stateInstances[i].switchIndex = 0
        end
    end

    #Setting second state information to be 0, because we need to access information from the first state only
    if length(stateInstances) > 1 && displayMode == MultiImage
        stateInstances[2].switchIndex = 0
    end
    if length(stateInstances) > 1 && displayMode == QuadImage
        for i in 2:length(stateInstances)
            stateInstances[i].switchIndex = 0
        end
    end

    foreach(enumerate(stateInstances)) do (index, stateInstance)
        stateInstance.textureToModifyVec = filter(it -> it.isEditable, initializedTextures[index])
    end

    # Start the single persistent inference worker thread
    MakieEventHandlers.start_inference_worker()

    # Hide Panel 2 (PET-only) for MRI modalities at startup
    if length(stateInstances) >= 2
        MakieEventHandlers._update_quad_layout_for_modality!(stateInstances, 0)
    end

    # Preload initial CT into Docker nnInteractive GPU (fire-and-forget)
    try
        if InferenceClient.is_ai_enabled() && !isempty(stateInstances) && !isempty(stateInstances[1].onScrollData.dataToScroll)
            for dat in stateInstances[1].onScrollData.dataToScroll
                if dat.name == "CT"
                    InferenceClient.preload_ct_for_nninteractive(Array{Float32,3}(dat.dat))
                    println("[Display] Initial CT preload into nnInteractive GPU initiated"); flush(stdout)
                    break
                end
            end
        end
    catch e
        println("[Display] Initial CT preload skipped: $e"); flush(stdout)
    end

    shouldStop = [false]
    
    #    in case we are recreating all we need to destroy old textures ... generally simplest is destroy window


    function cleanUp()
        # Post CloseWindowEvent to serialize all OpenGL teardown and window destruction on the consumer task
        try
            shouldStop[1] = true
            put!(stopChannel, true)
        catch
        end
    end

    # Set callback to trigger channel shutdown
    GLFW.SetWindowCloseCallback(window, (_) -> begin
        # Reset GLFW's internal shouldClose flag immediately so the main loop
        # does not terminate before the consumer task finishes orderly teardown.
        GLFW.SetWindowShouldClose(window, false)
        if MakieEventHandlers.app_is_loading[]
            println("[Display] Ignoring Wayland compositor close event during startup.")
            return
        end
        try
            put!(mainMedEye3dInstance.channel, CloseWindowEvent())
        catch
            cleanUp()
        end
    end)

    function consumer(mainChannel::Base.Channel{Any})
        first_frame = Ref(true)
        # Pre-allocated per-frame scratch vectors (reused via empty!/resize!, never freed)
        _upload_batch = VulkanStaging.TextureUploadBatchItem[]
        _vk_main_panels = VulkanRender.PanelRenderData[]
        _vk_m2_panels = VulkanRender.PanelRenderData[]
        _push_consts_pool = [Vector{Float32}(undef, 12) for _ in 1:16]  # scale(2) + offset(2) + ndc(4) + crosshairUV(2) + showCrosshair+pad(2)
        _mouse_agg_buf = MouseStruct[]
        m2_glfw = SegmentationDisplay._m2_glfw_ref
        m2_vk = SegmentationDisplay._m2_vk_ref

        function _present_vulkan_frame!(; is_paint_event::Bool=false, evt_label::String="", t_dispatch::UInt64=UInt64(0), t_after_dispatch::UInt64=UInt64(0))
            vk_ctx = stateInstances[1].mainForDisplayObjects.vulkanCtx

            if first_frame[]
                for s in stateInstances
                    s.isSliceChanged = true
                end
                first_frame[] = false
            end

            # GPU Heat-GDT initialization fallback: if not uploaded yet, try ensuring it
            if !_vk_heat_uploaded[] && vk_ctx !== nothing && InferenceClient._heatgdt_diffusivity[] !== nothing
                ensure_heatgdt_gpu!(vk_ctx)
            end

            # 1. Collect all dirty textures across ALL panels into ONE batch
            empty!(_upload_batch)
            for (panel_idx, state) in enumerate(stateInstances)
                if state.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, state.calcDimsStruct.mainImageQuadVert)
                    continue
                end
                if state.currentlyDispDat.sliceNumber == 0
                    continue
                end

                obj = state.mainForDisplayObjects
                if obj.vulkanPipelineState === nothing || obj.vulkanCtx === nothing
                    continue
                end

                if state.isSliceChanged && state.currentlyDispDat !== nothing && !isempty(state.currentlyDispDat.listOfDataAndImageNames)
                    mod_tex_name = if is_paint_event
                        if !MakieEventHandlers._lesion_active[] && !MakieEventHandlers.lymph_node_validation_mode[]
                            "Bone_Overlay"
                        elseif !isempty(state.textureToModifyVec)
                            state.textureToModifyVec[1].name
                        elseif MakieEventHandlers.lymph_node_validation_mode[]
                            "Anatomy"
                        else
                            "Mask"
                        end
                    else
                        ""
                    end
                    for updateDat in state.currentlyDispDat.listOfDataAndImageNames
                        if is_paint_event && updateDat.name != mod_tex_name
                            continue
                        end
                        for vk_tex in obj.vulkanTextures
                            if hasproperty(vk_tex, :name) && vk_tex.name == updateDat.name
                                push!(_upload_batch, VulkanStaging.TextureUploadBatchItem(vk_tex, updateDat.dat))
                                break
                            end
                        end
                    end
                    state.isSliceChanged = false
                end
            end

            # 2. Upload all dirty textures across all panels in ONE single GPU queue submission
            _t_before_upload = time_ns()
            _n_uploaded = length(_upload_batch)
            if !isempty(_upload_batch) && vk_ctx !== nothing && vk_ctx.staging_pool !== nothing
                if MakieEventHandlers.DEBUG_VERBOSE[]
                    for (bi, bitem) in enumerate(_upload_batch)
                        println("  [VK-UPLOAD] item $bi: name=$(bitem.texture.name) data=$(size(bitem.data)) tex=$(bitem.texture.width)x$(bitem.texture.height) fmt=$(bitem.texture.format) eltype=$(eltype(bitem.data))"); flush(stdout)
                    end
                end
                try
                    VulkanStaging.upload_textures_batched!(vk_ctx, vk_ctx.staging_pool, _upload_batch)
                catch e
                    println("[CRASH-GUARD] Vulkan upload FAILED: $e"); flush(stdout)
                    for (st_i, st_line) in enumerate(stacktrace(catch_backtrace()))
                        st_i > 15 && break
                        println("  [$st_i] $st_line"); flush(stdout)
                    end
                end
            end
            _t_after_upload = time_ns()

            # 3. Build panel render data for Vulkan
            empty!(_vk_main_panels)
            empty!(_vk_m2_panels)
            _ubo_dirty_count = 0
            LMW = MakieEventHandlers._get_lmw()
            is_crosshair_on = (LMW !== nothing) ? LMW.is_crosshair_visible() : false
            ix, iy, iz = MakieEventHandlers.current_viewer_position[]
            hovered_idx = stateInstances[1].switchIndex
            _meas_obj = !isempty(stateInstances) ? stateInstances[1].mainForDisplayObjects : nothing

            for (panel_idx, state) in enumerate(stateInstances)
                if state.calcDimsStruct.mainQuadVertSize <= 0 || all(iszero, state.calcDimsStruct.mainImageQuadVert)
                    continue
                end
                if state.currentlyDispDat.sliceNumber == 0
                    continue
                end

                obj = state.mainForDisplayObjects
                if obj.vulkanPipelineState === nothing
                    continue
                end

                if obj.vulkanPipelineState.ubo_dirty
                    _ubo_dirty_count += 1
                end
                VulkanPipeline.update_ubo!(obj.vulkanCtx, obj.vulkanPipelineState, obj.listOfTextSpecifications)
                zoom = max(0.1f0, state.calcDimsStruct.zoom)
                offsetX = state.calcDimsStruct.panY
                offsetY = state.calcDimsStruct.panX

                data_w = Float32(state.calcDimsStruct.imageTextureWidth)
                data_h = Float32(state.calcDimsStruct.imageTextureHeight)
                tex_w = data_w
                tex_h = data_h
                if !isempty(obj.vulkanTextures)
                    tex_w = Float32(obj.vulkanTextures[1].width)
                    tex_h = Float32(obj.vulkanTextures[1].height)
                end
                ratio_x = data_w / max(1.0f0, tex_w)
                ratio_y = data_h / max(1.0f0, tex_h)
                scale_x = ratio_x / zoom
                scale_y = ratio_y / zoom
                offset_corr_x = -(1.0f0 - ratio_x) / 2.0f0
                offset_corr_y = -(1.0f0 - ratio_y) / 2.0f0

                verts = state.calcDimsStruct.mainImageQuadVert
                if length(verts) >= 32
                    ndc_left   = min(verts[1], verts[9], verts[17], verts[25])
                    ndc_right  = max(verts[1], verts[9], verts[17], verts[25])
                    ndc_bottom = min(verts[2], verts[10], verts[18], verts[26])
                    ndc_top    = max(verts[2], verts[10], verts[18], verts[26])
                else
                    ndc_left   = -1.0f0
                    ndc_bottom = -1.0f0
                    ndc_right  =  1.0f0
                    ndc_top    =  1.0f0
                end

                push_consts = _push_consts_pool[min(panel_idx, 16)]
                push_consts[1] = scale_x; push_consts[2] = scale_y
                push_consts[3] = offsetX + offset_corr_x; push_consts[4] = offsetY + offset_corr_y
                push_consts[5] = ndc_left; push_consts[6] = ndc_bottom
                push_consts[7] = ndc_right; push_consts[8] = ndc_top

                show_crosshair = 0.0f0
                cx, cy = 0.0f0, 0.0f0

                if is_crosshair_on && ix > 0 && iy > 0 && iz > 0
                    show_crosshair = reinterpret(Float32, Int32(1))
                    tex_w_gpu = !isempty(obj.vulkanTextures) ? Float32(obj.vulkanTextures[1].width) : Float32(state.calcDimsStruct.imageTextureWidth)
                    tex_h_gpu = !isempty(obj.vulkanTextures) ? Float32(obj.vulkanTextures[1].height) : Float32(state.calcDimsStruct.imageTextureHeight)

                    is_mri_quad = (MakieEventHandlers.mri_main_multimodal_mode[] && panel_idx in (1, 2, 3, 4)) ||
                                  ((MakieEventHandlers.mri_compare_mode[] || MakieEventHandlers.mri_main_multimodal_mode[]) && panel_idx in (6, 7, 8, 9))
                    vx, vy = if is_mri_quad
                        p_dim = state.onScrollData.dimensionToScroll
                        if p_dim == 1
                            (iy, iz)
                        elseif p_dim == 2
                            (ix, iz)
                        else
                            (ix, iy)
                        end
                    else
                        panel_idx_mapped = panel_idx > 5 ? panel_idx - 5 : panel_idx
                        if panel_idx_mapped == 3
                            (iy, iz)
                        elseif panel_idx_mapped == 4
                            (ix, iz)
                        else
                            (ix, iy)
                        end
                    end
                    cx = (Float32(vx) - 0.5f0) / max(1.0f0, tex_w_gpu)
                    cy = (Float32(vy) - 0.5f0) / max(1.0f0, tex_h_gpu)
                end
                push_consts[9] = cx; push_consts[10] = cy
                push_consts[11] = show_crosshair; push_consts[12] = 1.0f0

                w_screen = (panel_idx > 5 && m2_vk[] !== nothing) ? Float32(m2_vk[].swapchain_extent.width) : Float32(obj.vulkanCtx.width)
                h_screen = (panel_idx > 5 && m2_vk[] !== nothing) ? Float32(m2_vk[].swapchain_extent.height) : Float32(obj.vulkanCtx.height)

                vector_vertices = Float32[]
                if _meas_obj !== nothing
                    has_spheres = !isempty(_meas_obj.measurements) || (obj !== _meas_obj && !isempty(obj.measurements))
                    has_lines = !isempty(_meas_obj.line_measurements) || (obj !== _meas_obj && !isempty(obj.line_measurements))
                    if has_spheres
                        _all_spheres = (obj !== _meas_obj && !isempty(obj.measurements)) ? vcat(_meas_obj.measurements, obj.measurements) : _meas_obj.measurements
                        vector_vertices = Measurements.compute_measurement_vertices(_all_spheres, stateInstances, panel_idx)
                    end
                    if has_lines
                        _all_lines = (obj !== _meas_obj && !isempty(obj.line_measurements)) ? vcat(_meas_obj.line_measurements, obj.line_measurements) : _meas_obj.line_measurements
                        line_verts = Measurements.compute_line_vertices(_all_lines, stateInstances, panel_idx)
                        if isempty(vector_vertices)
                            vector_vertices = line_verts
                        elseif !isempty(line_verts)
                            append!(vector_vertices, line_verts)
                        end
                    end
                end
                if state.valueForMasToSet.is_painting_active &&
                   !MakieEventHandlers.measurements_mode[] &&
                   !ReactOnMouseClickAndDrag._heatgdt_mode_active[] &&
                   ix > 0 && iy > 0 && iz > 0
                    p_mapped_b = panel_idx > 5 ? panel_idx - 5 : panel_idx
                    h_mapped_b = hovered_idx > 5 ? hovered_idx - 5 : hovered_idx
                    same_orient = (hovered_idx <= 0) || (p_mapped_b == h_mapped_b) ||
                                  (p_mapped_b in (1, 2, 5) && h_mapped_b in (1, 2, 5))
                    if same_orient
                        stroke_w = !isempty(state.textureToModifyVec) ? max(1, Int(state.textureToModifyVec[1].strokeWidth)) :
                                   (!isempty(stateInstances[1].textureToModifyVec) ? max(1, Int(stateInstances[1].textureToModifyVec[1].strokeWidth)) : 1)
                        is_ctrl = ReactOnKeyboard.is_ctrl_down_ref[]
                        is_erase = is_ctrl || (state.valueForMasToSet.value <= 0)
                        cur_sl = Float32(state.currentDisplayedSlice)
                        b_center = if p_mapped_b == 3
                            (cur_sl, Float32(iy), Float32(iz))
                        elseif p_mapped_b == 4
                            (Float32(ix), cur_sl, Float32(iz))
                        else
                            (Float32(ix), Float32(iy), cur_sl)
                        end
                        brush_verts = Measurements.compute_brush_circle_vertices(stateInstances, panel_idx, b_center, stroke_w; is_erase=is_erase)
                        if isempty(vector_vertices)
                            vector_vertices = brush_verts
                        elseif !isempty(brush_verts)
                            append!(vector_vertices, brush_verts)
                        end
                    end
                end

                vbo_for_panel = obj.vulkanVectorVBO
                data_size = sizeof(Float32) * length(vector_vertices)
                if data_size > 0 && obj.vulkanCtx !== nothing
                    vbo_for_panel = VulkanRender.ensure_vector_vbo!(obj.vulkanCtx, vbo_for_panel, data_size)
                    obj.vulkanVectorVBO = vbo_for_panel
                end

                panel = VulkanRender.PanelRenderData(
                    obj.vulkanPipelineState,
                    obj.vulkanVectorPipelineState,
                    push_consts,
                    Float32(0), Float32(0), w_screen, h_screen,
                    vector_vertices,
                    vbo_for_panel
                )
                if panel_idx > 5
                    push!(_vk_m2_panels, panel)
                else
                    push!(_vk_main_panels, panel)
                end
            end

            _t_before_render = time_ns()
            if !isempty(_vk_main_panels) && vk_ctx !== nothing
                if !VulkanRender.render_frame!(vk_ctx, _vk_main_panels)
                end
            end

            if m2_vk[] !== nothing
                try
                    if !isempty(_vk_m2_panels) && !VulkanRender.render_frame!(vk_ctx, _vk_m2_panels, m2_vk[])
                    end
                catch e
                    println(">> [DEBUG] M2 Render Error: ", e)
                    flush(stdout)
                end
            end
            _t_after_render = time_ns()

            if MakieEventHandlers.PERF_LOG[] && t_dispatch > 0
                _t_total_ms = (_t_after_render - t_dispatch) / 1e6
                if _t_total_ms > 30.0
                    println("[PERF-FRAME] $(evt_label): total=$(round(_t_total_ms, digits=1))ms dispatch=$(round((t_after_dispatch - t_dispatch)/1e6, digits=1))ms upload=$(round((_t_after_upload - _t_before_upload)/1e6, digits=1))ms render=$(round((_t_after_render - _t_before_render)/1e6, digits=1))ms tex=$(_n_uploaded) panels=$(length(_vk_main_panels)) ubo=$(_ubo_dirty_count)"); flush(stdout)
                end
            end
            return nothing
        end

        MakieEventHandlers._present_frame_callback[] = () -> _present_vulkan_frame!()

        while !shouldStop[1]
            try
                channelData = take!(mainChannel)
                
                # Register panel 1's display objects for measurement autosave (once)
                if MakieEventHandlers._main_obj_ref[] === nothing && !isempty(stateInstances)
                    MakieEventHandlers._main_obj_ref[] = stateInstances[1].mainForDisplayObjects
                    MakieEventHandlers._state_instances_ref[] = stateInstances
                    println("  [MEAS-INIT] Registered _main_obj_ref, h5_path='$(MakieEventHandlers.h5_save_path_ref[])', tp=$(MakieEventHandlers.current_tp_index[])"); flush(stdout)
                    # Load saved measurements from HDF5
                    try
                        MakieEventHandlers.load_measurements_from_h5!(MakieEventHandlers.current_tp_index[], stateInstances[1].mainForDisplayObjects)
                    catch e
                        println("  [MEAS-INIT] Load failed: $e"); flush(stdout)
                    end
                end
                # Coalesce consecutive HeatGDTTickEvent ticks into one
                if channelData isa MakieEvents.HeatGDTTickEvent
                    while isready(mainChannel)
                        peeked = fetch(mainChannel)
                        if peeked isa MakieEvents.HeatGDTTickEvent
                            channelData = take!(mainChannel)
                        else
                            break
                        end
                    end
                end                
                # Coalesce SyncLesionEvent: skip intermediate events, keep only the latest
                if channelData isa SyncLesionEvent
                    while isready(mainChannel)
                        peeked = fetch(mainChannel)
                        if peeked isa SyncLesionEvent
                            channelData = take!(mainChannel)  # skip intermediate, keep latest
                        else
                            break
                        end
                    end
                end
                # Coalesce scroll events: sum all pending scroll deltas into one
                if channelData isa Int64
                    while isready(mainChannel)
                        peeked = fetch(mainChannel)
                        if peeked isa Int64
                            channelData += take!(mainChannel)
                        else
                            break
                        end
                    end
                end
                if channelData isa CloseWindowEvent
                    println("CloseWindowEvent received: shutting down window")
                    flush(stdout)
                    shouldStop[1] = true
                    
                    # Destroy Vulkan resources ONCE (shared context)
                    try
                        for state in stateInstances
                            obj = state.mainForDisplayObjects
                            if obj.vulkanPipelineState !== nothing && obj.vulkanCtx !== nothing
                                VulkanPipeline.destroy_pipeline_state!(obj.vulkanCtx, obj.vulkanPipelineState)
                                obj.vulkanPipelineState = nothing
                            end
                        end
                        # Destroy GPU heat diffusion resources BEFORE vk_ctx
                        heat_s = MakieEventHandlers._vk_heat_state[]
                        if heat_s !== nothing
                            try VulkanHeatDiffusion.destroy_heat_diffusion!(heat_s, vk_ctx) catch; end
                            MakieEventHandlers._vk_heat_state[] = nothing
            GC.gc(true)
                            MakieEventHandlers._vk_heat_ctx[] = nothing
                        end
                        MakieEventHandlers._present_frame_callback[] = nothing
                        vk_ctx = stateInstances[1].mainForDisplayObjects.vulkanCtx
                        if vk_ctx !== nothing
                            if vk_ctx.staging_pool !== nothing
                                VulkanStaging.destroy_staging_pool!(vk_ctx, vk_ctx.staging_pool)
                                vk_ctx.staging_pool = nothing
                            end
                            VulkanContext.destroy_vulkan_context!(vk_ctx)
                            for state in stateInstances
                                state.mainForDisplayObjects.vulkanCtx = nothing
                            end
                        end
                    catch e
                        @warn "Error cleaning Vulkan resources: $e"
                    end
                    
                    try put!(stopChannel, true) catch end
                    
                    try
                        if window.handle != C_NULL
                            # Signal the main thread to close the window
                            # Do NOT call DestroyWindow here (unsafe from background task)
                            GLFW.SetWindowShouldClose(window, true)
                        end
                    catch e
                        @warn "Error destroying GLFW window: $e"
                    end
                    break
                end

                # get the aggregation here, only when the type is mouseStruct.
                if typeof(channelData) == MouseStruct
                    # Fix 2D: Close any open Makie dropdowns when the 3D viewer receives a click
                    if channelData.isLeftButtonDown
                        try
                            LMW = MakieEventHandlers._get_lmw()
                            if LMW !== nothing && isdefined(LMW, :_active_open_menu) && LMW._active_open_menu[] !== nothing
                                if isdefined(LMW, :_ALL_MENUS)
                                    for m in LMW._ALL_MENUS
                                        m.is_open[] && (m.is_open[] = false)
                                    end
                                end
                            end
                        catch; end
                    end
                    # Left-button drag aggregation for mask painting OR measurements when active.
                    if channelData.isLeftButtonDown && (stateInstances[1].valueForMasToSet.is_painting_active || MakieEventHandlers.measurements_mode[])
                        empty!(_mouse_agg_buf)
                        push!(_mouse_agg_buf, channelData)
                        while !isempty(mainChannel) && typeof(fetch(mainChannel)) == MouseStruct
                            peeked = fetch(mainChannel)
                            if !peeked.isLeftButtonDown
                                break
                            end
                            push!(_mouse_agg_buf, take!(mainChannel))
                        end
                        channelData = _mouse_agg_buf
                    else
                        # Coalesce rapid non-painting mouse movements: drain stale intermediate moves,
                        # but preserve button state transitions (press / release).
                        while !isempty(mainChannel) && typeof(fetch(mainChannel)) == MouseStruct
                            peeked = fetch(mainChannel)
                            if peeked.isRightButtonDown != channelData.isRightButtonDown ||
                               peeked.isLeftButtonDown != channelData.isLeftButtonDown
                                break
                            end
                            channelData = take!(mainChannel)  # discard stale move, keep latest
                        end
                    end

                elseif channelData isa SyncViewsEvent
                    # Handle syncing state (stub for now)
                    @info "SyncViewsEvent: $(channelData.is_synced)"
                elseif channelData isa LaunchM2Event
                    if m2_glfw[] === nothing && channelData.window !== nothing
                        @info "Registering M2 Compare Window (created on main thread) into consumer!"
                        try
                            m2_glfw[] = channelData.window
                            if m2_glfw[] !== nothing
                                m2_vk[] = VulkanContext.create_secondary_window(vk_ctx, m2_glfw[], 1200, 800)
                                @info "M2 Window spawned successfully!"
                            end
                        catch e
                            @error "Failed to spawn M2 window" exception=e
                        end
                    end
                    
                    if m2_glfw[] !== nothing && length(stateInstances) >= 10
                        @info "Configuring M2 window for mode: $(channelData.mode)..."
                        
                        m2_ext = m2_vk[] !== nothing ? m2_vk[].swapchain_extent : nothing
                        cur_w = m2_ext !== nothing ? Int(m2_ext.width) : 1200
                        cur_h = m2_ext !== nothing ? Int(m2_ext.height) : 800
                        
                        for i in 6:10
                            stateInstances[i].calcDimsStruct.windowWidth = Int64(cur_w)
                            stateInstances[i].calcDimsStruct.windowHeight = Int64(cur_h)
                            stateInstances[i].calcDimsStruct.avWindWidtForMain = Int32(cur_w)
                            stateInstances[i].calcDimsStruct.avWindHeightForMain = Int32(cur_h)
                        end
                        
                        apply_m2_layout!(stateInstances, channelData.mode, channelData.tp_index)
                    end
                elseif typeof(channelData) == CalcDimsStruct || typeof(channelData) == forDisplayObjects || typeof(channelData) == FullScrollableDat
                    stateInstances[1].switchIndex = channelData.imagePos
                end

                if !(channelData isa MouseStruct) && !(channelData isa Vector{MouseStruct}) && !(channelData isa Int64) && !(channelData isa MakieEvents.HeatGDTTickEvent)
                    @debug "[CONSUMER] dispatch" event_type=string(typeof(channelData))
                end
                # Breadcrumb: log dangerous events (CompareTimePoints, SetTimePoint) before dispatch
                if MakieEventHandlers.PERF_LOG[]
                    if channelData isa CompareTimePointsEvent
                        println("[CONSUMER] >>> CompareTimePointsEvent(compare=$(channelData.compare)) — DISPATCHING"); flush(stdout)
                    elseif channelData isa SetTimePointEvent
                        println("[CONSUMER] >>> SetTimePointEvent — DISPATCHING"); flush(stdout)
                    end
                end
                _t_dispatch = time_ns()
                _dispatch_ret = on_next!(stateInstances, channelData)
                _t_after_dispatch = time_ns()
                # Universal interaction timing: log any event taking >5ms (skip raw mouse moves to avoid spam)
                if MakieEventHandlers.PERF_LOG[]
                    _dispatch_ms = (_t_after_dispatch - _t_dispatch) / 1e6
                    if _dispatch_ms > 5.0 && !(channelData isa MouseStruct) && !(channelData isa MakieEvents.HeatGDTTickEvent)
                        _evt_name = string(typeof(channelData))
                        _dot = findlast('.', _evt_name)
                        if _dot !== nothing; _evt_name = _evt_name[_dot+1:end]; end
                        println("[PERF] $(_evt_name): $(round(_dispatch_ms, digits=1))ms"); flush(stdout)
                    end
                end
                
                # Mark UBO dirty for events that may change uniform parameters
                # (visibility toggles, ctrl+scroll windowing, mask contribution, etc.)
                # Skip for mouse-only, scroll-only, and skipped/debounced events
                if _dispatch_ret !== :skip_render && !(channelData isa MouseStruct) && !(channelData isa Vector{MouseStruct}) && !(channelData isa Int64) && !(channelData isa MakieEvents.HeatGDTTickEvent)
                    for s in stateInstances
                        obj = s.mainForDisplayObjects
                        if obj.vulkanPipelineState !== nothing
                            obj.vulkanPipelineState.ubo_dirty = true
                        end
                    end
                end
                
                if !shouldStop[1] && _dispatch_ret !== :skip_render
                    _evt_lbl = string(typeof(channelData))
                    _dot_lbl = findlast('.', _evt_lbl)
                    if _dot_lbl !== nothing; _evt_lbl = _evt_lbl[_dot_lbl+1:end]; end
                    _present_vulkan_frame!(
                        is_paint_event=(channelData isa Vector{MouseStruct}),
                        evt_label=_evt_lbl,
                        t_dispatch=_t_dispatch,
                        t_after_dispatch=_t_after_dispatch
                    )
                end
                
                # Prevent event processing from starving the main thread's render loop
                yield()
            catch e
                if (e isa InvalidStateException && e.state === :closed) || !isopen(mainChannel)
                    shouldStop[1] = true
                    break
                elseif e isa InterruptException || (e isa GLFW.GLFWError && e.code == GLFW.NOT_INITIALIZED)
                    println("CONSUMER FATAL ERROR: $e")
                    println(sprint(showerror, e, catch_backtrace()))
                    flush(stdout)
                    shouldStop[1] = true
                else
                    # Truncate error output to prevent terminal flood (BoundsError can include huge arrays)
                    err_msg = try sprint(showerror, e; context=:limit=>true) catch; string(typeof(e)) end
                    if length(err_msg) > 500
                        err_msg = first(err_msg, 500) * "... [truncated]"
                    end
                    println("CONSUMER ERROR (continuing): ", err_msg)
                    bt = try sprint(showerror, e, catch_backtrace(); context=:limit=>true) catch; "" end
                    if length(bt) > 2000
                        bt = first(bt, 2000) * "... [truncated]"
                    end
                    println(bt)
                    flush(stdout)
                    # Update AI status label so user sees the error
                    try
                        ai_msg = try sprint(showerror, e; context=:limit=>true) catch; string(typeof(e)) end
                        if length(ai_msg) > 200; ai_msg = first(ai_msg, 200) * "..."; end
                        MakieEventHandlers.set_ai_status!("[Error] $ai_msg")
                    catch; end
                    # Log to file for post-mortem analysis (full output OK in file)
                    try
                        open("/tmp/medeye3d_errors.log", "a") do f
                            println(f, "$(Dates.now()) CONSUMER ERROR: $(sprint(showerror, e))")
                            println(f, sprint(showerror, e, catch_backtrace()))
                            println(f, "---")
                        end
                    catch; end
                end
            end
        end
        # Clean shutdown of secondary window and Vulkan device
        if m2_vk[] !== nothing
            try
                VulkanContext.destroy_secondary_window!(vk_ctx, m2_vk[])
            catch; end
            m2_glfw[] = nothing
            m2_vk[] = nothing
        end
        # Clean up GPU heat diffusion resources (may already be cleaned up by CloseWindowEvent)
        heat_s = MakieEventHandlers._vk_heat_state[]
        if heat_s !== nothing && vk_ctx !== nothing
            try
                VulkanHeatDiffusion.destroy_heat_diffusion!(heat_s, vk_ctx)
            catch; end
            MakieEventHandlers._vk_heat_state[] = nothing
            GC.gc(true)
            MakieEventHandlers._vk_heat_ctx[] = nothing
        end
        if vk_ctx !== nothing
            try
                VulkanContext.destroy_vulkan_context!(vk_ctx)
            catch; end
        end
    end #end of consumer

    # Release context from the main thread so the background consumer task can claim it (or just release it)
    # Run consumer task (Vulkan context is thread-safe, no context switching needed)
    mainMedEye3dInstance = MainMedEye3d(channel=Base.Channel{Any}(consumer, 1000; spawn=false), textDispObj=forTextDispStructs[1], displayMode=displayMode, states=stateInstances)
    
    # Register main channel for background tasks to dispatch events back
    MakieEventHandlers.register_main_channel!(mainMedEye3dInstance.channel)

    foreach(calcDimStructs) do currentCalcDim
        put!(mainMedEye3dInstance.channel, currentCalcDim)
    end

    foreach(forDispObjs) do currentDispObj
        put!(mainMedEye3dInstance.channel, currentDispObj)
    end




    put!(mainMedEye3dInstance.channel, forTextDispStructs[1])



    registerInteractions(window, mainMedEye3dInstance, calcDimStructs)#passing needed subscriptions from GLFW
    
    # Set initial window title
    idx = MakieEventHandlers.current_tp_index[]
    label = get(MakieEventHandlers.tp_labels, idx, "TP $idx")
    GLFW.SetWindowTitle(window, "MedEye3d - Viewing: $label")

    return mainMedEye3dInstance
end #coordinateDisplay

"""
Close the MedEye3d viewer window gracefully through the channel.
"""
close_window(main::MainMedEye3d) = put!(main.channel, CloseWindowEvent())

"""
Update the window title through the channel.
"""
set_window_title(main::MainMedEye3d, title::String) = put!(main.channel, SetWindowTitleEvent(title))

"""
Resize the window viewport and framebuffer dimensions through the channel.
"""
resize_window(main::MainMedEye3d, width::Int, height::Int) = put!(main.channel, ResizeWindowEvent(width, height))


"""
Defining some default textures for PET, CT and ManualModif, subject to change
"""
function getDefaultTexture(
    studyType::Union{MedImages.MedImage_data_struct.Image_type,String},
    numbIndex::Int32
)
    if studyType == MedImages.MedImage_data_struct.PET_type
        return TextureSpec{Float32}(
            name="PET",
            studyType="PET",
            isContinuusMask=true,
            numb=numbIndex,
            colorSet=[RGB(0.0, 0.0, 0.0), RGB(1.0, 1.0, 0.0), RGB(1.0, 0.5, 0.0), RGB(1.0, 0.0, 0.0), RGB(1.0, 0.0, 0.0)],
            minAndMaxValue=Float32.([200, 8000])
        )
    elseif studyType == MedImages.MedImage_data_struct.CT_type
        return TextureSpec{Float32}(
            name="CTIm",
            studyType="CT",
            numb=numbIndex,
            color=RGB(1.0, 1.0, 1.0),
            minAndMaxValue=Float32.([0, 100])
        )
    elseif studyType == "ManualModif" || studyType == "manualModif"
        colors_mapped = map(c -> RGB(c[1]/255, c[2]/255, c[3]/255), distinctColorsSaved.listOfColors)
        return TextureSpec{Float32}(
            name="manualModif",
            numb=Int32(2),
            isMultiDiscreteMask=true,
            colorSet=colors_mapped,
            minAndMaxValue=Float32.([0, length(colors_mapped)]),
            isEditable=true
        )

    else
        return TextureSpec{Float32}(
            name="default",
            studyType="CT",
            numb=Int32(4),
            colorSet=[RGB(0.0, 0.0, 0.0), RGB(1.0, 1.0, 1.0)]
        )
    end
end

"""
Loading Nifti volumes or Dicom Series with MedImages.jl package.
Single Image or Multi-Image display supported.
"""
function loadRegisteredImages(
    studySrc::Union{Vector{Tuple{String,String}},Tuple{String,String},Vector{Vector{Tuple{String,String}}}}
)

    medImageDataInstances::Union{Vector{MedImages.MedImage},Vector{Vector{MedImages.MedImage}}} = typeof(studySrc) == Vector{Vector{Tuple{String,String}}} ? Vector{Vector{MedImages.MedImage}}() : Vector{MedImages.MedImage}()

    # FIRST: Load all the images
    if typeof(studySrc) == Tuple{String,String}
        push!(medImageDataInstances, MedImages.Load_and_save.load_image(studySrc[1], studySrc[2]))
    elseif typeof(studySrc) == Vector{Tuple{String,String}}
        for studySrcPath in studySrc
            push!(medImageDataInstances, MedImages.Load_and_save.load_image(studySrcPath[1], studySrcPath[2]))
        end
    elseif typeof(studySrc) == Vector{Vector{Tuple{String,String}}}
        for studySrcVector in studySrc
            medImageInnerVector::Vector{MedImages.MedImage} = Vector{MedImages.MedImage}()
            for studySrcPath in studySrcVector
                push!(medImageInnerVector, MedImages.Load_and_save.load_image(studySrcPath[1], studySrcPath[2]))
            end
            push!(medImageDataInstances, medImageInnerVector)
        end
    end

    # SECOND: Now handle resampling for overlaid images (AFTER loading)
    if typeof(studySrc) == Vector{Tuple{String,String}} && length(studySrc) > 1
        @info "Detected overlaid images with $(length(studySrc)) images"
        
        # Use the first image (typically CT) as reference
        reference_image = medImageDataInstances[1] 
        reference_size = size(reference_image.voxel_data)
        
        for i in 2:length(medImageDataInstances)
            current_size = size(medImageDataInstances[i].voxel_data)
            if current_size != reference_size
                @info "Image $(i) size $(current_size) differs from reference $(reference_size)"
                @info "Resampling using SimpleITK..."
                medImageDataInstances[i] = resample_to_reference_sitk(medImageDataInstances[i], reference_image)
                @info "SimpleITK resampling completed for image $(i)"
            else
                @info "Image $(i) already matches reference dimensions"
            end
        end
        
        @info "All images now have matching dimensions: $(size(medImageDataInstances[1].voxel_data))"
    end

    # INTERMEDIATE: Increase resolution by 2 times by default for all images loaded
    if typeof(medImageDataInstances) == Vector{MedImages.MedImage}
        for (i, medImage) in enumerate(medImageDataInstances)
            @info "Applying default 2x resolution increase to image $(i) by resampling..."
            new_sp = (medImage.spacing[1]/2.0, medImage.spacing[2]/2.0, medImage.spacing[3]/2.0)
            medImageDataInstances[i] = MedImages.Resample_to_target.resample_to_spacing(medImage, new_sp, MedImages.MedImage_data_struct.Linear_en, 0.0)
        end
    elseif typeof(medImageDataInstances) == Vector{Vector{MedImages.MedImage}}
        for i in 1:length(medImageDataInstances)
            for j in 1:length(medImageDataInstances[i])
                @info "Applying default 2x resolution increase to image $(i),$(j) by resampling..."
                medImage = medImageDataInstances[i][j]
                new_sp = (medImage.spacing[1]/2.0, medImage.spacing[2]/2.0, medImage.spacing[3]/2.0)
                medImageDataInstances[i][j] = MedImages.Resample_to_target.resample_to_spacing(medImage, new_sp, MedImages.MedImage_data_struct.Linear_en, 0.0)
            end
        end
    end

    # THIRD: Apply orientation corrections and type conversions
    if typeof(medImageDataInstances) == Vector{MedImages.MedImage}
        for medImageDataInstance in medImageDataInstances
            #permuting the voxelData to some default orientation, such that the image is not inverted or sideways
            sizeInfo = size(medImageDataInstance.voxel_data)
            for outerNum in 1:sizeInfo[1]
                for innerNum in 1:sizeInfo[3]
                    medImageDataInstance.voxel_data[outerNum, :, innerNum] = reverse(medImageDataInstance.voxel_data[outerNum, :, innerNum])
                end
            end
            #Float conversion happens here for voxelData, currently only Floats are supported to keep it simple
            medImageDataInstance.voxel_data = Float32.(medImageDataInstance.voxel_data)
        end

    elseif typeof(medImageDataInstances) == Vector{Vector{MedImages.MedImage}}
        for medImageInnerVector in medImageDataInstances
            for medImageDataInstance in medImageInnerVector
                #medImageDataInstance.voxel_data = permutedims(medImageDataInstance.voxel_data, (3, 2, 1)) #previously in the test script the default was (3, 2, 1)
                sizeInfo = size(medImageDataInstance.voxel_data)
                for outerNum in 1:sizeInfo[1]
                    for innerNum in 1:sizeInfo[3]
                        medImageDataInstance.voxel_data[outerNum, :, innerNum] = reverse(medImageDataInstance.voxel_data[outerNum, :, innerNum])
                    end
                end
                #Float conversion happens here for voxelData, currently only Floats are supported to keep it simple
                medImageDataInstance.voxel_data = Float32.(medImageDataInstance.voxel_data)
            end
        end
    end

    return medImageDataInstances #returns the vector of MedImages or a Vector of Vector of MedImages
end



"""
    displayImage(studySrc; kwargs...)

High-Level entry point for the MedEye3d Visualizer.

# Arguments
- `studySrc`: Path(s) and metadata for the volume data (e.g. `Vector{Tuple{String,String}}` where tuples represent path and image type).

# Keyword Arguments
- `textureSpecArray`: Definitions of masks, colors, and visibility defaults.
- `voxelDataTupleVector`: Explicitly passed dense voxel data (used by `run_interactive_mrb.jl`).
- `spacings` & `origins`: Patient anatomical spatial scaling vectors.
- `fractionOfMainImage`: Width ratio occupied by the OpenGL panel (0.0 - 1.0).
- `windowWidth`: Starting horizontal resolution of the GLFW window.
- `quadView`: Pass `true` to enable the 4-panel multi-planar layout.
- `dimensionsToScroll`: The primary slicing dimension.

# Returns
`MainMedEye3d`: A handle representing the running viewer, containing the `channel` for posting GUI events.
"""
function displayImage(
    studySrc::Union{Vector{Tuple{String,String}},Tuple{String,String},Vector{Vector{Tuple{String,String}}}}
    ; textureSpecArray::Union{Vector{TextureSpec},Vector{Vector{TextureSpec}}}=Vector{TextureSpec}(),
    voxelDataTupleVector::Union{Vector{Any},Vector{Vector{Any}}}=[],
    spacings::Union{Vector{Tuple{Float64,Float64,Float64}},Vector{Vector{Tuple{Float64,Float64,Float64}}}}=Vector{Tuple{Float64,Float64,Float64}}(),
    origins::Union{Vector{Tuple{Float64,Float64,Float64}},Vector{Vector{Tuple{Float64,Float64,Float64}}}}=Vector{Tuple{Float64,Float64,Float64}}(),
    fractionOfMainImage::Float32=Float32(0.8),
    windowWidth::Int=1000,
    svVertAndInd::Dict{String,Vector}=Dict{String,Vector}("supervoxel_vertices" => [], "supervoxel_indices" => []),
    all_supervoxels::Dict{Int,Dict{Int, Dict{String, Any}}} = Dict{Int, Dict{Int, Dict{String, Any}}}(),
    quadView::Bool=false,
    dimensionsToScroll::Union{Int, Vector{Int}}=3
)


    #asserting that the length of the studySrc is 2, if it is a multi-dimensions vector
    if typeof(studySrc) == Vector{Vector{Tuple{String,String}}} && !quadView
        try
            @assert isempty(studySrc) || length(studySrc) == 2 || length(studySrc) == 4
        catch assertionError
            @error "MedEye3d.jl currently do not support more than 2 images for comparison, unless quadView is true." assertionError
        end
    end

    medImageData::Union{Vector{MedImages.MedImage},Vector{Vector{MedImages.MedImage}}} = loadRegisteredImages(studySrc)
    #NOTE : for overlaid images, they need to be resampled first

    if isempty(textureSpecArray) && isempty(voxelDataTupleVector) && isempty(spacings) && isempty(origins)
        #Reassigning textureSpecArray, voxelDataTupleVector, spacings  depending upong the typeof studySrc
        textureSpecArray = typeof(studySrc) == Vector{Vector{Tuple{String,String}}} ? Vector{Vector{TextureSpec}}() : Vector{TextureSpec}()
        voxelDataTupleVector = typeof(studySrc) == Vector{Vector{Tuple{String,String}}} ? Vector{Vector{Any}}() : Vector{Any}()
        spacings = typeof(studySrc) == Vector{Vector{Tuple{String,String}}} ? Vector{Vector{Tuple{Float64,Float64,Float64}}}() : Vector{Tuple{Float64,Float64,Float64}}()
        origins = typeof(studySrc) == Vector{Vector{Tuple{String,String}}} ? Vector{Vector{Tuple{Float64,Float64,Float64}}}() : Vector{Tuple{Float64,Float64,Float64}}()

        if typeof(medImageData) == Vector{MedImages.MedImage}
            for (index, medImage) in enumerate(medImageData)
                if medImage.image_type == MedImages.MedImage_data_struct.PET_type
                    push!(textureSpecArray, getDefaultTexture(MedImages.MedImage_data_struct.PET_type, Int32(index)))
                    push!(voxelDataTupleVector, ("PET", medImage.voxel_data))
                    push!(spacings, medImage.spacing)
                    push!(origins, medImage.origin)
                elseif medImage.image_type == MedImages.MedImage_data_struct.CT_type
                    push!(textureSpecArray, getDefaultTexture(MedImages.MedImage_data_struct.CT_type, Int32(index)))
                    push!(voxelDataTupleVector, ("CTIm", medImage.voxel_data))
                    push!(spacings, medImage.spacing)
                    push!(origins, medImage.origin)
                end

            end

        elseif typeof(medImageData) == Vector{Vector{MedImages.MedImage}}
            for medImageInnerVector in medImageData
                for (innerIndex, medImage) in enumerate(medImageInnerVector)


                    #==
                     check to ensure No texture has number 2, since it is reserved for ManualModif
                    ==#
                    innerIndex = innerIndex == 2 ? innerIndex + 1 : innerIndex

                    innerTextureSpecArray::Vector{TextureSpec} = Vector{TextureSpec}()
                    innerVoxelDataTupleVector::Vector{Any} = Vector{Any}()
                    innerSpacings::Vector{Tuple{Float64,Float64,Float64}} = Vector{Tuple{Float64,Float64,Float64}}()
                    innerOrigins::Vector{Tuple{Float64,Float64,Float64}} = Vector{Tuple{Float64,Float64,Float64}}()

                    if medImage.image_type == MedImages.MedImage_data_struct.PET_type
                        push!(innerTextureSpecArray, getDefaultTexture(MedImages.MedImage_data_struct.PET_type, Int32(innerIndex)))
                        push!(innerVoxelDataTupleVector, ("PET", medImage.voxel_data))
                        push!(innerSpacings, medImage.spacing)
                        push!(innerOrigins, medImage.origin)
                    elseif medImage.image_type == MedImages.MedImage_data_struct.CT_type
                        push!(innerTextureSpecArray, getDefaultTexture(MedImages.MedImage_data_struct.CT_type, Int32(innerIndex)))
                        push!(innerVoxelDataTupleVector, ("CTIm", medImage.voxel_data))
                        push!(innerSpacings, medImage.spacing)
                        push!(innerOrigins, medImage.origin)
                    end

                    push!(textureSpecArray, innerTextureSpecArray)
                    push!(voxelDataTupleVector, innerVoxelDataTupleVector)
                    push!(spacings, innerSpacings)
                    push!(origins, innerOrigins)
                end
            end

        end
    end

    #for correct display and windowing for PET we do (median -std /2) for min and (median + std * 2) for max

    if typeof(textureSpecArray) == Vector{TextureSpec}
        for textur in textureSpecArray
            if textur.studyType == "PET" && isempty(textur.minAndMaxValue)
                pet_idx = findfirst(t -> t[1] == "PET" || t[1] == "SPECT", voxelDataTupleVector)
                if pet_idx !== nothing
                    pet_data = voxelDataTupleVector[pet_idx][2]
                    textur.minAndMaxValue = Float32.([median(pet_data) - std(pet_data) / 2, median(pet_data) + std(pet_data) * 2])
                end
            end
        end

    elseif typeof(textureSpecArray) == Vector{Vector{TextureSpec}}

        for (index, texturVector) in enumerate(textureSpecArray)
            for textur in texturVector
                if textur.studyType == "PET" && isempty(textur.minAndMaxValue)
                    pet_idx = findfirst(t -> t[1] == "PET" || t[1] == "SPECT", voxelDataTupleVector[index])
                    if pet_idx !== nothing
                        pet_data = voxelDataTupleVector[index][pet_idx][2]
                        textur.minAndMaxValue = Float32.([median(pet_data) - std(pet_data) / 2, median(pet_data) + std(pet_data) * 2])
                    end
                end
            end
        end

    end


    #Texture specification for manual modification Mask (only if not already provided)
    if typeof(textureSpecArray) == Vector{TextureSpec}
        has_editable = any(t -> t.isEditable || t.name == "Mask" || t.name == "manualModif", textureSpecArray)
        if !has_editable
            insert!(textureSpecArray, 2, getDefaultTexture("manualModif", Int32(2)))
        end
    elseif typeof(textureSpecArray) == Vector{Vector{TextureSpec}}
        for texturVector in textureSpecArray
            has_editable = any(t -> t.isEditable || t.name == "Mask" || t.name == "manualModif", texturVector)
            if !has_editable
                insert!(texturVector, 2, getDefaultTexture("manualModif", Int32(2)))
            end
        end
    end


        # // In displayImage function, after manual modification insertion:
    if typeof(textureSpecArray) == Vector{TextureSpec}
            if typeof(studySrc) == Vector{Tuple{String, String}} && length(studySrc) > 1
            # Fix the PET texture to have numb=3 instead of 2
            for (index, texture) in enumerate(textureSpecArray)
                if texture.studyType == "PET"
                    textureSpecArray[index] = setproperties(texture, (numb = Int32(3),))  # Give PET unique number
                    @info "Fixed PET texture numb to 3"
                end
            end
            
            # Fix PET intensity range
            for (index, textur) in enumerate(textureSpecArray)
                if textur.studyType == "PET"
                    pet_data = voxelDataTupleVector[2][2]  # PET is second image
                    positive_pet = pet_data[pet_data .> 0]
                    if !isempty(positive_pet)
                        # Use a higher threshold to exclude very low values
                        pet_threshold = quantile(positive_pet, 0.05)  # Bottom 5% threshold
                        pet_max = quantile(positive_pet, 0.95)        # Top 5% threshold
                        textureSpecArray[index] = setproperties(textur, (
                minAndMaxValue = Float32.([pet_threshold, pet_max]),
                maskContribution = Float32(1.0),  # Full contribution
                isVisible = true,
                colorSet = [
                    RGB(0.0, 0.0, 0.0),      # Transparent for very low values
                    RGB(0.0, 0.0, 0.8),      # Dark blue
                    RGB(0.0, 0.8, 0.8),      # Cyan
                    RGB(0.0, 1.0, 0.0),      # Green
                    RGB(1.0, 1.0, 0.0),      # Yellow
                    RGB(1.0, 0.5, 0.0),      # Orange
                    RGB(1.0, 0.0, 0.0)       # Bright red
                ]
            ))
        
                        @info "Fixed PET range to: $(textureSpecArray[index].minAndMaxValue)"
                    end
                end
            end
        end
    end

    # @info "look here" typeof(voxelDataTupleVector) typeof(voxelDataTupleVector[1]) voxelDataTupleVector[1]
    # Extract volume data from tuples — supports mixed types (Float32/Int16/Int8/UInt16)
    voxelDataForUniforms = typeof(voxelDataTupleVector) == Vector{Any} ? map(tuple -> tuple[2], voxelDataTupleVector) : map(innerVector -> map(tuple -> tuple[2], innerVector), voxelDataTupleVector)

    if typeof(voxelDataTupleVector) == Vector{Any}
        voxelDataForUniforms = map(tuple -> tuple[2], voxelDataTupleVector)
    elseif typeof(voxelDataTupleVector) == Vector{Vector{Any}}
        voxelDataForUniforms = map(innerVector -> map(tuple -> tuple[2], innerVector), voxelDataTupleVector)
    end

    #Since there are repeating Tuples for Manual Modif, we need to ensure only a unique ones exist based on the first loaded image
    if typeof(voxelDataTupleVector) == Vector{Any}
        has_manual = any(t -> t[1] == "manualModif" || t[1] == "Mask", voxelDataTupleVector)
        if !has_manual && !isempty(voxelDataTupleVector)
            insert!(voxelDataTupleVector, 2, ("manualModif", zeros(Float32, size(voxelDataForUniforms[1]))))
        end
    elseif typeof(voxelDataTupleVector) == Vector{Vector{Any}}
        for (vectorIndex, innerVector) in enumerate(voxelDataTupleVector)
            has_manual = any(t -> t[1] == "manualModif" || t[1] == "Mask", innerVector)
            if !has_manual && !isempty(innerVector)
                insert!(innerVector, 2, ("manualModif", zeros(Float32, size(voxelDataForUniforms[vectorIndex][1]))))
            end
        end
    end


    datToScrollDimsB::Union{DataToScrollDims,Vector{DataToScrollDims}} = typeof(voxelDataTupleVector) == Vector{Vector{Any}} ? Vector{DataToScrollDims}() : DataToScrollDims()
    mainLines::Union{Vector{Vector{SimpleLineTextStruct}},Vector{SimpleLineTextStruct}} = Vector{SimpleLineTextStruct}() #Subject to change
    supplLines::Union{Vector{Vector{Vector{SimpleLineTextStruct}}},Vector{Vector{SimpleLineTextStruct}}} = Vector{Vector{SimpleLineTextStruct}}() #Subject to change


    if isa(voxelDataForUniforms, Vector) && !isempty(voxelDataForUniforms) && isa(voxelDataForUniforms[1], AbstractArray{<:Real, 3})
        dimToScroll = typeof(dimensionsToScroll) <: Vector ? dimensionsToScroll[1] : dimensionsToScroll
        datToScrollDimsB = DataToScrollDims(imageSize=size(voxelDataForUniforms[1]), voxelSize=spacings[1], dimensionToScroll=dimToScroll)
        mainLines = textLinesFromStrings(["main line 1", "main line 2"])
        supplLines = map(x -> textLinesFromStrings(["sub line 1 in $(x)", "sub line 2 in $(x)"]), 1:size(voxelDataForUniforms[1])[dimToScroll])

    elseif isa(voxelDataForUniforms, Vector) && !isempty(voxelDataForUniforms) && isa(voxelDataForUniforms[1], Vector)
        for (index, innerVector) in enumerate(voxelDataForUniforms)
            dimToScroll = typeof(dimensionsToScroll) <: Vector ? dimensionsToScroll[index] : dimensionsToScroll
            push!(datToScrollDimsB, DataToScrollDims(imageSize=size(innerVector[1]), voxelSize=spacings[index][1], dimensionToScroll=dimToScroll))
        end
        mainLines = textLinesFromStrings(["main line 1", "main line 2"])
        dimToScroll0 = typeof(dimensionsToScroll) <: Vector ? dimensionsToScroll[1] : dimensionsToScroll
        supplLines = map(x -> textLinesFromStrings(["sub line 1 in $(x)", "sub line 2 in $(x)"]), 1:size(voxelDataForUniforms[1][1])[dimToScroll0]) #change this added [1] bcuz to get the first vector

    end



    sliceData = typeof(voxelDataTupleVector) == Vector{Vector{Any}} ? Vector{Any}() : Any[]
    mainScrollData::Union{FullScrollableDat,Vector{FullScrollableDat}} = typeof(voxelDataTupleVector) == Vector{Vector{Any}} ? Vector{FullScrollableDat}() : FullScrollableDat()
    if typeof(voxelDataTupleVector) == Vector{Any}
        sliceDatad = getThreeDims(voxelDataTupleVector)
        # @info typeof(sliceDatad)
        sliceData = sliceDatad
        dimToScroll = typeof(dimensionsToScroll) <: Vector ? dimensionsToScroll[1] : dimensionsToScroll
        mainScrollData = FullScrollableDat(dataToScrollDims=datToScrollDimsB, dimensionToScroll=dimToScroll, dataToScroll=sliceData, mainTextToDisp=mainLines, sliceTextToDisp=supplLines)
    elseif typeof(voxelDataTupleVector) == Vector{Vector{Any}}
        for (index, innerVector) in enumerate(voxelDataTupleVector)
            push!(sliceData, getThreeDims(innerVector))
        end
    end

    if typeof(voxelDataForUniforms[1]) <: Vector
        # so we have multiple planes per image
        mainScrollData = Vector{FullScrollableDat}()
        for (index, innerVector) in enumerate(voxelDataForUniforms)
            dimToScroll = typeof(dimensionsToScroll) <: Vector ? dimensionsToScroll[index] : dimensionsToScroll
            push!(mainScrollData, FullScrollableDat(dataToScrollDims=datToScrollDimsB[index], dimensionToScroll=dimToScroll, dataToScroll=sliceData[index], mainTextToDisp=mainLines, sliceTextToDisp=supplLines))
        end
    end


    # Type/name consistency checks (relaxed for mixed integer/float textures)
    if typeof(textureSpecArray) == Vector{TextureSpec}
        for (textureSpec, tupleVector) in zip(textureSpecArray, voxelDataTupleVector)
            @assert isa(tupleVector[2], AbstractArray{<:Real, 3}) "Expected 3D array, got $(typeof(tupleVector[2]))"
            @assert textureSpec.name == tupleVector[1]
        end
    elseif typeof(textureSpecArray) == Vector{Vector{TextureSpec}}
        for (p_i, (textureSpecVector, tupleVector)) in enumerate(zip(textureSpecArray, voxelDataTupleVector))
            for (t_i, (textureSpec, tuple)) in enumerate(zip(textureSpecVector, tupleVector))
                @assert isa(tuple[2], AbstractArray{<:Real, 3}) "Expected 3D array, got $(typeof(tuple[2])) in panel $p_i tex $t_i"
                @assert textureSpec.name == tuple[1] "Mismatch in panel $p_i tex $t_i: spec=$(textureSpec.name) vs tuple=$(tuple[1])"
            end
        end
    end



    medEye3dChannelInstance = coordinateDisplay(textureSpecArray, fractionOfMainImage, datToScrollDimsB, spacings, origins, svVertAndInd, all_supervoxels, windowWidth; quadView=quadView)



    # Populating the fields for mainMedEye3dInstance
    # try
    displayMode = getDisplayMode(textureSpecArray, quadView)

    if displayMode == SingleImage
        medEye3dChannelInstance.voxelArrayShapes = map(x -> size(x[2]), voxelDataTupleVector)
        medEye3dChannelInstance.voxelArrayTypes = map(x -> typeof(x[2][1, 1, 1]), voxelDataTupleVector) #getting the type of the first element

        @info "!! Crosshair rendering is currently only supported in Multi image display mode !!"
    else
        @info "!! On Screen Voxel modification is currently only supported in Single image display mode !!"
    end



    passDataForScrolling(medEye3dChannelInstance, mainScrollData)
    return medEye3dChannelInstance
end




####################################################################################################
end #SegmentationDisplay


"""
DOCS::
Usage of interactive thread
In mutli-image only one image modality at a time can be visualized simultaneously. Either pet or ct.
During the initilization of states in consumer not all the fields of GlShaderAndBufferFields are populated. (for eg mainRectFields.shaderProgram)
Annotations are not saved and are cannot be undone.
Crosshair rendering is only supported in multi-image display mode.
Annotations are only supported in single-image display mode.
Disabling the concept of overlaid images in multi-image display mode. Thought manual-modification masks are working.
Advise Users to restart their Julia REPL session once they are done with the visualization
Advise Users to only change the plane of the left image in multi-image display for crosshair display.
ADvise users when willing to display hdf5 data first convert into nifti with the function and then display normally
Loading of DICOM Series is Supported now

NOTS:
return stuff similar to words_display for each calcDimStruct in the vector of calcDims
make changes to put forTextDispStruct in the mainMedEye3dInstance
allow user access to voxel modification in the case of single Image display  [DONE]
fix text rendering when in multi image
Add support for dynamic crosshair rendering on passive image
add support for supervoxel line rendering and sobel filter
Dynamic allocation of texture number no matter if the images are overlaid or not
Correct windowing for ct images f1, f2,f3
Test overlaid images in single Image and multi-image
With Crosshair rendering added, the keymaps for setting visiblity does not work
With Crosshair rendering added, the keymaps for changing windowing does not work
Allow People to load and visualize custom annotations masks [manual modifications]
In shader and vertices for supervoxels, during the calculation of vertices for supervoxels, make sure to use Float32 for calculation.
Add a sample nifti file in the supervoxel directory, since the function seem to be modifying the original nifti input image
Fix text rendering in single Image display , which is sprouting from reactToScroll.jl file with rendering for supervoxels.
"""

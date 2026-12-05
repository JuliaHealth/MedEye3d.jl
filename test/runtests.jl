# MedEye3d test suite.
#
# Headless tier: everything that needs no OpenGL context. Runs everywhere.
# Display tier: opens the viewer on synthetic volumes, sends it the messages the GLFW
# callbacks send, and reads the frame back with glReadPixels.
#
# MEDEYE3D_TEST_DISPLAY = auto (default) | true | false
#   auto   run the display tier when Julia has one interactive thread and a window can be opened
#   true   run it and fail when no window can be opened
#   false  skip it
#
# The viewer needs exactly one interactive thread: julia -t 4,1 or JULIA_NUM_THREADS=4,1.

using Test
using MedEye3d, MedImages, PyCall

include("synthetic_data.jl")
include(joinpath("headless", "helpers.jl"))
include(joinpath("display", "harness.jl"))

"SimpleITK is needed by the CT and PET overlay loader. CI installs it; a local run without it reports the tests as skipped."
function simpleitk()
    try
        return pyimport("SimpleITK")
    catch err
        get(ENV, "CI", "false") == "true" && rethrow()
        @warn "SimpleITK cannot be imported by PyCall: the CT and PET overlay tests are skipped" exception = err
        return nothing
    end
end

const DISPLAY_SETTING = lowercase(get(ENV, "MEDEYE3D_TEST_DISPLAY", "auto"))
DISPLAY_SETTING in ("auto", "true", "false") ||
    error("MEDEYE3D_TEST_DISPLAY must be auto, true or false, got \"$(DISPLAY_SETTING)\"")

const HEADLESS_FILES = [
    "test_package.jl", "test_structs.jl", "test_slices.jl", "test_geometry.jl", "test_crosshair_math.jl",
    "test_shader_source.jl", "test_text.jl", "test_gl_tables.jl", "test_keyboard.jl", "test_loading.jl",
    "test_display_data.jl", "test_supervoxels.jl"]
const DISPLAY_FILES = ["test_single_image.jl", "test_two_images.jl", "test_pet_and_overlay.jl"]

@testset verbose = true "MedEye3d" begin
    headlessSeconds = @elapsed @testset verbose = true "headless" begin
        for file in HEADLESS_FILES
            include(joinpath("headless", file))
        end
    end
    @info "Headless tier finished" seconds = round(headlessSeconds, digits=1)

    runDisplay, reason = DISPLAY_SETTING == "false" ? (false, "MEDEYE3D_TEST_DISPLAY=false") : DisplayHarness.display_available()
    if DISPLAY_SETTING == "true" && !runDisplay
        error("MEDEYE3D_TEST_DISPLAY=true, and the display tier cannot run: $(reason)")
    end
    if runDisplay
        @info "Display tier: running" context = reason
        displaySeconds = @elapsed @testset verbose = true "display" begin
            for file in DISPLAY_FILES
                include(joinpath("display", file))
            end
        end
        @info "Display tier finished" seconds = round(displaySeconds, digits=1)
    else
        @warn "Display tier SKIPPED: $(reason). Set MEDEYE3D_TEST_DISPLAY=true to make this an error."
    end
end

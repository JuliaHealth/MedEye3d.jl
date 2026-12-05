# Drives the viewer without a person: the tests put the messages the GLFW callbacks
# would send on the viewer's channel, and read the rendered frame with glReadPixels.
module DisplayHarness

using MedEye3d, ModernGL, GLFW, Statistics
import MedEye3d.ForDisplayStructs: KeyInputFields, KeyboardStruct, MouseStruct, StateDataFields, MainMedEye3d
import MedEye3d.SegmentationDisplay
import MedEye3d.PrepareWindowHelpers

export Viewer, Region, display_available, open_viewer, close_viewer, probe, frame, gl_error
export press, release, tap, chord, scroll, move_mouse, paint
export image_region, text_region, part, mean_rgb, yellow_pixels, window_to_frame, window_point, expected_gray

"""
A message for the viewer's event loop. The loop hands every message to `on_next!`;
for a `Probe` it calls `f` on the vector of viewer states and sends the result back.
The loop handles messages in order, so the result reflects every message sent before
the probe. The tests need no sleeps.
"""
struct Probe
    f::Function
    reply::Channel{Any}
end

function SegmentationDisplay.on_next!(states::Vector{StateDataFields}, message::Probe)
    # the loop was started before the test defined `f`, so `f` is called in the latest world
    result = try
        (true, Base.invokelatest(message.f, states))
    catch err
        (false, err)
    end
    put!(message.reply, result)
end

struct Viewer
    instance::MainMedEye3d
    window::GLFW.Window
end

struct Region
    x::UnitRange{Int}
    y::UnitRange{Int}
end

"""
Returns `(true, description of the context)` when the display tier can run, otherwise
`(false, reason)`. MedEye3d needs exactly one interactive thread, and GLFW has to
open a window with an OpenGL context.
"""
function display_available()
    interactive = Threads.nthreads(:interactive)
    interactive == 1 ||
        return (false, "Julia runs with $(interactive) interactive threads and the viewer needs exactly 1 (julia -t 4,1 or JULIA_NUM_THREADS=4,1)")
    try
        GLFW.Init()
        PrepareWindowHelpers.setContextHints()
        GLFW.WindowHint(GLFW.VISIBLE, false)
        window = GLFW.CreateWindow(64, 64, "MedEye3d test probe")
        GLFW.MakeContextCurrent(window)
        scale = GLFW.GetFramebufferSize(window).width / GLFW.GetWindowSize(window).width
        description = "OpenGL $(unsafe_string(glGetString(GL_VERSION))), GLSL $(unsafe_string(glGetString(GL_SHADING_LANGUAGE_VERSION))), $(unsafe_string(glGetString(GL_RENDERER))), $(scale) framebuffer pixels per window unit"
        GLFW.DestroyWindow(window)
        GLFW.DefaultWindowHints()
        return (true, description)
    catch err
        return (false, "GLFW cannot open a window with an OpenGL context: $(sprint(showerror, err))")
    end
end

"Runs `f(states)` inside the viewer's event loop and returns its result."
function probe(f, instance::MainMedEye3d; timeout=120)
    message = Probe(f, Channel{Any}(1))
    put!(instance.channel, message)
    timedwait(() -> isready(message.reply) || !isopen(instance.channel), timeout; pollint=0.002)
    isready(message.reply) || error(isopen(instance.channel) ?
        "the viewer did not answer within $(timeout) s" : "the viewer's event loop has stopped")
    ok, value = take!(message.reply)
    ok || throw(value)
    return value
end
probe(f, viewer::Viewer; kwargs...) = probe(f, viewer.instance; kwargs...)

"""
Opens the viewer with `displayImage` and keeps real input away from it: the tests send
every input themselves. The window does not take the keyboard focus, its input callbacks
are disconnected, and keys typed before that are dropped from the viewer's key history.
"""
function open_viewer(source; windowWidth=600)
    GLFW.Init()
    GLFW.WindowHint(GLFW.FOCUSED, false)
    GLFW.WindowHint(GLFW.FOCUS_ON_SHOW, false)
    instance = SegmentationDisplay.displayImage(source; windowWidth=windowWidth)
    window = probe(states -> states[1].mainForDisplayObjects.window, instance)
    for register in (GLFW.SetCursorPosCallback, GLFW.SetScrollCallback, GLFW.SetKeyCallback, GLFW.SetMouseButtonCallback)
        register(window, nothing)
    end
    probe(states -> foreach(state -> state.fieldKeyboardStruct = KeyboardStruct(), states), instance)
    return Viewer(instance, window)
end

function close_viewer(viewer::Viewer)
    GLFW.SetWindowShouldClose(viewer.window, true)
    sleep(0.1)                       # the viewer's polling task sees the flag and stops
    GLFW.DestroyWindow(viewer.window)
    return nothing
end

# After a buffer swap the frame is in the front buffer. Mesa's software renderers return
# zeros for GL_FRONT under Xvfb (hosted run 47480139696: every frame read back black on
# llvmpipe). Their swap copies the back buffer and leaves it intact, so the frame is read
# from GL_BACK there. On a GPU the back buffer is undefined after a swap, so it stays GL_FRONT.
function read_buffer()
    renderer = lowercase(unsafe_string(glGetString(GL_RENDERER)))
    return occursin(r"llvmpipe|softpipe|swrast", renderer) ? GL_BACK : GL_FRONT
end

"The frame on screen: a 4 x width x height array of RGBA bytes. Row 1 is the bottom of the window."
function frame(viewer::Viewer)
    probe(viewer) do states
        size = GLFW.GetFramebufferSize(viewer.window)
        pixels = zeros(UInt8, 4, size.width, size.height)
        glFinish()
        glReadBuffer(read_buffer())
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        glReadPixels(0, 0, size.width, size.height, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
        pixels
    end
end

gl_error(viewer::Viewer) = probe(states -> glGetError(), viewer)

# Input, as the GLFW callbacks in ReactOnKeyboard, ReactToScroll and ReactOnMouseClickAndDrag send it.
press(viewer::Viewer, key) = put!(viewer.instance.channel, KeyInputFields(scancode=Int32(key), action=GLFW.PRESS))
release(viewer::Viewer, key) = put!(viewer.instance.channel, KeyInputFields(scancode=Int32(key), action=GLFW.RELEASE))
tap(viewer::Viewer, key) = (press(viewer, key); release(viewer, key))
"Hold `modifier`, type `key`, let go of `modifier`."
chord(viewer::Viewer, modifier, key) = (press(viewer, modifier); tap(viewer, key); release(viewer, modifier))
"`steps` wheel clicks; positive moves to higher slice numbers."
scroll(viewer::Viewer, steps::Integer) = foreach(_ -> put!(viewer.instance.channel, Int64(sign(steps))), 1:abs(steps))
"Cursor position in window coordinates: pixels from the left and from the top."
move_mouse(viewer::Viewer, x::Integer, y::Integer) =
    put!(viewer.instance.channel, MouseStruct(isLeftButtonDown=false, lastCoordinates=[CartesianIndex(Int(x), Int(y))]))
"Cursor position with the left button held down."
paint(viewer::Viewer, x::Integer, y::Integer) =
    put!(viewer.instance.channel, MouseStruct(isLeftButtonDown=true, lastCoordinates=[CartesianIndex(Int(x), Int(y))]))

clip_to_pixels(coordinate, count) = (coordinate + 1) / 2 * count

"The pixels covered by the quad of image `image` (1 is the only or the left image), from the vertex positions the viewer draws with."
function image_region(viewer::Viewer, pixels::Array{UInt8,3}; image::Int=1)
    vertices = probe(states -> copy(states[image].calcDimsStruct.mainImageQuadVert), viewer)
    width, height = size(pixels, 2), size(pixels, 3)
    left, right = clip_to_pixels(vertices[17], width), clip_to_pixels(vertices[1], width)
    bottom, top = clip_to_pixels(vertices[10], height), clip_to_pixels(vertices[2], height)
    return Region(max(1, ceil(Int, left) + 1):min(width, floor(Int, right)), max(1, ceil(Int, bottom) + 1):min(height, floor(Int, top)))
end

"The strip right of the image where the viewer writes its text lines."
function text_region(viewer::Viewer, pixels::Array{UInt8,3})
    fraction = probe(states -> states[1].calcDimsStruct.fractionOfMainIm, viewer)
    width = size(pixels, 2)
    return Region((ceil(Int, fraction * width) + 2):width, 1:size(pixels, 3))
end

"The part of `region` between the fractions `fx` and `fy`, counted from the left and from the bottom."
function part(region::Region, fx::Tuple{Real,Real}, fy::Tuple{Real,Real})
    pick(range, f) = (first(range) + round(Int, f[1] * (length(range) - 1))):(first(range) + round(Int, f[2] * (length(range) - 1)))
    return Region(pick(region.x, fx), pick(region.y, fy))
end

"Mean red, green and blue of the pixels in `region`."
mean_rgb(pixels::Array{UInt8,3}, region::Region) = [mean(@view pixels[channel, region.x, region.y]) for channel in 1:3]

"Positions (x, y) in `region` whose colour is the crosshair's yellow."
function yellow_pixels(pixels::Array{UInt8,3}, region::Region)
    return [(x, y) for x in region.x, y in region.y if pixels[1, x, y] > 200 && pixels[2, x, y] > 200 && pixels[3, x, y] < 80]
end

"Window coordinates (from the top left, in screen units) to frame coordinates (from the bottom left, in pixels)."
function window_to_frame(viewer::Viewer, pixels::Array{UInt8,3}, x::Real, y::Real)
    window = GLFW.GetWindowSize(viewer.window)
    scaleX, scaleY = size(pixels, 2) / window.width, size(pixels, 3) / window.height
    return (x * scaleX, (window.height - y) * scaleY)
end

"Window coordinates of the point at the fractions (`fx` from the left, `fy` from the bottom) of `region`."
function window_point(viewer::Viewer, pixels::Array{UInt8,3}, region::Region, fx::Real, fy::Real)
    window = GLFW.GetWindowSize(viewer.window)
    scaleX, scaleY = size(pixels, 2) / window.width, size(pixels, 3) / window.height
    frameX, frameY = first(region.x) + fx * length(region.x), first(region.y) + fy * length(region.y)
    return (round(Int, frameX / scaleX), round(Int, window.height - frameY / scaleY))
end

"""
Grey level a CT value gets with the default window 0 to 100 when the CT shares the
image with `textures - 1` other textures: the fragment shader weights every texture
by 1 / textures, so the value is divided by 100 * textures.
"""
expected_gray(value; textures=2, range=100) = 255 * clamp(value / (range * textures), 0, 1)

end # module

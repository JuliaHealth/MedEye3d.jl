"""
    UndoStack

Global undo stack for reversible operations (lesion deletion, etc.).
Ctrl+Z pops the most recent action and invokes its undo closure.
"""
module UndoStack

export UndoRecord, push_undo!, push_or_coalesce_undo!, pop_undo!, can_undo, peek_undo, undo_count, clear_undo!

"""One undoable action with a description and a closure that restores state."""
struct UndoRecord
    description::String       # e.g. "Delete lesion 3: Right Ilium"
    undo_fn::Function         # () -> nothing; restores state when called
    created_at::Float64       # time() when the action was recorded
    group_key::Any            # Optional key for coalescing rapid slider/scroll bursts
end
UndoRecord(desc::String, fn::Function, created_at::Float64) = UndoRecord(desc, fn, created_at, nothing)

const _undo_stack = UndoRecord[]
const _undo_lock = ReentrantLock()
const MAX_UNDO = 20

"""Push an undoable record onto the stack (thread-safe)."""
function push_undo!(rec::UndoRecord)
    depth = lock(_undo_lock) do
        push!(_undo_stack, rec)
        while length(_undo_stack) > MAX_UNDO
            popfirst!(_undo_stack)
        end
        length(_undo_stack)
    end
    @info "[UNDO] Recorded: $(rec.description) (stack depth=$depth)"
    nothing
end

"""
    push_or_coalesce_undo!(rec::UndoRecord; coalesce_window_s::Float64=1.0)

Push `rec`, or coalesce with the top-of-stack record if it shares the same non-nothing
`group_key` within `coalesce_window_s` seconds (preserving the original pre-gesture
`undo_fn` while updating the timestamp and description).
"""
function push_or_coalesce_undo!(rec::UndoRecord; coalesce_window_s::Float64=1.0)
    rec.group_key === nothing && return push_undo!(rec)
    coalesced = lock(_undo_lock) do
        if !isempty(_undo_stack)
            top = _undo_stack[end]
            if top.group_key == rec.group_key && (rec.created_at - top.created_at) <= coalesce_window_s
                _undo_stack[end] = UndoRecord(rec.description, top.undo_fn, rec.created_at, rec.group_key)
                return true
            end
        end
        push!(_undo_stack, rec)
        while length(_undo_stack) > MAX_UNDO
            popfirst!(_undo_stack)
        end
        return false
    end
    if !coalesced
        @info "[UNDO] Recorded: $(rec.description) (stack depth=$(undo_count()))"
    end
    nothing
end

"""Clear all recorded undo entries (e.g. on case reset/tests)."""
function clear_undo!()
    lock(_undo_lock) do
        empty!(_undo_stack)
    end
    nothing
end

"""Pop and execute the most recent undo action. Returns the description or nothing."""
function pop_undo!()::Union{String, Nothing}
    rec = lock(_undo_lock) do
        isempty(_undo_stack) ? nothing : pop!(_undo_stack)
    end
    if rec === nothing
        @info "[UNDO] Nothing to undo."
        return nothing
    end
    @info "[UNDO] Undoing: $(rec.description)"
    try
        rec.undo_fn()
    catch e
        @error "[UNDO] Failed to undo '$(rec.description)': $e" exception=(e, catch_backtrace())
    end
    return rec.description
end

"""Check if there are undoable actions."""
can_undo()::Bool = lock(_undo_lock) do; !isempty(_undo_stack); end

"""Peek at the description of the most recent undoable action."""
function peek_undo()::Union{String, Nothing}
    lock(_undo_lock) do
        isempty(_undo_stack) ? nothing : _undo_stack[end].description
    end
end

"""Number of items on the undo stack."""
undo_count()::Int = lock(_undo_lock) do; length(_undo_stack); end

end # module UndoStack

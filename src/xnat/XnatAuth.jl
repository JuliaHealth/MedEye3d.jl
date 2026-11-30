"""
    XnatAuth

Module for XNAT authentication and 24-hour rotating Alias/Secret token lifecycle.
Implements the "verify-first" policy: checks existing cached tokens automatically
and only prompts the user if tokens are expired, missing, or invalid.
"""
module XnatAuth

using JSON
using Base64
using Downloads
using Dates

export XnatCredentials,
       DEFAULT_XNAT_SERVER,
       get_credentials_path,
       load_cached_credentials,
       save_cached_credentials,
       clear_cached_credentials,
       is_token_valid_locally,
       get_auth_headers,
       get_session_headers,
       ensure_jsession!,
       clear_jsession_cache!,
       is_auth_backoff_active,
       validate_credentials,
       issue_token_from_userpass,
       auto_verify_credentials

"""
    DEFAULT_XNAT_SERVER

Hardcoded primary XNAT endpoint URL for MedEye3d pipelines.
"""
const DEFAULT_XNAT_SERVER = "https://imaging-platform.diz-ag.med.ovgu.de"

"""
    XnatCredentials

Holds active XNAT server connection parameters and 24-hour rotating token credentials.
"""
struct XnatCredentials
    server_url::String
    alias::String
    secret::String
    issued_at::Float64
    expires_at::Float64
    username::String

    function XnatCredentials(
        server_url::AbstractString,
        alias::AbstractString,
        secret::AbstractString,
        issued_at::Real,
        expires_at::Real,
        username::AbstractString
    )
        s_url = isempty(strip(server_url)) ? DEFAULT_XNAT_SERVER : String(strip(server_url))
        clean_url = String(rstrip(s_url, '/'))
        new(
            clean_url,
            String(strip(alias)),
            String(strip(secret)),
            Float64(issued_at),
            Float64(expires_at),
            String(strip(username))
        )
    end
end

function XnatCredentials(;
    server_url::AbstractString=DEFAULT_XNAT_SERVER,
    alias::AbstractString="",
    secret::AbstractString="",
    issued_at::Real=time(),
    expires_at::Real=time() + 86400.0,
    username::AbstractString=""
)
    return XnatCredentials(
        server_url,
        alias,
        secret,
        issued_at,
        expires_at,
        username
    )
end

"""
    get_credentials_path() -> String

Returns the absolute path to the local credentials cache file.
Respects MEDEYE3D_XNAT_CREDS environment variable if defined.
"""
function get_credentials_path()::String
    if haskey(ENV, "MEDEYE3D_XNAT_CREDS") && !isempty(ENV["MEDEYE3D_XNAT_CREDS"])
        return ENV["MEDEYE3D_XNAT_CREDS"]
    end
    if Sys.iswindows()
        appdata = get(ENV, "APPDATA", "")
        base_dir = !isempty(appdata) ? joinpath(appdata, "MedEye3D") : joinpath(homedir(), "AppData", "Roaming", "MedEye3D")
    else
        base_dir = joinpath(homedir(), ".medeye3d")
    end
    return joinpath(base_dir, "xnat_credentials.json")
end

"""
    load_cached_credentials() -> Union{XnatCredentials, Nothing}

Loads saved credentials from disk if present and parseable.
"""
function load_cached_credentials()::Union{XnatCredentials, Nothing}
    path = get_credentials_path()
    !isfile(path) && return nothing
    try
        raw = JSON.parse(read(path, String))
        server_url = get(raw, "server_url", DEFAULT_XNAT_SERVER)
        if isempty(server_url) || occursin("bmia.nl", server_url)
            server_url = DEFAULT_XNAT_SERVER
        end
        alias = get(raw, "alias", "")
        secret = get(raw, "secret", "")
        issued_at = Float64(get(raw, "issued_at", time()))
        expires_at = Float64(get(raw, "expires_at", issued_at + 86400.0))
        username = get(raw, "username", "")

        # Check if token expiration time has elapsed
        now_sec = time()
        if now_sec >= expires_at
            @info "[XNAT] Token expired. Clearing cached secret and credentials."
            clear_cached_credentials()
            return nothing
        end

        if isempty(server_url) || isempty(alias) || isempty(secret)
            return nothing
        end
        return XnatCredentials(
            server_url = server_url,
            alias = alias,
            secret = secret,
            issued_at = issued_at,
            expires_at = expires_at,
            username = username
        )
    catch e
        @warn "Failed to parse cached XNAT credentials: $e"
        return nothing
    end
end

"""
    save_cached_credentials(creds::XnatCredentials) -> Bool

Saves credentials to local disk cache with restrictive permissions.
"""
function save_cached_credentials(creds::XnatCredentials)::Bool
    path = get_credentials_path()
    try
        mkpath(dirname(path))
        dict = Dict(
            "server_url" => creds.server_url,
            "alias" => creds.alias,
            "secret" => creds.secret,
            "issued_at" => creds.issued_at,
            "expires_at" => creds.expires_at,
            "username" => creds.username,
            "last_saved" => string(now())
        )
        open(path, "w") do io
            JSON.print(io, dict, 2)
        end
        if !Sys.iswindows()
            try chmod(path, 0o600) catch end
        end
        return true
    catch e
        @warn "Failed to write XNAT credentials to $path: $e"
        return false
    end
end

"""
    clear_cached_credentials() -> Bool

Deletes cached credentials file.
"""
function clear_cached_credentials()::Bool
    path = get_credentials_path()
    if isfile(path)
        try
            rm(path, force=true)
            return true
        catch; return false; end
    end
    return true
end

"""
    is_token_valid_locally(creds::XnatCredentials) -> Bool

Checks if token expiration time has not elapsed (with 15 minute safety margin)
and has not exceeded 24 hours since it was first provided.
"""
function is_token_valid_locally(creds::XnatCredentials)::Bool
    if isempty(creds.alias) || isempty(creds.secret) || isempty(creds.server_url)
        return false
    end
    now_sec = time()
    if (now_sec - creds.issued_at) >= 86400.0 || now_sec >= creds.expires_at
        return false
    end
    return now_sec < (creds.expires_at - 900.0)
end

const _jsession_lock = ReentrantLock()
const _cached_jsession = Ref{Tuple{String, String, Float64}}(("", "", 0.0))
const _auth_401_backoff = Ref{Tuple{String, Float64}}(("", 0.0))

function _creds_cache_key(creds::XnatCredentials)::String
    return "$(creds.server_url)|$(creds.alias)|$(creds.secret)"
end

"""
    clear_jsession_cache!()

Clears any cached XNAT JSESSIONID cookie and resets 401 rate-limit backoff.
"""
function clear_jsession_cache!()
    lock(_jsession_lock) do
        _cached_jsession[] = ("", "", 0.0)
        _auth_401_backoff[] = ("", 0.0)
    end
    return nothing
end

function _store_jsession!(creds::XnatCredentials, jsess::AbstractString)
    clean_js = strip(String(jsess))
    isempty(clean_js) && return nothing
    lock(_jsession_lock) do
        _cached_jsession[] = (_creds_cache_key(creds), clean_js, time())
        _auth_401_backoff[] = ("", 0.0)
    end
    return clean_js
end

function _trip_auth_401_backoff!(creds::XnatCredentials; cooldown_sec::Float64=60.0)
    lock(_jsession_lock) do
        _cached_jsession[] = ("", "", 0.0)
        _auth_401_backoff[] = (_creds_cache_key(creds), time() + cooldown_sec)
    end
end

function is_auth_backoff_active(creds::XnatCredentials)::Bool
    key = _creds_cache_key(creds)
    return lock(_jsession_lock) do
        bkey, until_t = _auth_401_backoff[]
        return bkey == key && time() < until_t
    end
end

function _extract_jsession_from_headers(headers)::String
    for (k, v) in headers
        if lowercase(String(k)) == "set-cookie"
            m = match(r"JSESSIONID=([^;\s]+)", String(v))
            if m !== nothing
                return String(m.captures[1])
            end
        end
    end
    return ""
end

function _auth_request_with_fallback(
    url::String,
    method::String,
    headers::Vector{Pair{String, String}},
    timeout::Float64
)::Tuple{Int, String, Vector{Pair{String, String}}}
    last_err = nothing
    for attempt in 1:2
        buf = IOBuffer()
        dl = Downloads.Downloader(grace=0.0)
        try
            resp = Downloads.request(url; method=method, headers=headers, output=buf, timeout=timeout, downloader=dl)
            body = String(take!(buf))
            return (Int(resp.status), body, Pair{String, String}[Pair(String(k), String(v)) for (k, v) in resp.headers])
        catch e
            last_err = e
            if attempt == 1 && (e isa Downloads.RequestError)
                sleep(0.15)
                continue
            end
        end
    end
    # Fallback via curl CLI when libcurl's Downloads multi-handle hits select/poll errors
    curl_exe = Sys.which("curl")
    if curl_exe !== nothing
        hdr_file = tempname()
        body_file = tempname()
        try
            args = String["-k", "-s", "-X", method, "-D", hdr_file, "-o", body_file, "-w", "%{http_code}", "--max-time", string(max(5, ceil(Int, timeout)))]
            for (k, v) in headers
                push!(args, "-H", "$k: $v")
            end
            push!(args, url)
            code_str = strip(read(Cmd(vcat([curl_exe], args)), String))
            status = tryparse(Int, code_str)
            if status !== nothing && status > 0
                body = isfile(body_file) ? read(body_file, String) : ""
                hdrs = Pair{String, String}[]
                if isfile(hdr_file)
                    for ln in readlines(hdr_file)
                        if occursin(':', ln)
                            p = split(ln, ':'; limit=2)
                            push!(hdrs, Pair(String(strip(p[1])), String(strip(p[2]))))
                        end
                    end
                end
                return (status, body, hdrs)
            end
        catch
        finally
            try; isfile(hdr_file) && rm(hdr_file; force=true); catch; end
            try; isfile(body_file) && rm(body_file; force=true); catch; end
        end
    end
    throw(last_err)
end

"""
    ensure_jsession!(creds::XnatCredentials; timeout::Float64=10.0, force::Bool=false) -> Union{String, Nothing}

Acquires or reuses a cached XNAT `JSESSIONID` so bulk REST queries share a single Tomcat
session instead of creating hundreds of server sessions via repeated Basic-auth calls.
"""
function ensure_jsession!(creds::XnatCredentials; timeout::Float64=10.0, force::Bool=false)::Union{String, Nothing}
    if isempty(creds.server_url) || isempty(creds.alias) || isempty(creds.secret)
        return nothing
    end
    key = _creds_cache_key(creds)
    if !force
        existing = lock(_jsession_lock) do
            ckey, jsess, ts = _cached_jsession[]
            if ckey == key && !isempty(jsess) && (time() - ts) < 600.0
                return jsess
            end
            bkey, until_t = _auth_401_backoff[]
            if bkey == key && time() < until_t
                return :backoff
            end
            return nothing
        end
        existing === :backoff && return nothing
        existing !== nothing && return String(existing)
    end
    jsession_url = "$(creds.server_url)/data/JSESSION"
    try
        status, body, hdrs = _auth_request_with_fallback(jsession_url, "GET", get_auth_headers(creds), timeout)
        if status == 200
            jsess = _extract_jsession_from_headers(hdrs)
            isempty(jsess) && (jsess = strip(body))
            if !isempty(jsess) && !occursin('<', jsess) && length(jsess) < 128
                return _store_jsession!(creds, jsess)
            end
        elseif status == 401
            _trip_auth_401_backoff!(creds)
        end
    catch
    end
    return nothing
end

"""
    get_auth_headers(creds::XnatCredentials) -> Vector{Pair{String, String}}

Generates HTTP Basic Auth headers using `base64(alias:secret)`.
"""
function get_auth_headers(creds::XnatCredentials)::Vector{Pair{String, String}}
    token = Base64.base64encode("$(creds.alias):$(creds.secret)")
    return [
        "Authorization" => "Basic $token",
        "Accept" => "application/json, text/plain, */*"
    ]
end

"""
    get_session_headers(creds::XnatCredentials) -> Tuple{Vector{Pair{String, String}}, Bool}

Returns cached `Cookie: JSESSIONID=...` headers if an active session cookie exists
(preventing repeated Tomcat session creation), otherwise Basic auth headers.
Second tuple element indicates whether a cached JSESSIONID cookie was used.
"""
function get_session_headers(creds::XnatCredentials)::Tuple{Vector{Pair{String, String}}, Bool}
    key = _creds_cache_key(creds)
    jsess = lock(_jsession_lock) do
        ckey, val, ts = _cached_jsession[]
        (ckey == key && !isempty(val) && (time() - ts) < 600.0) ? val : ""
    end
    if !isempty(jsess)
        return ([
            "Cookie" => "JSESSIONID=$jsess",
            "Accept" => "application/json, text/plain, */*"
        ], true)
    end
    return (get_auth_headers(creds), false)
end

function _format_401_message(body::AbstractString)::String
    bl = lowercase(body)
    if occursin("maximum number of user sessions", bl) || occursin("locked", bl)
        return "Token expired/invalid, max XNAT sessions open, or account temporarily locked (HTTP 401)"
    end
    return "Token expired or unauthorized (HTTP 401)"
end

"""
    validate_credentials(creds::XnatCredentials; timeout::Float64=12.0) -> Tuple{Bool, String}

Directly pings the XNAT server to verify the token is active using an isolated Downloader
with curl fallback and caches the returned JSESSIONID for subsequent REST calls.
"""
function validate_credentials(creds::XnatCredentials; timeout::Float64=12.0)::Tuple{Bool, String}
    if isempty(creds.server_url) || isempty(creds.alias) || isempty(creds.secret)
        return (false, "Missing server URL or token credentials")
    end

    clear_jsession_cache!()
    js_headers = [
        "Authorization" => "Basic $(Base64.base64encode("$(creds.alias):$(creds.secret)"))",
        "Accept" => "text/plain, */*"
    ]

    # 1. Primary check: /data/JSESSION (standard XNAT session endpoint, returns 200 + JSESSIONID)
    jsession_url = "$(creds.server_url)/data/JSESSION"
    try
        status, body, hdrs = _auth_request_with_fallback(jsession_url, "GET", js_headers, timeout)
        if status == 200
            jsess = _extract_jsession_from_headers(hdrs)
            isempty(jsess) && (jsess = strip(body))
            if !isempty(jsess) && !occursin('<', jsess) && length(jsess) < 128
                _store_jsession!(creds, jsess)
            end
            return (true, "Token valid")
        elseif status == 401
            _trip_auth_401_backoff!(creds)
            return (false, _format_401_message(body))
        end
    catch
    end

    # 2. Secondary check: /data/projects?format=json
    proj_url = "$(creds.server_url)/data/projects?format=json"
    proj_headers = [
        "Authorization" => "Basic $(Base64.base64encode("$(creds.alias):$(creds.secret)"))",
        "Accept" => "application/json, */*"
    ]
    try
        status, body, hdrs = _auth_request_with_fallback(proj_url, "GET", proj_headers, timeout)
        if status == 200
            jsess = _extract_jsession_from_headers(hdrs)
            !isempty(jsess) && _store_jsession!(creds, jsess)
            return (true, "Token valid")
        elseif status == 401
            _trip_auth_401_backoff!(creds)
            return (false, _format_401_message(body))
        elseif status == 403
            return (false, "Access forbidden (HTTP 403)")
        else
            return (false, "Server returned HTTP $status")
        end
    catch e
        return (false, "Connection error: $(sprint(showerror, e))")
    end
end

"""
    issue_token_from_userpass(server_url, username, password; timeout::Float64=10.0) -> Tuple{Union{XnatCredentials, Nothing}, String}

Contacts XNAT `POST /data/services/tokens/issue` using standard credentials to request
a fresh 24-hour Alias and Secret Token. Automatically persists the resulting credentials.
"""
function issue_token_from_userpass(
    server_url::AbstractString,
    username::AbstractString,
    password::AbstractString;
    timeout::Float64=10.0
)::Tuple{Union{XnatCredentials, Nothing}, String}
    clean_url = String(rstrip(strip(server_url), '/'))
    user_str = String(strip(username))
    pass_str = String(strip(password))
    if isempty(clean_url) || isempty(user_str) || isempty(pass_str)
        return (nothing, "Server URL, username, and password are required")
    end

    issue_url = "$clean_url/data/services/tokens/issue"
    basic_token = Base64.base64encode("$user_str:$pass_str")
    headers = [
        "Authorization" => "Basic $basic_token",
        "Accept" => "application/json"
    ]

    try
        status, body, hdrs = _auth_request_with_fallback(issue_url, "POST", headers, Float64(max(timeout, 15.0)))
        if status != 200
            return (nothing, status == 401 ? _format_401_message(body) : "Failed to issue token: HTTP $status")
        end

        data = JSON.parse(body)
        alias = get(data, "alias", "")
        secret = get(data, "secret", "")
        # estimatedExpirationTime is in milliseconds from issue
        exp_ms = get(data, "estimatedExpirationTime", 86400000.0)
        exp_sec = Float64(exp_ms) / 1000.0

        if isempty(alias) || isempty(secret)
            return (nothing, "Server did not return alias and secret tokens")
        end

        now_t = time()
        creds = XnatCredentials(
            server_url = clean_url,
            alias = String(alias),
            secret = String(secret),
            issued_at = now_t,
            expires_at = now_t + exp_sec,
            username = user_str
        )
        save_cached_credentials(creds)
        jsess = _extract_jsession_from_headers(hdrs)
        !isempty(jsess) && _store_jsession!(creds, jsess)
        return (creds, "Token issued successfully (valid for $(round(exp_sec/3600, digits=1)) hours)")
    catch e
        return (nothing, "Connection error: $(sprint(showerror, e))")
    end
end

"""
    auto_verify_credentials(; timeout::Float64=5.0) -> Tuple{Bool, Union{XnatCredentials, Nothing}, String}

Executes the "verify-first" check:
1. Loads cached credentials from disk if present.
2. If present, tests them against XNAT.
3. If valid, returns `(true, creds, "Valid")`.
4. If missing or invalid, returns `(false, creds_or_nothing, reason)`.
"""
function auto_verify_credentials(; timeout::Float64=12.0)::Tuple{Bool, Union{XnatCredentials, Nothing}, String}
    creds = load_cached_credentials()
    if creds === nothing
        return (false, nothing, "No stored credentials found")
    end

    # Check local expiration first
    if !is_token_valid_locally(creds)
        clear_cached_credentials()
        return (false, nothing, "Token has expired locally (>24h since first provided)")
    end

    ok, msg = validate_credentials(creds; timeout=timeout)
    if ok
        return (true, creds, "Authenticated")
    else
        if occursin("401", msg) && !occursin("max XNAT sessions", msg) && !occursin("locked", msg)
            clear_cached_credentials()
        end
        return (false, creds, msg)
    end
end

end # module XnatAuth

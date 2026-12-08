module NeatConfig

using TOML

export get_config, reload_config!, write_default_config

"""
NeatConfig manages the NEAT hyperparameters.

The built-in defaults (tuned for XOR) are used unless a `neat_config.toml` exists in the
current working directory; values found there override the defaults section by section.
The configuration is read once and cached; call [`reload_config!`](@ref) after editing the file.
"""
const CONFIG_FILENAME = "neat_config.toml"

"""
    DEFAULT_CONFIG :: Dict{String,Any}

Default settings for training, mutation, crossover, speciation and the training data set.
"""
const DEFAULT_CONFIG = Dict{String,Any}(
    "train_param" => Dict{String,Any}(
        "pop_size" => 300,
        "n_generations" => 200,
        "input_size" => 2,
        "output_size" => 1,
        "speciation_threshold" => 4.0,
        "elite_frac" => 0.1,
    ),
    "mutation" => Dict{String,Any}(
        "node_add_prob" => 0.03,
        "add_connection_prob" => 0.3,
        "sigma" => 0.06,
        "perturb_chance" => 0.96,
        "max_attempts" => 50,
    ),
    "crossover" => Dict{String,Any}("disable_chance" => 0.75),
    "speciation" => Dict{String,Any}("c1" => 0.5, "c2" => 0.5, "c3" => 3.0),
    "data" => Dict{String,Any}("training_data" => "XOR_DATA"),
)

const _config = Ref{Union{Nothing,Dict{String,Any}}}(nothing)

_default_toml_path() = joinpath(pwd(), CONFIG_FILENAME)

# A TOML value like `4` should still work where the default is a Float64 (`4.0`).
_coerce(default, value) = default isa AbstractFloat && value isa Integer ? Float64(value) : value

"""
    get_config() -> Dict{String,Any}

Return the active configuration. It is loaded on first use and cached afterwards.
"""
function get_config()
    cfg = _config[]
    return cfg === nothing ? reload_config!() : cfg
end

"""
    reload_config!(path = joinpath(pwd(), "neat_config.toml")) -> Dict{String,Any}

Rebuild the configuration from the defaults and, if `path` exists, the values in that TOML file.
"""
function reload_config!(path::AbstractString=_default_toml_path())
    cfg = deepcopy(DEFAULT_CONFIG)
    if isfile(path)
        for (section, values) in TOML.parsefile(path)
            target = get!(cfg, section, Dict{String,Any}())
            for (key, value) in values
                target[key] = _coerce(get(target, key, nothing), value)
            end
        end
        @info "NeatConfig: using settings from $(path)"
    end
    return _config[] = cfg
end

"""
    write_default_config(path = joinpath(pwd(), "neat_config.toml"))

Write the default configuration to `path` as a starting point for your own settings.
"""
function write_default_config(path::AbstractString=_default_toml_path())
    open(path, "w") do io
        TOML.print(io, DEFAULT_CONFIG; sorted=true)
    end
    return path
end

end # module NeatConfig

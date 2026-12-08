using Test
using Neat

@testset "NeatConfig" begin
    mktempdir() do dir
        cd(dir) do
            # Loading the package or reading the config must not create files
            cfg = reload_config!()
            @test isempty(readdir(dir))
            @test cfg["train_param"]["pop_size"] == Neat.NeatConfig.DEFAULT_CONFIG["train_param"]["pop_size"]
            @test get_config() === cfg  # cached

            # A config file overrides single values and keeps the other defaults
            write("neat_config.toml", "[train_param]\npop_size = 42\nspeciation_threshold = 3\n")
            cfg = reload_config!()
            @test cfg["train_param"]["pop_size"] == 42
            @test cfg["train_param"]["speciation_threshold"] === 3.0  # integer coerced to Float64
            @test cfg["mutation"]["sigma"] == Neat.NeatConfig.DEFAULT_CONFIG["mutation"]["sigma"]

            path = write_default_config(joinpath(dir, "defaults.toml"))
            @test isfile(path)
        end
    end
    reload_config!()  # back to the configuration of the test run
end

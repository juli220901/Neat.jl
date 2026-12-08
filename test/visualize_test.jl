using Test
using Neat.Visualize: plot_fitness_history, visualize_genome
using Neat
using Neat.Types: Genome, Node, Connection

@testset "Visualize.plot_fitness_history tests" begin
    # Test with empty history: should produce a plot and save an empty-line graph
    empty_hist = Float64[]
    empty_file = "test_empty_fitness.png"
    p_empty = plot_fitness_history(empty_hist; filename=empty_file)
    @test isfile(empty_file)
    rm(empty_file; force=true)

    # Test with a sample history
    sample_hist = [0.2, 0.4, 0.6, 0.8, 1.0]
    sample_file = "test_sample_fitness.png"
    p_sample = plot_fitness_history(sample_hist; filename=sample_file)
    @test isfile(sample_file)
    # Verify the plotted data matches the input history
    series = p_sample.series_list[1]
    @test length(series[:x]) == length(sample_hist)
    @test length(series[:y]) == length(sample_hist)
    @test series[:y] == sample_hist
    rm(sample_file; force=true)
end

@testset "Visualize.visualize_genome tests" begin
    nodes = Dict(1 => Node(1, :input), 2 => Node(2, :input), 3 => Node(3, :output), 4 => Node(4, :hidden))
    connections = Dict(
        (1, 4) => Connection(1, 4, 0.8, true, 1),
        (4, 3) => Connection(4, 3, -1.2, true, 2),
        (2, 3) => Connection(2, 3, 0.4, true, 3),
        (1, 3) => Connection(1, 3, 0.5, false, 4),  # disabled
    )
    genome = Genome(1, nodes, connections, 0.0, 0.0)

    layers = Neat.Visualize.node_layers(genome)
    @test layers[1] == 0 && layers[2] == 0
    @test layers[4] == 1
    @test layers[3] == 2

    for show_disabled in (false, true)
        file = "test_genome.png"
        visualize_genome(genome; filename=file, show_disabled=show_disabled)
        @test isfile(file)
        rm(file; force=true)
    end
end

using Test
using Neat.NeatTrain: train
using Neat.Types: Genome

@testset "NeatTrain.train tests" begin
    # Test zero generations: should return initial population and empty history
    pop_size = 5
    gens = 0
    population, history = train(pop_size=pop_size, n_generations=gens, ds_name="XOR_DATA", verbose=false)
    @test length(population) == pop_size
    @test isa(population, Vector{Genome})
    @test history == Float64[]

    # Test one generation evolution: history length matches n_generations
    pop_size2 = 4
    gens2 = 1
    population2, history2 = train(pop_size=pop_size2, n_generations=gens2, ds_name="XOR_DATA", verbose=false)
    @test length(population2) == pop_size2
    @test length(history2) == gens2
    @test isa(history2[1], Float64)

    # Test that each genome has an assigned fitness
    @test all(g -> isa(g.fitness, Float64), population2)

    # With elitism for every species, the best fitness never gets worse between generations
    _, history3 = train(pop_size=30, n_generations=15, ds_name="XOR_DATA", verbose=false, elitism_min_species_size=1)
    @test all(diff(history3) .>= -1e-12)

    # Early stopping
    _, history4 = train(pop_size=10, n_generations=50, ds_name="XOR_DATA", verbose=false, target_fitness=-10.0)
    @test length(history4) == 1
end

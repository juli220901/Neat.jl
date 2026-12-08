using Test
using Neat
using Neat: Genome, select_elites

struct MockGenome
    adjusted_fitness::Float64
end

@testset "Speciation" begin

    @testset "compatibility_distance" begin
        g1 = create_genome(2, 1)
        g2 = create_genome(2, 1)

        d = compatibility_distance(g1, g2)
        @test isa(d, Float64)
        @test d ≥ 0
    end

    @testset "assign_species!" begin
        pop = [create_genome(2, 1) for _ in 1:4]
        for g in pop
            g.fitness = evaluate_fitness(g)
        end

        species_list = Vector{Vector{Genome}}()
        assign_species!(pop, species_list; speciation_threshold=3.0)

        @test sum(length.(species_list)) == length(pop)
        @test all(length(s) > 0 for s in species_list)
    end

    @testset "adjust_fitness!" begin
        pop = [create_genome(2, 1) for _ in 1:3]
        pop[1].fitness = -1.0
        pop[2].fitness = -0.5
        pop[3].fitness = -0.2

        species_list = [[pop[1], pop[2]], [pop[3]]]
        adjust_fitness!(species_list)

        # Shifted so the worst genome sits at 0, then divided by species size
        @test pop[1].adjusted_fitness ≈ 0.0
        @test pop[2].adjusted_fitness ≈ 0.25
        @test pop[3].adjusted_fitness ≈ 0.8
        @test all(g.adjusted_fitness >= 0 for g in pop)
    end

    @testset "compute_offspring_counts" begin
        g1 = create_genome(2, 1)
        g2 = create_genome(2, 1)
        g3 = create_genome(2, 1)
        g1.fitness = 2.0
        g2.fitness = 2.0
        g3.fitness = 6.0

        species_list = [[g1, g2], [g3]]
        adjust_fitness!(species_list)

        counts = compute_offspring_counts(species_list, 10)
        @test length(counts) == 2
        @test sum(counts) == 10
        @test counts[2] > counts[1]  # more fit species gets more offspring
    end

    @testset "compute_offspring_counts with negative fitness" begin
        # Fitness is a negative error: the species closer to 0 is the better one
        good = [create_genome(2, 1) for _ in 1:5]
        bad = [create_genome(2, 1) for _ in 1:5]
        foreach(g -> g.fitness = -0.1, good)
        foreach(g -> g.fitness = -0.9, bad)

        species_list = [bad, good]
        adjust_fitness!(species_list)
        counts = compute_offspring_counts(species_list, 20)

        @test sum(counts) == 20
        @test all(>=(0), counts)
        @test counts[2] > counts[1]
    end

    @testset "compute_offspring_counts with equal fitness" begin
        species_list = [[create_genome(2, 1)] for _ in 1:3]
        foreach(s -> s[1].fitness = -0.5, species_list)
        adjust_fitness!(species_list)
        counts = compute_offspring_counts(species_list, 10)
        @test sum(counts) == 10
        @test maximum(counts) - minimum(counts) <= 1
    end

    @testset "select_elites tests" begin
        # Create a species with known adjusted fitness values
        species = [
            MockGenome(0.9),
            MockGenome(0.3),
            MockGenome(0.7),
            MockGenome(0.5),
            MockGenome(0.8)
        ]
    
        elite_frac = 0.4  # Should select top 2 genomes (ceil(5 * 0.4) = 2)
        elites = select_elites(species, elite_frac)
    
        @test length(elites) == 2
        @test elites[1].adjusted_fitness ≥ elites[2].adjusted_fitness
        @test all(e.adjusted_fitness ≥ 0.7 for e in elites)
    
        # Edge case: elite fraction small but ensures at least one elite
        elites_one = select_elites(species, 0.01)
        @test length(elites_one) == 1
        @test elites_one[1].adjusted_fitness == maximum(g.adjusted_fitness for g in species)
    end
end
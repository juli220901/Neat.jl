module NeatTrain

using Random
using ..NeatConfig: get_config
using ..Types
using ..CreateGenome
using ..Fitness: evaluate_fitness
using ..Population
using ..Speciation
using ..Mutation: mutate
using ..Crossover: crossover
using ..Visualize: plot_fitness_history, visualize_genome

export train

"""
    train(; kwargs...) -> (population::Vector{Genome}, best_fitness_history::Vector{Float64})

Run the NEAT evolutionary loop and return the final population together with the best
fitness of every generation.

Every hyperparameter defaults to the active configuration (see [`get_config`](@ref)).

# Keyword Arguments
- `pop_size`              : Number of genomes per generation.
- `n_generations`         : Maximum number of generations.
- `input_size`            : Number of input neurons.
- `output_size`           : Number of output neurons.
- `speciation_threshold`  : Compatibility distance up to which a genome joins a species.
- `elite_frac`            : Fraction of each species that is allowed to reproduce.
- `perturb_chance`        : Probability of a small weight perturbation instead of a new weight.
- `sigma`                 : Standard deviation of weight perturbations.
- `add_connection_prob`   : Probability of trying to add a connection.
- `node_add_prob`         : Probability of adding a hidden node.
- `max_attempts`          : Attempts when searching for a new connection.
- `c1`, `c2`, `c3`        : Weights of excess genes, disjoint genes and weight difference in the compatibility distance.
- `ds_name`               : Training data set, `"XOR_DATA"` or `"PARITY3_DATA"`.
- `target_fitness`        : Stop early once the best fitness reaches this value (`nothing` = never).
- `verbose`               : Print the best fitness of every generation.
- `save_plots`            : Save `fitness_history.png` and `best_genome.png` in the working directory.
- `elitism_min_species_size` : Species with at least this many members pass their champion on unchanged
                            (5 as in the NEAT paper). With 1, the best fitness can never decrease, but a
                            degenerate early champion can block progress.

# Each generation
1. Evaluate the fitness of every genome.
2. Group genomes into species and apply fitness sharing.
3. Split the next population among species in proportion to their shared fitness.
4. Copy the champion of each sufficiently large species unchanged into the next generation
   (elitism), then fill the rest of the species' share with mutated offspring of its best members.
"""
function train(;
    pop_size::Int=get_config()["train_param"]["pop_size"],
    n_generations::Int=get_config()["train_param"]["n_generations"],
    input_size::Int=get_config()["train_param"]["input_size"],
    output_size::Int=get_config()["train_param"]["output_size"],
    speciation_threshold::Float64=get_config()["train_param"]["speciation_threshold"],
    elite_frac::Float64=get_config()["train_param"]["elite_frac"],
    perturb_chance::Float64=get_config()["mutation"]["perturb_chance"],
    sigma::Float64=get_config()["mutation"]["sigma"],
    add_connection_prob::Float64=get_config()["mutation"]["add_connection_prob"],
    node_add_prob::Float64=get_config()["mutation"]["node_add_prob"],
    max_attempts::Int=get_config()["mutation"]["max_attempts"],
    c1::Float64=get_config()["speciation"]["c1"],
    c2::Float64=get_config()["speciation"]["c2"],
    c3::Float64=get_config()["speciation"]["c3"],
    ds_name::String=get_config()["data"]["training_data"],
    target_fitness::Union{Nothing,Float64}=nothing,
    verbose::Bool=true,
    save_plots::Bool=false,
    elitism_min_species_size::Real=5,
)
    population = initialize_population(pop_size, input_size, output_size)
    best_fitness_history = Float64[]

    for generation in 1:n_generations
        for genome in population
            genome.fitness = evaluate_fitness(genome; ds_name=ds_name)
        end

        best_fitness = maximum(g -> g.fitness, population)
        push!(best_fitness_history, best_fitness)
        verbose && println("Generation $generation: best fitness = $(round(best_fitness; digits=4))")

        if target_fitness !== nothing && best_fitness >= target_fitness
            verbose && println("Target fitness reached after $generation generations.")
            break
        end

        species_list = Vector{Vector{Genome}}()
        assign_species!(population, species_list; speciation_threshold=speciation_threshold, c1=c1, c2=c2, c3=c3)
        adjust_fitness!(species_list)
        offspring_counts = compute_offspring_counts(species_list, pop_size)

        # Never lose the overall best genome: its species keeps at least one slot for it
        best_species = findfirst(s -> any(g -> g.fitness == best_fitness, s), species_list)
        if offspring_counts[best_species] == 0
            offspring_counts[argmax(offspring_counts)] -= 1
            offspring_counts[best_species] = 1
        end

        new_population = Genome[]
        for (species, count) in zip(species_list, offspring_counts)
            (isempty(species) || count == 0) && continue

            # Elitism (as in the NEAT paper): the champion of every species with at least
            # `elitism_min_species_size` members survives unchanged
            n_children = count
            if length(species) >= elitism_min_species_size
                champion = argmax(g -> g.fitness, species)
                push!(new_population, Genome(next_genome_id(), copy(champion.nodes), copy(champion.connections), 0.0, 0.0))
                n_children -= 1
            end

            # Only the best members of a species reproduce (all of them if that would be fewer than two)
            elites = select_elites(species, elite_frac)
            mating_pool = length(elites) >= 2 ? elites : species

            for _ in 1:n_children
                parent1, parent2 = rand(mating_pool, 2)
                child = crossover(parent1, parent2)
                mutate(
                    child;
                    perturb_chance=perturb_chance,
                    sigma=sigma,
                    add_connection_prob=add_connection_prob,
                    node_add_prob=node_add_prob,
                    max_attempts=max_attempts,
                )
                push!(new_population, child)
            end
        end
        population = new_population
    end

    # Final evaluation, so the returned population carries up-to-date fitness values
    for genome in population
        genome.fitness = evaluate_fitness(genome; ds_name=ds_name)
    end

    if save_plots
        plot_fitness_history(best_fitness_history; filename="fitness_history.png")
        visualize_genome(argmax(g -> g.fitness, population); filename="best_genome.png", title="Best genome")
    end

    return population, best_fitness_history
end

end # module NeatTrain

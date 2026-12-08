module Speciation

using ..Types
using Random
using ..NeatConfig: get_config

export compatibility_distance
export assign_species!
export adjust_fitness!
export compute_offspring_counts
export select_elites

"""
    compatibility_distance(g1::Genome, g2::Genome; c1::Union{Float64,Missing}=missing, c2::Union{Float64,Missing}=missing, c3::Union{Float64,Missing}=missing) -> Float64

Compute the NEAT compatibility distance between two genomes:

    δ = (c1 * E / N) + (c2 * D / N) + (c3 * W)

where
- `E` is the number of excess genes,
- `D` is the number of disjoint genes,
- `W` is the average weight difference of matching genes,
- `N` is the number of genes in the larger genome (treated as 1 if small for stability).

If any of `c1`, `c2`, or `c3` is not defined, its value is loaded from the speciation section of the configuration.

# Arguments
- `g1`, `g2` : The two `Genome` instances to compare.
- `c1` : Coefficient for excess genes.
- `c2` : Coefficient for disjoint genes.
- `c3` : Coefficient for average weight differences.

# Returns
- `Float64` : The compatibility distance (lower means more similar).
"""
function compatibility_distance(g1::Genome, g2::Genome;
    c1::Float64                  = get_config()["speciation"]["c1"],
    c2::Float64                  = get_config()["speciation"]["c2"],
    c3::Float64                  = get_config()["speciation"]["c3"],
    )


    # Build lookup tables for connections in each genome
    conns1 = Dict(c.innovation_number => c for c in values(g1.connections))
    conns2 = Dict(c.innovation_number => c for c in values(g2.connections))

    # Collect innovation numbers
    innovs1 = keys(conns1)
    innovs2 = keys(conns2)
    all_innovs = union(innovs1, innovs2)

    # Determine the highest innovation number in each genome
    max_innov1 = isempty(innovs1) ? 0 : maximum(innovs1)
    max_innov2 = isempty(innovs2) ? 0 : maximum(innovs2)

    # Initialize distance components
    D = 0       # Disjoint gene count
    E = 0       # Excess gene count
    W = 0.0     # Sum of weight differences for matching genes
    M = 0       # Count of matching genes

    # Iterate through all innovation numbers seen in either genome
    for innov in all_innovs
        c1_conn = get(conns1, innov, nothing)
        c2_conn = get(conns2, innov, nothing)

        if c1_conn !== nothing && c2_conn !== nothing
            # Matching gene
            W += abs(c1_conn.weight - c2_conn.weight)
            M += 1
        elseif innov <= max_innov1 && innov <= max_innov2
            # Disjoint gene
            D += 1
        else
            # Excess gene
            E += 1
        end
    end

    # Compute average weight difference
    avg_weight_diff = M > 0 ? W / M : 0.0

    # Normalize by the size of the larger genome
    N = max(length(conns1), length(conns2))
    N = N < 20 ? 1 : N

    return (c1 * E / N) + (c2 * D / N) + (c3 * avg_weight_diff)
end

"""
    assign_species!(population::Vector{Genome}, species_list::Vector{Vector{Genome}}; speciation_threshold::Union{Float64,Missing}=missing, c1::Union{Float64,Missing}=missing, c2::Union{Float64,Missing}=missing, c3::Union{Float64,Missing}=missing)

Divide a population of genomes into species based on compatibility distance.

For each genome (in random order), compute its distance to the representative of each existing species (the first member). If the smallest distance is ≤ `speciation_threshold`, add it to that species; otherwise, start a new species with this genome as its representative.

If `speciation_threshold`, `c1`, `c2`, or `c3` is `missing`, the corresponding value is loaded from the training parameters in the configuration.

# Arguments
- `population` : Vector of genomes to classify.
- `species_list` : Vector of species (each a vector of genomes) to populate.
- `speciation_threshold` : Maximum compatibility distance to join an existing species.
- `c1`, `c2`, `c3` : Coefficients forwarded to `compatibility_distance`.

# Side Effects
- Clears and reassigns `species_list` in-place.
"""
function assign_species!(
    population::Vector{Genome},
    species_list::Vector{Vector{Genome}};
    speciation_threshold::Float64 = get_config()["train_param"]["speciation_threshold"],
    c1::Float64                  = get_config()["speciation"]["c1"],
    c2::Float64                  = get_config()["speciation"]["c2"],
    c3::Float64                  = get_config()["speciation"]["c3"],
)

    empty!(species_list)
    shuffle!(population)

    reps = Genome[]  # current representatives

    for g in population
        if isempty(reps)
            push!(species_list, [g])
            push!(reps, g)
            continue
        end

        # Compute distances to each representative
        dists = [compatibility_distance(g, rep; c1=c1, c2=c2, c3=c3) for rep in reps]
        idx = argmin(dists)

        if dists[idx] <= speciation_threshold
            push!(species_list[idx], g)
        else
            push!(species_list, [g])
            push!(reps, g)
        end
    end
end

"""
    adjust_fitness!(species_list::Vector{Vector{Genome}})

Applies fitness sharing to scale each genome’s fitness relative to its species size.

Fitness sharing as in NEAT: each genome's fitness is divided by the size of its species,
so that large species cannot take over the population.

Sharing only works for non-negative values (dividing a negative fitness by a large species
size would *raise* it). The fitness used here is a negative error, so it is first shifted
so that the worst genome of the population sits at zero.

# Arguments
- `species_list` : A vector of species (each a vector of genomes).

# Side Effects
- Sets each genome’s `adjusted_fitness` to `(fitness - worst_fitness) / species_size`.
"""
function adjust_fitness!(species_list::Vector{Vector{Genome}})
    all(isempty, species_list) && return nothing
    worst = minimum(g.fitness for species in species_list for g in species)
    for species in species_list
        s_size = length(species)
        for genome in species
            genome.adjusted_fitness = (genome.fitness - worst) / s_size
        end
    end
    return nothing
end

"""
    compute_offspring_counts(species_list::Vector{Vector{Genome}}, population_size::Int=300) -> Vector{Int}

Allocate the total number of offspring among species proportionally to their total adjusted fitness.

# Arguments
- `species_list` : List of species (each a vector of genomes).
- `population_size` : Total number of offspring to distribute.

# Returns
- A vector of integers indicating the offspring count for each species (in the same order).
"""
function compute_offspring_counts(species_list::Vector{Vector{Genome}}, population_size::Int=300)
    n = length(species_list)
    n == 0 && return Int[]

    species_totals = [max(0.0, sum(g.adjusted_fitness for g in s; init=0.0)) for s in species_list]
    total = sum(species_totals)

    # Equal shares if no species is better than another
    shares = total > 0 ? species_totals ./ total .* population_size : fill(population_size / n, n)

    # Largest-remainder rounding: counts are never negative and always sum to population_size
    counts = floor.(Int, shares)
    order = sortperm(shares .- counts; rev=true)
    for i in 1:(population_size - sum(counts))
        counts[order[i]] += 1
    end

    return counts
end

"""
    select_elites(species::Vector{T}, elite_frac::Float64) where {T}

Select the top-performing genomes in a species based on adjusted fitness.

# Arguments
- `species` : Vector of genomes (each with an `adjusted_fitness` field).
- `elite_frac` : Fraction of the species to keep as elites (e.g., 0.1 for 10%).

# Returns
- A vector of the top `ceil(elite_frac * length(species))` genomes, sorted by descending `adjusted_fitness`.
"""
function select_elites(species::Vector{T}, elite_frac::Float64) where {T}
    num_elites = max(1, ceil(Int, elite_frac * length(species)))
    sorted = sort(species, by = g -> g.adjusted_fitness, rev = true)
    return sorted[1:num_elites]
end

export select_elites

end

using Test
using Neat
using Neat.Innovation: get_split_node_id
using Neat.Mutation: add_node!

@testset "Innovation" begin
    @testset "same connection, same innovation number" begin
        reset_innovation_counter!()
        a = get_innovation_number(1, 3)
        b = get_innovation_number(2, 3)
        @test a != b
        @test get_innovation_number(1, 3) == a
    end

    @testset "reset clears all innovations" begin
        get_innovation_number(1, 3)
        get_innovation_number(2, 3)
        reset_innovation_counter!()
        @test get_innovation_number(2, 3) == 1
    end

    @testset "splitting the same connection gives the same node id" begin
        reset_innovation_counter!()
        id_a = get_split_node_id(1, 3, Set([1, 2, 3]))
        id_b = get_split_node_id(1, 3, Set([1, 2, 3]))
        id_c = get_split_node_id(2, 3, Set([1, 2, 3]))
        @test id_a == id_b
        @test id_c != id_a
        @test id_a > 3 && id_c > 3

        # A genome that already has that node gets a fresh id
        @test get_split_node_id(1, 3, Set([1, 2, 3, id_a])) ∉ (id_a, id_c)
    end

    @testset "hidden node ids mean the same thing across genomes" begin
        reset_innovation_counter!()
        g1 = create_genome(2, 1)
        g2 = create_genome(2, 1)
        delete!(g1.connections, (2, 3))  # g1 can only split 1 → 3
        delete!(g2.connections, (1, 3))  # g2 can only split 2 → 3
        add_node!(g1)
        add_node!(g2)
        hidden1 = only(id for (id, n) in g1.nodes if n.nodetype == :hidden)
        hidden2 = only(id for (id, n) in g2.nodes if n.nodetype == :hidden)
        @test hidden1 != hidden2  # different splits must not share an id
    end
end

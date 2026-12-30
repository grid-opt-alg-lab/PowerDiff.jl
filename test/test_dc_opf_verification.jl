# Copyright 2026 Samuel Talkington and contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# FD verification of DC OPF sensitivities for cost (:cq, :cl), flow limit
# (:fmax), and susceptance (:b) parameters. Uses a 2-bus network for primal
# checks and case5 for dual (LMP) checks.
#
# Primal FD checks (θ, g, f) use a 2-bus network at 5% tolerance.
# LMP FD checks use case5 where the solver gives precise duals (10% tolerance).

using PowerDiff
using LinearAlgebra
using SparseArrays
using Test

import PowerDiff: kkt, flatten_variables, calc_kkt_jacobian_flowlimit

@testset "DC OPF Finite-Difference Verification" begin
    # Base 2-bus network setup (matches existing pattern from runtests.jl)
    n, m, k = 2, 1, 1
    A = sparse([1.0 -1.0])
    G_inc = sparse(reshape([1.0, 0.0], 2, 1))
    b_base = [-10.0]
    d = [0.0, 1.0]

    # Shared parameters
    fmax_base = [100.0]
    gmax = [10.0]
    gmin = [0.0]
    cl_base = [10.0]
    cq_base = [1.0]
    τ = 0.01

    delta = 1e-5
    # 5%: generous for single-DOF 2-bus network; absorbs Ipopt barrier residuals
    primal_tol = 0.05

    function make_net(; b=b_base, fmax=fmax_base, cl=cl_base, cq=cq_base)
        DCNetwork(n, m, k, A, G_inc, b;
            fmax=fmax, gmax=gmax, gmin=gmin,
            cl=cl, cq=cq, ref_bus=1, tau=τ)
    end

    function solve_opf(net, demand=d)
        prob = DCOPFProblem(net, demand)
        sol = solve!(prob)
        return prob, sol
    end

    # Helper: compare analytical column vs finite difference for primal variables
    function check_primal(analytical_matrix, sol_base, sol_pert, extract_fn, col_idx)
        fd = (extract_fn(sol_pert) - extract_fn(sol_base)) / delta
        analytical_col = Matrix(analytical_matrix)[:, col_idx]
        if norm(fd) > 1e-10
            rel_err = norm(analytical_col - fd) / norm(fd)
            @test rel_err < primal_tol
        else
            @test norm(analytical_col) < 1e-6
        end
    end

    # =========================================================================
    # :cq (quadratic cost) — primal operands
    # =========================================================================
    @testset "w.r.t. :cq" begin
        net_base = make_net()
        prob_base, sol_base = solve_opf(net_base)

        cq_pert = copy(cq_base); cq_pert[1] += delta
        net_pert = make_net(cq=cq_pert)
        _, sol_pert = solve_opf(net_pert)

        dva_dcq = calc_sensitivity(prob_base, :va, :cq)
        dpg_dcq = calc_sensitivity(prob_base, :pg, :cq)
        df_dcq  = calc_sensitivity(prob_base, :f, :cq)

        check_primal(dva_dcq, sol_base, sol_pert, s -> s.va, 1)
        check_primal(dpg_dcq, sol_base, sol_pert, s -> s.pg, 1)
        check_primal(df_dcq, sol_base, sol_pert, s -> s.f, 1)
    end

    # =========================================================================
    # :fmax (flow limits) — use reduced demand so fmax=0.8 is feasible
    # =========================================================================
    @testset "w.r.t. :fmax" begin
        d_fmax = [0.0, 0.5]  # Demand within flow limit
        net_base = make_net(fmax=[0.8])
        prob_base, sol_base = solve_opf(net_base, d_fmax)

        fmax_pert = [0.8 + delta]
        net_pert = make_net(fmax=fmax_pert)
        _, sol_pert = solve_opf(net_pert, d_fmax)

        dva_dfmax = calc_sensitivity(prob_base, :va, :fmax)
        dpg_dfmax = calc_sensitivity(prob_base, :pg, :fmax)
        df_dfmax  = calc_sensitivity(prob_base, :f, :fmax)

        check_primal(dva_dfmax, sol_base, sol_pert, s -> s.va, 1)
        check_primal(dpg_dfmax, sol_base, sol_pert, s -> s.pg, 1)
        check_primal(df_dfmax, sol_base, sol_pert, s -> s.f, 1)

        # The 2-bus case above is interior (f = 0.5, fmax = 0.8), so λ_lb = 0
        # and ∂K_λlb/∂fmax is never exercised. Reverse line 2 (3→1) so the
        # transfer from bus 1 to bus 3 sits on the lower limit.
        @testset "lower-limit binding" begin
            A_lb = sparse([
                 1.0  -1.0   0.0;   # line 1: 1→2
                -1.0   0.0   1.0;   # line 2: 3→1 (binds at f = -fmax)
                 0.0   1.0  -1.0    # line 3: 2→3
            ])
            G_lb = sparse([
                1.0  0.0;
                0.0  1.0;
                0.0  0.0
            ])
            fmax_lb = [10.0, 0.5, 10.0]
            d_lb = [0.0, 0.0, 1.0]
            mknet_lb(fmax) = DCNetwork(3, 3, 2, A_lb, G_lb, [-10.0, -10.0, -10.0];
                fmax=fmax, gmax=[2.0, 2.0], gmin=[0.0, 0.0],
                cl=[6.0, 30.0], cq=[0.0, 0.0], ref_bus=1, tau=0.0)

            net_lb = mknet_lb(fmax_lb)
            prob_lb, sol_lb = solve_opf(net_lb, d_lb)

            @test sol_lb.f[2] ≈ -fmax_lb[2] atol=1e-6
            @test sol_lb.lam_lb[2] > 1.0

            fmax_lb_pert = copy(fmax_lb)
            fmax_lb_pert[2] += delta
            _, sol_lb_pert = solve_opf(mknet_lb(fmax_lb_pert), d_lb)

            check_primal(calc_sensitivity(prob_lb, :va, :fmax), sol_lb, sol_lb_pert, s -> s.va, 2)
            check_primal(calc_sensitivity(prob_lb, :pg, :fmax), sol_lb, sol_lb_pert, s -> s.pg, 2)
            check_primal(calc_sensitivity(prob_lb, :f, :fmax),  sol_lb, sol_lb_pert, s -> s.f, 2)

            # Residual Jacobian ∂K/∂fmax at fixed z: K_λlb = λ_lb ∘ (f + fmax)
            # so the λ_lb block is +diag(λ_lb), not -diag(λ_lb).
            z = flatten_variables(sol_lb, prob_lb)
            _, idx = kkt_layout(prob_lb)
            e, h = 2, 1e-6
            fmax_h = copy(fmax_lb)
            fmax_h[e] += h
            fd_K = (kkt(z, mknet_lb(fmax_h), d_lb) .- kkt(z, net_lb, d_lb)) ./ h
            J_fmax = calc_kkt_jacobian_flowlimit(prob_lb, sol_lb)
            @test J_fmax[idx.lam_lb[e], e] ≈ sol_lb.lam_lb[e]
            @test fd_K[idx.lam_lb[e]] ≈ sol_lb.lam_lb[e] atol=1e-4
            @test J_fmax[idx.lam_lb[e], e] ≈ fd_K[idx.lam_lb[e]] atol=1e-4
        end
    end

    # =========================================================================
    # :b (susceptances) — primal operands
    # =========================================================================
    @testset "w.r.t. :b" begin
        net_base = make_net()
        prob_base, sol_base = solve_opf(net_base)

        b_pert = copy(b_base); b_pert[1] += delta
        net_pert = make_net(b=b_pert)
        _, sol_pert = solve_opf(net_pert)

        dva_db = calc_sensitivity(prob_base, :va, :b)
        dpg_db = calc_sensitivity(prob_base, :pg, :b)
        df_db  = calc_sensitivity(prob_base, :f, :b)

        check_primal(dva_db, sol_base, sol_pert, s -> s.va, 1)
        check_primal(dpg_db, sol_base, sol_pert, s -> s.pg, 1)
        check_primal(df_db, sol_base, sol_pert, s -> s.f, 1)
    end

    # =========================================================================
    # :cl (linear cost) — :va and :f operands (not covered by existing tests)
    # =========================================================================
    @testset ":va and :f w.r.t. :cl" begin
        net_base = make_net()
        prob_base, sol_base = solve_opf(net_base)

        dva_dcl = calc_sensitivity(prob_base, :va, :cl)
        df_dcl  = calc_sensitivity(prob_base, :f, :cl)

        cl_pert = copy(cl_base); cl_pert[1] += delta
        net_pert = make_net(cl=cl_pert)
        _, sol_pert = solve_opf(net_pert)

        check_primal(dva_dcl, sol_base, sol_pert, s -> s.va, 1)
        check_primal(df_dcl, sol_base, sol_pert, s -> s.f, 1)
    end
end

# =============================================================================
# LMP Finite-Difference Verification (case5)
#
# Uses case5 where the solver gives precise duals, unlike the degenerate
# 2-bus topology above. Follows the pattern from runtests.jl demand FD tests.
# =============================================================================
@testset "LMP Finite-Difference (case5)" begin
    net = load_test_case("case5.m")
    if isnothing(net)
        @info "Skipping LMP FD tests - PowerModels test data not found"
        @test_skip false
    else
        dc_net = DCNetwork(net)
        d = calc_demand_vector(net)
        delta = 1e-5
        # 10%: dual variables are sensitive to active-set changes near constraint boundaries
        lmp_tol = 0.10

        # Base solve
        prob_base = DCOPFProblem(dc_net, d)
        sol_base = solve!(prob_base)
        lmp_base = calc_lmp(sol_base, dc_net)

        # -----------------------------------------------------------------
        # LMP w.r.t. :d — perturb demand at a load bus
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :d" begin
            dlmp_dd = calc_sensitivity(prob_base, :lmp, :d)

            bus_idx = findfirst(d .> 0)
            if isnothing(bus_idx)
                bus_idx = 1
            end

            d_pert = copy(d)
            d_pert[bus_idx] += delta
            prob_pert = DCOPFProblem(dc_net, d_pert)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net)

            fd_lmp = (lmp_pert - lmp_base) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_dd)[:, bus_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

        # -----------------------------------------------------------------
        # LMP w.r.t. :sw — perturb a switching state
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :sw" begin
            dlmp_dsw = calc_sensitivity(prob_base, :lmp, :sw)

            # Perturb switching state of branch 1
            branch_idx = 1
            sw_pert = copy(dc_net.sw)
            sw_pert[branch_idx] -= delta

            # Rebuild DCNetwork with perturbed sw
            dc_net_pert = DCNetwork(net)
            dc_net_pert.sw .= sw_pert

            prob_pert = DCOPFProblem(dc_net_pert, d)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net_pert)

            # Negative perturbation, so fd = (base - pert) / delta
            fd_lmp = (lmp_base - lmp_pert) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_dsw)[:, branch_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

        # -----------------------------------------------------------------
        # LMP w.r.t. :cl — perturb linear cost of a marginal generator
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :cl" begin
            dlmp_dcl = calc_sensitivity(prob_base, :lmp, :cl)

            # Find a marginal generator (interior, not at bounds)
            gen_idx = findfirst(i ->
                sol_base.pg[i] > dc_net.gmin[i] + 0.01 &&
                sol_base.pg[i] < dc_net.gmax[i] - 0.01, 1:dc_net.k)
            @test !isnothing(gen_idx)

            dc_net_pert = deepcopy(dc_net)
            dc_net_pert.cl[gen_idx] += delta
            prob_pert = DCOPFProblem(dc_net_pert, d)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net_pert)

            fd_lmp = (lmp_pert - lmp_base) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_dcl)[:, gen_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

        # -----------------------------------------------------------------
        # LMP w.r.t. :cq — perturb quadratic cost of a marginal generator
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :cq" begin
            dlmp_dcq = calc_sensitivity(prob_base, :lmp, :cq)

            # Find a marginal generator (interior, not at bounds)
            gen_idx = findfirst(i ->
                sol_base.pg[i] > dc_net.gmin[i] + 0.01 &&
                sol_base.pg[i] < dc_net.gmax[i] - 0.01, 1:dc_net.k)
            @test !isnothing(gen_idx)

            dc_net_pert = deepcopy(dc_net)
            dc_net_pert.cq[gen_idx] += delta
            prob_pert = DCOPFProblem(dc_net_pert, d)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net_pert)

            fd_lmp = (lmp_pert - lmp_base) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_dcq)[:, gen_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

        # -----------------------------------------------------------------
        # LMP w.r.t. :fmax — perturb flow limit of a branch
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :fmax" begin
            dlmp_dfmax = calc_sensitivity(prob_base, :lmp, :fmax)

            # Pick the branch with the most binding flow constraint
            flow_ratio = abs.(sol_base.f) ./ dc_net.fmax
            branch_idx = argmax(flow_ratio)

            net_pert = load_test_case("case5.m")
            dc_net_pert = DCNetwork(net_pert)
            dc_net_pert.fmax[branch_idx] += delta
            prob_pert = DCOPFProblem(dc_net_pert, d)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net_pert)

            fd_lmp = (lmp_pert - lmp_base) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_dfmax)[:, branch_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

        # -----------------------------------------------------------------
        # LMP w.r.t. :b — perturb susceptance of a branch
        # -----------------------------------------------------------------
        @testset "LMP w.r.t. :b" begin
            dlmp_db = calc_sensitivity(prob_base, :lmp, :b)

            # Perturb susceptance of branch 1
            branch_idx = 1
            net_pert = load_test_case("case5.m")
            # Perturb the reactance to change susceptance: b = -x/(r² + x²)
            # Easier to rebuild DCNetwork with direct b perturbation
            dc_net_pert = DCNetwork(net_pert)
            dc_net_pert.b[branch_idx] += delta
            prob_pert = DCOPFProblem(dc_net_pert, d)
            sol_pert = solve!(prob_pert)
            lmp_pert = calc_lmp(sol_pert, dc_net_pert)

            fd_lmp = (lmp_pert - lmp_base) / delta
            if norm(fd_lmp) > 1e-10
                rel_err = norm(Matrix(dlmp_db)[:, branch_idx] - fd_lmp) / norm(fd_lmp)
                @test rel_err < lmp_tol
            end
        end

    end
end

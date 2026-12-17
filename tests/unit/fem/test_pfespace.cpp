// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "mfem.hpp"
#include "unit_tests.hpp"

#include <memory>

using namespace mfem;

#ifdef MFEM_USE_MPI

namespace
{

void SmoothField(const Vector &x, Vector &v)
{
   v(0) = 1.0 + sin(2.0*x(1)) + 0.3*x(0) + 0.5*x(2);
   v(1) = 2.0 - cos(3.0*x(0)) + 0.7*x(2)*x(1);
   v(2) = 0.4 + x(0)*x(1) + sin(x(2));
}

// Distribute the elements round-robin, so that most faces are shared.
ParMesh MakeScatteredParMesh(Mesh &serial_mesh)
{
   Array<int> partitioning(serial_mesh.GetNE());
   for (int e = 0; e < partitioning.Size(); e++)
   {
      partitioning[e] = e % Mpi::WorldSize();
   }
   return ParMesh(MPI_COMM_WORLD, serial_mesh, partitioning);
}

real_t GlobalMaxDifference(const Vector &x, const Vector &y)
{
   Vector diff(x);
   diff -= y;
   return GlobalLpNorm(infinity(), diff.Normlinf(), MPI_COMM_WORLD);
}

// Overwrite the shared entries of all ranks with those of the group masters.
Vector BroadcastFromMasters(ParFiniteElementSpace &fes, const Vector &x)
{
   Vector y(x);
   fes.GroupComm().Bcast<real_t>(y.HostReadWrite());
   return y;
}

} // namespace

TEST_CASE("ParFiniteElementSpace Shared Basis",
          "[Parallel][ParFiniteElementSpace]")
{
#ifdef MFEM_USE_SINGLE
   constexpr real_t tol = 1e-5;
#else
   constexpr real_t tol = 1e-12;
#endif

   const std::string mesh_name = GENERATE("escher", "fichera", "fichera-mixed");
   const bool nonconforming = GENERATE(false, true);
   const bool nedelec = GENERATE(false, true);
   const int order = GENERATE(1, 2, 3);
   const int vdim = GENERATE(1, 2);
   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   CAPTURE(mesh_name, nonconforming, nedelec, order, vdim, ordering);

   Mesh serial_mesh("../../data/" + mesh_name + ".mesh", 1, 1);
   if (nonconforming)
   {
      serial_mesh.EnsureNCMesh(true);
      Array<int> elements;
      for (int e = 0; e < serial_mesh.GetNE(); e += 3) { elements.Append(e); }
      serial_mesh.GeneralRefinement(elements);
   }
   ParMesh mesh = MakeScatteredParMesh(serial_mesh);

   const int dim = mesh.Dimension();
   std::unique_ptr<FiniteElementCollection> fec;
   if (nedelec) { fec.reset(new ND_FECollection(order, dim)); }
   else { fec.reset(new RT_FECollection(order - 1, dim)); }

   // Project a smooth field on each rank. The result represents the same field
   // on all ranks, but each rank uses its local basis.
   ParFiniteElementSpace scalar_fes(&mesh, fec.get());
   ParGridFunction scalar_gf(&scalar_fes);
   VectorFunctionCoefficient coeff(dim, SmoothField);
   scalar_gf.ProjectCoefficient(coeff);

   ParFiniteElementSpace fes(&mesh, fec.get(), vdim, ordering);
   Vector x(fes.GetVSize());
   for (int i = 0; i < scalar_gf.Size(); i++)
   {
      for (int vd = 0; vd < vdim; vd++)
      {
         x(fes.DofToVDof(i, vd)) = (vd + 1.0) * scalar_gf(i);
      }
   }

   // In the shared basis, all ranks must have the same value for a shared DOF.
   Vector y(x);
   fes.LocalToSharedBasis(y);
   CHECK(GlobalMaxDifference(y, BroadcastFromMasters(fes, y)) < tol);

   // Make sure that the check above is not trivial, i.e. that the ranks disagree
   // without the transformation when it is expected to matter. This excludes the
   // lowest-order Nedelec spaces: their DOFs are on edges only, and the ranks
   // use the same local orientation for the edges of these NC meshes.
   const bool need_signs = fes.HaveDofSigns() && !fes.LocalDofsIncludeSigns();
   int changes_basis = need_signs || fes.SharedNDTriangleDofs();
   MPI_Allreduce(MPI_IN_PLACE, &changes_basis, 1, MPI_INT, MPI_MAX,
                 MPI_COMM_WORLD);
   if (!nedelec || order > 1)
   {
      const bool ranks_agree =
         GlobalMaxDifference(x, BroadcastFromMasters(fes, x)) < tol;
      CHECK(ranks_agree == !changes_basis);
   }

   fes.SharedToLocalBasis(y);
   CHECK(GlobalMaxDifference(x, y) < tol);
}

TEST_CASE("ParFiniteElementSpace Shared Triangle Orientations",
          "[Parallel][ParFiniteElementSpace]")
{
   if (Mpi::WorldSize() == 1) { return; }

   // This is a property of the mesh and the partitioning, and not of the space.
   // It ensures that "ParFiniteElementSpace Shared Basis" covers all possible
   // transformations of the Nedelec DOFs.
   Mesh serial_mesh("../../data/escher.mesh", 1, 1);
   ParMesh mesh = MakeScatteredParMesh(serial_mesh);

   Array<int> count(6);
   count = 0;
   for (int gr = 1; gr < mesh.GetNGroups(); gr++)
   {
      for (int i = 0; i < mesh.GroupNTriangles(gr); i++)
      {
         int face, orientation;
         mesh.GroupTriangle(gr, i, face, orientation);
         count[orientation]++;
      }
   }
   MPI_Allreduce(MPI_IN_PLACE, count.GetData(), count.Size(), MPI_INT, MPI_SUM,
                 MPI_COMM_WORLD);
   CHECK(count.Min() > 0);
}

#endif // MFEM_USE_MPI

// -----------------------------------------------------------------------------
//  Output.hpp -- result serialisation.
//
//  The Python build wrote PNG contour plots through matplotlib.  A C++ solver
//  with no plotting dependency writes data instead, in formats that are more
//  useful downstream anyway:
//
//    * results.json    parameters, KPIs, balances and the convergence history
//    * fields.csv      every cell-centred field, one row per cell
//    * fields.vtk      legacy VTK structured grid, opens directly in ParaView
//    * profiles.csv    axial and radial line profiles for quick plotting
//    * report.txt      a human-readable operating report
//
//  Nothing here needs a third-party library.
// -----------------------------------------------------------------------------
#pragma once

#include <fstream>
#include <string>

#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/PlantOutput.hpp"
#include "bf2d/Raceway.hpp"
#include "bf2d/Simulation.hpp"

namespace bf2d {

// Create the directory if it does not exist.  Returns false on failure.
bool ensureDirectory(const std::string& path);

void writeResultsJson(const std::string& path, const Parameters& p,
                      const SimulationResult& res, const Raceway& rw,
                      const Mesh& mesh);

void writeFieldsCsv(const std::string& path, const Fields& f, const Mesh& mesh);

void writeFieldsVtk(const std::string& path, const Fields& f, const Mesh& mesh);

void writeProfilesCsv(const std::string& path, const Fields& f, const Mesh& mesh,
                      const Parameters& p);

void writeHistoryCsv(const std::string& path, const SimulationResult& res);

// Opens path for writing; throws if it cannot, and any later write failure
// (disk full) throws too, so a missing output is never reported as written.
std::ofstream openOutput(const std::string& path);

// plots.html: residuals, monitors, axial and radial profiles and 2D maps on
// one self-contained page; open it in any browser (Plots.cpp).
void writePlotsHtml(const std::string& path, const Parameters& p,
                    const SimulationResult& res, const Fields& f, const Mesh& mesh);

// Human-readable operating report, also printed to the console.
std::string formatReport(const Parameters& p, const SimulationResult& res,
                         const Raceway& rw, const Mesh& mesh);

void writeReport(const std::string& path, const std::string& text);

}  // namespace bf2d

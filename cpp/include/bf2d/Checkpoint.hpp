// -----------------------------------------------------------------------------
//  Checkpoint.hpp -- save a run, pause it, and continue it later.
//
//  A converged case at 24x60 costs about a minute, a 40x120 case or a closure
//  many times that, and until now a run could only finish or be lost.  A
//  checkpoint holds everything the outer loop carries from one iteration to
//  the next (SimulationState): every field, the residual history the
//  convergence test reads, the relaxation factors, the production estimate
//  and the coke temperature the raceway balance uses.  Continued from it, a
//  run reproduces the uninterrupted run bit for bit (pinned by a test).
//
//  The parameters are stored with it, as text, so a checkpoint is a complete
//  case: resuming it needs no flags at all, and any flag given on top changes
//  only that input.  Whether the continuation is EXACT or a WARM START is then
//  decided by what changed (changedOperatingKeys):
//
//    nothing, or only run control  -> the history, relaxation and iteration
//      (iterations, tolerances,        count carry on; a paused run continues
//       output folder, case name)      as if it had never stopped
//    an operating or model input   -> the fields carry on, convergence is
//      (blast, charge, geometry...)    tracked afresh -- the old history says
//                                      nothing about the new operating point
//
//  File layout (binary, native little-endian doubles, so exact): magic and
//  format version, the parameter text, the mesh mask, the loop scalars, every
//  field array by name and size, the residual history, an end marker.  The
//  names and sizes are checked on load, so a truncated file or one from a
//  different build fails with a message instead of loading garbage.
//
//  NOTE  Every field of Parameters must be listed in visitParameters
//  (Checkpoint.cpp) and every array of Fields in visitFieldArrays; a field
//  left out is silently reset to its default on resume.  The bit-for-bit
//  continuation test catches a missing array, not a missing parameter.
// -----------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

#include "bf2d/Parameters.hpp"
#include "bf2d/Simulation.hpp"

namespace bf2d {

// File name used inside an output folder.
constexpr const char* CHECKPOINT_FILE = "checkpoint.bf2d";
// Dropping a file of this name into the output folder pauses a running case.
constexpr const char* PAUSE_FILE = "PAUSE";

// Every parameter as "key = value" lines, doubles at full precision.
std::string parametersToText(const Parameters& p);

// Apply the keys found in text on top of p.  Keys the text does not carry
// keep p's value; keys p does not know go to *unknown.  Returns false, with
// *error set, on a value that does not parse.
bool parametersFromText(const std::string& text, Parameters& p,
                        std::vector<std::string>* unknown, std::string* error);

// Keys whose values differ between a and b, other than run control:
// iteration limit, convergence tolerances, output folder, case name, logging,
// output switches and the closure's hot-metal target.  Empty means b is the
// same operating point as a, and a saved run can be continued exactly.
std::vector<std::string> changedOperatingKeys(const Parameters& a,
                                              const Parameters& b);

struct Checkpoint {
    Parameters params;
    SimulationState state;
    std::vector<std::string> unknown_keys;   // parameters this build ignored
};

// Write atomically: to path.tmp, then renamed over path.  Throws
// std::runtime_error if the file cannot be written.
void saveCheckpoint(const std::string& path, const Parameters& p,
                    const SimulationState& s);
void saveCheckpoint(const std::string& path, const Simulation& sim);

// Throws std::runtime_error with a readable reason on any problem.
Checkpoint loadCheckpoint(const std::string& path);

// A folder resolves to folder/checkpoint.bf2d; anything else is taken as the
// file itself.
std::string checkpointPath(const std::string& file_or_folder);

// Warm start on another mesh: every cell-centred array of g takes the value
// of the nearest active cell of f's mesh (from); g's face arrays are kept.
void remapFields(const Fields& f, const Mesh& from, const Mesh& to, Fields& g);

}  // namespace bf2d

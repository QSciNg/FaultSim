////////////////////////////////////////////////////////////
/// @file BPOSD.cpp
/// @brief Implements belief propagation with ordered statistics decoding (BP-OSD).
///
/// Builds the decoding matrix and the logical correction matrix for X errors and for Z errors, merges faults with the
/// same effect, and computes the column probabilities from the active noise. Decoding uses the ldpc library, whose
/// headers must not be included in any other source file, because some of their functions are not inline.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BPOSD.hpp"

#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Mod2.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Strings.hpp>

#include <algorithm>
#include <array>
#include <bp.hpp>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <map>
#include <osd.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <tuple>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Name of each message rule in decoder names.
////////////////////////////////////////////////////////////
static const std::array<std::pair<BPOSDMessageRule, std::string>, 2> MESSAGE_RULE_NAMES = {
    {{BPOSDMessageRule::MINIMUM_SUM, "ms"}, {BPOSDMessageRule::PRODUCT_SUM, "ps"}}};

////////////////////////////////////////////////////////////
/// @brief Name of each search method in decoder names.
////////////////////////////////////////////////////////////
static const std::array<std::pair<BPOSDSearchMethod, std::string>, 3> SEARCH_METHOD_NAMES = {
    {{BPOSDSearchMethod::ORDER_ZERO, "osd_0"},
     {BPOSDSearchMethod::EXHAUSTIVE, "osd_e"},
     {BPOSDSearchMethod::COMBINATION_SWEEP, "osd_cs"}}};

////////////////////////////////////////////////////////////
/// @struct BPOSDSolver
/// @brief Decoding matrix of one error type and the ldpc decoders that work on it.
///
/// The ldpc decoders refer to the matrix and to each other's probabilities. Each member has its own allocation, so
/// these references stay valid when the struct is moved. All members are null if the error type has no columns.
////////////////////////////////////////////////////////////
struct BPOSDSolver {
    ////////////////////////////////////////////////////////////
    /// @brief Decoding matrix, with the messages of belief propagation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ldpc::bp::BpSparse> matrix;

    ////////////////////////////////////////////////////////////
    /// @brief Belief propagation. Refers to the matrix, and owns the column probabilities of both stages.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ldpc::bp::BpDecoder> beliefPropagation;

    ////////////////////////////////////////////////////////////
    /// @brief Ordered statistics decoding, or null until belief propagation first fails.
    ///
    /// Refers to the matrix and to the column probabilities of belief propagation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ldpc::osd::OsdDecoder> orderedStatistics;
};

////////////////////////////////////////////////////////////
/// @brief Adds a row to a column modulo 2.
///
/// @param rows Rows of the column with a 1.
/// @param row Row to flip.
////////////////////////////////////////////////////////////
static void FlipRow(std::set<std::size_t>& rows, const std::size_t row) {
  if (!rows.erase(row)) { // Remove row if already in set (modulo 2)
    rows.insert(row); // Add row if not in set
  }
}

////////////////////////////////////////////////////////////
/// @brief Builds a sparse binary matrix from the rows of its ones.
///
/// columnRows[j] lists the row indices of the ones in column j. An empty list gives a column of zeros.
/// For example, {{0, 2}, {1}, {}} with 3 rows gives the matrix
///
///     1 0 0
///     0 1 0
///     1 0 0
///
/// The row indices of a column can be in any order, but must not repeat, because Eigen adds repeated entries as
/// integers and would store a 2.
///
/// @param rowCount Number of rows. Must be larger than every row index in @p columnRows.
/// @param columnRows Row indices of the ones in each column, without repeats.
/// @return Compressed matrix with one column per entry of @p columnRows.
/// @throws std::overflow_error If an index does not fit the index type of the matrix.
////////////////////////////////////////////////////////////
static BPOSDSparseMatrix BuildSparseMatrix(
    const std::size_t rowCount,
    const std::vector<std::vector<std::size_t>>& columnRows) {
  using Index = BPOSDSparseMatrix::StorageIndex;
  std::vector<Eigen::Triplet<std::uint8_t, Index>> ones;
  for (std::size_t column = 0; column < columnRows.size(); ++column) {
    for (const std::size_t row : columnRows[column]) {
      ones.emplace_back(
          CheckedIntegerCast<Index>(row, "BPOSD matrix row"),
          CheckedIntegerCast<Index>(column, "BPOSD matrix column"),
          std::uint8_t{1});
    }
  }
  BPOSDSparseMatrix matrix(
      CheckedIntegerCast<Index>(rowCount, "BPOSD matrix row count"),
      CheckedIntegerCast<Index>(columnRows.size(), "BPOSD matrix column count"));
  matrix.setFromTriplets(ones.begin(), ones.end());
  return matrix;
}

////////////////////////////////////////////////////////////
/// @brief Finds the last round in which a detector compares measurements.
///
/// @param detector Detector.
/// @return Last round of any of its qubits.
////////////////////////////////////////////////////////////
static std::uint64_t GetLastRound(const Detector& detector) {
  std::uint64_t lastRound = 0;
  for (const auto& [qubit, rounds] : detector) {
    (void)(qubit);
    for (const std::uint64_t round : rounds) {
      lastRound = std::max(lastRound, round);
    }
  }
  return lastRound;
}

////////////////////////////////////////////////////////////
/// @brief Collects the detectors that the faults fire.
///
/// The order does not depend on the order of the faults. It is the order in which a code registers its detectors if it
/// goes round by round and through the check qubits in ascending order, as BivariateBicycleCode does. Decoders built
/// from the faults and from such a code then have the same rows. The row order affects rounding in belief propagation,
/// which can change the solution found.
///
/// @param faultEvents Faults and their outcomes.
/// @return Detectors without repeats, sorted by their last round and then by BPOSDDetectorKey.
////////////////////////////////////////////////////////////
static std::vector<Detector> CollectDetectors(const std::vector<FaultEvent>& faultEvents) {
  std::map<std::tuple<std::uint64_t, BPOSDDetectorKey, DetectorFamily>, Detector> sortedDetectors;
  for (const FaultEvent& event : faultEvents) {
    if (event.synthetic) {
      continue;
    }
    for (const FaultOutcome& outcome : event.outcomes) {
      for (const Detector& detector : outcome.detectors) {
        sortedDetectors.try_emplace(
            {GetLastRound(detector), BPOSDDetectorKey(detector.begin(), detector.end()), detector.family}, detector);
      }
    }
  }
  std::vector<Detector> detectors;
  detectors.reserve(sortedDetectors.size());
  for (const auto& [key, detector] : sortedDetectors) {
    (void)(key);
    detectors.push_back(detector);
  }
  return detectors;
}

////////////////////////////////////////////////////////////
/// @brief Adds the detectors that the faults fire and that are not in the list yet.
///
/// New detectors go at the end, sorted by their last round. Within a round they follow the order in which the list
/// first names their checks, so an unregistered round gets the same order as the registered ones. Checks that the list
/// does not name come last in their round, in the order of CollectDetectors.
///
/// @param detectors Detectors so far, extended by the new ones.
/// @param faultEvents Faults and their outcomes.
/// @return Number of detectors added.
////////////////////////////////////////////////////////////
static std::size_t AddMissingDetectors(std::vector<Detector>& detectors, const std::vector<FaultEvent>& faultEvents) {
  using Check = std::pair<DetectorFamily, std::vector<QubitCoordinates>>;
  const auto GetCheck = [](const Detector& detector) {
    Check check{detector.family, {}};
    for (const auto& [qubit, rounds] : BPOSDDetectorKey(detector.begin(), detector.end())) {
      (void)(rounds);
      check.second.push_back(qubit);
    }
    return check;
  };
  std::set<std::pair<DetectorFamily, BPOSDDetectorKey>> known;
  std::map<Check, std::size_t> checkOrder;
  for (const Detector& detector : detectors) {
    known.emplace(detector.family, BPOSDDetectorKey(detector.begin(), detector.end()));
    checkOrder.try_emplace(GetCheck(detector), checkOrder.size());
  }
  const std::size_t knownCheckCount = checkOrder.size();
  // The third entry in the tuple counts the missing detectors so far. It keeps the order of CollectDetectors for checks that the list
  // does not name, thus sorting by the order of CollectDetectors after sorting by last round and previous check order.
  std::map<std::tuple<std::uint64_t, std::size_t, std::size_t>, Detector> missing;
  for (const Detector& detector : CollectDetectors(faultEvents)) {
    if (!known.contains({detector.family, BPOSDDetectorKey(detector.begin(), detector.end())})) {
      const auto check = checkOrder.find(GetCheck(detector));
      const std::size_t order = ((check == checkOrder.end()) ? knownCheckCount : check->second);
      missing.emplace(std::tuple(GetLastRound(detector), order, missing.size()), detector);
    }
  }
  for (const auto& [key, detector] : missing) {
    (void)(key);
    detectors.push_back(detector);
  }
  return missing.size();
}

////////////////////////////////////////////////////////////
/// @brief Checks whether the logical circuit does anything other than keep the logical qubits idle.
///
/// Noisy preparation and noisy readout are the first and the last cycle of the logical circuit. They are not gates.
///
/// @param encoding Initialized encoding.
/// @return Whether the logical circuit has a gate.
////////////////////////////////////////////////////////////
static bool HasLogicalGates(const EncodingBase& encoding) {
  const CircuitLayout& circuit = encoding.GetLogicalCircuit();
  const std::size_t first = (encoding.HasNoisyInitalization() ? 1 : 0);
  const std::size_t last = circuit.size() - ((encoding.HasNoisyObservables() && !circuit.empty()) ? 1 : 0);
  for (std::size_t cycle = first; cycle < last; ++cycle) {
    if (std::any_of(circuit[cycle].begin(), circuit[cycle].end(), [](const auto& operation) {
          return operation.first != "I";
        })) {
      return true;
    }
  }
  return false;
}

void ValidateBPOSDSettings(const BPOSDSettings& settings) {
  if (settings.maximumIterations == 0) {
    throw std::invalid_argument("ValidateBPOSDSettings: belief propagation needs at least one round.");
  }
  if (!(settings.minimumSumScaling >= 0.0) || !(settings.minimumSumScaling <= 1.0)) {
    throw std::invalid_argument("ValidateBPOSDSettings: the minimum-sum scaling factor must be in [0, 1].");
  }
  if ((settings.searchMethod == BPOSDSearchMethod::ORDER_ZERO) != (settings.searchOrder == 0)) {
    throw std::invalid_argument("ValidateBPOSDSettings: the order must be zero for osd_0 and positive otherwise.");
  }
  if (settings.assumedErrorRate && (!(*settings.assumedErrorRate > 0.0) || !(*settings.assumedErrorRate < 1.0))) {
    throw std::invalid_argument("ValidateBPOSDSettings: the assumed error rate must be in (0, 1).");
  }
  if ((settings.searchMethod == BPOSDSearchMethod::EXHAUSTIVE) &&
      (settings.searchOrder > BPOSD_MAXIMUM_EXHAUSTIVE_ORDER)) {
    throw std::invalid_argument(
        "ValidateBPOSDSettings: the order of the exhaustive search must not exceed " +
        std::to_string(BPOSD_MAXIMUM_EXHAUSTIVE_ORDER) + ".");
  }
}

BPOSDSettings ParseBPOSDSettings(const std::string& arguments) {
  BPOSDSettings settings;
  if (arguments.empty()) {
    return settings;
  }
  const std::vector<std::string> tokens = SplitStringEveryDelimiter(arguments, '|');
  if (tokens.size() > 6) {
    throw std::invalid_argument("ParseBPOSDSettings: expected at most six arguments, got '" + arguments + "'.");
  }
  const auto rule = std::ranges::find(MESSAGE_RULE_NAMES, tokens[0], &std::pair<BPOSDMessageRule, std::string>::second);
  if (rule == MESSAGE_RULE_NAMES.end()) {
    throw std::invalid_argument("ParseBPOSDSettings: unknown message rule '" + tokens[0] + "'; use ms or ps.");
  }
  settings.messageRule = rule->first;
  if (tokens.size() > 1) {
    const auto method =
        std::ranges::find(SEARCH_METHOD_NAMES, tokens[1], &std::pair<BPOSDSearchMethod, std::string>::second);
    if (method == SEARCH_METHOD_NAMES.end()) {
      throw std::invalid_argument(
          "ParseBPOSDSettings: unknown search method '" + tokens[1] + "'; use osd_0, osd_e or osd_cs.");
    }
    settings.searchMethod = method->first;
    if (settings.searchMethod == BPOSDSearchMethod::ORDER_ZERO) {
      settings.searchOrder = 0;
    }
  }
  if (tokens.size() > 2) {
    settings.searchOrder = ParseSize(tokens[2], "ParseBPOSDSettings order");
  }
  if (tokens.size() > 3) {
    settings.maximumIterations = ParseSize(tokens[3], "ParseBPOSDSettings maximum number of rounds");
  }
  if (tokens.size() > 4) {
    if (settings.messageRule == BPOSDMessageRule::MINIMUM_SUM) {
      settings.minimumSumScaling = ParseFloatingPoint(tokens[4], "ParseBPOSDSettings scaling factor");
    } else if (!tokens[4].empty() || (tokens.size() == 5)) {
      throw std::invalid_argument("ParseBPOSDSettings: only ms takes a scaling factor.");
    }
  }
  if (tokens.size() > 5) {
    settings.assumedErrorRate = ParseFloatingPoint(tokens[5], "ParseBPOSDSettings assumed error rate");
  }
  ValidateBPOSDSettings(settings);
  return settings;
}

std::string BuildBPOSDIdentifier(const BPOSDSettings& settings) {
  const auto rule =
      std::ranges::find(MESSAGE_RULE_NAMES, settings.messageRule, &std::pair<BPOSDMessageRule, std::string>::first);
  const auto method =
      std::ranges::find(SEARCH_METHOD_NAMES, settings.searchMethod, &std::pair<BPOSDSearchMethod, std::string>::first);
  std::string arguments = rule->second + "|" + method->second + "|" + std::to_string(settings.searchOrder) + "|" +
      std::to_string(settings.maximumIterations);
  const auto WriteNumber = [](const double value) {
    std::array<char, 32> buffer;
    const std::to_chars_result result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    return std::string(buffer.data(), result.ptr);
  };
  if (settings.messageRule == BPOSDMessageRule::MINIMUM_SUM) {
    // Negative zero is written as 0.
    arguments += "|" + WriteNumber((settings.minimumSumScaling == 0.0) ? 0.0 : settings.minimumSumScaling);
  }
  if (settings.assumedErrorRate) {
    arguments += ((settings.messageRule == BPOSDMessageRule::MINIMUM_SUM) ? "|" : "||");
    arguments += WriteNumber(*settings.assumedErrorRate);
  }
  return ConstructParameterizedIdentifier("BPOSD", arguments);
}

BPOSD::BPOSD(
    const EncodingBase& encoding,
    const Noise& noise,
    const std::string& circuitIdentifier,
    const BPOSDSettings& settings)
    : settings(settings) {
  ValidateBPOSDSettings(settings);
  const auto* code = dynamic_cast<const ErrorCorrectionCodeBase*>(&encoding);
  if (code == nullptr) {
    throw std::invalid_argument("BPOSD::BPOSD: the encoding must be an error-correction code.");
  }
  // These checks come first because the calibration can take minutes.
  if (HasLogicalGates(encoding)) {
    throw std::invalid_argument("BPOSD::BPOSD: logical qubits must be idle, because logical gates are not supported.");
  }
  bool usesY = false;
  for (const auto& [initialization, observable, identifier] :
       ResolveFaultOutcomeCacheContexts(encoding, circuitIdentifier, false)) {
    (void)(identifier);
    const bool preparesY = std::any_of(
        initialization.begin(), initialization.end(), [](const auto& state) { return state.second.first == 'Y'; });
    const bool measuresY = std::any_of(
        observable.second.begin(), observable.second.end(), [](const auto& factor) { return factor.second == 'Y'; });
    usesY = (usesY || preparesY || measuresY);
  }
  if (usesY && (encoding.HasNoisyInitalization() || encoding.HasNoisyObservables())) {
    throw std::invalid_argument("BPOSD::BPOSD: preparing or measuring logical qubits in Y must be free of noise.");
  }
  // A Y result flips for logical X and for logical Z errors. The calibrations in Z and in X each show one of them.
  std::vector<FaultEvent> calibrationInZ;
  std::vector<FaultEvent> calibrationInX;
  if (usesY) {
    calibrationInZ = code->GetFaultOutcomesForAxis(noise, circuitIdentifier, 'Z');
    calibrationInX = code->GetFaultOutcomesForAxis(noise, circuitIdentifier, 'X');
  }
  const std::vector<FaultEvent>& xErrorEvents =
      (usesY ? calibrationInZ : code->GetFaultOutcomes(noise, circuitIdentifier));
  const std::vector<FaultEvent>& zErrorEvents = (usesY ? calibrationInX : xErrorEvents);
  // The rotated surface code only registers its last detectors when it first reads a measurement record. If the
  // calibration was loaded instead of calculated, they are still missing.
  std::vector<Detector> detectors = code->GetRegisteredDetectors();
  std::size_t addedCount = AddMissingDetectors(detectors, xErrorEvents);
  addedCount += AddMissingDetectors(detectors, zErrorEvents);
  if (Verbose() && (addedCount > 0)) {
    std::osyncstream(std::cerr) << "Note: BPOSD added " << addedCount << " detector(s) that faults fire but "
                                << encoding.GetEncodingIdentifier() << " had not registered.\n";
  }
  matrices = BuildMatrices(xErrorEvents, zErrorEvents, detectors);
  ComputeColumnProbabilities(noise);
  BuildSolvers();
}

BPOSD::BPOSD(const std::vector<FaultEvent>& faultEvents, const Noise& noise, const BPOSDSettings& settings)
    : settings(settings) {
  ValidateBPOSDSettings(settings);
  matrices = BuildMatrices(faultEvents, faultEvents, CollectDetectors(faultEvents));
  ComputeColumnProbabilities(noise);
  BuildSolvers();
}

BPOSD::BPOSD(const BPOSD& other)
    : DecoderBase(other),
      matrices(other.matrices),
      columnProbabilities(other.columnProbabilities),
      settings(other.settings) {
  BuildSolvers();
}

BPOSD::~BPOSD() = default;

QubitPauliCorrections BPOSD::Decode(const std::vector<Detector>& defects) {
  std::vector<std::vector<std::uint8_t>> syndromes;
  for (const BPOSDErrorTypeMatrices& errorType : matrices->errorTypes) {
    syndromes.emplace_back(errorType.rowDetectors.size(), std::uint8_t{0});
  }
  for (const Detector& defect : defects) {
    const BPOSDDetectorKey key(defect.begin(), defect.end());
    bool isKnown = false;
    for (std::size_t index = 0; index < matrices->errorTypes.size(); ++index) {
      const BPOSDErrorTypeMatrices& errorType = matrices->errorTypes[index];
      if (defect.family != errorType.detectorFamily) {
        continue;
      }
      const auto row = errorType.detectorRows.find(key);
      if (row != errorType.detectorRows.end()) {
        syndromes[index][row->second] ^= 1;
        isKnown = true;
      }
    }
    if (!isKnown) {
      throw std::invalid_argument("BPOSD::Decode: a fired detector is not known to the decoder.");
    }
  }

  QubitPauliCorrections corrections;
  for (std::size_t index = 0; index < matrices->errorTypes.size(); ++index) {
    const BPOSDErrorTypeMatrices& errorType = matrices->errorTypes[index];
    const std::vector<std::uint8_t>& syndrome = syndromes[index];
    if ((errorType.decodingMatrix.cols() == 0) ||
        std::none_of(syndrome.begin(), syndrome.end(), [](const std::uint8_t fired) { return fired != 0; })) {
      continue;
    }
    std::set<std::size_t> flippedRows;
    for (const std::size_t column : FindColumns(index, syndrome)) {
      for (BPOSDSparseMatrix::InnerIterator entry(errorType.logicalCorrectionMatrix, static_cast<Eigen::Index>(column));
           entry;
           ++entry) {
        FlipRow(flippedRows, static_cast<std::size_t>(entry.row()));
      }
    }
    for (const std::size_t row : flippedRows) {
      corrections[errorType.rowLogicalQubits[row]].push_back(errorType.correctionLetter);
    }
  }
  return corrections;
}

std::vector<std::size_t> BPOSD::FindColumns(const std::size_t errorTypeIndex, std::vector<std::uint8_t> syndrome) {
  BPOSDSolver& solver = solvers.at(errorTypeIndex);
  ldpc::bp::BpDecoder& beliefPropagation = *solver.beliefPropagation;
  beliefPropagation.decode(syndrome);
  const bool useOrderedStatistics = !beliefPropagation.converge;
  if (useOrderedStatistics) {
    if (!solver.orderedStatistics) {
      PrepareOrderedStatistics(solver);
    }
    ++orderedStatisticsCount;
  }
  const std::vector<std::uint8_t>& solution =
      (useOrderedStatistics ? solver.orderedStatistics->decode(syndrome, beliefPropagation.log_prob_ratios)
                            : beliefPropagation.decoding);
  std::vector<std::size_t> columns;
  for (std::size_t column = 0; column < solution.size(); ++column) {
    if (solution[column] == 0) {
      continue;
    }
    columns.push_back(column);
    // This is a check to ensure that the solution gives the syndrome exactly by flipping syndrome bits
    // based on the solution obtained and the decoding matrix and checking it equals 0 i.e. De = s
    for (BPOSDSparseMatrix::InnerIterator entry(
             matrices->errorTypes[errorTypeIndex].decodingMatrix, static_cast<Eigen::Index>(column));
         entry;
         ++entry) {
      syndrome[static_cast<std::size_t>(entry.row())] ^= 1;
    }
  }
  // The rows can depend on each other, so some syndromes have no solution. The ldpc library does not report this.
  if (std::any_of(syndrome.begin(), syndrome.end(), [](const std::uint8_t unexplained) { return unexplained != 0; })) {
    throw std::runtime_error("BPOSD::FindColumns: no combination of the calibrated faults fires these detectors.");
  }
  return columns;
}

std::unique_ptr<DecoderBase> BPOSD::Clone() const {
  return std::make_unique<BPOSD>(*this);
}

void BPOSD::RefreshDecoderWeights(const Noise& noise) {
  ComputeColumnProbabilities(noise);
  for (std::size_t index = 0; index < solvers.size(); ++index) {
    if (solvers[index].beliefPropagation) {
      // Ordered statistics decoding refers to the same vector, so this updates both stages.
      solvers[index].beliefPropagation->channel_probabilities = columnProbabilities[index];
    }
  }
}

void BPOSD::BuildSolvers() {
  solvers.clear();
  for (std::size_t index = 0; index < matrices->errorTypes.size(); ++index) {
    const BPOSDSparseMatrix& decodingMatrix = matrices->errorTypes[index].decodingMatrix;
    BPOSDSolver& solver = solvers.emplace_back();
    if (decodingMatrix.cols() == 0) {
      continue;
    }
    solver.matrix = std::make_unique<ldpc::bp::BpSparse>(
        CheckedIntegerCast<int>(decodingMatrix.rows(), "BPOSD decoding matrix row count"),
        CheckedIntegerCast<int>(decodingMatrix.cols(), "BPOSD decoding matrix column count"));
    // The ldpc library keeps entries in memory in the order they are inserted. Belief propagation is faster if the
    // entries of a row are next to each other. The order does not change the solutions.
    using RowOrderedMatrix = Eigen::SparseMatrix<std::uint8_t, Eigen::RowMajor>;
    const RowOrderedMatrix rowOrderedMatrix = decodingMatrix;
    for (Eigen::Index row = 0; row < rowOrderedMatrix.outerSize(); ++row) {
      for (RowOrderedMatrix::InnerIterator entry(rowOrderedMatrix, row); entry; ++entry) {
        solver.matrix->insert_entry(entry.row(), entry.col());
      }
    }
    solver.beliefPropagation = std::make_unique<ldpc::bp::BpDecoder>(
        *solver.matrix,
        columnProbabilities[index],
        CheckedIntegerCast<int>(settings.maximumIterations, "BPOSD iteration count"),
        ((settings.messageRule == BPOSDMessageRule::PRODUCT_SUM) ? ldpc::bp::PRODUCT_SUM : ldpc::bp::MINIMUM_SUM),
        ldpc::bp::PARALLEL,
        settings.minimumSumScaling,
        1,
        ldpc::bp::NULL_INT_VECTOR,
        0,
        false,
        // The default guesses from the length of the input, which is ambiguous for a square matrix.
        ldpc::bp::SYNDROME);
  }
}

void BPOSD::PrepareOrderedStatistics(BPOSDSolver& solver) const {
  ldpc::bp::BpSparse& matrix = *solver.matrix;
  const auto rowCount = static_cast<std::size_t>(matrix.m);
  const auto columnCount = static_cast<std::size_t>(matrix.n);
  std::size_t order = settings.searchOrder;
  // The rank is at most the number of rows, so it only matters for matrices with few more columns than rows.
  if (columnCount < rowCount + order) {
    Mod2Matrix dense = Mod2Matrix::Zero(matrix.m, matrix.n);
    for (int column = 0; column < matrix.n; ++column) {
      for (const auto& entry : matrix.iterate_column(column)) {
        dense(entry.row_index, column) = 1;
      }
    }
    order = std::min(order, columnCount - Mod2Rank(dense));
  }
  ldpc::osd::OsdMethod method = ldpc::osd::OSD_0;
  if (order > 0) {
    method =
        ((settings.searchMethod == BPOSDSearchMethod::EXHAUSTIVE) ? ldpc::osd::EXHAUSTIVE
                                                                  : ldpc::osd::COMBINATION_SWEEP);
  }
  solver.orderedStatistics = std::make_unique<ldpc::osd::OsdDecoder>(
      matrix, method, static_cast<int>(order), solver.beliefPropagation->channel_probabilities);
}

std::shared_ptr<const BPOSDMatrices> BPOSD::BuildMatrices(
    const std::vector<FaultEvent>& xErrorEvents,
    const std::vector<FaultEvent>& zErrorEvents,
    const std::vector<Detector>& detectors) {
  auto result = std::make_shared<BPOSDMatrices>();
  result->errorTypes.resize(2);
  result->errorTypes[0].detectorFamily = DetectorFamily::Z_CHECK;
  result->errorTypes[0].correctionLetter = 'X';
  result->errorTypes[1].detectorFamily = DetectorFamily::X_CHECK;
  result->errorTypes[1].correctionLetter = 'Z';

  // AddSources adds faultEvents to sources and returns the range of the faultEvents added to sources
  std::vector<const FaultOutcome*> sources;
  const auto AddSources = [&](const std::vector<FaultEvent>& faultEvents) {
    const std::size_t first = sources.size();
    for (const FaultEvent& event : faultEvents) {
      if (event.synthetic) {
        continue;
      }
      for (const FaultOutcome& outcome : event.outcomes) {
        for (const auto& [logicalQubit, letters] : outcome.observables) {
          (void)(logicalQubit);
          if (!std::all_of(letters.begin(), letters.end(), [](const char c) { return (c == 'X') || (c == 'Z'); })) {
            throw std::invalid_argument("BPOSD::BuildMatrices: logical flips must be X or Z.");
          }
        }
        DecoderColumnDescriptor descriptor;
        descriptor.circuitLocation = event.circuitLocation;
        descriptor.operationLabel = event.faultOperationType;
        descriptor.branchId = outcome.branchId;
        descriptor.outcomeProbability = outcome.probability;
        result->outcomeDescriptors.push_back(std::move(descriptor));
        sources.push_back(&outcome);
      }
    }
    return std::pair(first, sources.size());
  };
  // sourceRanges stores the range of the outcomes in sources that each error type uses.
  std::array<std::pair<std::size_t, std::size_t>, 2> sourceRanges;
  sourceRanges[0] = AddSources(xErrorEvents);
  sourceRanges[1] = ((&zErrorEvents == &xErrorEvents) ? sourceRanges[0] : AddSources(zErrorEvents));
  for (const Detector& detector : detectors) {
    if ((detector.family != DetectorFamily::X_CHECK) && (detector.family != DetectorFamily::Z_CHECK)) {
      throw std::invalid_argument("BPOSD::BuildMatrices: every detector must belong to an X check or a Z check.");
    }
  }

  for (std::size_t type = 0; type < result->errorTypes.size(); ++type) {
    BPOSDErrorTypeMatrices& errorType = result->errorTypes[type];
    const auto [firstSource, lastSource] = sourceRanges[type];
    // The rows keep the order of the detectors. For an encoding, this is the order in which it registered them. A
    // detector can be listed more than once, but gets only one row.
    for (const Detector& detector : detectors) {
      if (detector.family != errorType.detectorFamily) {
        continue;
      }
      // Row of detector is recorded with .size() as new detectors are added at the largest index
      // which is equal to the current size
      const bool isNew =
          errorType.detectorRows
              .try_emplace(BPOSDDetectorKey(detector.begin(), detector.end()), errorType.rowDetectors.size())
              .second;
      if (isNew) {
        errorType.rowDetectors.push_back(detector);
      }
    }

    std::map<QubitCoordinates, std::size_t> logicalRows;
    for (std::size_t index = firstSource; index < lastSource; ++index) {
      for (const auto& [logicalQubit, letters] : sources[index]->observables) {
        if (std::ranges::contains(letters, errorType.correctionLetter)) {
          logicalRows.emplace(logicalQubit, 0);
        }
      }
    }
    for (auto& [logicalQubit, row] : logicalRows) {
      row = errorType.rowLogicalQubits.size();
      errorType.rowLogicalQubits.push_back(logicalQubit);
    }
    if (errorType.rowLogicalQubits.empty()) {
      errorType.decodingMatrix = BuildSparseMatrix(errorType.rowDetectors.size(), {});
      continue;
    }

    // Outcomes with the same detectors but different logical flips stay in separate columns. Merging them would lose
    // the information about which correction to apply.
    // columns maps {detector rows, logical rows} to a column index. columnDetectorRows[j] and columnLogicalRows[j] list
    // the rows of the ones in column j of the decoding matrix and of the logical correction matrix.
    // i.e. they're basically a list of the columns in the form of the index of the 1s in the column
    std::map<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>, std::size_t> columns;
    std::vector<std::vector<std::size_t>> columnDetectorRows;
    std::vector<std::vector<std::size_t>> columnLogicalRows;
    for (std::size_t index = firstSource; index < lastSource; ++index) {
      std::set<std::size_t> firedRows;
      for (const Detector& detector : sources[index]->detectors) {
        if (detector.family != errorType.detectorFamily) {
          continue;
        }
        const auto row = errorType.detectorRows.find(BPOSDDetectorKey(detector.begin(), detector.end()));
        if (row == errorType.detectorRows.end()) {
          throw std::runtime_error("BPOSD::BuildMatrices: a fault fires a detector that is not registered.");
        }
        FlipRow(firedRows, row->second);
      }
      if (firedRows.empty()) {
        continue;
      }
      std::set<std::size_t> flippedRows;
      for (const auto& [logicalQubit, letters] : sources[index]->observables) {
        for (const char letter : letters) {
          if (letter == errorType.correctionLetter) {
            FlipRow(flippedRows, logicalRows.at(logicalQubit));
          }
        }
      }
      const auto [column, isNew] = columns.try_emplace(
          {{firedRows.begin(), firedRows.end()}, {flippedRows.begin(), flippedRows.end()}}, columns.size());
      if (isNew) {
        columnDetectorRows.push_back(column->first.first);
        columnLogicalRows.push_back(column->first.second);
        errorType.columnOutcomes.emplace_back();
      }
      errorType.columnOutcomes[column->second].push_back(index);
    }
    errorType.decodingMatrix = BuildSparseMatrix(errorType.rowDetectors.size(), columnDetectorRows);
    errorType.logicalCorrectionMatrix = BuildSparseMatrix(errorType.rowLogicalQubits.size(), columnLogicalRows);
  }
  return result;
}

void BPOSD::ComputeColumnProbabilities(const Noise& noise) {
  const DecoderFaultProbabilityContext context = BuildDecoderFaultProbabilities(
      noise, DecoderFaultModelMode::ADAPTIVE, matrices->outcomeDescriptors, settings.assumedErrorRate);
  if (!context.topologyCoversActiveLocalization) {
    throw std::runtime_error("BPOSD::ComputeColumnProbabilities: the noise has a fault that was not calibrated.");
  }
  std::vector<double> outcomeProbabilities;
  outcomeProbabilities.reserve(matrices->outcomeDescriptors.size());
  for (const DecoderColumnDescriptor& outcome : matrices->outcomeDescriptors) {
    outcomeProbabilities.push_back(ResolveDecoderColumnProbability(outcome, context));
  }

  columnProbabilities.assign(matrices->errorTypes.size(), {});
  for (std::size_t index = 0; index < matrices->errorTypes.size(); ++index) {
    for (const std::vector<std::size_t>& merged : matrices->errorTypes[index].columnOutcomes) {
      columnProbabilities[index].push_back(
          std::clamp(
              MergeDecoderColumnProbabilities(merged, outcomeProbabilities, matrices->outcomeDescriptors),
              BPOSD_PROBABILITY_MARGIN,
              1.0 - BPOSD_PROBABILITY_MARGIN));
    }
  }
}

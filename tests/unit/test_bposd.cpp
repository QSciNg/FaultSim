////////////////////////////////////////////////////////////
/// @file test_bposd.cpp
/// @brief Tests for belief propagation with ordered statistics decoding (BP-OSD).
///
/// This test file checks:
/// - Merging of faults into columns, and the column probabilities, against values worked out by hand
/// - The row order of the decoding matrices
/// - The matrices of the [[18,4,4]] and [[72,12,6]] bivariate bicycle codes against their calibrated faults
/// - Decoding of every calibrated fault, and of several faults at once with both decoding stages
/// - Ordered statistics decoding against a search of every solution of small matrices
/// - Changed noise, copies of the decoder and reuse of the saved calibration
/// - Rejected detectors, logical flips, noise, logical states and settings
/// - Decoder names, and decoding through the Decoding class
///
/// The comparison with errors inserted into the circuit is in test_bivariate_bicycle_code.cpp.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/BPOSD.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Relative tolerance between column probabilities that differ only by rounding.
////////////////////////////////////////////////////////////
constexpr double PROBABILITY_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Compares a sparse matrix with a dense one, checking the shapes before the entries.
///
/// @param actual Matrix to check.
/// @param expected Expected entries.
/// @return Success when the shapes and entries agree.
////////////////////////////////////////////////////////////
static testing::AssertionResult SameMatrix(const BPOSDSparseMatrix& actual, const Eigen::MatrixXi& expected) {
  const Eigen::MatrixXi dense = actual.cast<int>();
  if ((dense.rows() == expected.rows()) && (dense.cols() == expected.cols()) && (dense == expected)) {
    return testing::AssertionSuccess();
  }
  return testing::AssertionFailure() << "actual (" << dense.rows() << "x" << dense.cols() << "):\n"
                                     << dense << "\nexpected (" << expected.rows() << "x" << expected.cols() << "):\n"
                                     << expected;
}

////////////////////////////////////////////////////////////
/// @class BPOSDTestAccess
/// @brief Gives the tests access to the matrices, the column probabilities and the columns found.
////////////////////////////////////////////////////////////
class BPOSDTestAccess : public BPOSD {
  public:
    using BPOSD::BPOSD;
    using BPOSD::columnProbabilities;
    using BPOSD::FindColumns;
    using BPOSD::matrices;
    using BPOSD::orderedStatisticsCount;
};

////////////////////////////////////////////////////////////
/// @brief Finds the detectors that a set of columns fires.
///
/// @param errorType Matrices of one error type.
/// @param columns Columns to combine.
/// @return One entry per row of the decoding matrix, 1 if the detector fires.
////////////////////////////////////////////////////////////
static std::vector<std::uint8_t> ComputeSyndrome(
    const BPOSDErrorTypeMatrices& errorType,
    const std::vector<std::size_t>& columns) {
  std::vector<std::uint8_t> syndrome(errorType.rowDetectors.size(), 0);
  for (const std::size_t column : columns) {
    for (BPOSDSparseMatrix::InnerIterator entry(errorType.decodingMatrix, static_cast<Eigen::Index>(column)); entry;
         ++entry) {
      syndrome[static_cast<std::size_t>(entry.row())] ^= 1;
    }
  }
  return syndrome;
}

////////////////////////////////////////////////////////////
/// @brief Lists the detectors of a syndrome.
///
/// @param errorType Matrices of one error type.
/// @param syndrome One entry per row of the decoding matrix.
/// @return Detectors whose entry is 1.
////////////////////////////////////////////////////////////
static std::vector<Detector> ListFiredDetectors(
    const BPOSDErrorTypeMatrices& errorType,
    const std::vector<std::uint8_t>& syndrome) {
  std::vector<Detector> fired;
  for (std::size_t row = 0; row < syndrome.size(); ++row) {
    if (syndrome[row] != 0) {
      fired.push_back(errorType.rowDetectors[row]);
    }
  }
  return fired;
}

////////////////////////////////////////////////////////////
/// @brief Draws random sets of columns.
///
/// @param columnCount Number of columns to choose from.
/// @param setSize Number of draws per set. A column can be drawn twice.
/// @param setCount Number of sets.
/// @return Column sets, the same on every call.
////////////////////////////////////////////////////////////
static std::vector<std::vector<std::size_t>> DrawColumnSets(
    const std::size_t columnCount,
    const std::size_t setSize,
    const std::size_t setCount) {
  std::mt19937_64 generator(7);
  std::vector<std::vector<std::size_t>> sets(setCount);
  for (std::vector<std::size_t>& set : sets) {
    for (std::size_t draw = 0; draw < setSize; ++draw) {
      set.push_back(generator() % columnCount);
    }
  }
  return sets;
}

////////////////////////////////////////////////////////////
/// @class BPOSDCodeTest
/// @brief Runs a test on several bivariate bicycle codes.
///
/// The parameter holds the preset name, the number of logical qubits and the number of checks of each type.
////////////////////////////////////////////////////////////
class BPOSDCodeTest : public testing::TestWithParam<std::tuple<std::string, std::uint16_t, std::size_t>> {};

////////////////////////////////////////////////////////////
/// @brief Runs the code tests on the [[18,4,4]] and the [[72,12,6]] code.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    Presets,
    BPOSDCodeTest,
    testing::Values(std::tuple("18", 4, 9), std::tuple("72", 12, 36)),
    [](const testing::TestParamInfo<BPOSDCodeTest::ParamType>& info) { return "N" + std::get<0>(info.param); });

////////////////////////////////////////////////////////////
/// @brief Builds a detector of one check.
///
/// @param family Check family.
/// @param check Index of the check qubit.
/// @param round Measurement round.
/// @return Detector.
////////////////////////////////////////////////////////////
static Detector MakeDetector(const DetectorFamily family, const std::uint16_t check, const std::uint64_t round = 0) {
  Detector detector{{{check, 0}, {round}}};
  detector.family = family;
  return detector;
}

////////////////////////////////////////////////////////////
/// @brief Builds a Pauli fault on an idle qubit with a certain outcome.
///
/// @param qubit Index of the qubit.
/// @param label Pauli letter of the fault.
/// @param detectors Detectors that fire.
/// @param observables Logical flips.
/// @return Fault event.
////////////////////////////////////////////////////////////
static FaultEvent MakeFault(
    const std::uint16_t qubit,
    const std::string& label,
    const std::vector<Detector>& detectors,
    const QubitPauliCorrections& observables = {}) {
  FaultEvent event;
  event.faultOperationType = label;
  event.circuitLocation = {0, "I", {{qubit, 0}}};
  event.outcomes.push_back({1.0, detectors, observables, 0});
  return event;
}

////////////////////////////////////////////////////////////
/// @brief Applies depolarizing noise to idle qubits, so that X, Y and Z faults have half of the error rate each.
///
/// The error rate is the worst-case infidelity. An eigenstate of one of the three errors is not changed by it, so the
/// errors have a total probability of 3/2 of the error rate.
///
/// @param encoding Encoding without error correction.
/// @param noise Noise object.
/// @param qubitCount Number of idle qubits.
////////////////////////////////////////////////////////////
static void InitializeIdleNoise(Encoding& encoding, Noise& noise, const std::uint16_t qubitCount) {
  InstructionCycle idle;
  for (std::uint16_t qubit = 0; qubit < qubitCount; ++qubit) {
    idle["I"].push_back({qubit, 0});
  }
  const PauliEigenstate initialization{{{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  encoding().Initialize(
      {{"Test", {idle}}}, {{initialization, {{observable, "Test"}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Initializes a bivariate bicycle code with idle logical qubits and its localized noise.
///
/// @param encoding Bivariate bicycle code.
/// @param noise Noise object.
/// @param logicalQubitCount Number of logical qubits.
/// @param axes Preparation axis of each logical qubit, repeated until all have one.
/// @param plusEigen Whether to prepare +1 eigenstates.
////////////////////////////////////////////////////////////
static void InitializeCode(
    Encoding& encoding,
    Noise& noise,
    const std::uint16_t logicalQubitCount,
    const std::string& axes,
    const bool plusEigen = true) {
  InstructionCycle idle;
  PauliEigenstate initialization;
  for (std::uint16_t index = 0; index < logicalQubitCount; ++index) {
    idle["I"].push_back({index, 0});
    initialization[{index, 0}] = {axes[index % axes.size()], plusEigen};
  }
  encoding().Initialize(
      {{"Test", {idle}}},
      {{initialization, {{PauliOperator{false, {}}, "Test"}}}},
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Faults with the same detectors and the same logical flips share a column.
///
/// With error rate 0.02, each of X, Y and Z has probability 0.01 on each of the three qubits. Outcomes 0 and 1 share a
/// location, so they add up to 0.02. Combined with outcome 3 at another location, an odd number occurs with probability
/// 0.02 * 0.99 + 0.98 * 0.01.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, MergesFaultsWithTheSameEffect) {
  const Detector z0 = MakeDetector(DetectorFamily::Z_CHECK, 0);
  const Detector z1 = MakeDetector(DetectorFamily::Z_CHECK, 1);
  const Detector z2 = MakeDetector(DetectorFamily::Z_CHECK, 2);
  const Detector x0 = MakeDetector(DetectorFamily::X_CHECK, 0);
  const QubitCoordinates logicalQubit{5, 0};
  const QubitPauliCorrections flip = {{logicalQubit, {'X'}}};
  FaultEvent artificial = MakeFault(0, "ArtificialBoundary", {MakeDetector(DetectorFamily::GENERIC, 9)});
  artificial.synthetic = true;
  const std::vector<FaultEvent> events = {
      MakeFault(0, "X", {z0, z1}),
      MakeFault(0, "Y", {z1, x0, z0}),
      MakeFault(0, "Z", {x0}),
      MakeFault(1, "X", {z0, z1}),
      artificial,
      MakeFault(1, "Y", {z1, z2}, flip),
      MakeFault(1, "Z", {}),
      // The same detectors as outcome 0, but another logical flip.
      MakeFault(2, "X", {z0, z1}, flip),
      // A detector that fires twice does not fire.
      MakeFault(2, "Y", {z0, z2, z1, z2}, flip),
      // No detector reports this logical flip.
      MakeFault(2, "Z", {}, flip)};
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.02, 0.02, 1});
  InitializeIdleNoise(encoding, noise, 3);
  const BPOSDTestAccess decoder(events, noise);

  EXPECT_EQ(decoder.matrices->outcomeDescriptors.size(), 9U);
  ASSERT_EQ(decoder.matrices->errorTypes.size(), 2U);
  const BPOSDErrorTypeMatrices& xErrors = decoder.matrices->errorTypes[0];
  EXPECT_EQ(xErrors.detectorFamily, DetectorFamily::Z_CHECK);
  EXPECT_EQ(xErrors.correctionLetter, 'X');
  EXPECT_EQ(xErrors.rowDetectors, (std::vector<Detector>{z0, z1, z2}));
  EXPECT_EQ(xErrors.rowLogicalQubits, std::vector<QubitCoordinates>{logicalQubit});
  EXPECT_TRUE(SameMatrix(xErrors.decodingMatrix, Eigen::MatrixXi{{1, 0, 1}, {1, 1, 1}, {0, 1, 0}}));
  EXPECT_TRUE(SameMatrix(xErrors.logicalCorrectionMatrix, Eigen::MatrixXi{{0, 1, 1}}));
  EXPECT_EQ(xErrors.columnOutcomes, (std::vector<std::vector<std::size_t>>{{0, 1, 3}, {4}, {6, 7}}));
  ASSERT_EQ(decoder.columnProbabilities[0].size(), 3U);
  EXPECT_NEAR(decoder.columnProbabilities[0][0], 0.0296, PROBABILITY_TOLERANCE);
  EXPECT_NEAR(decoder.columnProbabilities[0][1], 0.01, PROBABILITY_TOLERANCE);
  EXPECT_NEAR(decoder.columnProbabilities[0][2], 0.02, PROBABILITY_TOLERANCE);

  // No fault flips a logical qubit with Z, so this error type has nothing to correct.
  const BPOSDErrorTypeMatrices& zErrors = decoder.matrices->errorTypes[1];
  EXPECT_EQ(zErrors.detectorFamily, DetectorFamily::X_CHECK);
  EXPECT_EQ(zErrors.correctionLetter, 'Z');
  EXPECT_EQ(zErrors.rowDetectors, std::vector<Detector>{x0});
  EXPECT_TRUE(zErrors.rowLogicalQubits.empty());
  EXPECT_EQ(zErrors.decodingMatrix.rows(), 1);
  EXPECT_EQ(zErrors.decodingMatrix.cols(), 0);
  EXPECT_EQ(zErrors.logicalCorrectionMatrix.cols(), 0);
  EXPECT_TRUE(decoder.columnProbabilities[1].empty());
}

////////////////////////////////////////////////////////////
/// @brief A random outcome contributes its own share, and a fault that cannot occur keeps a small probability.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, WeighsRandomAndImpossibleOutcomes) {
  const Detector z0 = MakeDetector(DetectorFamily::Z_CHECK, 0);
  const Detector z1 = MakeDetector(DetectorFamily::Z_CHECK, 1);
  const QubitPauliCorrections flip = {{{0, 0}, {'X'}}};
  FaultEvent random = MakeFault(0, "X", {});
  random.outcomes = {{0.25, {z0}, flip, 0}, {0.75, {z1}, {}, 1}};
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.02, 0.02, 1});
  InitializeIdleNoise(encoding, noise, 1);
  // The noise acts on qubit 0 only.
  const BPOSDTestAccess decoder(
      {random, MakeFault(0, "Y", {}), MakeFault(0, "Z", {}), MakeFault(7, "X", {z0, z1})}, noise);
  ASSERT_EQ(decoder.columnProbabilities[0].size(), 3U);
  EXPECT_NEAR(decoder.columnProbabilities[0][0], 0.0025, PROBABILITY_TOLERANCE);
  EXPECT_NEAR(decoder.columnProbabilities[0][1], 0.0075, PROBABILITY_TOLERANCE);
  EXPECT_DOUBLE_EQ(decoder.columnProbabilities[0][2], BPOSD_PROBABILITY_MARGIN);
}

////////////////////////////////////////////////////////////
/// @brief Unsupported detectors, logical flips and encodings, and faults that are missing, are rejected.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, RejectsUnsupportedFaults) {
  const Detector z0 = MakeDetector(DetectorFamily::Z_CHECK, 0);
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.02, 0.02, 1});
  InitializeIdleNoise(encoding, noise, 1);
  const std::vector<FaultEvent> valid = {
      MakeFault(0, "X", {z0}, {{{0, 0}, {'X'}}}), MakeFault(0, "Y", {z0}), MakeFault(0, "Z", {})};
  EXPECT_NO_THROW(BPOSD(valid, noise));

  std::vector<FaultEvent> events = valid;
  events[1].outcomes[0].detectors = {MakeDetector(DetectorFamily::GENERIC, 0)};
  EXPECT_THROW(BPOSD(events, noise), std::invalid_argument);
  events = valid;
  events[1].outcomes[0].observables = {{{0, 0}, {'Y'}}};
  EXPECT_THROW(BPOSD(events, noise), std::invalid_argument);
  events = valid;
  events.pop_back();
  EXPECT_THROW(BPOSD(events, noise), std::runtime_error);
  EXPECT_THROW(BPOSD(encoding(), noise, "Test"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The rows of the decoding matrices follow the order in which the encoding registered its detectors.
///
/// The code registers all checks of a round before the next round, so check c of round r is in row r * checkCount + c.
/// A decoder built from the faults alone has the same rows, also when the faults are listed in reverse.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, RowsFollowRegisteredDetectors) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  Encoding encoding("BivariateBicycleCode(" + name + "|2)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
  InitializeCode(encoding, noise, logicalQubitCount, "ZX");
  const BPOSDTestAccess decoder(encoding(), noise, "Test");
  const auto* code = dynamic_cast<const ErrorCorrectionCodeBase*>(&encoding());
  ASSERT_NE(code, nullptr);
  std::vector<FaultEvent> events = encoding().GetFaultOutcomes(noise, "Test");
  std::reverse(events.begin(), events.end());
  const BPOSDTestAccess fromEvents(events, noise);
  ASSERT_EQ(decoder.matrices->errorTypes.size(), 2U);
  for (std::size_t index = 0; index < 2; ++index) {
    const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[index];
    SCOPED_TRACE(std::string("errors ") + errorType.correctionLetter);
    std::vector<Detector> registered;
    for (const Detector& detector : code->GetRegisteredDetectors()) {
      if (detector.family == errorType.detectorFamily) {
        registered.push_back(detector);
      }
    }
    EXPECT_EQ(errorType.rowDetectors, registered);
    EXPECT_EQ(fromEvents.matrices->errorTypes[index].rowDetectors, registered);

    // One ideal round follows the two noisy ones.
    ASSERT_EQ(errorType.rowDetectors.size(), 3 * checkCount);
    ASSERT_EQ(errorType.detectorRows.size(), errorType.rowDetectors.size());
    const std::size_t firstCheck = ((errorType.detectorFamily == DetectorFamily::X_CHECK) ? 0 : 3 * checkCount);
    for (std::size_t row = 0; row < errorType.rowDetectors.size(); ++row) {
      const Detector& detector = errorType.rowDetectors[row];
      EXPECT_EQ(
          detector,
          MakeDetector(
              errorType.detectorFamily, static_cast<std::uint16_t>(firstCheck + row % checkCount), row / checkCount))
          << "row " << row;
      EXPECT_EQ(errorType.detectorRows.at({detector.begin(), detector.end()}), row);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every calibrated fault is in the column with its detectors and logical flips.
///
/// Checks both matrices against the faults themselves, and the probabilities against a separate count of the faults at
/// each location. For error rate p, a fault has probability p/2 on one qubit and p/12 on two, because 1 of the 3 and 3
/// of the 15 errors leave the worst-case state unchanged. Covers logical |0>, |+> and a mixture of
/// both, in which each error type corrects only some of the logical qubits.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, ColumnsMatchCalibratedFaults) {
  constexpr double strength = 1e-3;
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  for (const std::string axes : {"Z", "X", "ZX"}) {
    SCOPED_TRACE("logical axes " + axes);
    Encoding encoding("BivariateBicycleCode(" + name + "|1)");
    Noise noise("Depolarizing[CircuitLevel(1)]", {strength, strength, 1});
    InitializeCode(encoding, noise, logicalQubitCount, axes);
    const BPOSDTestAccess decoder(encoding(), noise, "Test");

    std::vector<std::pair<const FaultEvent*, const FaultOutcome*>> outcomes;
    for (const FaultEvent& event : encoding().GetFaultOutcomes(noise, "Test")) {
      for (const FaultOutcome& outcome : event.outcomes) {
        if (!event.synthetic) {
          outcomes.emplace_back(&event, &outcome);
        }
      }
    }
    ASSERT_EQ(decoder.matrices->outcomeDescriptors.size(), outcomes.size());
    ASSERT_EQ(decoder.matrices->errorTypes.size(), 2U);
    for (std::size_t index = 0; index < 2; ++index) {
      const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[index];
      SCOPED_TRACE(std::string("errors ") + errorType.correctionLetter);
      // One ideal round follows the noisy one, and each has all checks of this type.
      EXPECT_EQ(errorType.rowDetectors.size(), 2 * checkCount);
      EXPECT_EQ(errorType.decodingMatrix.rows(), static_cast<Eigen::Index>(2 * checkCount));
      const char preparedAxis = ((errorType.correctionLetter == 'X') ? 'Z' : 'X');
      const std::size_t expectedLogicalCount =
          ((axes.find(preparedAxis) == std::string::npos) ? 0 : (logicalQubitCount / axes.size()));
      ASSERT_EQ(errorType.rowLogicalQubits.size(), expectedLogicalCount);
      EXPECT_EQ(errorType.logicalCorrectionMatrix.rows(), static_cast<Eigen::Index>(expectedLogicalCount));
      if (expectedLogicalCount == 0) {
        EXPECT_EQ(errorType.decodingMatrix.cols(), 0);
        continue;
      }

      using DetectorLabels = std::set<std::pair<std::uint16_t, std::uint64_t>>;
      using Effect = std::pair<DetectorLabels, std::set<QubitCoordinates>>;
      using Location = std::tuple<std::uint64_t, std::string, std::vector<QubitCoordinates>>;
      std::map<Effect, std::map<Location, double>> expected;
      std::map<Effect, std::set<std::size_t>> expectedOutcomes;
      for (std::size_t position = 0; position < outcomes.size(); ++position) {
        const auto& [event, outcome] = outcomes[position];
        Effect effect;
        for (const Detector& detector : outcome->detectors) {
          if (detector.family == errorType.detectorFamily) {
            effect.first.emplace(detector.begin()->first[0], detector.begin()->second.front());
          }
        }
        for (const auto& [logicalQubit, letters] : outcome->observables) {
          if (std::count(letters.begin(), letters.end(), errorType.correctionLetter) == 1) {
            effect.second.insert(logicalQubit);
          }
        }
        if (effect.first.empty()) {
          EXPECT_TRUE(effect.second.empty());
          continue;
        }
        const CircuitLocation& location = event->circuitLocation;
        expected[effect][{location.cycleIndex, location.operationType, location.qubits}] +=
            strength / ((location.qubits.size() == 2) ? 12 : 2);
        expectedOutcomes[effect].insert(position);
      }

      // The numbers of columns and of effects agree, and every column has an effect, so no effect has two columns.
      const auto columnCount = static_cast<Eigen::Index>(expected.size());
      ASSERT_EQ(errorType.decodingMatrix.cols(), columnCount);
      ASSERT_EQ(errorType.logicalCorrectionMatrix.cols(), columnCount);
      ASSERT_EQ(errorType.columnOutcomes.size(), expected.size());
      ASSERT_EQ(decoder.columnProbabilities[index].size(), expected.size());
      std::set<Effect> seen;
      for (std::size_t column = 0; column < expected.size(); ++column) {
        const auto matrixColumn = static_cast<Eigen::Index>(column);
        Effect effect;
        for (BPOSDSparseMatrix::InnerIterator entry(errorType.decodingMatrix, matrixColumn); entry; ++entry) {
          EXPECT_EQ(entry.value(), 1);
          const Detector& detector = errorType.rowDetectors.at(static_cast<std::size_t>(entry.row()));
          effect.first.emplace(detector.begin()->first[0], detector.begin()->second.front());
        }
        for (BPOSDSparseMatrix::InnerIterator entry(errorType.logicalCorrectionMatrix, matrixColumn); entry; ++entry) {
          EXPECT_EQ(entry.value(), 1);
          effect.second.insert(errorType.rowLogicalQubits.at(static_cast<std::size_t>(entry.row())));
        }
        EXPECT_TRUE(seen.insert(effect).second);
        ASSERT_TRUE(expected.contains(effect));
        const std::vector<std::size_t>& merged = errorType.columnOutcomes[column];
        EXPECT_EQ(std::set<std::size_t>(merged.begin(), merged.end()), expectedOutcomes.at(effect));
        double probability = 0.0;
        for (const auto& [location, local] : expected.at(effect)) {
          (void)(location);
          probability = probability * (1.0 - local) + (1.0 - probability) * local;
        }
        EXPECT_NEAR(decoder.columnProbabilities[index][column], probability, PROBABILITY_TOLERANCE);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A new error rate changes only the probabilities, and gives the same decoder as building it at that rate.
///
/// The new decoder uses the saved calibration, and a copy keeps its probabilities when the original changes.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, RefreshKeepsMatricesAndCalibration) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  Encoding encoding("BivariateBicycleCode(" + name + "|1)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 5e-3, 2});
  noise.localization().UpdateNoiseParameter(1e-3, 0);
  InitializeCode(encoding, noise, logicalQubitCount, "Z");
  BPOSDTestAccess decoder(encoding(), noise, "Test");
  const auto [initialization, observable, identifier] =
      ResolveFaultOutcomeCacheContexts(encoding(), "Test", false).front();
  const std::filesystem::path calibrationPath = BuildFaultOutcomeCachePath(
      encoding(), noise, identifier, initialization, observable, DecoderFaultModelMode::ADAPTIVE);
  ASSERT_TRUE(std::filesystem::exists(calibrationPath));
  // An old time stamp shows whether the file is written again.
  const auto oldTime = std::filesystem::last_write_time(calibrationPath) - std::chrono::hours(1);
  std::filesystem::last_write_time(calibrationPath, oldTime);
  const std::shared_ptr<const BPOSDMatrices> matrices = decoder.matrices;
  const std::vector<std::vector<double>> oldProbabilities = decoder.columnProbabilities;
  const BPOSDTestAccess copy(decoder);

  noise.localization().UpdateNoiseParameter(5e-3, 0);
  decoder.RefreshDecoderWeights(noise);
  EXPECT_EQ(decoder.matrices, matrices);
  EXPECT_EQ(copy.matrices, matrices);
  EXPECT_EQ(copy.columnProbabilities, oldProbabilities);
  ASSERT_EQ(decoder.columnProbabilities[0].size(), oldProbabilities[0].size());
  for (std::size_t column = 0; column < oldProbabilities[0].size(); ++column) {
    EXPECT_GT(decoder.columnProbabilities[0][column], 4.0 * oldProbabilities[0][column]);
  }

  Encoding otherEncoding("BivariateBicycleCode(" + name + "|1)");
  Noise otherNoise("Depolarizing[CircuitLevel(1)]", {5e-3, 5e-3, 1});
  InitializeCode(otherEncoding, otherNoise, logicalQubitCount, "Z");
  const BPOSDTestAccess rebuilt(otherEncoding(), otherNoise, "Test");
  const BPOSDErrorTypeMatrices& rebuiltErrors = rebuilt.matrices->errorTypes[0];
  const BPOSDErrorTypeMatrices& oldErrors = matrices->errorTypes[0];
  EXPECT_TRUE(SameMatrix(rebuiltErrors.decodingMatrix, oldErrors.decodingMatrix.cast<int>()));
  EXPECT_TRUE(SameMatrix(rebuiltErrors.logicalCorrectionMatrix, oldErrors.logicalCorrectionMatrix.cast<int>()));
  EXPECT_EQ(rebuilt.columnProbabilities, decoder.columnProbabilities);
  EXPECT_EQ(std::filesystem::last_write_time(calibrationPath), oldTime);
}

////////////////////////////////////////////////////////////
/// @brief Every calibrated fault on its own is decoded to its own logical flips.
///
/// No two faults with the same detectors differ in their logical flips, so a fault that is more likely than any
/// combination must be decoded correctly. Covers logical |0>, |+> and a mixture of both. The columns found must fire
/// exactly the detectors that they were given.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, DecodesEverySingleFault) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  for (const std::string axes : {"Z", "X", "ZX"}) {
    SCOPED_TRACE("logical axes " + axes);
    Encoding encoding("BivariateBicycleCode(" + name + "|1)");
    Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
    InitializeCode(encoding, noise, logicalQubitCount, axes);
    BPOSDTestAccess decoder(encoding(), noise, "Test");
    std::size_t logicalFlipCount = 0;
    std::size_t wrongCount = 0;
    for (const FaultEvent& event : encoding().GetFaultOutcomes(noise, "Test")) {
      if (event.synthetic) {
        continue;
      }
      ASSERT_EQ(event.outcomes.size(), 1U);
      const FaultOutcome& outcome = event.outcomes.front();
      wrongCount += ((decoder.Decode(outcome.detectors) != outcome.observables) ? 1 : 0);
      logicalFlipCount += (outcome.observables.empty() ? 0 : 1);
    }
    EXPECT_EQ(wrongCount, 0U);
    EXPECT_GT(logicalFlipCount, 0U);

    for (std::size_t index = 0; index < 2; ++index) {
      const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[index];
      std::size_t unexplainedCount = 0;
      for (std::size_t column = 0; column < errorType.columnOutcomes.size(); ++column) {
        const std::vector<std::uint8_t> syndrome = ComputeSyndrome(errorType, {column});
        unexplainedCount += ((ComputeSyndrome(errorType, decoder.FindColumns(index, syndrome)) != syndrome) ? 1 : 0);
      }
      EXPECT_EQ(unexplainedCount, 0U);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Several faults at once are explained by the columns found, whichever decoding stage finds them.
///
/// Few rounds of belief propagation leave part of the cases to ordered statistics decoding. The logical flips are those
/// of the columns found, which may differ from those of the faults. A detector that is listed twice does not count.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, ExplainsSeveralFaults) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  Encoding encoding("BivariateBicycleCode(" + name + "|1)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
  InitializeCode(encoding, noise, logicalQubitCount, "ZX");
  BPOSDSettings settings;
  settings.maximumIterations = 20;
  BPOSDTestAccess decoder(encoding(), noise, "Test", settings);
  constexpr std::size_t setCount = 100;
  for (std::size_t index = 0; index < 2; ++index) {
    const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[index];
    SCOPED_TRACE(std::string("errors ") + errorType.correctionLetter);
    const std::size_t oldCount = decoder.orderedStatisticsCount;
    for (const std::vector<std::size_t>& faults : DrawColumnSets(errorType.columnOutcomes.size(), 6, setCount)) {
      const std::vector<std::uint8_t> syndrome = ComputeSyndrome(errorType, faults);
      const std::vector<std::size_t> found = decoder.FindColumns(index, syndrome);
      EXPECT_EQ(ComputeSyndrome(errorType, found), syndrome);
      Eigen::VectorXi flips = Eigen::VectorXi::Zero(errorType.logicalCorrectionMatrix.rows());
      for (const std::size_t column : found) {
        flips += errorType.logicalCorrectionMatrix.col(static_cast<Eigen::Index>(column)).cast<int>().toDense();
      }
      QubitPauliCorrections expected;
      for (Eigen::Index row = 0; row < flips.size(); ++row) {
        if (flips[row] % 2 == 1) {
          expected[errorType.rowLogicalQubits[static_cast<std::size_t>(row)]] = {errorType.correctionLetter};
        }
      }
      std::vector<Detector> fired = ListFiredDetectors(errorType, syndrome);
      EXPECT_EQ(decoder.Decode(fired), expected);
      fired.insert(fired.end(), {errorType.rowDetectors.back(), errorType.rowDetectors.back()});
      EXPECT_EQ(decoder.Decode(fired), expected);
    }
    // Each case is decoded three times.
    EXPECT_GT(decoder.orderedStatisticsCount, oldCount);
    EXPECT_LT(decoder.orderedStatisticsCount, oldCount + 3 * setCount);
  }
}

////////////////////////////////////////////////////////////
/// @brief Copies decode like the original, and a new error rate gives the answers of a decoder built at that rate.
///
/// A copy made before the change keeps answering for the old rate. Few rounds of belief propagation make sure that both
/// decoding stages use the new probabilities.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, CopiesAndRefreshedDecodersDecodeIndependently) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  // Two-qubit and one-qubit faults change by different factors, so that the likeliest explanation can change.
  Encoding encoding("BivariateBicycleCode(" + name + "|1)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 0.3, 2});
  noise.localization().UpdateNoiseParameter(1e-3, 0);
  InitializeCode(encoding, noise, logicalQubitCount, "Z");
  BPOSDSettings settings;
  settings.maximumIterations = 20;
  BPOSDTestAccess decoder(encoding(), noise, "Test", settings);
  const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[0];
  std::vector<std::vector<std::uint8_t>> syndromes;
  std::vector<std::vector<std::size_t>> oldAnswers;
  for (const std::vector<std::size_t>& faults : DrawColumnSets(errorType.columnOutcomes.size(), 6, 60)) {
    syndromes.push_back(ComputeSyndrome(errorType, faults));
    oldAnswers.push_back(decoder.FindColumns(0, syndromes.back()));
  }
  EXPECT_GT(decoder.orderedStatisticsCount, 0U);
  BPOSDTestAccess copy(decoder);
  EXPECT_EQ(copy.orderedStatisticsCount, 0U);
  const std::unique_ptr<DecoderBase> clone = decoder.Clone();

  noise.localization().UpdateNoiseParameter(0.3, 0);
  decoder.RefreshDecoderWeights(noise);
  BPOSDTestAccess rebuilt(encoding(), noise, "Test", settings);
  std::size_t changedCount = 0;
  for (std::size_t index = 0; index < syndromes.size(); ++index) {
    const std::vector<Detector> fired = ListFiredDetectors(errorType, syndromes[index]);
    const std::vector<std::size_t> refreshed = decoder.FindColumns(0, syndromes[index]);
    EXPECT_EQ(refreshed, rebuilt.FindColumns(0, syndromes[index]));
    EXPECT_EQ(copy.FindColumns(0, syndromes[index]), oldAnswers[index]);
    EXPECT_EQ(clone->Decode(fired), copy.Decode(fired));
    changedCount += ((refreshed != oldAnswers[index]) ? 1 : 0);
  }
  EXPECT_GT(changedCount, 0U);
  EXPECT_GT(copy.orderedStatisticsCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief An error type that flips no logical qubit is not decoded, but its detectors are still known.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, SkipsIrrelevantErrors) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  Encoding encoding("BivariateBicycleCode(" + name + "|1)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
  InitializeCode(encoding, noise, logicalQubitCount, "Z");
  BPOSDTestAccess decoder(encoding(), noise, "Test");
  EXPECT_TRUE(decoder.Decode({}).empty());
  const std::vector<Detector>& xChecks = decoder.matrices->errorTypes[1].rowDetectors;
  ASSERT_FALSE(xChecks.empty());
  // No fault fires this pattern, which would be an error if it were decoded.
  EXPECT_TRUE(decoder.Decode({xChecks.front()}).empty());
  EXPECT_EQ(decoder.orderedStatisticsCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Logical states in X and Z of either sign are accepted, and one Y state is rejected before calibration.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, RejectsLogicalY) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  for (const bool plusEigen : {true, false}) {
    for (const std::string axes : {"X", "Z", "Y", "ZZZY"}) {
      SCOPED_TRACE(axes + (plusEigen ? " +" : " -"));
      Encoding encoding("BivariateBicycleCode(" + name + "|1)");
      Noise noise("Depolarizing[CodeCapacity]", {1e-3, 1e-3, 1});
      InitializeCode(encoding, noise, logicalQubitCount, axes, plusEigen);
      if (axes.find('Y') == std::string::npos) {
        EXPECT_NO_THROW(BPOSD(encoding(), noise, "Test"));
        continue;
      }
      EXPECT_THROW(BPOSD(encoding(), noise, "Test"), std::invalid_argument);
      const auto [initialization, observable, identifier] =
          ResolveFaultOutcomeCacheContexts(encoding(), "Test", false).front();
      EXPECT_FALSE(
          std::filesystem::exists(BuildFaultOutcomeCachePath(
              encoding(), noise, identifier, initialization, observable, DecoderFaultModelMode::ADAPTIVE)));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Ordered statistics decoding finds the most likely solution of small matrices.
///
/// Compares it with a search of all sets of columns. The matrices have at most two free columns, that is, columns minus
/// rank, so that every solution sets at most two of them, and both search methods try them all. The default order is
/// larger and must be reduced. The likelihood is the product of the probabilities of the columns set, which is what the
/// search minimizes the logarithm of. Belief propagation runs for one round, and the cases that it solves are left out.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, FindsTheMostLikelySolution) {
  std::mt19937_64 generator(11);
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.1, 0.1, 1});
  constexpr std::uint16_t faultCount = 7;
  InitializeIdleNoise(encoding, noise, faultCount);
  std::map<BPOSDSearchMethod, std::size_t> testedCounts;
  std::size_t choiceCount = 0;
  for (std::size_t trial = 0; trial < 150; ++trial) {
    std::vector<FaultEvent> events;
    for (std::uint16_t fault = 0; fault < faultCount; ++fault) {
      std::vector<Detector> detectors;
      for (std::uint16_t check = 0; check < 6; ++check) {
        if (generator() % 2 == 0) {
          detectors.push_back(MakeDetector(DetectorFamily::Z_CHECK, check));
        }
      }
      // The share of this outcome gives each column its own probability.
      const double share = 0.05 + 0.9 * static_cast<double>(generator() % 1000) / 1000.0;
      FaultEvent event = MakeFault(fault, "X", detectors, {{{0, 0}, {'X'}}});
      event.outcomes.front().probability = share;
      event.outcomes.push_back({1.0 - share, {}, {}, 1});
      events.push_back(event);
      events.push_back(MakeFault(fault, "Y", {}));
      events.push_back(MakeFault(fault, "Z", {}));
    }
    BPOSDSettings settings;
    settings.maximumIterations = 1;
    if (trial % 2 == 0) {
      settings.searchMethod = BPOSDSearchMethod::EXHAUSTIVE;
    }
    BPOSDTestAccess decoder(events, noise, settings);
    const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[0];
    const std::size_t columnCount = errorType.columnOutcomes.size();
    std::map<std::vector<std::uint8_t>, std::vector<double>> weights;
    for (std::size_t mask = 0; mask < (std::size_t{1} << columnCount); ++mask) {
      std::vector<std::size_t> columns;
      double weight = 0.0;
      for (std::size_t column = 0; column < columnCount; ++column) {
        if (((mask >> column) & 1) != 0) {
          columns.push_back(column);
          weight -= std::log(decoder.columnProbabilities[0][column]);
        }
      }
      weights[ComputeSyndrome(errorType, columns)].push_back(weight);
    }
    // Every syndrome has 2^k solutions, where k is the number of free columns.
    if (weights.begin()->second.size() > 4) {
      continue;
    }
    for (const auto& [syndrome, solutionWeights] : weights) {
      const std::size_t oldCount = decoder.orderedStatisticsCount;
      const std::vector<std::size_t> found = decoder.FindColumns(0, syndrome);
      EXPECT_EQ(ComputeSyndrome(errorType, found), syndrome);
      if (decoder.orderedStatisticsCount == oldCount) {
        continue;
      }
      double weight = 0.0;
      for (const std::size_t column : found) {
        weight -= std::log(decoder.columnProbabilities[0][column]);
      }
      EXPECT_NEAR(weight, *std::min_element(solutionWeights.begin(), solutionWeights.end()), 1e-9);
      ++testedCounts[settings.searchMethod];
      choiceCount += ((solutionWeights.size() > 1) ? 1 : 0);
    }
  }
  EXPECT_GT(testedCounts[BPOSDSearchMethod::EXHAUSTIVE], 100U);
  EXPECT_GT(testedCounts[BPOSDSearchMethod::COMBINATION_SWEEP], 100U);
  EXPECT_GT(choiceCount, 100U);
}

////////////////////////////////////////////////////////////
/// @brief Unknown detectors, and detectors that no combination of faults fires, are rejected.
///
/// Every fault fires two of the three detectors, so an odd number cannot fire. The library gives no warning of this.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, RejectsImpossibleDetectors) {
  const Detector z0 = MakeDetector(DetectorFamily::Z_CHECK, 0);
  const Detector z1 = MakeDetector(DetectorFamily::Z_CHECK, 1);
  const Detector z2 = MakeDetector(DetectorFamily::Z_CHECK, 2);
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.02, 0.02, 1});
  InitializeIdleNoise(encoding, noise, 1);
  const QubitPauliCorrections flip = {{{0, 0}, {'X'}}};
  for (const BPOSDSearchMethod method :
       {BPOSDSearchMethod::ORDER_ZERO, BPOSDSearchMethod::EXHAUSTIVE, BPOSDSearchMethod::COMBINATION_SWEEP}) {
    for (const BPOSDMessageRule rule : {BPOSDMessageRule::MINIMUM_SUM, BPOSDMessageRule::PRODUCT_SUM}) {
      BPOSDSettings settings;
      settings.messageRule = rule;
      settings.searchMethod = method;
      settings.searchOrder = ((method == BPOSDSearchMethod::ORDER_ZERO) ? 0 : 7);
      settings.maximumIterations = 50;
      BPOSD decoder(
          {MakeFault(0, "X", {z0, z1}, flip), MakeFault(0, "Y", {z1, z2}), MakeFault(0, "Z", {})}, noise, settings);
      EXPECT_EQ(decoder.Decode({z0, z1}), flip);
      EXPECT_EQ(decoder.Decode({z0, z2}), flip);
      EXPECT_TRUE(decoder.Decode({z2, z1}).empty());
      EXPECT_THROW(decoder.Decode({z0}), std::runtime_error);
      EXPECT_THROW(decoder.Decode({z0, z1, z2}), std::runtime_error);
      // An error does not affect later calls.
      EXPECT_EQ(decoder.Decode({z0, z1}), flip);
      EXPECT_THROW(decoder.Decode({MakeDetector(DetectorFamily::Z_CHECK, 3)}), std::invalid_argument);
      EXPECT_THROW(decoder.Decode({MakeDetector(DetectorFamily::X_CHECK, 0)}), std::invalid_argument);
      EXPECT_THROW(decoder.Decode({MakeDetector(DetectorFamily::Z_CHECK, 0, 1)}), std::invalid_argument);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The default settings are valid, and settings that contradict each other or are out of range are not.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, ValidatesSettings) {
  EXPECT_NO_THROW(ValidateBPOSDSettings({}));
  const auto Change = [](const auto& change) {
    BPOSDSettings settings;
    change(settings);
    return settings;
  };
  const std::vector<BPOSDSettings> invalid = {
      Change([](BPOSDSettings& s) { s.maximumIterations = 0; }),
      Change([](BPOSDSettings& s) { s.minimumSumScaling = -0.1; }),
      Change([](BPOSDSettings& s) { s.minimumSumScaling = 1.1; }),
      Change([](BPOSDSettings& s) { s.minimumSumScaling = std::nan(""); }),
      Change([](BPOSDSettings& s) { s.searchOrder = 0; }),
      Change([](BPOSDSettings& s) { s.searchMethod = BPOSDSearchMethod::ORDER_ZERO; }),
      Change([](BPOSDSettings& s) {
        s.searchMethod = BPOSDSearchMethod::EXHAUSTIVE;
        s.searchOrder = BPOSD_MAXIMUM_EXHAUSTIVE_ORDER + 1;
      })};
  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.02, 0.02, 1});
  InitializeIdleNoise(encoding, noise, 1);
  const std::vector<FaultEvent> events = {MakeFault(0, "X", {}), MakeFault(0, "Y", {}), MakeFault(0, "Z", {})};
  for (const BPOSDSettings& settings : invalid) {
    EXPECT_THROW(ValidateBPOSDSettings(settings), std::invalid_argument);
    EXPECT_THROW(BPOSD(events, noise, settings), std::invalid_argument);
    EXPECT_THROW(BPOSD(encoding(), noise, "Test", settings), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Every setting is read from the decoder name, and equal settings are written as one name.
////////////////////////////////////////////////////////////
TEST(BPOSDTest, ReadsAndWritesDecoderNames) {
  const std::map<std::string, std::string> canonicalNames = {
      {"BPOSD", "BPOSD(ms|osd_cs|7|10000|0)"},
      {"BPOSD(ms)", "BPOSD(ms|osd_cs|7|10000|0)"},
      {" BPOSD( ms | osd_cs | 07 | 10000 | 0.0 ) ", "BPOSD(ms|osd_cs|7|10000|0)"},
      {"BPOSD(ms|osd_cs|7|10000|-0)", "BPOSD(ms|osd_cs|7|10000|0)"},
      {"BPOSD(ms|osd_0)", "BPOSD(ms|osd_0|0|10000|0)"},
      {"BPOSD(ms|osd_e|15|20|0.625)", "BPOSD(ms|osd_e|15|20|0.625)"},
      {"BPOSD(ms|osd_cs|60|1|1.0)", "BPOSD(ms|osd_cs|60|1|1)"},
      {"BPOSD(ps)", "BPOSD(ps|osd_cs|7|10000)"}};
  for (const auto& [name, canonicalName] : canonicalNames) {
    SCOPED_TRACE(name);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier(name), canonicalName);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier(canonicalName), canonicalName);
  }
  EXPECT_EQ(ParseBPOSDSettings(""), BPOSDSettings{});
  EXPECT_EQ(
      ParseBPOSDSettings("ms|osd_e|3|20|0.625"),
      (BPOSDSettings{BPOSDMessageRule::MINIMUM_SUM, BPOSDSearchMethod::EXHAUSTIVE, 3, 20, 0.625}));
  EXPECT_EQ(
      ParseBPOSDSettings("ps|osd_0|0|30"),
      (BPOSDSettings{BPOSDMessageRule::PRODUCT_SUM, BPOSDSearchMethod::ORDER_ZERO, 0, 30, 0.0}));
  for (const std::string arguments :
       {"MS",
        "|",
        "ms|",
        "ms|cs",
        "ms|osd_cs|-1",
        "ms|osd_cs|1.5",
        "ms|osd_cs|0",
        "ms|osd_0|1",
        "ms|osd_e|16",
        "ms|osd_cs|7|0",
        "ms|osd_cs|7|10|1.5",
        "ms|osd_cs|7|10|nan",
        "ps|osd_cs|7|10|0",
        "ms|osd_cs|7|10|0|0"}) {
    SCOPED_TRACE(arguments);
    EXPECT_THROW(ParseBPOSDSettings(arguments), std::invalid_argument);
    EXPECT_THROW(Decoding({"BPOSD(" + arguments + ")"}), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief The Decoding class builds, copies and refreshes BPOSD with the configured settings.
///
/// Covers construction from fault events, from an encoding, and for a circuit other than the initialized one. The
/// answers are compared with those of a decoder that is built directly.
////////////////////////////////////////////////////////////
TEST_P(BPOSDCodeTest, DecodesThroughTheDecodingClass) {
  const auto [name, logicalQubitCount, checkCount] = GetParam();
  (void)(checkCount);
  Encoding encoding("BivariateBicycleCode(" + name + "|1)");
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-2, 2});
  InitializeCode(encoding, noise, logicalQubitCount, "ZX");
  // One round of belief propagation followed by order 0 often differs from the default settings.
  const std::vector<std::string> names = {"BPOSD(ms|osd_cs|7|10000|0)", "BPOSD(ms|osd_0|0|1|0)"};
  Decoding decoding({"BPOSD", names[1], "BPOSD(ms|osd_cs)"});
  ASSERT_EQ(decoding.GetDecoderIdentifiers(), names);
  Decoding fromEvents = decoding;
  Decoding fromContext = decoding;
  fromEvents.Initialize(encoding().GetFaultOutcomes(noise, "Test"), noise);
  decoding.Initialize(encoding, noise, "Test");
  std::size_t differingCount = 0;
  for (std::size_t rate = 0; rate < 2; ++rate) {
    if (rate == 1) {
      noise.localization().UpdateNoiseParameter(1e-2, 0);
      decoding.RefreshDecoderWeights(encoding, noise, "Test");
      fromEvents.Initialize(encoding().GetFaultOutcomes(noise, "Test"), noise);
      fromContext = Decoding(names);
    }
    Decoding copy = decoding;
    BPOSDTestAccess expected(encoding(), noise, "Test");
    BPOSD expectedFast(encoding(), noise, "Test", ParseBPOSDSettings("ms|osd_0|0|1"));
    for (std::size_t index = 0; index < 2; ++index) {
      const BPOSDErrorTypeMatrices& errorType = expected.matrices->errorTypes[index];
      for (const std::vector<std::size_t>& faults : DrawColumnSets(errorType.columnOutcomes.size(), 4, 15)) {
        const std::vector<Detector> fired = ListFiredDetectors(errorType, ComputeSyndrome(errorType, faults));
        const std::unordered_map<std::string, QubitPauliCorrections> answers = {
            {names[0], expected.Decode(fired)}, {names[1], expectedFast.Decode(fired)}};
        EXPECT_EQ(decoding.Decode(fired), answers);
        EXPECT_EQ(copy.Decode(fired), answers);
        EXPECT_EQ(fromEvents.Decode(fired), answers);
        EXPECT_EQ(fromContext.DecodeWithContext(encoding(), noise, "Test", fired), answers);
        differingCount += ((answers.at(names[0]) != answers.at(names[1])) ? 1 : 0);
      }
    }
  }
  EXPECT_GT(differingCount, 0U);
}

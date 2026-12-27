////////////////////////////////////////////////////////////
/// @file test_bposd.cpp
/// @brief Tests for belief propagation with ordered statistics decoding (BP-OSD).
///
/// This test file checks:
/// - Merging of faults into columns, and the column probabilities, against values worked out by hand
/// - The matrices of the [[18,4,4]] and [[72,12,6]] bivariate bicycle codes against their calibrated faults
/// - Changed noise, copies of the decoder and reuse of the saved calibration
/// - Rejected detectors, logical flips, noise and logical states
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/BPOSD.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <map>
#include <memory>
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
/// @brief Gives the tests access to the matrices and the column probabilities.
////////////////////////////////////////////////////////////
class BPOSDTestAccess : public BPOSD {
  public:
    using BPOSD::BPOSD;
    using BPOSD::columnProbabilities;
    using BPOSD::matrices;
};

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

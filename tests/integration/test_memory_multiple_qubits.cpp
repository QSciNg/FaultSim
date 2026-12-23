////////////////////////////////////////////////////////////
/// @file test_memory_multiple_qubits.cpp
/// @brief Execution of Memory circuits with several logical qubits across encodings.
///
/// This test file checks:
/// - Noiseless survival of every prepared state, with ideal and explicit logical preparation and readout
/// - That a logical flip on any qubit, including an even number of flips, fails the trial
/// - Sampled infidelity of independent repetition-code blocks against its closed form
/// - Separation of cached fault outcomes and decoder topologies by qubit count
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <test_paths.hpp>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Binomial standard deviations allowed between a sampled mean and its closed form.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_TEST_STANDARD_DEVIATIONS = 5.0;

////////////////////////////////////////////////////////////
/// @brief Builds a Memory circuit at one noise strength with its noise map ready to run.
///
/// @param config Memory configuration.
/// @param noise Noise scheme.
/// @param strength Channel infidelity.
/// @param encoding Encoding scheme.
/// @param decoder Decoder identifier.
/// @return Initialized circuit.
////////////////////////////////////////////////////////////
static Circuit BuildMemoryTestCircuit(
    const std::string& config,
    const std::string& noise,
    const double strength,
    const std::string& encoding,
    const std::string& decoder) {
  Circuit circuit(
      config, noise, {strength, strength, 1}, "ChannelInfidelity(WRST)", encoding, {decoder}, "StabilizerState", false);
  circuit().noise.localization().UpdateNoiseParameter(strength, 0);
  circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
  return circuit;
}

////////////////////////////////////////////////////////////
/// @brief Every prepared state survives a noiseless memory, with and without explicit logical boundaries.
////////////////////////////////////////////////////////////
TEST(MemoryMultipleQubits, NoiselessStatesSurviveAcrossEncodings) {
  const auto explicitBoundaries = WriteTestNoiseConfigFile("memory_multiple_qubits_spam.json", R"({
    "useTwoQubitChannels": false, "relativePhysicalMetricValues": true,
    "logicalNoise": {"gates":"ALL", "initialization":true, "measurement":true},
    "physicalNoise": [{"gateType":"I", "channel":"Depolarizing", "channelInfidelity":1.0}]
  })");
  for (const std::string& noise : {std::string("Depolarizing[CodeCapacity]"), explicitBoundaries}) {
    const bool noisyBoundaries = (noise == explicitBoundaries);
    for (const std::string encoding :
         {"None",
          "CliNR(2|1)",
          "RepetitionCode(Z|3)",
          "SteaneCode(1|3)",
          "FourTwoTwoCode(1)",
          "RotatedSurfaceCode(3)"}) {
      const bool surface = encoding.starts_with("RotatedSurfaceCode");
      if (surface && noisyBoundaries) {
        // Decoder calibration enumerates the random stabilizer outcomes of the noisy preparation, whose number is
        // exponential in the number of blocks.
        continue;
      }
      const std::string decoder = (surface ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
      for (const std::string state : {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}) {
        const std::string config = "Memory(" + state + "|k=3)";
        SCOPED_TRACE(config + " " + encoding + " " + noise);
        Circuit circuit = BuildMemoryTestCircuit(config, noise, 0.0, encoding, decoder);
        EXPECT_EQ(Circuit::HasSPAMErrors(config, circuit().noise), noisyBoundaries);

        const CircuitLayout& layout = circuit().encoding().GetLogicalCircuit();
        const std::vector<QubitCoordinates> qubits = {{0, 0}, {1, 0}, {2, 0}};
        ASSERT_EQ(layout.size(), (noisyBoundaries ? 3U : 1U));
        EXPECT_EQ(layout.at(noisyBoundaries ? 1 : 0).at("I"), qubits);
        if (noisyBoundaries) {
          EXPECT_EQ(layout.front().at(INITIALIZATION_OPERATIONS.at(state)), qubits);
          EXPECT_EQ(layout.back().at(OBSERVABLE_OPERATIONS.at(state)), qubits);
        }

        const auto result = circuit().Run("StabilizerState");
        EXPECT_DOUBLE_EQ(result.acceptedTrials.at(decoder).at(config).at(0).trialExpectation, 1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief One flip and an even number of flips both fail; errors that preserve the prepared state do not.
////////////////////////////////////////////////////////////
TEST(MemoryMultipleQubits, AnyFlippedQubitFailsTheTrial) {
  for (const auto& [state, flip, harmless] :
       std::vector<std::tuple<std::string, std::string, std::string>>{{"+Z", "X", "Z"}, {"-X", "Z", "X"}}) {
    const std::string config = "Memory(" + state + "|k=2)";
    Circuit circuit = BuildMemoryTestCircuit(config, "Depolarizing[CircuitLevel(0)]", 0.01, "None", "NATIVE");
    const auto& schedule = circuit().noise.localization().GetEncodedLocalizedSchedule();
    const auto RunWithFault = [&](const std::string& fault, const std::vector<QubitCoordinates>& qubits) {
      circuit().noise.localization().UpdateNoiseParameter(0.01, qubits.size());
      circuit().noise.localization().ConstructNoiseMap(circuit().encoding, circuit().noise);
      SampledFaultConfiguration faults;
      for (const QubitCoordinates& qubit : qubits) {
        const auto site = std::find_if(schedule.begin(), schedule.end(), [&](const auto& candidate) {
          return candidate.first.operationType == "I" && candidate.first.qubits == std::vector<QubitCoordinates>{qubit};
        });
        if (site == schedule.end()) {
          throw std::runtime_error("AnyFlippedQubitFailsTheTrial: no idle location for the requested qubit");
        }
        auto& slot = faults[site->first.cycleIndex].second;
        slot.first.push_back(static_cast<std::size_t>(site - schedule.begin()));
        slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(fault));
      }
      return circuit()
          .encoding()
          .TraceFaultConfiguration(config, faults, circuit().noise, circuit().decoding, "StabilizerState", 42)
          .expectations.at(NATIVE_DECODER_IDENTIFIER);
    };

    SCOPED_TRACE(config);
    const auto& qubits = circuit().encoding().GetLogicalQubits();
    ASSERT_EQ(qubits.size(), 2U);
    EXPECT_DOUBLE_EQ(RunWithFault(flip, {qubits[0]}), 0.0);
    EXPECT_DOUBLE_EQ(RunWithFault(flip, {qubits[1]}), 0.0);
    EXPECT_DOUBLE_EQ(RunWithFault(flip, qubits), 0.0);
    EXPECT_DOUBLE_EQ(RunWithFault(harmless, qubits), 1.0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Independent distance-3 repetition blocks fail with probability 1 - (1 - pL)^k, pL = 3p^2 - 2p^3.
///
/// Code-capacity bit flips of probability p strike each data qubit once. At p = 0.3 the joint parity readout would
/// give 0.339 for k = 2 instead of 0.385, which the sample size resolves.
////////////////////////////////////////////////////////////
TEST(MemoryMultipleQubits, RepetitionBlocksFailIndependently) {
  constexpr std::size_t shots = 20000;
  constexpr double strength = 0.3;
  const double blockFailure = 3.0 * std::pow(strength, 2) - 2.0 * std::pow(strength, 3);
  for (const std::string decoder : {"NATIVE", "MWPM"}) {
    for (const std::size_t qubitCount : {1, 2, 3}) {
      const std::string config =
          "Memory(+Z" + ((qubitCount == 1) ? std::string() : "|k=" + std::to_string(qubitCount)) + ")";
      SCOPED_TRACE(config + " " + decoder);
      Circuit circuit = BuildMemoryTestCircuit(
          config, "Depolarizing(X:1|Y:0|Z:0)[CodeCapacity]", strength, "RepetitionCode(Z|3)", decoder);
      const auto distribution = circuit().noise.localization().CalculateFaultDistribution(circuit().noise, strength);
      std::mt19937_64 rng(731);
      double sum = 0.0;
      for (std::size_t shot = 0; shot < shots; ++shot) {
        const double target = DrawUnitInterval(rng);
        double cumulative = 0.0;
        std::size_t faultCount = distribution.back().first;
        for (const auto& [count, probability] : distribution) {
          cumulative += probability;
          if (target < cumulative) {
            faultCount = count;
            break;
          }
        }
        circuit().noise.localization().UpdateNoiseParameter(strength, faultCount);
        const auto result = circuit().Run("StabilizerState");
        sum += result.acceptedTrials.at(decoder).at(config).at(0).trialExpectation;
      }
      const double expected = 1.0 - std::pow(1.0 - blockFailure, static_cast<double>(qubitCount));
      EXPECT_NEAR(
          1.0 - sum / shots,
          expected,
          MEMORY_TEST_STANDARD_DEVIATIONS * std::sqrt(expected * (1.0 - expected) / shots));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Circuits with different qubit counts never share cached fault outcomes or decoder topologies.
////////////////////////////////////////////////////////////
TEST(MemoryMultipleQubits, DecoderCachesAreSeparatedByQubitCount) {
  const auto CachePaths = [](const std::string& config) {
    Circuit circuit = BuildMemoryTestCircuit(config, "Depolarizing[CodeCapacity]", 0.01, "RepetitionCode(Z|3)", "MWPM");
    const auto& [initialization, readouts] = *circuit().encoding().GetCircuitConfigurations().begin();
    const PauliOperator& observable = readouts.front().first;
    return std::make_pair(
        BuildFaultOutcomeCachePath(circuit().encoding(), circuit().noise, config, initialization, observable),
        BuildMWPMTopologyCacheRoot(circuit().encoding(), circuit().noise, config, initialization, observable));
  };
  const auto one = CachePaths("Memory(+Z)");
  const auto two = CachePaths("Memory(+Z|k=2)");
  const auto three = CachePaths("Memory(+Z|k=3)");
  EXPECT_NE(one.first, two.first);
  EXPECT_NE(two.first, three.first);
  EXPECT_NE(one.second, two.second);
  EXPECT_NE(two.second, three.second);
}

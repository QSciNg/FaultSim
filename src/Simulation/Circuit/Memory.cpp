////////////////////////////////////////////////////////////
/// @file Memory.cpp
/// @brief Implementation of the Memory class for quantum memory circuit simulation.
///
/// This file contains the implementation of the Memory class methods,
/// which implements quantum memory circuits for simulating state preparation,
/// storage, and measurement operations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Memory.hpp"

#include <Simulation/Numerics/Statistics.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <scip/cons_linear.h>
#include <scip/cons_nonlinear.h>
#include <scip/scip.h>
#include <scip/scipdefplugins.h>
#include <string_view>

////////////////////////////////////////////////////////////
/// @brief Number of single-qubit Pauli eigenstates used by Memory composites.
////////////////////////////////////////////////////////////
static constexpr std::size_t MEMORY_STATE_COUNT = 6;

////////////////////////////////////////////////////////////
/// @brief Eigen dimension for memory state matrices.
////////////////////////////////////////////////////////////
static constexpr Eigen::Index MEMORY_STATE_DIMENSION = 6;

////////////////////////////////////////////////////////////
/// @brief Plus/minus state index pairs for X, Y, and Z bases.
////////////////////////////////////////////////////////////
static constexpr std::array<std::pair<std::size_t, std::size_t>, 3> MEMORY_STATE_PAIRS = {{
    {0, 1},
    {2, 3},
    {4, 5},
}};

////////////////////////////////////////////////////////////
/// @brief Minimum relative spread of component infidelities for reference-point selection.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_REFERENCE_RELATIVE_TOLERANCE = 0.02;

////////////////////////////////////////////////////////////
/// @brief SCIP (Solving Constraint Integer Programs) solver feasibility tolerance for worst-case memory optimization.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_SCIP_FEASIBILITY_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief SCIP absolute gap target for worst-case memory optimization.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_SCIP_ABSOLUTE_GAP = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Branch-and-bound node limit, across restarts, for SCIP worst-case memory optimization.
///
/// A work limit makes success or failure the same on every machine; it allows about three minutes of search at the
/// measured fraction of a millisecond per node.
////////////////////////////////////////////////////////////
static constexpr long long MEMORY_SCIP_NODE_LIMIT = 1000000;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for roundoff below physical uncertainty bounds.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_UNCERTAINTY_ROUNDOFF_TOLERANCE = 1e-10;

////////////////////////////////////////////////////////////
/// @brief Smallest magnitude that scales the spread of component infidelities in reference-point selection.
////////////////////////////////////////////////////////////
static constexpr double MEMORY_REFERENCE_SPREAD_SCALE_FLOOR = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Prefix of the optional logical-qubit-count field in Memory arguments.
////////////////////////////////////////////////////////////
static constexpr std::string_view MEMORY_QUBIT_COUNT_PREFIX = "k=";

////////////////////////////////////////////////////////////
/// @brief Largest logical qubit count whose indices fit in one QubitCoordinates component.
////////////////////////////////////////////////////////////
static constexpr std::size_t MEMORY_MAX_QUBIT_COUNT =
    std::size_t{std::numeric_limits<QubitCoordinates::value_type>::max()} + 1;

////////////////////////////////////////////////////////////
/// @struct MemoryArguments
/// @brief Parsed form of a single-component Memory argument, i.e. anything other than WRST or AVG.
////////////////////////////////////////////////////////////
struct MemoryArguments {
    ////////////////////////////////////////////////////////////
    /// @brief Prepared Pauli eigenstate of every logical qubit as sign and axis, e.g. "+Z".
    ////////////////////////////////////////////////////////////
    std::string initialState;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli eigenstate projected onto at readout; equals initialState when the argument omits it.
    ////////////////////////////////////////////////////////////
    std::string projectionState;

    ////////////////////////////////////////////////////////////
    /// @brief Number of logical qubits.
    ////////////////////////////////////////////////////////////
    std::size_t qubitCount = 1;
};

////////////////////////////////////////////////////////////
/// @brief Parses one Pauli eigenstate into sign and uppercase axis.
///
/// @param state Pauli axis (case-insensitive) with an optional sign, defaulting to positive.
/// @return Sign and axis, e.g. "+Z".
/// @throws std::invalid_argument If @p state is not a Pauli eigenstate.
////////////////////////////////////////////////////////////
static std::string ParsePauliEigenstate(const std::string& state) {
  char sign = '+';
  char axis = '\0';

  if (state.size() == 2 && (state[0] == '+' || state[0] == '-')) {
    sign = state[0];
    axis = std::toupper(state[1]);
  } else if (state.size() == 1) {
    axis = std::toupper(state[0]);
  } else {
    throw std::invalid_argument("Memory: invalid Pauli eigenstate: '" + state + "'");
  }

  if (axis != 'X' && axis != 'Y' && axis != 'Z') {
    throw std::invalid_argument("Memory: unknown axis in Pauli state: '" + state + "'");
  }

  return std::string(1, sign) + axis;
}

////////////////////////////////////////////////////////////
/// @brief Parses and validates a Memory argument of the form `rho[|phi][|k=N]`.
///
/// @param circuitArgs Argument string inside `Memory(...)`, canonical or not.
/// @return Parsed states and logical qubit count, which is 1 when the `k=N` field is absent.
/// @throws std::invalid_argument If a state is not a Pauli eigenstate (including WRST and AVG, which name several
///         components), N is not an integer from 1 to MEMORY_MAX_QUBIT_COUNT, or N > 1 is combined with a projection
///         that differs from rho.
////////////////////////////////////////////////////////////
static MemoryArguments ParseMemoryArguments(const std::string& circuitArgs) {
  MemoryArguments arguments;
  std::string states = circuitArgs;

  const std::size_t delimiter = circuitArgs.rfind('|');
  if (delimiter != std::string::npos) {
    const std::string field = std::get<0>(SplitStringFirstDelimiter(circuitArgs.substr(delimiter + 1), '|'));
    if (field.starts_with(MEMORY_QUBIT_COUNT_PREFIX)) {
      states = circuitArgs.substr(0, delimiter);
      arguments.qubitCount =
          ParsePositiveSize(field.substr(MEMORY_QUBIT_COUNT_PREFIX.size()), "Memory logical qubit count k");
      if (arguments.qubitCount > MEMORY_MAX_QUBIT_COUNT) {
        throw std::invalid_argument(
            "Memory: logical qubit count k exceeds " + std::to_string(MEMORY_MAX_QUBIT_COUNT) + " in '" + circuitArgs +
            "'");
      }
    }
  }

  const auto [initialState, projectionState] = SplitStringFirstDelimiter(states, '|');
  if (initialState == MEMORY_WRST || initialState == MEMORY_AVG) {
    throw std::invalid_argument(
        "Memory: " + initialState + " is defined for one logical qubit and takes no other fields; list the states " +
        "instead, e.g. Memory(+Z|k=2), Memory(+X|k=2). Got '" + circuitArgs + "'");
  }
  arguments.initialState = ParsePauliEigenstate(initialState);
  arguments.projectionState = projectionState.empty() ? arguments.initialState : ParsePauliEigenstate(projectionState);

  if (arguments.qubitCount > 1 && arguments.initialState != arguments.projectionState) {
    throw std::invalid_argument(
        "Memory: a separate projection state requires one logical qubit: '" + circuitArgs + "'");
  }
  return arguments;
}

////////////////////////////////////////////////////////////
/// @brief Builds the logical qubit coordinates of a Memory circuit.
///
/// @param qubitCount Number of logical qubits, at most MEMORY_MAX_QUBIT_COUNT.
/// @return Coordinates {i, 0} for i in [0, qubitCount).
////////////////////////////////////////////////////////////
static std::vector<QubitCoordinates> BuildMemoryQubits(const std::size_t qubitCount) {
  std::vector<QubitCoordinates> logicalQubits;
  logicalQubits.reserve(qubitCount);
  for (std::size_t index = 0; index < qubitCount; ++index) {
    logicalQubits.push_back({static_cast<QubitCoordinates::value_type>(index), 0});
  }
  return logicalQubits;
}

////////////////////////////////////////////////////////////
/// @brief Checks whether a logical operation is noisy on any of the given qubits.
///
/// @param noise Noise model for localization queries.
/// @param cycle Logical cycle index of the operation.
/// @param operation Single-qubit operation name.
/// @param logicalQubits Qubits the operation acts on.
/// @return True if at least one qubit's operation is noisy.
////////////////////////////////////////////////////////////
static bool IsNoisyOnAnyQubit(
    Noise& noise,
    const std::size_t cycle,
    const std::string& operation,
    const std::vector<QubitCoordinates>& logicalQubits) {
  return std::any_of(logicalQubits.begin(), logicalQubits.end(), [&](const QubitCoordinates& logicalQubit) {
    const CircuitLocation location = {cycle, operation, {logicalQubit}};
    return noise.localization().IsNoisyOperation(location, "Logical");
  });
}

Memory::Memory(
    const std::string& circuitIdentifier,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : CircuitBase(
          circuitIdentifier,
          noiseScheme,
          noiseRange,
          physicalMetric,
          encodingScheme,
          decoderNames,
          quickSimulation,
          noisePlacement,
          decompositionApproximationTolerance) {
  auto [_, memoryConfig] = ParseParameterizedIdentifier(circuitIdentifier);

  const auto componentCircuitConfigs = GetComponentCircuitConfigurations(memoryConfig);

  std::unordered_map<std::string, CircuitLayout> componentCircuitLayouts;

  bool anyNoisyInitializations = false;
  bool anyNoisyObservables = false;

  CircuitConfigurationMap initalStateObservableConfigs;
  for (const auto& componentCircuitConfig : componentCircuitConfigs) {
    auto [_, componentMemoryArgs] = ParseParameterizedIdentifier(componentCircuitConfig);

    const auto [inputState, projectionState, qubitCount] = ParseMemoryArguments(componentMemoryArgs);
    const std::vector<QubitCoordinates> logicalQubits = BuildMemoryQubits(qubitCount);
    PauliEigenstate initializationState;
    if (inputState != "+Z") {
      const char axis = inputState[1];
      const bool positiveSign = (inputState[0] == '+');
      for (const QubitCoordinates& logicalQubit : logicalQubits) {
        initializationState[logicalQubit] = {axis, positiveSign};
      }
    }

    // If qubit count is more than 1, use an empty observable in order to do a fidelity calculation instead of calculating joint parity
    // A Pauli observable on several qubits measures only their joint parity, which an even number of logical flips
    // preserves. An empty observable instead requests the fidelity with the prepared state: every qubit must match.
    PauliOperator observableOp{false, {}};
    if (qubitCount == 1) {
      observableOp.first = (projectionState[0] == '-');
      observableOp.second[logicalQubits.front()] = projectionState[1];
    }
    initalStateObservableConfigs[initializationState].emplace_back(observableOp, componentCircuitConfig);

    CircuitLayout circuitLayout(1);
    circuitLayout[0]["I"] = logicalQubits;

    const auto& initializationOperation = INITIALIZATION_OPERATIONS.at(inputState);
    const auto& observableOperation = OBSERVABLE_OPERATIONS.at(projectionState);
    if (IsNoisyOnAnyQubit(noise, 0, initializationOperation, logicalQubits)) {
      anyNoisyInitializations = true;

      InstructionCycle initializationCycle;
      initializationCycle[initializationOperation] = logicalQubits;
      circuitLayout.insert(circuitLayout.begin(), std::move(initializationCycle));
    }
    if (IsNoisyOnAnyQubit(noise, 2, observableOperation, logicalQubits)) {
      anyNoisyObservables = true;

      InstructionCycle measurementCycle;
      measurementCycle[observableOperation] = logicalQubits;
      circuitLayout.push_back(std::move(measurementCycle));
    }

    componentCircuitLayouts[componentCircuitConfig] = std::move(circuitLayout);
  }

  if (anyNoisyInitializations || anyNoisyObservables) {
    if (componentCircuitLayouts.size() != 1) {
      throw std::invalid_argument(
          "Memory: Invalid circuit configuration when noisy initializations or observables are "
          " present: " +
          circuitIdentifier + " with " + noiseScheme + " noise scheme");
    }
  }

  Setup(
      componentCircuitLayouts,
      initalStateObservableConfigs,
      anyNoisyInitializations,
      anyNoisyObservables,
      simulatorIdentifier);
}

std::string Memory::NormalizeArgumentFormat(const std::string& circuitArgs) {
  if (circuitArgs == MEMORY_WRST || circuitArgs == MEMORY_AVG) {
    return circuitArgs;
  }

  const auto [initialState, projectionState, qubitCount] = ParseMemoryArguments(circuitArgs);
  std::string normalizedArgs = initialState;
  if (projectionState != initialState) {
    normalizedArgs += "|" + projectionState;
  }
  if (qubitCount > 1) {
    normalizedArgs += "|" + std::string(MEMORY_QUBIT_COUNT_PREFIX) + std::to_string(qubitCount);
  }
  return normalizedArgs;
}

std::vector<std::string> Memory::GetComponentCircuitConfigurations(const std::string& circuitArgs) {
  const std::unordered_set<std::string> eigenStates = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};

  std::vector<std::string> componentConfigs;
  if (circuitArgs == MEMORY_WRST) {
    for (const auto& rho : eigenStates) {
      for (const auto& phi : eigenStates) {
        if (rho == phi) {
          componentConfigs.emplace_back(ConstructParameterizedIdentifier("Memory", rho));
        } else {
          componentConfigs.emplace_back(ConstructParameterizedIdentifier("Memory", rho + "|" + phi));
        }
      }
    }
  } else if (circuitArgs == MEMORY_AVG) {
    for (const auto& rho : eigenStates) {
      componentConfigs.emplace_back(ConstructParameterizedIdentifier("Memory", rho));
    }
  } else {
    return {ConstructParameterizedIdentifier("Memory", Memory::NormalizeArgumentFormat(circuitArgs))};
  }
  return componentConfigs;
}

std::pair<std::size_t, std::size_t> Memory::GetLogicalQubitAndGateCount(const std::string& circuitArgs) {
  if (circuitArgs == MEMORY_WRST || circuitArgs == MEMORY_AVG) {
    return {1, 0};
  }
  return {ParseMemoryArguments(circuitArgs).qubitCount, 0};
}

bool Memory::HasSPAMErrors(const std::string& circuitArgs, Noise& noise) {
  const auto [inputState, projectionState, qubitCount] = ParseMemoryArguments(circuitArgs);
  const std::vector<QubitCoordinates> logicalQubits = BuildMemoryQubits(qubitCount);
  return IsNoisyOnAnyQubit(noise, 0, INITIALIZATION_OPERATIONS.at(inputState), logicalQubits) ||
      IsNoisyOnAnyQubit(noise, 2, OBSERVABLE_OPERATIONS.at(projectionState), logicalQubits);
}

bool Memory::ComponentsShareCircuitBody(const std::string& circuitArgs, Noise& noise) {
  (void)(circuitArgs);
  (void)(noise);
  return true;
}

std::vector<std::vector<double>> Memory::AggregateData(
    const std::string& circuitArgs,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel,
    const ComponentCovariances* componentCovariances,
    const ComponentDraws* componentDraws,
    const bool jointlySimulated) {
  if (componentResults.empty()) {
    throw std::invalid_argument("Memory::AggregateData: empty input map");
  }
  std::string normalizedArgs = Memory::NormalizeArgumentFormat(circuitArgs);
  if (componentResults.size() == 1 && normalizedArgs != MEMORY_WRST && normalizedArgs != MEMORY_AVG) {
    return componentResults.begin()->second;
  }

  if (normalizedArgs != MEMORY_WRST && normalizedArgs != MEMORY_AVG) {
    throw std::invalid_argument("Memory::AggregateData: unsupported aggregate mode: " + normalizedArgs);
  }

  const auto alignedComponentResults = RestrictComponentResultsToCommonXGrid(componentResults, "Memory::AggregateData");

  if (normalizedArgs == MEMORY_WRST) {
    for (const auto& [componentConfig, componentDataVectors] : alignedComponentResults) {
      (void)componentConfig;
      if (componentDataVectors.size() < 2 || componentDataVectors[0].empty() ||
          componentDataVectors[1].size() != componentDataVectors[0].size()) {
        throw std::invalid_argument("Memory::AggregateData: WRST aggregation expects aligned x and y vectors");
      }
    }
  }

  std::size_t numDataVectors = alignedComponentResults.begin()->second.size();
  if (numDataVectors == 0) {
    throw std::invalid_argument("Memory::AggregateData: empty component matrix");
  }
  std::size_t numDataPoints = alignedComponentResults.begin()->second[0].size();
  const auto [varianceCol, lowerCICol, upperCICol] = uncertaintyColumns;
  const bool hasVariance = (varianceCol >= 0);
  const bool hasLowerCI = (lowerCICol >= 0);
  const bool hasUpperCI = (upperCICol >= 0);
  if (hasLowerCI != hasUpperCI) {
    throw std::invalid_argument("Memory::AggregateData: lower and upper CI columns must both be present or absent");
  }
  ValidateUncertaintyColumn(varianceCol, numDataVectors, "variance", "Memory::AggregateData");
  ValidateUncertaintyColumn(lowerCICol, numDataVectors, "lower CI", "Memory::AggregateData");
  ValidateUncertaintyColumn(upperCICol, numDataVectors, "upper CI", "Memory::AggregateData");
  const std::size_t varianceColumn = (hasVariance ? static_cast<std::size_t>(varianceCol) : 0);
  const std::size_t lowerCIColumn = (hasLowerCI ? static_cast<std::size_t>(lowerCICol) : 0);
  const std::size_t upperCIColumn = (hasUpperCI ? static_cast<std::size_t>(upperCICol) : 0);
  const double zScore = (hasLowerCI ? NormalDistributionQuantile(confidenceLevel) : 0.0);

  const auto AggregateVariance = [&](std::size_t point, const std::map<std::string, double>& weights) {
    const auto parameter = alignedComponentResults.begin()->second[0][point];
    if (componentCovariances && componentCovariances->contains(parameter)) {
      const auto& covariance = componentCovariances->at(parameter);
      double variance = 0.0;
      for (const auto& [left, a] : weights) {
        for (const auto& [right, b] : weights) {
          variance += a * b * covariance.at({left, right});
        }
      }
      return std::max(0.0, variance);
    }
    double deviationBound = 0.0;
    for (const auto& [context, weight] : weights) {
      const auto& values = alignedComponentResults.at(context);
      const double variance =
          (hasVariance ? values[varianceColumn][point]
                       : std::pow(0.5 * (values[upperCIColumn][point] - values[lowerCIColumn][point]) / zScore, 2));
      deviationBound += std::abs(weight) * std::sqrt(std::max(0.0, variance));
    }
    return deviationBound * deviationBound;
  };
  const double tailFraction = std::clamp((100.0 - confidenceLevel) / 200.0, 0.0, 0.5);
  const auto AggregateDraws =
      [&](std::size_t point, const std::map<std::string, double>& weights) -> std::optional<std::array<double, 4>> {
    if (!componentDraws) {
      return std::nullopt;
    }
    const auto parameter = componentDraws->find(alignedComponentResults.begin()->second[0][point]);
    if (parameter == componentDraws->end()) {
      return std::nullopt;
    }
    std::size_t drawCount = 0;
    for (const auto& [context, weight] : weights) {
      const auto draws = parameter->second.find(context);
      if (weight != 0.0 && draws != parameter->second.end()) {
        drawCount = std::max(drawCount, draws->second.size());
      }
    }
    if (drawCount < 2) {
      return std::nullopt;
    }
    std::vector<double> combined(drawCount, 0.0);
    for (const auto& [context, weight] : weights) {
      if (weight == 0.0) {
        continue;
      }
      const auto draws = parameter->second.find(context);
      if (draws == parameter->second.end() || draws->second.size() != drawCount) {
        for (double& value : combined) {
          value += weight * alignedComponentResults.at(context)[1][point];
        }
        continue;
      }
      std::vector<double> paired = draws->second;
      if (jointlySimulated) {
        std::sort(paired.begin(), paired.end());
        if (weight < 0.0) {
          std::reverse(paired.begin(), paired.end());
        }
      }
      for (std::size_t draw = 0; draw < drawCount; ++draw) {
        combined[draw] += weight * paired[draw];
      }
    }
    const double drawMean = std::accumulate(combined.begin(), combined.end(), 0.0) / combined.size();
    double squares = 0.0;
    for (const double value : combined) {
      squares += (value - drawMean) * (value - drawMean);
    }
    std::sort(combined.begin(), combined.end());
    const auto lower = combined[static_cast<std::size_t>(std::floor(tailFraction * (combined.size() - 1)))];
    const auto upper = combined[static_cast<std::size_t>(std::ceil((1.0 - tailFraction) * (combined.size() - 1)))];
    const std::size_t middle = combined.size() / 2;
    const double median = ((combined.size() % 2) ? combined[middle] : 0.5 * (combined[middle - 1] + combined[middle]));
    return std::array<double, 4>{squares / (combined.size() - 1), lower, upper, median};
  };

  if (normalizedArgs == MEMORY_WRST) {
    const std::size_t referenceIndex = Memory::SelectWorstCaseReferencePhysicalMetricIndex(
        alignedComponentResults, MEMORY_REFERENCE_RELATIVE_TOLERANCE);
    const Eigen::MatrixXd referenceInfidelityMatrix =
        Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(alignedComponentResults, referenceIndex, 1);
    const Eigen::VectorXd worstStateCoefficients = Memory::SolveWorstInfidelityStateWithScip(referenceInfidelityMatrix);
    // Keep the bounded canonical decomposition; diagonal-only variance bounds cannot
    // constrain equivalent decompositions when shared measurements cancel.
    const Eigen::VectorXd selectedStateCoefficients = worstStateCoefficients;
    const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
    std::map<std::string, double> weights;
    for (std::size_t a = 0; a < states.size(); ++a) {
      for (std::size_t b = 0; b < states.size(); ++b) {
        weights["Memory(" + NormalizeArgumentFormat(states[a] + "|" + states[b]) + ")"] =
            selectedStateCoefficients[a] * selectedStateCoefficients[b];
      }
    }

    std::vector<std::vector<double>> aggregatedData(numDataVectors, std::vector<double>(numDataPoints, 0.0));
    aggregatedData[0] = alignedComponentResults.begin()->second[0];

    for (std::size_t physicalMetricIndex = 0; physicalMetricIndex < numDataPoints; ++physicalMetricIndex) {
      const Eigen::MatrixXd pointInfidelityMatrix =
          Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(alignedComponentResults, physicalMetricIndex, 1);
      aggregatedData[1][physicalMetricIndex] =
          selectedStateCoefficients.dot(pointInfidelityMatrix * selectedStateCoefficients);
      if (const auto drawn = AggregateDraws(physicalMetricIndex, weights)) {
        const double value = aggregatedData[1][physicalMetricIndex];
        if (hasVariance) {
          aggregatedData[varianceColumn][physicalMetricIndex] = (*drawn)[0];
        }
        if (hasLowerCI) {
          aggregatedData[lowerCIColumn][physicalMetricIndex] = std::clamp(std::min((*drawn)[1], value), 0.0, 1.0);
          aggregatedData[upperCIColumn][physicalMetricIndex] = std::clamp(std::max((*drawn)[2], value), 0.0, 1.0);
        }
        continue;
      }
      const double aggregateVariance =
          ((hasVariance || hasLowerCI) ? AggregateVariance(physicalMetricIndex, weights) : 0.0);
      if (hasVariance) {
        aggregatedData[varianceColumn][physicalMetricIndex] = aggregateVariance;
      }
      if (hasLowerCI) {
        const double aggregateHalfCI = zScore * std::sqrt(std::max(0.0, aggregateVariance));
        aggregatedData[lowerCIColumn][physicalMetricIndex] =
            std::clamp(aggregatedData[1][physicalMetricIndex] - aggregateHalfCI, 0.0, 1.0);
        aggregatedData[upperCIColumn][physicalMetricIndex] =
            std::clamp(aggregatedData[1][physicalMetricIndex] + aggregateHalfCI, 0.0, 1.0);
      }
    }

    return aggregatedData;
  }

  std::unordered_map<std::string, double> componentWeight;
  double uniformWeight = 1.0 / alignedComponentResults.size();
  for (const auto& [componentConfig, componentDataVectors] : alignedComponentResults) {
    (void)(componentDataVectors);
    componentWeight[componentConfig] = uniformWeight;
  }

  std::vector<std::vector<double>> aggregatedData(numDataVectors, std::vector<double>(numDataPoints, 0.0));
  for (const auto& [componentConfig, componentDataVectors] : alignedComponentResults) {
    if (componentDataVectors.size() != numDataVectors) {
      throw std::invalid_argument("Memory::AggregateData: inconsistent matrix shapes");
    }
    for (const auto& componentDataVector : componentDataVectors) {
      if (componentDataVector.size() != numDataPoints) {
        throw std::invalid_argument("Memory::AggregateData: inconsistent matrix shapes");
      }
    }

    for (std::size_t i = 0; i < numDataVectors; i++) {
      for (std::size_t k = 0; k < numDataPoints; k++) {
        const double weight = componentWeight.at(componentConfig);
        aggregatedData[i][k] += componentDataVectors[i][k] * weight;
      }
    }
  }

  if (hasVariance || hasLowerCI) {
    for (std::size_t k = 0; k < numDataPoints; k++) {
      if (const auto drawn = AggregateDraws(k, {componentWeight.begin(), componentWeight.end()})) {
        aggregatedData[1][k] = (*drawn)[3];
        if (hasVariance) {
          aggregatedData[varianceColumn][k] = (*drawn)[0];
        }
        if (hasLowerCI) {
          aggregatedData[lowerCIColumn][k] = std::clamp((*drawn)[1], 0.0, 1.0);
          aggregatedData[upperCIColumn][k] = std::clamp((*drawn)[2], 0.0, 1.0);
        }
        continue;
      }
      const double aggregateVariance = AggregateVariance(k, {componentWeight.begin(), componentWeight.end()});
      if (hasVariance) {
        aggregatedData[varianceColumn][k] = aggregateVariance;
      }
      if (hasLowerCI) {
        const double aggregateHalfCI = zScore * std::sqrt(std::max(0.0, aggregateVariance));
        aggregatedData[lowerCIColumn][k] = std::clamp(aggregatedData[1][k] - aggregateHalfCI, 0.0, 1.0);
        aggregatedData[upperCIColumn][k] = std::clamp(aggregatedData[1][k] + aggregateHalfCI, 0.0, 1.0);
      }
    }
  }

  return aggregatedData;
}

std::size_t Memory::SelectWorstCaseReferencePhysicalMetricIndex(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& alignedComponentResults,
    double relativeTolerance) {
  if (alignedComponentResults.empty()) {
    throw std::invalid_argument("Memory::SelectWorstCaseReferencePhysicalMetricIndex: empty input");
  }
  if (relativeTolerance < 0.0) {
    throw std::invalid_argument("Memory::SelectWorstCaseReferencePhysicalMetricIndex: negative tolerance");
  }

  const auto& physicalMetricValues = alignedComponentResults.begin()->second.at(0);
  if (physicalMetricValues.empty()) {
    throw std::invalid_argument("Memory::SelectWorstCaseReferencePhysicalMetricIndex: empty physical metric grid");
  }

  for (const auto& [componentConfig, componentDataVectors] : alignedComponentResults) {
    if (componentDataVectors.size() < 2) {
      throw std::invalid_argument(
          "Memory::SelectWorstCaseReferencePhysicalMetricIndex: component has fewer than two columns: " +
          componentConfig);
    }
    if (componentDataVectors[0].size() != physicalMetricValues.size() ||
        componentDataVectors[1].size() != physicalMetricValues.size()) {
      throw std::invalid_argument(
          "Memory::SelectWorstCaseReferencePhysicalMetricIndex: component column size mismatch: " + componentConfig);
    }
  }

  std::vector<std::size_t> indices(physicalMetricValues.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(), [&](std::size_t lhs, std::size_t rhs) {
    return physicalMetricValues[lhs] > physicalMetricValues[rhs];
  });

  for (std::size_t candidateIndex : indices) {
    double minY = std::numeric_limits<double>::max();
    double maxY = std::numeric_limits<double>::lowest();
    for (const auto& [componentConfig, componentDataVectors] : alignedComponentResults) {
      (void)componentConfig;
      const double y = componentDataVectors[1][candidateIndex];
      minY = std::min(minY, y);
      maxY = std::max(maxY, y);
    }

    const double scale = std::max({std::abs(minY), std::abs(maxY), MEMORY_REFERENCE_SPREAD_SCALE_FLOOR});
    if ((maxY - minY) / scale > relativeTolerance) {
      return candidateIndex;
    }
  }

  return indices.front();
}

Eigen::MatrixXd Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex(
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& alignedComponentResults,
    std::size_t physicalMetricIndex,
    std::size_t valueColumn) {
  if (alignedComponentResults.empty()) {
    throw std::invalid_argument("Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex: empty input");
  }

  const std::vector<std::string> states = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(MEMORY_STATE_DIMENSION, MEMORY_STATE_DIMENSION);
  for (std::size_t stateA = 0; stateA < MEMORY_STATE_COUNT; ++stateA) {
    for (std::size_t stateB = 0; stateB < MEMORY_STATE_COUNT; ++stateB) {
      const std::string key = states[stateA] + "|" + states[stateB];
      const std::string circuitConfig = "Memory(" + Memory::NormalizeArgumentFormat(key) + ")";
      const auto componentIt = alignedComponentResults.find(circuitConfig);
      if (componentIt == alignedComponentResults.end()) {
        throw std::invalid_argument(
            "Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex: missing component " + circuitConfig);
      }
      const auto& componentDataVectors = componentIt->second;
      if (valueColumn >= componentDataVectors.size()) {
        throw std::invalid_argument(
            "Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex: column out of range for " + circuitConfig);
      }
      if (physicalMetricIndex >= componentDataVectors[valueColumn].size()) {
        throw std::invalid_argument(
            "Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex: physical metric index out of range for " +
            circuitConfig);
      }
      const double value = componentDataVectors[valueColumn][physicalMetricIndex];
      if (valueColumn != 1 && value < -MEMORY_UNCERTAINTY_ROUNDOFF_TOLERANCE) {
        throw std::invalid_argument(
            "Memory::BuildMemoryPairMatrixAtPhysicalMetricIndex: negative variance-like value for " + circuitConfig);
      }
      matrix(stateA, stateB) = ((valueColumn != 1) ? std::max(0.0, value) : value);
    }
  }
  return matrix;
}

Eigen::VectorXd Memory::SolveWorstInfidelityStateWithScip(const Eigen::MatrixXd& infidelityMatrix) {
  if (infidelityMatrix.rows() != MEMORY_STATE_DIMENSION || infidelityMatrix.cols() != MEMORY_STATE_DIMENSION) {
    throw std::invalid_argument("Memory::SolveWorstInfidelityStateWithScip: expected a 6x6 infidelity matrix");
  }

  SCIP* scip = nullptr;
  std::vector<SCIP_VAR*> variables;
  std::vector<SCIP_CONS*> constraints;
  std::vector<SCIP_VAR*> stateVars(MEMORY_STATE_COUNT, nullptr);
  SCIP_VAR* worstInfidelityVar = nullptr;

  const auto Cleanup = [&]() {
    if (scip == nullptr) {
      return;
    }
    for (SCIP_CONS* constraint : constraints) {
      if (constraint != nullptr) {
        SCIPreleaseCons(scip, &constraint);
      }
    }
    for (SCIP_VAR* variable : variables) {
      if (variable != nullptr) {
        SCIPreleaseVar(scip, &variable);
      }
    }
    SCIPfree(&scip);
  };

  const auto RequireScipSuccess = [](SCIP_RETCODE returnCode, const std::string& action) {
    if (returnCode != SCIP_OKAY) {
      throw std::runtime_error(
          "Memory::SolveWorstInfidelityStateWithScip: SCIP failed while " + action + " (code " +
          std::to_string(static_cast<int>(returnCode)) + ").");
    }
  };

  try {
    RequireScipSuccess(SCIPcreate(&scip), "creating the solver");
    RequireScipSuccess(SCIPincludeDefaultPlugins(scip), "including default plugins");
    RequireScipSuccess(SCIPcreateProbBasic(scip, "memory_wrst_state"), "creating the problem");
    RequireScipSuccess(SCIPsetObjsense(scip, SCIP_OBJSENSE_MAXIMIZE), "setting objective sense");
    RequireScipSuccess(SCIPsetIntParam(scip, "display/verblevel", 0), "silencing solver output");
    RequireScipSuccess(
        SCIPsetRealParam(scip, "numerics/feastol", MEMORY_SCIP_FEASIBILITY_TOLERANCE), "setting feasibility tolerance");
    RequireScipSuccess(SCIPsetRealParam(scip, "limits/absgap", MEMORY_SCIP_ABSOLUTE_GAP), "setting absolute gap limit");
    RequireScipSuccess(SCIPsetLongintParam(scip, "limits/totalnodes", MEMORY_SCIP_NODE_LIMIT), "setting node limit");

    const auto AddVariable =
        [&](SCIP_VAR** variable, const std::string& name, double lowerBound, double upperBound, double objective) {
          RequireScipSuccess(
              SCIPcreateVarBasic(
                  scip, variable, name.c_str(), lowerBound, upperBound, objective, SCIP_VARTYPE_CONTINUOUS),
              "creating variable " + name);
          variables.push_back(*variable);
          RequireScipSuccess(SCIPaddVar(scip, *variable), "adding variable " + name);
        };

    for (std::size_t state = 0; state < MEMORY_STATE_COUNT; ++state) {
      AddVariable(&stateVars[state], "stateCoeff" + std::to_string(state), -1.0 / 3.0, 2.0 / 3.0, 0.0);
    }
    AddVariable(&worstInfidelityVar, "worstInfidelity", -SCIPinfinity(scip), SCIPinfinity(scip), 1.0);

    const auto AddLinearConstraint = [&](const std::string& name,
                                         const std::vector<SCIP_VAR*>& vars,
                                         const std::vector<SCIP_Real>& coefs,
                                         double lhs,
                                         double rhs) {
      const int varCount =
          CheckedIntegerCast<int>(vars.size(), "Memory::SolveWorstInfidelityStateWithScip SCIP variable count");
      SCIP_CONS* constraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicLinear(
              scip,
              &constraint,
              name.c_str(),
              varCount,
              const_cast<SCIP_VAR**>(vars.data()),
              const_cast<SCIP_Real*>(coefs.data()),
              lhs,
              rhs),
          "creating linear constraint " + name);
      constraints.push_back(constraint);
      RequireScipSuccess(SCIPaddCons(scip, constraint), "adding linear constraint " + name);
    };

    const auto AddQuadraticConstraint = [&](const std::string& name,
                                            const std::vector<SCIP_VAR*>& linVars,
                                            const std::vector<SCIP_Real>& linCoefs,
                                            const std::vector<SCIP_VAR*>& quadVars1,
                                            const std::vector<SCIP_VAR*>& quadVars2,
                                            const std::vector<SCIP_Real>& quadCoefs,
                                            double lhs,
                                            double rhs) {
      const int linVarCount = CheckedIntegerCast<int>(
          linVars.size(), "Memory::SolveWorstInfidelityStateWithScip SCIP linear variable count");
      const int quadVarCount = CheckedIntegerCast<int>(
          quadVars1.size(), "Memory::SolveWorstInfidelityStateWithScip SCIP quadratic variable count");
      SCIP_CONS* constraint = nullptr;
      RequireScipSuccess(
          SCIPcreateConsBasicQuadraticNonlinear(
              scip,
              &constraint,
              name.c_str(),
              linVarCount,
              linVars.empty() ? nullptr : const_cast<SCIP_VAR**>(linVars.data()),
              linCoefs.empty() ? nullptr : const_cast<SCIP_Real*>(linCoefs.data()),
              quadVarCount,
              quadVars1.empty() ? nullptr : const_cast<SCIP_VAR**>(quadVars1.data()),
              quadVars2.empty() ? nullptr : const_cast<SCIP_VAR**>(quadVars2.data()),
              quadCoefs.empty() ? nullptr : const_cast<SCIP_Real*>(quadCoefs.data()),
              lhs,
              rhs),
          "creating quadratic constraint " + name);
      constraints.push_back(constraint);
      RequireScipSuccess(SCIPaddCons(scip, constraint), "adding quadratic constraint " + name);
    };

    AddLinearConstraint("pairSumX", {stateVars[0], stateVars[1]}, {1.0, 1.0}, 1.0 / 3.0, 1.0 / 3.0);
    AddLinearConstraint("pairSumY", {stateVars[2], stateVars[3]}, {1.0, 1.0}, 1.0 / 3.0, 1.0 / 3.0);
    AddLinearConstraint("pairSumZ", {stateVars[4], stateVars[5]}, {1.0, 1.0}, 1.0 / 3.0, 1.0 / 3.0);

    std::vector<SCIP_VAR*> pureVars1;
    std::vector<SCIP_VAR*> pureVars2;
    std::vector<SCIP_Real> pureCoefs;
    for (const auto& [plusIndex, minusIndex] : MEMORY_STATE_PAIRS) {
      pureVars1.push_back(stateVars[plusIndex]);
      pureVars2.push_back(stateVars[plusIndex]);
      pureCoefs.push_back(1.0);
      pureVars1.push_back(stateVars[minusIndex]);
      pureVars2.push_back(stateVars[minusIndex]);
      pureCoefs.push_back(1.0);
      pureVars1.push_back(stateVars[plusIndex]);
      pureVars2.push_back(stateVars[minusIndex]);
      pureCoefs.push_back(-2.0);
    }
    AddQuadraticConstraint("pureState", {}, {}, pureVars1, pureVars2, pureCoefs, 1.0, 1.0);

    std::vector<SCIP_VAR*> infidelityLinVars = {worstInfidelityVar};
    std::vector<SCIP_Real> infidelityLinCoefs = {1.0};
    std::vector<SCIP_VAR*> infidelityQuadVars1;
    std::vector<SCIP_VAR*> infidelityQuadVars2;
    std::vector<SCIP_Real> infidelityQuadCoefs;
    for (std::size_t stateA = 0; stateA < MEMORY_STATE_COUNT; ++stateA) {
      for (std::size_t stateB = stateA; stateB < MEMORY_STATE_COUNT; ++stateB) {
        const double matrixCoefficient =
            ((stateA == stateB) ? infidelityMatrix(stateA, stateB)
                                : infidelityMatrix(stateA, stateB) + infidelityMatrix(stateB, stateA));
        infidelityQuadVars1.push_back(stateVars[stateA]);
        infidelityQuadVars2.push_back(stateVars[stateB]);
        infidelityQuadCoefs.push_back(-matrixCoefficient);
      }
    }
    AddQuadraticConstraint(
        "weightedInfidelity",
        infidelityLinVars,
        infidelityLinCoefs,
        infidelityQuadVars1,
        infidelityQuadVars2,
        infidelityQuadCoefs,
        0.0,
        0.0);

    RequireScipSuccess(SCIPsolve(scip), "solving the worst infidelity problem");
    SCIP_SOL* bestSolution = SCIPgetBestSol(scip);
    if (bestSolution == nullptr) {
      throw std::runtime_error("Memory::SolveWorstInfidelityStateWithScip: SCIP returned no solution");
    }
    const SCIP_STATUS status = SCIPgetStatus(scip);
    const double primalBound = SCIPgetPrimalbound(scip);
    const double dualBound = SCIPgetDualbound(scip);
    const bool acceptedStatus = (status == SCIP_STATUS_OPTIMAL || status == SCIP_STATUS_GAPLIMIT);
    const bool acceptedGap = (std::fabs(primalBound - dualBound) <= MEMORY_SCIP_ABSOLUTE_GAP);
    if (!acceptedStatus && !acceptedGap) {
      throw std::runtime_error(
          "Memory::SolveWorstInfidelityStateWithScip: SCIP did not reach an acceptable global solution");
    }

    Eigen::VectorXd stateCoefficients(MEMORY_STATE_DIMENSION);
    for (std::size_t state = 0; state < MEMORY_STATE_COUNT; ++state) {
      stateCoefficients[state] = SCIPgetSolVal(scip, bestSolution, stateVars[state]);
    }
    Cleanup();
    return stateCoefficients;
  } catch (...) {
    Cleanup();
    throw;
  }
}

std::unique_ptr<CircuitBase> Memory::Clone() const {
  return std::make_unique<Memory>(*this);
}

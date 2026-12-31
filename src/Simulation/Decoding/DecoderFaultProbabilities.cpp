////////////////////////////////////////////////////////////
/// @file DecoderFaultProbabilities.cpp
/// @brief Implements the fault probability lookup and merging shared by decoders.
///
/// Resolves the probability of each localized fault operation, scales it to a fault outcome, and combines the
/// outcomes that a decoder treats as one mechanism. What each fault does comes from the fault calibration, and
/// turning probabilities into weights or priors stays with each decoder.
///
/// Author: Mark Myers II with the aid of Codex, Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "DecoderFaultProbabilities.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "DecoderBase.hpp"

double ActiveDecoderNoiseParameter(const Noise& noise) {
  auto [noiseParameter, faultCount] = noise.localization().GetNoiseParameter();
  (void)faultCount;
  if (noiseParameter <= 0.0) {
    noiseParameter = std::get<1>(noise.GetChannelInfidelityRange());
  }
  return noiseParameter;
}

DecoderFaultProbabilityContext BuildDecoderFaultProbabilities(
    const Noise& noise,
    DecoderFaultModelMode mode,
    const std::vector<DecoderColumnDescriptor>& descriptors,
    const std::optional<double> assumedNoiseParameter) {
  DecoderFaultProbabilityContext context;
  context.topologyCoversActiveLocalization = true;
  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  if (localizedSchedule.size() != localizedMultipliers.size()) {
    throw std::runtime_error("BuildDecoderFaultProbabilities: localized schedule/multiplier size mismatch.");
  }

  std::unordered_set<std::string> topologyEventKeys;
  topologyEventKeys.reserve(descriptors.size());
  for (const DecoderColumnDescriptor& descriptor : descriptors) {
    topologyEventKeys.insert(DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel));
  }

  const double activeNoiseParameter =
      ((mode == DecoderFaultModelMode::ADAPTIVE) ? ActiveDecoderNoiseParameter(noise)
                                                 : std::get<0>(noise.localization().GetNoiseParameter()));
  const double noiseParameter = assumedNoiseParameter.value_or(activeNoiseParameter);
  for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
    const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
    const double configuredPhysicalMetricValue = localizedMultipliers[siteIndex];
    const double effectivePhysicalMetricValue =
        (noise.RelativePhysicalMetricValues() ? (configuredPhysicalMetricValue * noiseParameter)
                                              : configuredPhysicalMetricValue);
    const int channelQubitArity = DecoderFaultChannelArity(noise, circuitLocation);
    if (mode != DecoderFaultModelMode::ADAPTIVE) {
      context.operationProbabilities[DecoderFaultEventKey(circuitLocation, "UniformEffects")] +=
          DecoderUniformMixtureParameter(
              mode, channelQubitArity, effectivePhysicalMetricValue, noise.GetPhysicalMetric());
      continue;
    }
    const auto& channel = noise.GetChannel(channelIndex);
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectivePhysicalMetricValue, channelQubitArity, noise.GetPhysicalMetric());
    const auto& physicalDistribution = channel().GetSamplingDistribution(
        channelInfidelity, channelQubitArity, noise.GetDecompositionApproximationTolerance());

    for (const auto& [operationLabel, probability] : physicalDistribution) {
      if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
        throw std::invalid_argument(
            "BuildDecoderFaultProbabilities: active fault probability must be finite and in [0, 1].");
      }
      if (operationLabel == "I" || probability == 0.0) {
        continue;
      }
      context.operationProbabilities[DecoderFaultEventKey(circuitLocation, operationLabel)] += probability;
    }
  }

  for (const auto& [faultEventKey, probability] : context.operationProbabilities) {
    (void)probability;
    if (!topologyEventKeys.contains(faultEventKey)) {
      context.topologyCoversActiveLocalization = false;
      break;
    }
  }

  return context;
}

double ResolveDecoderColumnProbability(
    const DecoderColumnDescriptor& descriptor,
    const DecoderFaultProbabilityContext& probabilityContext) {
  if (descriptor.syntheticBoundary) {
    return descriptor.outcomeProbability;
  }
  const std::string eventKey = DecoderFaultEventKey(descriptor.circuitLocation, descriptor.operationLabel);
  const auto probabilityIt = probabilityContext.operationProbabilities.find(eventKey);

  if (probabilityIt == probabilityContext.operationProbabilities.end()) {
    return 0.0;
  }

  return probabilityIt->second * descriptor.outcomeProbability;
}

double MergeDecoderColumnProbabilities(
    const std::vector<std::size_t>& columns,
    const std::vector<double>& columnProbabilities,
    const std::vector<DecoderColumnDescriptor>& descriptors) {
  std::map<std::string, std::map<std::string, double>> stateProbabilitiesByLocation;
  for (const std::size_t column : columns) {
    if (column >= columnProbabilities.size() || column >= descriptors.size()) {
      throw std::out_of_range("MergeDecoderColumnProbabilities: column index out of range.");
    }
    const double probability = columnProbabilities[column];
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
      throw std::invalid_argument("MergeDecoderColumnProbabilities: probability must be finite and in [0, 1].");
    }
    const DecoderColumnDescriptor& descriptor = descriptors[column];
    const std::string locationKey = DecoderCircuitLocationKey(descriptor.circuitLocation);
    const std::string stateKey = descriptor.operationLabel + "|" + std::to_string(descriptor.branchId);
    auto [stateIt, inserted] = stateProbabilitiesByLocation[locationKey].emplace(stateKey, probability);
    if (!inserted && std::abs(stateIt->second - probability) > DECODER_DUPLICATE_STATE_PROBABILITY_TOLERANCE) {
      throw std::runtime_error(
          "MergeDecoderColumnProbabilities: duplicate outcome identity has conflicting probabilities.");
    }
  }

  double parityBias = 1.0;
  for (const auto& [locationKey, stateProbabilities] : stateProbabilitiesByLocation) {
    (void)locationKey;
    double localProbability = 0.0;
    for (const auto& [stateKey, stateProbability] : stateProbabilities) {
      (void)stateKey;
      localProbability += stateProbability;
    }
    parityBias *= 1.0 - (2.0 * std::clamp(localProbability, 0.0, 1.0));
  }
  return std::clamp((1.0 - parityBias) / 2.0, 0.0, 1.0);
}

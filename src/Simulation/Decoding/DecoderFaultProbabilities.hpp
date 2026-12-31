////////////////////////////////////////////////////////////
/// @file DecoderFaultProbabilities.hpp
/// @brief Current fault probabilities for decoders that weigh faults by likelihood.
///
/// Resolves the probability of each localized fault operation, scales it to a fault outcome, and combines the
/// outcomes that a decoder treats as one mechanism. What each fault does comes from the fault calibration, and
/// turning probabilities into weights or priors stays with each decoder.
///
/// Author: Mark Myers II with the aid of Codex, Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DECODER_FAULT_PROBABILITIES_HPP
#define DECODER_FAULT_PROBABILITIES_HPP

#include <Simulation/Utility/Types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "DecoderFaultModel.hpp"

class Noise;

////////////////////////////////////////////////////////////
/// @brief Largest difference between the probabilities recorded for one label/branch state at one location.
////////////////////////////////////////////////////////////
inline constexpr double DECODER_DUPLICATE_STATE_PROBABILITY_TOLERANCE = 1e-15;

////////////////////////////////////////////////////////////
/// @struct DecoderColumnDescriptor
/// @brief Compact decoder-column metadata needed to refresh column probabilities.
///
/// A column represents one decoder-relevant fault outcome.  It intentionally
/// keeps only the fault identity and outcome multiplier needed to resolve a
/// current noise-dependent probability. Detector and observable incidences are
/// retained separately as sparse topology; the decoder does not own the input outcomes.
////////////////////////////////////////////////////////////
struct DecoderColumnDescriptor {
    ////////////////////////////////////////////////////////////
    /// @brief Circuit location where the parent fault event is inserted.
    ////////////////////////////////////////////////////////////
    CircuitLocation circuitLocation;

    ////////////////////////////////////////////////////////////
    /// @brief Non-identity channel operation label for the parent fault event.
    ////////////////////////////////////////////////////////////
    std::string operationLabel;

    ////////////////////////////////////////////////////////////
    /// @brief Conditioned outcome identifier local to the parent event's preparation/readout context.
    ////////////////////////////////////////////////////////////
    std::uint64_t branchId = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Conditional probability of this outcome within its parent event.
    ////////////////////////////////////////////////////////////
    double outcomeProbability = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Whether this column is an artificial boundary-support helper, copied from the event's @c synthetic flag.
    ////////////////////////////////////////////////////////////
    bool syntheticBoundary = false;
};

////////////////////////////////////////////////////////////
/// @struct DecoderFaultProbabilityContext
/// @brief Per-noise lookup table used while refreshing column probabilities.
///
/// The context is built from the active @c Noise localization schedule.  It
/// records the current probability of each localized fault operation, keyed by
/// circuit location plus operation label.
////////////////////////////////////////////////////////////
struct DecoderFaultProbabilityContext {
    ////////////////////////////////////////////////////////////
    /// @brief Current parent-event probability keyed by location and operation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> operationProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Whether cached topology contains every active localized event.
    ////////////////////////////////////////////////////////////
    bool topologyCoversActiveLocalization = false;
};

////////////////////////////////////////////////////////////
/// @brief Returns the active scalar noise parameter used for decoder probabilities.
///
/// @param noise Noise model whose active parameter is read.
/// @return Current positive parameter, or the configured upper range endpoint otherwise.
////////////////////////////////////////////////////////////
double ActiveDecoderNoiseParameter(const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Looks up the current probability of every localized fault operation.
///
/// The adaptive mode keys each site's configured sampling distribution by operation label; for signed
/// decompositions these are proposal probabilities, not a completely positive trace-preserving fault model.
/// The uniform modes give each site its uniform mixture parameter under the UniformEffects label.
///
/// @param noise Active noise model whose localization schedule is initialized.
/// @param mode Decoder probability policy.
/// @param descriptors Decoder columns whose coverage of the active operations is recorded in the result.
/// @param assumedNoiseParameter Noise parameter to use instead of the active one. It has no effect on noise with
///        absolute rates. The noise itself does not change.
/// @return Lookup used by ResolveDecoderColumnProbability().
/// @throws std::invalid_argument If a sampling probability is nonfinite or outside [0, 1].
/// @throws std::runtime_error If the localized schedule and its multipliers differ in size.
////////////////////////////////////////////////////////////
DecoderFaultProbabilityContext BuildDecoderFaultProbabilities(
    const Noise& noise,
    DecoderFaultModelMode mode,
    const std::vector<DecoderColumnDescriptor>& descriptors,
    std::optional<double> assumedNoiseParameter = std::nullopt);

////////////////////////////////////////////////////////////
/// @brief Resolves the current probability of one decoder column.
///
/// The parent fault-event probability is read from @p probabilityContext using the descriptor's location and
/// operation label, then multiplied by the descriptor's conditional outcome probability. An absent event receives
/// zero. A synthetic boundary column always receives its own outcome probability, whatever operation label it
/// carries.
///
/// @param descriptor Compact column metadata.
/// @param probabilityContext Current localized fault probability lookup.
/// @return Current probability assigned to the decoder column.
////////////////////////////////////////////////////////////
double ResolveDecoderColumnProbability(
    const DecoderColumnDescriptor& descriptor,
    const DecoderFaultProbabilityContext& probabilityContext);

////////////////////////////////////////////////////////////
/// @brief Combines the probabilities of decoder columns that have the same effect.
///
/// Probabilities of alternative labels and branches at one physical location are summed.
/// Independent locations are then combined as odd-parity mechanisms using
/// @f$p_{\mathrm{odd}}=(1-\prod_i(1-2p_i))/2@f$.
/// Duplicate label/branch states are counted once and must agree within
/// @c DECODER_DUPLICATE_STATE_PROBABILITY_TOLERANCE.
/// Each summed location probability and the final result are clipped to [0, 1].
///
/// @param columns Indices of the columns to combine.
/// @param columnProbabilities Current probability for each decoder column.
/// @param descriptors Compact metadata aligned with @p columnProbabilities.
/// @return Probability that an odd number of the locations produce the effect.
/// @throws std::out_of_range If a column lies outside @p columnProbabilities or @p descriptors.
/// @throws std::invalid_argument If a column probability is not finite and in [0, 1].
/// @throws std::runtime_error If one label/branch state carries conflicting probabilities.
////////////////////////////////////////////////////////////
double MergeDecoderColumnProbabilities(
    const std::vector<std::size_t>& columns,
    const std::vector<double>& columnProbabilities,
    const std::vector<DecoderColumnDescriptor>& descriptors);

#endif  // DECODER_FAULT_PROBABILITIES_HPP

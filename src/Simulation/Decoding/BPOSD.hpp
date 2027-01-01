////////////////////////////////////////////////////////////
/// @file BPOSD.hpp
/// @brief Belief propagation with ordered statistics decoding (BP-OSD) for CSS codes.
///
/// Builds the decoding matrix, the logical correction matrix and the column probabilities from calibrated faults, and
/// decodes fired detectors with the ldpc library. The calibration itself belongs to the encoding, and the lookup of
/// fault probabilities to DecoderFaultProbabilities.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef BPOSD_HPP
#define BPOSD_HPP

#include <Simulation/Utility/Types.hpp>

#include <Eigen/SparseCore>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "DecoderBase.hpp"
#include "DecoderFaultProbabilities.hpp"

class EncodingBase;
class Noise;
struct BPOSDSolver;

////////////////////////////////////////////////////////////
/// @brief Smallest column probability, and distance of the largest one from 1.
///
/// Belief propagation uses log((1 - p) / p), which is infinite for a column that cannot occur at the current noise.
////////////////////////////////////////////////////////////
inline constexpr double BPOSD_PROBABILITY_MARGIN = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Largest order of the exhaustive search, which tries 2^order combinations and stores them all.
////////////////////////////////////////////////////////////
inline constexpr std::size_t BPOSD_MAXIMUM_EXHAUSTIVE_ORDER = 15;

////////////////////////////////////////////////////////////
/// @enum BPOSDMessageRule
/// @brief How belief propagation computes the messages from checks to columns.
////////////////////////////////////////////////////////////
enum class BPOSDMessageRule {
  ////////////////////////////////////////////////////////////
  /// @brief Exact rule for independent columns.
  ////////////////////////////////////////////////////////////
  PRODUCT_SUM,

  ////////////////////////////////////////////////////////////
  /// @brief Faster approximation, whose messages are reduced by a scaling factor.
  ////////////////////////////////////////////////////////////
  MINIMUM_SUM
};

////////////////////////////////////////////////////////////
/// @enum BPOSDSearchMethod
/// @brief Which solutions ordered statistics decoding tries.
///
/// It first solves for a set of independent columns, taking the most likely ones, with all other columns set to 0. The
/// methods differ in which of these other columns they also try to set to 1.
////////////////////////////////////////////////////////////
enum class BPOSDSearchMethod {
  ////////////////////////////////////////////////////////////
  /// @brief None, so there is only one solution.
  ////////////////////////////////////////////////////////////
  ORDER_ZERO,

  ////////////////////////////////////////////////////////////
  /// @brief Every combination of the most likely ones, as many as the order.
  ////////////////////////////////////////////////////////////
  EXHAUSTIVE,

  ////////////////////////////////////////////////////////////
  /// @brief Each one alone, and every pair among the most likely ones, as many as the order.
  ////////////////////////////////////////////////////////////
  COMBINATION_SWEEP
};

////////////////////////////////////////////////////////////
/// @struct BPOSDSettings
/// @brief Settings of the two decoding stages. The default values are those of Bravyi et al. 2024 (arXiv:2308.07915).
////////////////////////////////////////////////////////////
struct BPOSDSettings {
    ////////////////////////////////////////////////////////////
    /// @brief Message rule of belief propagation.
    ////////////////////////////////////////////////////////////
    BPOSDMessageRule messageRule = BPOSDMessageRule::MINIMUM_SUM;

    ////////////////////////////////////////////////////////////
    /// @brief Search method of ordered statistics decoding.
    ////////////////////////////////////////////////////////////
    BPOSDSearchMethod searchMethod = BPOSDSearchMethod::COMBINATION_SWEEP;

    ////////////////////////////////////////////////////////////
    /// @brief Number of columns searched, as described for each method. Zero for ORDER_ZERO only.
    ///
    /// Limited to the number of columns that can be chosen freely.
    ////////////////////////////////////////////////////////////
    std::size_t searchOrder = 7;

    ////////////////////////////////////////////////////////////
    /// @brief Rounds of belief propagation before ordered statistics decoding takes over.
    ////////////////////////////////////////////////////////////
    std::size_t maximumIterations = 10000;

    ////////////////////////////////////////////////////////////
    /// @brief Scaling factor of MINIMUM_SUM, in [0, 1].
    ///
    /// Zero selects the factor 1 - 2^-i in round i. PRODUCT_SUM ignores it.
    ////////////////////////////////////////////////////////////
    double minimumSumScaling = 0.0;

    ////////////////////////////////////////////////////////////
    /// @brief Error rate for which the column probabilities are computed, in (0, 1). None selects the simulated rate.
    ///
    /// It is a value of the physical metric, such as those between MinPhysicalMetric and MaxPhysicalMetric. The
    /// documentation of BPOSD explains when to set it.
    ////////////////////////////////////////////////////////////
    std::optional<double> assumedErrorRate = std::nullopt;

    ////////////////////////////////////////////////////////////
    /// @brief Compares every setting.
    ///
    /// @param other Settings to compare with.
    /// @return True if all settings are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const BPOSDSettings& other) const = default;
};

////////////////////////////////////////////////////////////
/// @brief Checks that the settings can be used.
///
/// @param settings Settings to check.
/// @throws std::invalid_argument If the number of rounds is zero, the scaling factor is outside [0, 1], the order does
///         not suit the search method, or the assumed error rate is outside (0, 1).
////////////////////////////////////////////////////////////
void ValidateBPOSDSettings(const BPOSDSettings& settings);

////////////////////////////////////////////////////////////
/// @brief Reads the settings from the arguments of a decoder name.
///
/// The arguments are separated by '|', in this order: the message rule (ms or ps), the search method (osd_0, osd_e or
/// osd_cs), its order, the maximum number of rounds, the scaling factor of ms, and the assumed error rate. Arguments
/// left out at the end take their default values, except that the order of osd_0 is 0. The scaling factor of ps must be
/// empty, as in ps|osd_cs|7|100||0.002.
///
/// @param arguments Text between the brackets of the decoder name. Empty selects the default settings.
/// @return Valid settings.
/// @throws std::invalid_argument If an argument is unknown, malformed or out of range, there are too many, or a scaling
///         factor is given for ps, which does not use one.
////////////////////////////////////////////////////////////
BPOSDSettings ParseBPOSDSettings(const std::string& arguments);

////////////////////////////////////////////////////////////
/// @brief Writes the decoder name with every setting, such as BPOSD(ms|osd_cs|7|10000|0).
///
/// The assumed error rate is only written if there is one, as in BPOSD(ms|osd_cs|7|10000|0|0.002).
/// Settings with the same effect give the same name, since ps is written without a scaling factor.
///
/// @param settings Valid settings.
/// @return Decoder name that ParseBPOSDSettings() reads back.
////////////////////////////////////////////////////////////
std::string BuildBPOSDIdentifier(const BPOSDSettings& settings);

////////////////////////////////////////////////////////////
/// @brief Qubits and rounds of a detector in a fixed order, for lookups.
////////////////////////////////////////////////////////////
using BPOSDDetectorKey = std::map<QubitCoordinates, std::vector<std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @brief Sparse binary matrix, stored by column. Every stored entry is one.
///
/// Eigen adds and multiplies the entries as integers, so results must be reduced modulo 2.
////////////////////////////////////////////////////////////
using BPOSDSparseMatrix = Eigen::SparseMatrix<std::uint8_t>;

////////////////////////////////////////////////////////////
/// @struct BPOSDErrorTypeMatrices
/// @brief Decoding matrix and logical correction matrix for one error type.
///
/// The detectors of the Z checks report X errors, and those of the X checks report Z errors. Each error type is decoded
/// on its own.
///
/// Fault outcomes that fire the same detectors and flip the same logical qubits, counting only this error type,
/// share one column.
/// The same column j in both the decoding matrix and logical correction matrix represents the same group of
/// fault outcomes columnOutcomes[j].
///
/// Special case: if no fault outcome flips a logical qubit through this error type, decoding it could never produce a
/// correction, so no columns are built. Then:
/// - rowDetectors and detectorRows still hold every detector of this error type.
/// - decodingMatrix has one row per detector and zero columns.
/// - rowLogicalQubits and columnOutcomes are empty, and logicalCorrectionMatrix is 0 x 0.
///
/// This happens, for example, to Z errors when every logical qubit is prepared and measured in Z.
////////////////////////////////////////////////////////////
struct BPOSDErrorTypeMatrices {
    ////////////////////////////////////////////////////////////
    /// @brief Check family of the detectors.
    ////////////////////////////////////////////////////////////
    DetectorFamily detectorFamily = DetectorFamily::GENERIC;

    ////////////////////////////////////////////////////////////
    /// @brief Pauli letter of the errors that these detectors report, and of the logical corrections.
    ////////////////////////////////////////////////////////////
    char correctionLetter = 'X';

    ////////////////////////////////////////////////////////////
    /// @brief Detector of each row of the decoding matrix.
    ///
    /// Follows the order in which the encoding registered its detectors. Any that it has not registered come after
    /// them, sorted by their last round and then by the order in which their checks were first registered. Without an
    /// encoding, all detectors are sorted by their last round and then by BPOSDDetectorKey.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> rowDetectors;

    ////////////////////////////////////////////////////////////
    /// @brief Row of each detector, the inverse of rowDetectors.
    ////////////////////////////////////////////////////////////
    std::map<BPOSDDetectorKey, std::size_t> detectorRows;

    ////////////////////////////////////////////////////////////
    /// @brief Logical qubit of each row of the logical correction matrix, in ascending order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> rowLogicalQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Matrix with a 1 where the fault outcomes of a column fire the detector of a row.
    ////////////////////////////////////////////////////////////
    BPOSDSparseMatrix decodingMatrix;

    ////////////////////////////////////////////////////////////
    /// @brief Matrix with a 1 where the fault outcomes of a column flip the logical qubit of a row.
    ////////////////////////////////////////////////////////////
    BPOSDSparseMatrix logicalCorrectionMatrix;

    ////////////////////////////////////////////////////////////
    /// @brief Records the fault outcomes from BPOSDMatrices::outcomeDescriptors that make up each matrix column.
    ///
    /// columnOutcomes[j] lists the fault outcomes that make up column j of both decodingMatrix and
    /// logicalCorrectionMatrix, as indices into BPOSDMatrices::outcomeDescriptors in ascending order.
    /// For example, {{0, 1, 3}, {4}} means that column 0 is constructed from fault outcome 0, 1, and 3, and column 1
    /// is constructed from fault outcome 4 alone.
    ///
    /// The probability of a column is computed from the probabilities of its outcomes. An outcome that fires no
    /// detector of this error type is not used to construct any column.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::size_t>> columnOutcomes;
};

////////////////////////////////////////////////////////////
/// @struct BPOSDMatrices
/// @brief Matrices of both error types and the fault outcomes behind their columns.
///
/// This is the part of the decoder that does not depend on the fault probabilities.
////////////////////////////////////////////////////////////
struct BPOSDMatrices {
    ////////////////////////////////////////////////////////////
    /// @brief Identity of every calibrated fault outcome, including those without effect.
    ////////////////////////////////////////////////////////////
    std::vector<DecoderColumnDescriptor> outcomeDescriptors;

    ////////////////////////////////////////////////////////////
    /// @brief Matrices for X errors and for Z errors, in this order.
    ////////////////////////////////////////////////////////////
    std::vector<BPOSDErrorTypeMatrices> errorTypes;
};

////////////////////////////////////////////////////////////
/// @class BPOSD
/// @brief Decodes X and Z errors separately by belief propagation with ordered statistics decoding.
///
/// Belief propagation looks for a likely set of columns that explains the fired detectors. If it finds none, ordered
/// statistics decoding solves for one, preferring the columns that belief propagation considers likely. Decode returns
/// the logical flips of the columns found.
///
/// Configured as `BPOSD`, which is short for the default settings `BPOSD(ms|osd_cs|7|10000|0)`. Settings can be left
/// out from the end. In order, they are:
/// - Message rule: `ms` for minimum-sum or `ps` for product-sum.
/// - Search method: `osd_cs` for a combination sweep, `osd_e` for an exhaustive search or `osd_0` for no search.
/// - Order of the search: 0 for `osd_0`, 1 to 15 for `osd_e` and at least 1 for `osd_cs`.
/// - Maximum number of rounds of belief propagation.
/// - Scaling factor of `ms` from 0 to 1, where 0 varies it by round. Must be empty for `ps`.
/// - Error rate that the decoder assumes, as in `BPOSD(ms|osd_cs|7|10000|0|0.002)`. By default, it is the rate at which
///   FaultSim simulates.
///
/// Implementation details and compatibility:
/// Uses only the calibrated faults, so it works for every encoding whose detectors belong to X checks and Z checks and
/// whose logical flips are labelled X or Z. The Z checks must detect the errors that flip a logical qubit by X, and the
/// X checks those that flip it by Z. The repetition code with X checks, for example, does not have this property.
///
/// If a logical qubit is prepared or measured in Y, the decoder uses the calibration in Z for X errors and the one in X
/// for Z errors. This is because a logical Y result flips for a logical X and for a logical Z error, so its own
/// calibration does not tell which of the two error types a flip belongs to. This relies on each fault firing the
/// same detectors in every logical state. It has only been tested with Pauli noise, and does not cover noisy preparation
/// or readout.
///
/// Things to note:
/// Decoding changes internal state, so threads must not share a decoder. Each thread should use its own copy.
///
/// Logical qubits must be idle. This is because a logical gate can turn a logical X flip into a Z flip or mix the two,
/// and the errors of the two types could then no longer be decoded separately.
///
/// With `UseRejectionSampling = True`, FaultSim simulates at a high rate and reuses the results for lower ones. The
/// decoder then assumes the high rate at every point, which makes the logical error rates at low physical error rates
/// too high. Set `UseRejectionSampling = False` to simulate every point at its own rate, as
/// `Configs/BivariateBicycleCode.ini` does. To reuse one simulation for many points instead, set the assumed error rate
/// near or below the rates of interest.
////////////////////////////////////////////////////////////
class BPOSD : public DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoder from the fault calibration of an encoding.
    ///
    /// The decoding matrix has one row for every registered detector, including those that no fault fires. The last
    /// rows are for detectors that a fault fires but the encoding has not registered. A note in verbose mode gives
    /// their number. The rotated surface code registers its last detectors late, so they are missing if the calibration
    /// was loaded. Their rows are the same as if it was calculated. For any other encoding, the note can mean that it
    /// forgot to register them, so test its rows against its registered detectors.
    ///
    /// @param encoding Initialized error-correction code.
    /// @param noise Active noise model with an initialized localization.
    /// @param circuitIdentifier Logical circuit whose calibration is used.
    /// @param settings Settings of the two decoding stages.
    /// @throws std::invalid_argument If the encoding is not an error-correction code, its logical circuit has a gate, a
    ///         logical qubit is prepared or measured in Y with noise, a detector or logical flip has an unsupported
    ///         type, or @p settings are invalid.
    /// @throws std::runtime_error If the calibration misses a fault of @p noise.
    ////////////////////////////////////////////////////////////
    BPOSD(
        const EncodingBase& encoding,
        const Noise& noise,
        const std::string& circuitIdentifier,
        const BPOSDSettings& settings = {});

    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoder from a list of faults.
    ///
    /// The detectors are those that the faults fire, sorted by their last round and then by BPOSDDetectorKey.
    /// The logical flips must tell X from Z, which those of a calibration in Y do not. In that case, build the decoder
    /// from the encoding.
    ///
    /// @param faultEvents Faults and their outcomes.
    /// @param noise Active noise model with an initialized localization.
    /// @param settings Settings of the two decoding stages.
    /// @throws std::invalid_argument If @p settings are invalid, or a detector or logical flip has an unsupported type.
    /// @throws std::runtime_error If @p faultEvents misses a fault of @p noise.
    ////////////////////////////////////////////////////////////
    BPOSD(const std::vector<FaultEvent>& faultEvents, const Noise& noise, const BPOSDSettings& settings = {});

    ////////////////////////////////////////////////////////////
    /// @brief Copies a decoder.
    ///
    /// The copy shares the matrices, and has its own column probabilities and decoding state.
    ///
    /// @param other Decoder to copy.
    ////////////////////////////////////////////////////////////
    BPOSD(const BPOSD& other);

    ////////////////////////////////////////////////////////////
    /// @brief Not available; copy or clone the decoder instead.
    ///
    /// @param other Unused.
    /// @return Nothing.
    ////////////////////////////////////////////////////////////
    BPOSD& operator=(const BPOSD& other) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Destroys the decoder.
    ////////////////////////////////////////////////////////////
    ~BPOSD() override;

    ////////////////////////////////////////////////////////////
    /// @brief Predicts the logical flips caused by the faults behind the fired detectors.
    ///
    /// Error types that cannot flip a logical qubit are not decoded.
    ///
    /// @param defects Detectors that fired. One that is listed twice counts as not fired.
    /// @return Letter X, Z or both for each logical qubit to correct.
    /// @throws std::invalid_argument If a detector is not known to the decoder.
    /// @throws std::runtime_error If no combination of the calibrated faults fires these detectors.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections Decode(const std::vector<Detector>& defects) override;

    ////////////////////////////////////////////////////////////
    /// @brief Copies the decoder.
    ///
    /// @return Decoder that shares the matrices and has its own column probabilities and decoding state.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<DecoderBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Recomputes the column probabilities for the active noise. The matrices do not change.
    ///
    /// @param noise Active noise model.
    /// @throws std::runtime_error If @p noise has a fault that was not calibrated.
    ////////////////////////////////////////////////////////////
    void RefreshDecoderWeights(const Noise& noise) override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Finds a likely set of columns that fires exactly the given detectors of one error type.
    ///
    /// The implementation of FindColumns is based on the ldpc library's BpOsdDecoder.decode function, and
    /// also checks that the solution reproduces the syndrome i.e. De = s.
    ///
    /// @param errorTypeIndex Index into BPOSDMatrices::errorTypes. The error type must have columns.
    /// @param syndrome One entry per row of the decoding matrix, 1 if the detector fired and 0 if not.
    /// @return Column indexes in ascending order.
    /// @throws std::runtime_error If no set of columns fires these detectors.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> FindColumns(std::size_t errorTypeIndex, std::vector<std::uint8_t> syndrome);

    ////////////////////////////////////////////////////////////
    /// @brief Matrices and fault identities, shared between clones.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const BPOSDMatrices> matrices;

    ////////////////////////////////////////////////////////////
    /// @brief Probability of each column of each error type.
    ///
    /// columnProbabilities[i][j] is the probability of column j of the decoding matrix in BPOSDMatrices::errorTypes[i], so
    /// i = 0 is for X errors and i = 1 for Z errors. The inner vector is empty if the error type has no columns.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> columnProbabilities;

    ////////////////////////////////////////////////////////////
    /// @brief Number of times this object used ordered statistics decoding. A copy starts at zero.
    ////////////////////////////////////////////////////////////
    std::size_t orderedStatisticsCount = 0;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoding matrix and the logical correction matrix of both error types.
    ///
    /// Skips artificial events, which exist for matching decoders. Each error type also leaves out fault outcomes
    /// that fire none of its detectors. This includes fault outcomes that flip a logical qubit undetected.
    ///
    /// The columns of the decoding matrix are constructed with detector flips, and the columns of the logical
    /// correction matrix are constructed with logical flips. Fault outcomes with identical detector and logical flips
    /// for a given error type are merged into the same column, and the fault outcomes that make up each column
    /// are recorded in BPOSDErrorTypeMatrices::columnOutcomes.
    ///
    /// An error type that flips no logical qubit gets no columns.
    ///
    /// @param xErrorEvents Faults and their outcomes, for the matrices of X errors.
    /// @param zErrorEvents Faults and their outcomes, for the matrices of Z errors. May be the same object.
    /// @param detectors Every detector that an outcome may fire, in row order. Repeated detectors are ignored.
    /// @return Matrices and fault identities.
    /// @throws std::invalid_argument If a detector or logical flip has an unsupported type.
    /// @throws std::runtime_error If an outcome fires a detector that is not in @p detectors.
    ////////////////////////////////////////////////////////////
    static std::shared_ptr<const BPOSDMatrices> BuildMatrices(
        const std::vector<FaultEvent>& xErrorEvents,
        const std::vector<FaultEvent>& zErrorEvents,
        const std::vector<Detector>& detectors);

    ////////////////////////////////////////////////////////////
    /// @brief Computes the probability of each column at the current noise and stores it in columnProbabilities.
    ///
    /// Outcomes at one location exclude each other, so their probabilities add up. Different locations are independent,
    /// and the column occurs if an odd number of them contribute. The result is limited by BPOSD_PROBABILITY_MARGIN.
    ///
    /// @param noise Active noise model.
    /// @throws std::runtime_error If @p noise has a fault that was not calibrated.
    ////////////////////////////////////////////////////////////
    void ComputeColumnProbabilities(const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Prepares belief propagation for every error type that has columns, with the current column probabilities.
    ///
    /// Ordered statistics decoding is prepared when it is first needed.
    ///
    /// @throws std::overflow_error If a size does not fit the types of the ldpc library.
    ////////////////////////////////////////////////////////////
    void BuildSolvers();

    ////////////////////////////////////////////////////////////
    /// @brief Creates the ordered statistics decoder, which stores every combination of columns it will try.
    ///
    /// Its search writes out of bounds if the order exceeds the number of free columns, that is, columns minus rank.
    ///
    /// @param solver Solver whose belief propagation is prepared.
    ////////////////////////////////////////////////////////////
    void PrepareOrderedStatistics(BPOSDSolver& solver) const;

    ////////////////////////////////////////////////////////////
    /// @brief Settings of the two decoding stages.
    ////////////////////////////////////////////////////////////
    BPOSDSettings settings;

    ////////////////////////////////////////////////////////////
    /// @brief Solver of each error type. Its members are null if the error type has no columns.
    ////////////////////////////////////////////////////////////
    std::vector<BPOSDSolver> solvers;
};

#endif  // BPOSD_HPP

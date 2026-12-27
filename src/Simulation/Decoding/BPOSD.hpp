////////////////////////////////////////////////////////////
/// @file BPOSD.hpp
/// @brief Belief propagation with ordered statistics decoding (BP-OSD) for CSS codes.
///
/// Builds the decoding matrix, the logical correction matrix and the column probabilities from calibrated faults. The
/// calibration itself belongs to the encoding, and the lookup of fault probabilities to DecoderFaultProbabilities.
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
#include <memory>
#include <string>
#include <vector>

#include "DecoderBase.hpp"
#include "DecoderFaultProbabilities.hpp"

class EncodingBase;
class Noise;

////////////////////////////////////////////////////////////
/// @brief Smallest column probability, and distance of the largest one from 1.
///
/// Belief propagation uses log((1 - p) / p), which is infinite for a column that cannot occur at the current noise.
////////////////////////////////////////////////////////////
inline constexpr double BPOSD_PROBABILITY_MARGIN = 1e-12;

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
/// Both matrices have the same columns.
///
/// Special case: if no fault outcome flips a logical qubit through this error type, decoding it could never produce a
/// correction, so no columns are built. Then:
/// - rowDetectors still lists every detector of this error type.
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
    ////////////////////////////////////////////////////////////
    std::vector<Detector> rowDetectors;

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
    /// @brief Fault outcomes from BPOSDMatrices::outcomeDescriptors merged into each decoding matrix column.
    ///
    /// columnOutcomes[j] belongs to column j of both matrices. It lists the fault outcomes with the effect of that
    /// column, as indices into BPOSDMatrices::outcomeDescriptors in ascending order. For example, {{0, 1, 3}, {4}}
    /// means that column 0 stands for outcomes 0, 1 and 3, and column 1 for outcome 4 alone.
    ///
    /// The probability of a column is computed from the probabilities of its outcomes. An outcome that fires no detector
    /// of this error type is in no column.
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
/// Uses only the calibrated faults, so it works for every encoding whose detectors belong to X checks and Z checks and
/// whose logical flips are labelled X or Z.
///
/// Logical qubits must be prepared and measured in X or Z. A Y result flips for a logical X and for a logical Z
/// error, so its calibration does not tell which of the two error types the flip belongs to.
////////////////////////////////////////////////////////////
class BPOSD : public DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoder from the fault calibration of an encoding.
    ///
    /// The decoding matrix has one row for every registered detector, including those that no fault fires.
    ///
    /// @param encoding Initialized error-correction code.
    /// @param noise Active noise model with an initialized localization.
    /// @param circuitIdentifier Logical circuit whose calibration is used.
    /// @throws std::invalid_argument If the encoding is not an error-correction code, a logical qubit is prepared or
    ///         measured in Y, or a detector or logical flip has an unsupported type.
    /// @throws std::runtime_error If the calibration contradicts the registered detectors or misses a fault of
    ///         @p noise.
    ////////////////////////////////////////////////////////////
    BPOSD(const EncodingBase& encoding, const Noise& noise, const std::string& circuitIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoder from a list of faults.
    ///
    /// The detectors are those that the faults fire, in order of appearance.
    ///
    /// @param faultEvents Faults and their outcomes.
    /// @param noise Active noise model with an initialized localization.
    /// @throws std::invalid_argument If a detector or logical flip has an unsupported type.
    /// @throws std::runtime_error If @p faultEvents misses a fault of @p noise.
    ////////////////////////////////////////////////////////////
    BPOSD(const std::vector<FaultEvent>& faultEvents, const Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Not implemented.
    ///
    /// @param defects Detectors that fired.
    /// @return Nothing.
    /// @throws std::logic_error Always.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections Decode(const std::vector<Detector>& defects) override;

    ////////////////////////////////////////////////////////////
    /// @brief Copies the decoder.
    ///
    /// @return Decoder that shares the matrices and has its own column probabilities.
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
    /// @brief Matrices and fault identities, shared between clones.
    ////////////////////////////////////////////////////////////
    std::shared_ptr<const BPOSDMatrices> matrices;

    ////////////////////////////////////////////////////////////
    /// @brief Probability of each column of each error type.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<double>> columnProbabilities;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Builds the decoding matrix and the logical correction matrix of both error types.
    ///
    /// Skips artificial events, which exist for matching decoders. Each error type also leaves out fault outcomes
    /// that fire none of its detectors. This includes fault outcomes that flip a logical qubit undetected.
    ///
    /// @param faultEvents Faults and their outcomes.
    /// @param detectors Every detector that an outcome may fire.
    /// @return Matrices and fault identities.
    /// @throws std::invalid_argument If a detector or logical flip has an unsupported type.
    /// @throws std::runtime_error If an outcome fires a detector that is not in @p detectors.
    ////////////////////////////////////////////////////////////
    static std::shared_ptr<const BPOSDMatrices> BuildMatrices(
        const std::vector<FaultEvent>& faultEvents,
        const std::vector<Detector>& detectors);

    ////////////////////////////////////////////////////////////
    /// @brief Computes the probability of each column.
    ///
    /// Outcomes at one location exclude each other, so their probabilities add up. Different locations are independent,
    /// and the column occurs if an odd number of them contribute. The result is limited by BPOSD_PROBABILITY_MARGIN.
    ///
    /// @param noise Active noise model.
    /// @throws std::runtime_error If @p noise has a fault that was not calibrated.
    ////////////////////////////////////////////////////////////
    void ComputeColumnProbabilities(const Noise& noise);
};

#endif  // BPOSD_HPP

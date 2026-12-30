////////////////////////////////////////////////////////////
/// @file BivariateBicycleCode.hpp
/// @brief Bivariate bicycle codes: check matrices, logical operators and encoding.
///
/// Declares the parameters of a bivariate bicycle code, its presets and text form, its check matrices, and the search
/// for a basis of logical operators that follows Bravyi et al. 2024 (arXiv:2308.07915). The encoding class builds the
/// state preparation, syndrome and readout circuits from them. Decoders stay with Decoding and noise sampling stays
/// with Noise.
///
/// Conventions: x = S_l (tensor) I_m and y = I_l (tensor) S_m, where row i of the cyclic shift S has its one at column
/// i + 1. A polynomial is a binary vector of length l m holding the coefficient of x^i y^j at index i m + j. Its matrix
/// has the polynomial as first row, so a polynomial stored as a row vector is multiplied from the right.
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef BIVARIATE_BICYCLE_CODE_HPP
#define BIVARIATE_BICYCLE_CODE_HPP

#include <Simulation/Numerics/FidelityFitting.hpp>
#include <Simulation/Utility/Mod2.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ErrorCorrectionCodeBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Largest l m accepted; the 4 l m data and check qubits then have indices that fit in 16 bits.
////////////////////////////////////////////////////////////
inline constexpr std::size_t BIVARIATE_BICYCLE_MAX_BLOCK_SIZE = 16384;

////////////////////////////////////////////////////////////
/// @brief Number of random orders PairBivariateBicycleOperatorsGreedily() tries before it gives up.
////////////////////////////////////////////////////////////
inline constexpr std::size_t BIVARIATE_BICYCLE_PAIRING_ATTEMPTS = 500;

////////////////////////////////////////////////////////////
/// @brief Seed of the greedy pairing search.
///
/// The seed is fixed because fault data stored on disk refers to logical qubits by index: the same code must always
/// get the same logical operators.
////////////////////////////////////////////////////////////
inline constexpr std::uint64_t BIVARIATE_BICYCLE_PAIRING_SEED = 1;

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleTerm
/// @brief Describes a monomial x^i y^j as specified in Bravyi et al. 2024.
////////////////////////////////////////////////////////////
struct BivariateBicycleTerm {
    ////////////////////////////////////////////////////////////
    /// @brief Exponent i of x.
    ////////////////////////////////////////////////////////////
    std::size_t xExponent = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Exponent j of y.
    ////////////////////////////////////////////////////////////
    std::size_t yExponent = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Compares both exponents.
    ///
    /// @param other Term to compare with.
    /// @return True when the terms are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const BivariateBicycleTerm& other) const = default;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleParameters
/// @brief Definition of a bivariate bicycle code.
///
/// The order of the terms in the polynomials A and B is significant. It does not affect the check matrices, but the
/// position of a term is the label by which a syndrome schedule refers to it, so two different orders describe
/// two different syndrome extraction circuits.
////////////////////////////////////////////////////////////
struct BivariateBicycleParameters {
    ////////////////////////////////////////////////////////////
    /// @brief Order l of x.
    ////////////////////////////////////////////////////////////
    std::size_t l = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Order m of y.
    ////////////////////////////////////////////////////////////
    std::size_t m = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Terms A1, A2, A3 of the polynomial A.
    ////////////////////////////////////////////////////////////
    std::array<BivariateBicycleTerm, 3> aTerms;

    ////////////////////////////////////////////////////////////
    /// @brief Terms B1, B2, B3 of the polynomial B.
    ////////////////////////////////////////////////////////////
    std::array<BivariateBicycleTerm, 3> bTerms;

    ////////////////////////////////////////////////////////////
    /// @brief Code distance as stated by the preset or the user; it is not verified.
    ////////////////////////////////////////////////////////////
    std::size_t distance = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Compares every field, including the order of the terms.
    ///
    /// @param other Parameters to compare with.
    /// @return True when the parameters are equal.
    ////////////////////////////////////////////////////////////
    bool operator==(const BivariateBicycleParameters& other) const = default;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleCheckMatrices
/// @brief Check matrices of a code and the data-qubit neighbors of each check.
////////////////////////////////////////////////////////////
struct BivariateBicycleCheckMatrices {
    ////////////////////////////////////////////////////////////
    /// @brief Parity check matrix H_X = [A | B], of size l m x 2 l m, containing X checks.
    ////////////////////////////////////////////////////////////
    Mod2Matrix hx;

    ////////////////////////////////////////////////////////////
    /// @brief Parity check matrix H_Z [B^T | A^T], of size l m x 2 l m, containing Z checks.
    ////////////////////////////////////////////////////////////
    Mod2Matrix hz;

    ////////////////////////////////////////////////////////////
    /// @brief Column of the one in each row of the matrix of every term of A.
    ///
    /// aNeighbors[i][row] is the column of the one in the given row of the i-th term of A, counting i from 0.
    /// In hx, this is the left data qubit that the i-th term of A connects to X check row. In hz, which contains A^T, it
    /// is the Z check that the same term connects to right data qubit row.
    ///
    /// Columns are counted within the block A, not over all data qubits.
    ////////////////////////////////////////////////////////////
    std::array<std::vector<std::size_t>, 3> aNeighbors;

    ////////////////////////////////////////////////////////////
    /// @brief Column of the one in each row of the matrix of every term of B.
    ///
    /// bNeighbors[i][row] is the column of the one in the given row of the i-th term of B, counting i from 0.
    /// In hx, this is the right data qubit that the i-th term of B connects to X check row. In hz, which contains B^T, it
    /// is the Z check that the same term connects to left data qubit row.
    ///
    /// Columns are counted within the block B, not over all data qubits.
    ////////////////////////////////////////////////////////////
    std::array<std::vector<std::size_t>, 3> bNeighbors;

    ////////////////////////////////////////////////////////////
    /// @brief Number k of logical qubits.
    ////////////////////////////////////////////////////////////
    std::size_t logicalQubitCount = 0;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleLogicalPolynomials
/// @brief Polynomials f, g, h with B f = 0 and g B + h A = 0 that generate the logical operators.
///
/// The polynomials f, g and h are specified in row-vector form, with a 1 at a given index representing
/// a monomial in the polynomial with a value given by the index.
////////////////////////////////////////////////////////////
struct BivariateBicycleLogicalPolynomials {
    ////////////////////////////////////////////////////////////
    /// @brief Polynomial f.
    ////////////////////////////////////////////////////////////
    Mod2Vector f;

    ////////////////////////////////////////////////////////////
    /// @brief Polynomial g.
    ////////////////////////////////////////////////////////////
    Mod2Vector g;

    ////////////////////////////////////////////////////////////
    /// @brief Polynomial h.
    ////////////////////////////////////////////////////////////
    Mod2Vector h;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleOperatorFamilies
/// @brief The four families of l m logical operators each, one operator per row.
///
/// With F, G, H, the matrices of f, g, h, both products xUnprimed * zUnprimed^T and xPrimed * zPrimed^T equal F H.
/// The operators of an unprimed and a primed family commute as shown in Bravyi et al. 2024.
////////////////////////////////////////////////////////////
struct BivariateBicycleOperatorFamilies {
    ////////////////////////////////////////////////////////////
    /// @brief X operators X = [F | 0].
    ////////////////////////////////////////////////////////////
    Mod2Matrix xUnprimed;

    ////////////////////////////////////////////////////////////
    /// @brief X operators X' = [G | H].
    ////////////////////////////////////////////////////////////
    Mod2Matrix xPrimed;

    ////////////////////////////////////////////////////////////
    /// @brief Z operators Z = [H^T | G^T].
    ////////////////////////////////////////////////////////////
    Mod2Matrix zUnprimed;

    ////////////////////////////////////////////////////////////
    /// @brief Z operators Z' = [0 | F^T].
    ////////////////////////////////////////////////////////////
    Mod2Matrix zPrimed;

    ////////////////////////////////////////////////////////////
    /// @brief Matrix F H; entry (i, j) is one when X operator i and Z operator j of a matching family anticommute.
    ////////////////////////////////////////////////////////////
    Mod2Matrix commutation;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicyclePairing
/// @brief Choice of k/2 X operators and k/2 dual Z operators, used for both the unprimed and the primed families.
////////////////////////////////////////////////////////////
struct BivariateBicyclePairing {
    ////////////////////////////////////////////////////////////
    /// @brief Row of each chosen X operator in its family.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> xRows;

    ////////////////////////////////////////////////////////////
    /// @brief Rows of the Z operators that are combined.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> zRows;

    ////////////////////////////////////////////////////////////
    /// @brief Square matrix whose row i selects the entries of zRows summed into Z operator i.
    ///
    /// After assembling the logicalX matrix from xRows, to find logicalZ, first find logicalZ' from zRows, then
    /// calculate logicalZ = zCombination * logicalZ'.
    ////////////////////////////////////////////////////////////
    Mod2Matrix zCombination;
};

////////////////////////////////////////////////////////////
/// @struct BivariateBicycleLogicalBasis
/// @brief Logical operators of a code; row i of both matrices belongs to logical qubit i.
////////////////////////////////////////////////////////////
struct BivariateBicycleLogicalBasis {
    ////////////////////////////////////////////////////////////
    /// @brief Support of each logical X operator, of size k x 2 l m.
    ////////////////////////////////////////////////////////////
    Mod2Matrix logicalX;

    ////////////////////////////////////////////////////////////
    /// @brief Support of each logical Z operator, of size k x 2 l m.
    ////////////////////////////////////////////////////////////
    Mod2Matrix logicalZ;
};

////////////////////////////////////////////////////////////
/// @brief Reads code parameters from text.
///
/// The text is either the number of data qubits of a preset (18, 72, 90, 108, 144 or 288) or `l|m|A|B|d`. A and B are
/// sums of three terms, each `1`, `x<i>`, `y<j>` or `x<i>y<j>`, where an omitted exponent is one: `12|6|x3+y+y2|y3+x+x2|12`.
/// Exponents are reduced modulo l and m, and terms keep their order. Whitespace is ignored.
///
/// @param text Text to read.
/// @return Parameters of the code.
/// @throws std::invalid_argument If the text is malformed or ValidateBivariateBicycleParameters() rejects the result.
/// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
////////////////////////////////////////////////////////////
BivariateBicycleParameters ParseBivariateBicycleParameters(const std::string& text);

////////////////////////////////////////////////////////////
/// @brief Writes code parameters in canonical form, which ParseBivariateBicycleParameters() reads back.
///
/// @param parameters Parameters with reduced exponents.
/// @return Number of data qubits when the parameters equal a preset, including the order of the terms; otherwise
/// `l|m|A|B|d` with explicit exponents.
////////////////////////////////////////////////////////////
std::string FormatBivariateBicycleParameters(const BivariateBicycleParameters& parameters);

////////////////////////////////////////////////////////////
/// @brief Verifies that the given parameters in BivariateBicycleParameters are valid and describe a valid BB code.
///
/// @param parameters Parameters to check.
/// @throws std::invalid_argument If l, m or the distance is zero, an exponent is not reduced, or a polynomial repeats a
/// term.
/// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
////////////////////////////////////////////////////////////
void ValidateBivariateBicycleParameters(const BivariateBicycleParameters& parameters);

////////////////////////////////////////////////////////////
/// @brief Builds the l m x l m matrix of a polynomial, specified by a column vector.
///
/// Polynomials are specified in column-vector form, with a 1 at a given index representing
/// a monomial in the polynomial with a value given by the index.
/// Matrices are found by assembling the matrix row by row with the monomial form instead of the
/// direct x = S_l otimes I_m and y = I_l otimes S_m form described in Bravyi et al. 2024.
///
/// @param polynomial Coefficients, of length l m.
/// @param l Order of x.
/// @param m Order of y.
/// @return Matrix whose row for x^a y^b holds the polynomial multiplied by x^a y^b.
/// @throws std::invalid_argument If the length of @p polynomial is not l m.
////////////////////////////////////////////////////////////
Mod2Matrix BuildBivariateBicyclePolynomialMatrix(const Mod2Vector& polynomial, std::size_t l, std::size_t m);

////////////////////////////////////////////////////////////
/// @brief Builds the check matrices and determines the number of logical qubits.
///
/// @param parameters Code parameters.
/// @return Check matrices, neighbor tables and k = 2 l m - rank(Hx) - rank(Hz).
/// @throws std::invalid_argument If the parameters are invalid or the code has no logical qubit.
/// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
/// @throws std::runtime_error If the X and Z checks do not commute.
////////////////////////////////////////////////////////////
BivariateBicycleCheckMatrices BuildBivariateBicycleCheckMatrices(const BivariateBicycleParameters& parameters);

////////////////////////////////////////////////////////////
/// @brief Finds low-weight polynomials f, g, h whose operators reach every logical qubit.
///
/// Row vectors f with f B = 0 and (g, h) with g B + h A = 0 form the kernels of B^T and [B^T | A^T]. The basis vectors
/// of both kernels are tried in order of weight, and the first combination with rank(F H) = k/2 (i.e. the first
/// combination that spans k/2 logical qubits) is returned. Sums of basis vectors are not tried, so success is not
/// guaranteed for every code.
///
/// @param parameters Code parameters.
/// @param checks Check matrices of the same code.
/// @return Polynomials f, g and h.
/// @throws std::runtime_error If no combination reaches every logical qubit.
////////////////////////////////////////////////////////////
BivariateBicycleLogicalPolynomials FindBivariateBicycleLogicalPolynomials(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks);

////////////////////////////////////////////////////////////
/// @brief Builds the operator families generated by f, g and h.
///
/// More details about the construction of the operator families is available in @ref BivariateBicycleOperatorFamilies.
///
/// @param polynomials Polynomials f, g and h, each of length l m.
/// @param l Order of x.
/// @param m Order of y.
/// @return Operator families and their commutation matrix.
/// @throws std::invalid_argument If a polynomial does not have length l m.
////////////////////////////////////////////////////////////
BivariateBicycleOperatorFamilies BuildBivariateBicycleOperatorFamilies(
    const BivariateBicycleLogicalPolynomials& polynomials,
    std::size_t l,
    std::size_t m);

////////////////////////////////////////////////////////////
/// @brief Finds valid X and Z logical operators given a commutation matrix between operator families LX and LZ.
///
/// Searches for X and Z operators that directly form an identity commutation submatrix, so that no operators
/// need to be combined.
/// Visits the X operators in random order and attempts to select @p pairCount pairs of X and Z operators that keep
/// the chosen block of @p commutation equal to the identity. If the search fails, it starts again in another random
/// order until either BIVARIATE_BICYCLE_PAIRING_ATTEMPTS have been made or @p pairCount pairs have been found.
///
/// The random numbers are seeded by BIVARIATE_BICYCLE_PAIRING_SEED, so results are consistent across platforms.
///
/// @param commutation Commutation matrix of the families.
/// @param pairCount Number of pairs to find.
/// @param attempts Number of orders to try.
/// @return Pairing whose zCombination is the identity, or no value when every attempt fails.
////////////////////////////////////////////////////////////
std::optional<BivariateBicyclePairing> PairBivariateBicycleOperatorsGreedily(
    const Mod2Matrix& commutation,
    std::size_t pairCount,
    std::size_t attempts = BIVARIATE_BICYCLE_PAIRING_ATTEMPTS);

////////////////////////////////////////////////////////////
/// @brief Pairs X operators with sums of Z operators by inverting a block of the commutation matrix.
///
/// Chooses independent rows of @p commutation and independent columns within those rows. The chosen block W is
/// invertible, and combining the Z operators with (W^-1)^T makes them dual to the X operators. The sums usually have a
/// higher weight than the operators found by @ref PairBivariateBicycleOperatorsGreedily.
///
/// @param commutation Commutation matrix of the families.
/// @param pairCount Number of pairs, at most the rank of @p commutation.
/// @return Pairing with @p pairCount operators of each type.
/// @throws std::invalid_argument If the rank of @p commutation is below @p pairCount.
////////////////////////////////////////////////////////////
BivariateBicyclePairing PairBivariateBicycleOperatorsByInversion(const Mod2Matrix& commutation, std::size_t pairCount);

////////////////////////////////////////////////////////////
/// @brief Collects the paired operators into one basis.
///
/// @param families Operator families.
/// @param pairing Operators to take from the families.
/// @return Basis whose first half comes from the unprimed families and whose second half comes from the primed ones.
////////////////////////////////////////////////////////////
BivariateBicycleLogicalBasis AssembleBivariateBicycleLogicalBasis(
    const BivariateBicycleOperatorFamilies& families,
    const BivariateBicyclePairing& pairing);

////////////////////////////////////////////////////////////
/// @brief Checks that a basis describes the k logical qubits of a code.
///
/// @param checks Check matrices of the code.
/// @param basis Basis to check.
/// @throws std::runtime_error If a matrix does not have k rows and 2 l m columns, an operator anticommutes with a
/// check, X operator i and Z operator j anticommute for i != j or commute for i = j, or an operator depends on the
/// checks and the other operators of its type.
////////////////////////////////////////////////////////////
void ValidateBivariateBicycleLogicalBasis(
    const BivariateBicycleCheckMatrices& checks,
    const BivariateBicycleLogicalBasis& basis);

////////////////////////////////////////////////////////////
/// @brief Finds a validated basis of logical operators.
///
/// Uses the greedy pairing and falls back to the pairing by inversion.
///
/// @param parameters Code parameters.
/// @param checks Check matrices of the same code.
/// @return Basis accepted by ValidateBivariateBicycleLogicalBasis().
/// @throws std::runtime_error If no polynomials f, g, h reach every logical qubit or the basis is invalid.
////////////////////////////////////////////////////////////
BivariateBicycleLogicalBasis BuildBivariateBicycleLogicalBasis(
    const BivariateBicycleParameters& parameters,
    const BivariateBicycleCheckMatrices& checks);

////////////////////////////////////////////////////////////
/// @brief Hashes the sizes and entries of both logical operator matrices.
///
/// The value depends only on the basis, not on the machine or the run.
///
/// @param basis Basis to hash.
/// @return 64-bit FNV-1a hash.
////////////////////////////////////////////////////////////
std::uint64_t HashBivariateBicycleLogicalBasis(const BivariateBicycleLogicalBasis& basis);

////////////////////////////////////////////////////////////
/// @class BivariateBicycleCode
/// @brief Encoding of k logical qubits in one bivariate bicycle code block.
///
/// Configured as `BivariateBicycleCode(n)` for a preset n of 18, 72, 90, 108, 144 or 288, or as
/// `BivariateBicycleCode(l|m|A|B|d)`. An optional last field, as in `BivariateBicycleCode(144|6)`, sets the syndrome
/// round count, which defaults to d. Supports memory circuits on all k logical qubits with ideal logical preparation
/// and readout.
///
/// Physical qubits have coordinates {index, 0}: X checks in [0, l m), left data qubits in [l m, 2 l m), right data
/// qubits in [2 l m, 3 l m) and Z checks in [3 l m, 4 l m).
////////////////////////////////////////////////////////////
class BivariateBicycleCode : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the fidelity model and paired uncertainty of the configured estimator.
    ///
    /// Uses the bounded stretched model with the large-fault fidelity of GetLargeFaultFidelity().
    ///
    /// @param args Canonical encoding arguments.
    /// @param request Estimator observations, correction metadata, and uncertainty settings.
    /// @return Nominal fidelity and aligned uncertainty predictions.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Gets the joint fidelity of all k logical qubits in the limit of many faults.
    ///
    /// @param args Encoding arguments.
    /// @return 2^-k, the probability that k random logical signs all match the prepared ones.
    /// @throws std::invalid_argument If @p args is not a valid encoding argument.
    ////////////////////////////////////////////////////////////
    static double GetLargeFaultFidelity(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Validates and canonicalizes the code parameters and the round count.
    ///
    /// @param encodingArgs Preset name or @c l|m|A|B|d, optionally followed by @c |r.
    /// @return Canonical parameters, with the round count appended only when it differs from the distance.
    /// @throws std::invalid_argument If the parameters or the round count are malformed.
    /// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs the check matrices and the logical basis of a code.
    ///
    /// @param encodingArgs Arguments accepted by NormalizeArgumentFormat().
    /// @throws std::invalid_argument If @p encodingArgs is malformed.
    /// @throws std::overflow_error If l m exceeds BIVARIATE_BICYCLE_MAX_BLOCK_SIZE.
    /// @throws std::runtime_error If no valid logical basis is found.
    ////////////////////////////////////////////////////////////
    BivariateBicycleCode(const std::string& encodingArgs);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor.
    ////////////////////////////////////////////////////////////
    ~BivariateBicycleCode() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Rejects unsupported configurations and sets encodedQubitCount, which EncodeState() needs.
    ///
    /// @param noise Active noise object; not used.
    /// @throws std::invalid_argument If the circuit does not have exactly k logical qubits, a logical preparation or
    ///         readout is noisy, or an observable is not empty.
    ////////////////////////////////////////////////////////////
    void Setup(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Encodes the logical circuit, its detectors and the ideal readout circuits.
    ///
    /// Each logical cycle is encoded once for the block that all logical qubits share. It starts with one layer that
    /// idles the data qubits and resets the Z check qubits, followed by the syndrome rounds. The ideal readout adds one
    /// round of detectors.
    ///
    /// @param noise Noise object whose localization selects the round count.
    /// @throws std::invalid_argument If the logical circuit contains an operation other than I.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares an ideal product of logical Pauli eigenstates.
    ///
    /// Uses gates only: fault data stored on disk is identified by the prepared state and its measurement record, which
    /// random measurement outcomes would change from run to run.
    ///
    /// @param initializationState Logical Pauli eigenstates; omitted logical qubits are prepared in +Z.
    /// @param noise Active noise object; not used.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @return Prepared state with every check equal to +1.
    /// @throws std::invalid_argument If an axis is not X, Y or Z.
    /// @pre Setup() has run.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the logical signs and applies the corrections of each configured decoder.
    ///
    /// @param decoding Decoder registry.
    /// @param state State after the ideal readout circuit.
    /// @param observable Requested logical observable; always empty for this encoding.
    /// @param initialization Logical preparation, which sets the readout axes.
    /// @return Corrected logical signs keyed by decoder.
    /// @throws std::runtime_error If a check measurement is missing or a logical readout is not deterministic.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, QubitOutcomes> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override;

    ////////////////////////////////////////////////////////////
    /// @brief Rejects the evaluation of a Pauli observable, which this encoding does not support.
    ///
    /// @param decoding Decoder registry.
    /// @param state Encoded body state.
    /// @param initialization Logical preparation.
    /// @param observable Requested logical Pauli observable.
    /// @return Never returns.
    /// @throws std::logic_error Always; Setup() rejects circuits that request a Pauli observable.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a polymorphic copy.
    ///
    /// @return Copied encoding instance.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Identifies the logical basis in stored fault data, which refers to logical qubits by index.
    ///
    /// @return Decimal text of HashBivariateBicycleLogicalBasis().
    ////////////////////////////////////////////////////////////
    std::string GetCalibrationModelTag() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Maps a logical Pauli observable to the physical operator given by the logical basis.
    ///
    /// The sign includes that of @p observable and, for each logical Y = i X Z, the sign left when the product is
    /// written with physical Y letters.
    ///
    /// @param observable Logical Pauli observable.
    /// @return Signed physical Pauli product on the data qubits.
    /// @throws std::invalid_argument If an axis is not X, Y or Z.
    /// @throws std::out_of_range If a qubit is not a logical qubit of the circuit.
    /// @pre Setup() has run.
    ////////////////////////////////////////////////////////////
    PauliOperator EncodeObservable(const PauliOperator& observable) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Lists the checks whose measured sign differs from the previous round.
    ///
    /// The first round has no round before it and is compared with +1 instead.
    ///
    /// @param state State after the ideal readout circuit.
    /// @return Fired detector identities.
    /// @throws std::runtime_error If a check qubit does not have one measurement per registered round.
    /// @pre The run started from an ideal logical state, in which every check is +1, as EncodeState() prepares.
    ///      Otherwise, checks that start at -1 fire in the first round without a fault.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Lists the logical qubits whose sign differs from the prepared one.
    ///
    /// @param state State after the ideal readout circuit.
    /// @param referenceInitialization Expected logical preparation.
    /// @return One Pauli letter per flipped logical qubit: Z for the X axis, X for the Y and Z axes.
    /// @throws std::runtime_error If a logical readout is not deterministic.
    ////////////////////////////////////////////////////////////
    QubitPauliCorrections ExtractObservableFlips(const Simulator& state, const PauliEigenstate& referenceInitialization)
        const override;

    ////////////////////////////////////////////////////////////
    /// @brief Calibrates each fault with one simulation that tracks random measurement results as variables.
    ///
    /// The reset of an X check qubit has a random result that no detector depends on. Without this, calibration
    /// repeats the simulation of each fault for every such result.
    ///
    /// @return True.
    ////////////////////////////////////////////////////////////
    bool UsesSymbolicFaultCalibration() const override {
      return true;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Expresses every detector and logical flip as a parity of random measurement results.
    ///
    /// Follows the definitions of ExtractDetectorFlips() and ExtractObservableFlips().
    ///
    /// @param state State after the ideal readout circuit, simulated with outcome analysis.
    /// @param initialization Logical preparation, which sets the readout axes.
    /// @param reference Detectors and logical flips of this simulation, which set the constant terms.
    /// @return One entry per registered detector, then one per logical qubit.
    /// @throws std::runtime_error If a check qubit does not have one measurement per registered round.
    /// @throws std::logic_error If outcome analysis is disabled or a logical readout is not deterministic.
    ////////////////////////////////////////////////////////////
    std::vector<std::pair<FaultOutcome, AffineBit>> ExtractSymbolicFaultParities(
        const Simulator& state,
        const PauliEigenstate& initialization,
        const FaultOutcome& reference) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Flips the logical signs whose readout axis anticommutes with a correction.
    ///
    /// The corrected signs are found through commutation relations, rather than by applying the corrections to the
    /// simulated circuit and measuring the logical operators again. Both give the same signs, because a logical Pauli
    /// correction only flips the sign of each measured logical operator that anticommutes with it.
    ///
    /// A sign flips once for each correction letter that is neither I nor the readout axis, so two such letters cancel.
    ///
    /// @param signs Logical signs before correction.
    /// @param corrections Logical Pauli corrections of one decoder.
    /// @param initialization Logical preparation, which sets the readout axes; omitted logical qubits are read in Z.
    /// @return Corrected logical signs.
    /// @throws std::out_of_range If a corrected qubit has no entry in @p signs.
    ////////////////////////////////////////////////////////////
    QubitOutcomes ApplyLogicalCorrections(
        QubitOutcomes signs,
        const QubitPauliCorrections& corrections,
        const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the eight-layer syndrome round of Bravyi et al. 2024.
    ///
    /// Each check qubit is reset, coupled to its six data qubits with one CNOT per layer, and measured. X check qubits
    /// are reset in layer 0, use layers 1 to 6 and are measured in layer 7. Z check qubits use layers 0 to 5, are
    /// measured in layer 6 and are reset for the next round in layer 7, so they must be in |0> at the start.
    ///
    /// @return Physical circuit that measures every check once; idle qubits are not listed.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildSyndromeRound() const;

    ////////////////////////////////////////////////////////////
    /// @brief Registers the detectors of one syndrome round: one per check, X checks first.
    ///
    /// Assumes that the round measures every check exactly once, as in BuildSyndromeRound(). A detector is identified by
    /// its check qubit and round, and fires when the check differs from the round before. Rounds must be registered in
    /// order, because ExtractDetectorFlips() and ExtractSymbolicFaultParities() find the round and check of a
    /// detector from its position.
    ///
    /// @param round Zero-based syndrome round index; the round in the ideal readout follows the last noisy one.
    ////////////////////////////////////////////////////////////
    void RegisterRoundDetectors(std::size_t round);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Returns the configured rounds for fault-tolerant localization, else one.
    ///
    /// @param noise Noise object whose localization selects the schedule.
    /// @return Number of syndrome rounds.
    ////////////////////////////////////////////////////////////
    std::size_t GetEffectiveSyndromeRoundCount(const Noise& noise) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the physical gates that prepare logical Pauli eigenstates from the all-zero state.
    ///
    /// The usual method measures the checks of a product state, which projects it onto the code space with random check
    /// signs. This circuit instead directly encodes the state in which every check is +1 using Clifford gates:
    /// 1. All Z checks and logical Z operators are +1 in the all-zero state. Only X operators have to be prepared: the
    ///    X checks, and logical X for each logical qubit in X or Y.
    /// 2. These operators are row reduced, so that each remaining row has a pivot qubit that no other row contains. For
    ///    each row, H on the pivot and CNOTs from it to the other qubits of the row set that X operator to +1.
    /// 3. For Y, a logical S turns logical X into logical Y. CNOTs collect the parity of the logical Z support on one
    ///    of its qubits, S acts on that qubit, and the same CNOTs in reverse order undo the collection.
    /// 4. For a -1 eigenstate, logical X (for Z) or logical Z (for X and Y) flips the sign.
    ///
    /// The circuit is not fault tolerant, so it is only suitable for ideal preparation.
    ///
    /// @param initialization Logical Pauli eigenstates; omitted logical qubits are prepared in +Z.
    /// @return Physical preparation circuit without measurements or resets.
    /// @throws std::invalid_argument If an axis is not X, Y or Z.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildStatePreparationCircuit(const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the ideal readout: one noiseless syndrome round and a joint measurement of each logical operator.
    ///
    /// Resets the Z check qubits first, so that a failed reset in the last noisy round does not affect the readout.
    /// Each logical operator is measured on one of its data qubits, because a further measurement of a check qubit
    /// would be mistaken for a syndrome round.
    ///
    /// @param initialization Logical preparation, which sets the readout axes.
    /// @return Physical ideal readout circuit.
    ////////////////////////////////////////////////////////////
    CircuitLayout BuildLogicalReadoutCircuit(const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Collects the syndrome measurements of a run, grouped by check qubit.
    ///
    /// The result has one entry per check qubit: first the l m X checks, then the l m Z checks, in the order of
    /// RegisterRoundDetectors(). Each entry lists that qubit's measurements in order of time, one per syndrome round,
    /// ending with the round of the ideal readout. Thus result[check][round] is a pair of:
    ///   - the circuit cycle in which the check qubit was measured, which identifies the measurement in the
    ///     register, and
    ///   - the sign of the outcome, +1 or -1, without the simulator's distinction between random and deterministic
    ///     outcomes.
    ///
    /// @param state State after the ideal readout circuit.
    /// @return Cycle and sign of each measurement, indexed by check qubit and then by round.
    /// @throws std::runtime_error If a check qubit does not have one measurement per registered round.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<std::pair<std::uint64_t, std::int8_t>>> GetCheckMeasurements(const Simulator& state) const;

    ////////////////////////////////////////////////////////////
    /// @brief Reads the sign of every logical qubit in its preparation axis.
    ///
    /// @param state State after the ideal readout circuit.
    /// @param initialization Logical preparation, which sets the readout axes.
    /// @return Logical signs, +1 or -1.
    /// @throws std::runtime_error If a logical readout is not deterministic.
    ////////////////////////////////////////////////////////////
    QubitOutcomes ReadLogicalSigns(const Simulator& state, const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Code parameters.
    ////////////////////////////////////////////////////////////
    BivariateBicycleParameters parameters;

    ////////////////////////////////////////////////////////////
    /// @brief Number of syndrome rounds under fault-tolerant localization.
    ////////////////////////////////////////////////////////////
    std::size_t configuredRounds = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Check matrices and the data-qubit neighbors of each check.
    ////////////////////////////////////////////////////////////
    BivariateBicycleCheckMatrices checks;

    ////////////////////////////////////////////////////////////
    /// @brief Physical representatives of the logical operators; logicalQubitID gives the row of each logical qubit.
    ////////////////////////////////////////////////////////////
    BivariateBicycleLogicalBasis logicalBasis;
};

#endif  // BIVARIATE_BICYCLE_CODE_HPP

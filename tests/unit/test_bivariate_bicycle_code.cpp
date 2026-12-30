////////////////////////////////////////////////////////////
/// @file test_bivariate_bicycle_code.cpp
/// @brief Tests for the check matrices, logical operators and encoding of bivariate bicycle codes.
///
/// This test file checks:
/// - Parsing, formatting and validation of code parameters
/// - Check matrices and neighbor tables against a separate Kronecker-product construction
/// - The logical basis of every preset, from the greedy pairing and from the pairing by inversion
/// - Reproducibility of the basis and rejection of invalid ones
/// - Encoding arguments, rejected configurations and the ideal preparation of logical Pauli eigenstates
/// - The syndrome round against the check matrices, and its detectors
/// - The encoded circuit and the ideal readout
/// - The detectors and logical qubits that faults flip
/// - The logical signs after decoding
/// - The faults found by BPOSD against the same faults inserted into the circuit
/// - The registration as an encoding, with localized noise and fault calibration
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/BPOSD.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/BivariateBicycleCode.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/RepetitionCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/CircuitLayout.hpp>
#include <Simulation/Utility/Numeric.hpp>
#include <Simulation/Utility/Serialization.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <iterator>
#include <map>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @struct BivariateBicyclePresetCase
/// @brief Expected properties of one preset.
////////////////////////////////////////////////////////////
struct BivariateBicyclePresetCase {
    ////////////////////////////////////////////////////////////
    /// @brief Preset name, equal to the number n of data qubits.
    ////////////////////////////////////////////////////////////
    std::string name;

    ////////////////////////////////////////////////////////////
    /// @brief Number of logical qubits.
    ////////////////////////////////////////////////////////////
    std::size_t logicalQubitCount;

    ////////////////////////////////////////////////////////////
    /// @brief Code distance.
    ////////////////////////////////////////////////////////////
    std::size_t distance;

    ////////////////////////////////////////////////////////////
    /// @brief The same code written out as custom parameters.
    ////////////////////////////////////////////////////////////
    std::string customText;

    ////////////////////////////////////////////////////////////
    /// @brief Fingerprint() of the logical basis.
    ////////////////////////////////////////////////////////////
    std::uint64_t fingerprint;
};

////////////////////////////////////////////////////////////
/// @brief Prints a preset case by name in test output.
///
/// @param stream Output stream.
/// @param preset Preset case.
/// @return @p stream.
////////////////////////////////////////////////////////////
static std::ostream& operator<<(std::ostream& stream, const BivariateBicyclePresetCase& preset) {
  return stream << preset.name;
}

////////////////////////////////////////////////////////////
/// @brief Hashes both matrices of a logical basis.
///
/// @param basis Basis to hash.
/// @return 64-bit hash of the entries of logicalX followed by those of logicalZ, row by row.
////////////////////////////////////////////////////////////
static std::uint64_t Fingerprint(const BivariateBicycleLogicalBasis& basis) {
  std::uint64_t hash = FNV1A_64_OFFSET_BASIS;
  for (const Mod2Matrix& operators : {basis.logicalX, basis.logicalZ}) {
    hash = HashFnv1a64(
        std::string_view(reinterpret_cast<const char*>(operators.data()), static_cast<std::size_t>(operators.size())),
        hash);
  }
  return hash;
}

////////////////////////////////////////////////////////////
/// @brief Builds a power of the cyclic shift S, whose row r has its one at column r + 1, by repeated multiplication.
///
/// @param size Size of the matrix.
/// @param power Exponent.
/// @return Matrix S^power.
////////////////////////////////////////////////////////////
static Mod2Matrix CyclicShiftPower(const Eigen::Index size, const Eigen::Index power) {
  Mod2Matrix shift = Mod2Matrix::Zero(size, size);
  for (Eigen::Index row = 0; row + 1 < size; ++row) {
    shift(row, row + 1) = 1;
  }
  shift(size - 1, 0) = 1;
  Mod2Matrix result = Mod2Identity(static_cast<std::size_t>(size));
  for (Eigen::Index step = 0; step < power; ++step) {
    result = Mod2Multiply(result, shift);
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Builds the matrix of x^i y^j as the Kronecker product of S_l^i and S_m^j.
///
/// @param l Order of x.
/// @param m Order of y.
/// @param i Exponent of x.
/// @param j Exponent of y.
/// @return Matrix of size l m.
////////////////////////////////////////////////////////////
static Mod2Matrix ShiftProduct(const Eigen::Index l, const Eigen::Index m, const Eigen::Index i, const Eigen::Index j) {
  const Mod2Matrix outer = CyclicShiftPower(l, i);
  const Mod2Matrix inner = CyclicShiftPower(m, j);
  Mod2Matrix product(l * m, l * m);
  for (Eigen::Index row = 0; row < l; ++row) {
    for (Eigen::Index column = 0; column < l; ++column) {
      product.block(row * m, column * m, m, m) = outer(row, column) * inner;
    }
  }
  return product;
}

////////////////////////////////////////////////////////////
/// @brief Builds the coefficient vector of a polynomial.
///
/// @param exponents Exponents (i, j) of its terms.
/// @param l Order of x.
/// @param m Order of y.
/// @return Coefficients, with x^i y^j at index i m + j.
////////////////////////////////////////////////////////////
static Mod2Vector MakePolynomial(
    const std::vector<std::pair<int, int>>& exponents,
    const Eigen::Index l,
    const Eigen::Index m) {
  Mod2Vector polynomial = Mod2Vector::Zero(l * m);
  for (const auto& [i, j] : exponents) {
    polynomial(i * m + j) = 1;
  }
  return polynomial;
}

////////////////////////////////////////////////////////////
/// @class BivariateBicyclePresetTest
/// @brief Runs a test on every preset.
////////////////////////////////////////////////////////////
class BivariateBicyclePresetTest : public testing::TestWithParam<BivariateBicyclePresetCase> {};

////////////////////////////////////////////////////////////
/// @brief A preset parses to the same parameters as its written-out form, and both format to the preset name.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, ParsesAndFormats) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  EXPECT_EQ(parameters, ParseBivariateBicycleParameters(GetParam().customText));
  EXPECT_EQ(FormatBivariateBicycleParameters(parameters), GetParam().name);
  EXPECT_EQ(parameters.distance, GetParam().distance);
}

////////////////////////////////////////////////////////////
/// @brief A preset has the published n and k, and its X and Z checks commute and have weight six.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, HasPublishedCodeParameters) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  EXPECT_EQ(std::to_string(checks.hx.cols()), GetParam().name);
  EXPECT_EQ(checks.logicalQubitCount, GetParam().logicalQubitCount);
  EXPECT_TRUE(Mod2Multiply(checks.hx, checks.hz.transpose()).isZero());
  EXPECT_TRUE((checks.hx.cast<int>().rowwise().sum().array() == 6).all());
  EXPECT_TRUE((checks.hz.cast<int>().rowwise().sum().array() == 6).all());
}

////////////////////////////////////////////////////////////
/// @brief The check matrices and neighbor tables agree with sums of Kronecker products of cyclic shifts.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, MatchesKroneckerConstruction) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const Eigen::Index l = static_cast<Eigen::Index>(parameters.l);
  const Eigen::Index m = static_cast<Eigen::Index>(parameters.m);
  const auto Sum = [&](const std::array<BivariateBicycleTerm, 3>& terms,
                       const std::array<std::vector<std::size_t>, 3>& neighbors) {
    Mod2Matrix sum = Mod2Matrix::Zero(l * m, l * m);
    for (std::size_t term = 0; term < 3; ++term) {
      const Mod2Matrix shift = ShiftProduct(
          l, m, static_cast<Eigen::Index>(terms[term].xExponent), static_cast<Eigen::Index>(terms[term].yExponent));
      Mod2RowAdjacency adjacency;
      for (const std::size_t column : neighbors[term]) {
        adjacency.push_back({column});
      }
      EXPECT_EQ(adjacency, Mod2ToRowAdjacency(shift));
      sum += shift;
    }
    return sum;
  };
  const Mod2Matrix a = Sum(parameters.aTerms, checks.aNeighbors);
  const Mod2Matrix b = Sum(parameters.bTerms, checks.bNeighbors);
  EXPECT_EQ(checks.hx, Mod2HStack(a, b));
  EXPECT_EQ(checks.hz, Mod2HStack(b.transpose(), a.transpose()));
}

////////////////////////////////////////////////////////////
/// @brief The matrices of every monomial and of A and B agree with Kronecker products of cyclic shifts.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PolynomialMatrixMatchesKroneckerConstruction) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const Eigen::Index l = static_cast<Eigen::Index>(parameters.l);
  const Eigen::Index m = static_cast<Eigen::Index>(parameters.m);
  for (int i = 0; i < l; ++i) {
    for (int j = 0; j < m; ++j) {
      EXPECT_EQ(
          BuildBivariateBicyclePolynomialMatrix(MakePolynomial({{i, j}}, l, m), parameters.l, parameters.m),
          ShiftProduct(l, m, i, j))
          << "x^" << i << " y^" << j;
    }
  }
  for (const std::array<BivariateBicycleTerm, 3>& terms : {parameters.aTerms, parameters.bTerms}) {
    std::vector<std::pair<int, int>> exponents;
    Mod2Matrix expected = Mod2Matrix::Zero(l * m, l * m);
    for (const BivariateBicycleTerm& term : terms) {
      exponents.emplace_back(static_cast<int>(term.xExponent), static_cast<int>(term.yExponent));
      expected += ShiftProduct(l, m, exponents.back().first, exponents.back().second);
    }
    EXPECT_EQ(
        BuildBivariateBicyclePolynomialMatrix(MakePolynomial(exponents, l, m), parameters.l, parameters.m), expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief The polynomials f, g, h satisfy B f = 0 and g B + h A = 0 as row vectors.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, FindsPolynomialsInTheLeftKernels) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalPolynomials polynomials = FindBivariateBicycleLogicalPolynomials(parameters, checks);
  const Mod2Matrix a = checks.hx.leftCols(checks.hx.rows());
  const Mod2Matrix b = checks.hx.rightCols(checks.hx.rows());
  EXPECT_TRUE(Mod2Multiply(polynomials.f.transpose(), b).isZero());
  EXPECT_EQ(Mod2Multiply(polynomials.g.transpose(), b), Mod2Multiply(polynomials.h.transpose(), a));
  EXPECT_FALSE(polynomials.h.isZero());
}

////////////////////////////////////////////////////////////
/// @brief The operator families commute with the checks and have the documented commutation relations.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, OperatorFamiliesHaveDocumentedCommutation) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalPolynomials polynomials = FindBivariateBicycleLogicalPolynomials(parameters, checks);
  const BivariateBicycleOperatorFamilies families =
      BuildBivariateBicycleOperatorFamilies(polynomials, parameters.l, parameters.m);

  const Mod2Matrix product = Mod2Multiply(
      BuildBivariateBicyclePolynomialMatrix(polynomials.f, parameters.l, parameters.m),
      BuildBivariateBicyclePolynomialMatrix(polynomials.h, parameters.l, parameters.m));
  EXPECT_EQ(families.commutation, product);
  EXPECT_EQ(2 * Mod2Rank(product), checks.logicalQubitCount);
  EXPECT_EQ(Mod2Multiply(families.xUnprimed, families.zUnprimed.transpose()), product);
  EXPECT_EQ(Mod2Multiply(families.xPrimed, families.zPrimed.transpose()), product);
  EXPECT_TRUE(Mod2Multiply(families.xUnprimed, families.zPrimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(families.xPrimed, families.zUnprimed.transpose()).isZero());

  EXPECT_TRUE(Mod2Multiply(checks.hz, families.xUnprimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hz, families.xPrimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hx, families.zUnprimed.transpose()).isZero());
  EXPECT_TRUE(Mod2Multiply(checks.hx, families.zPrimed.transpose()).isZero());
}

////////////////////////////////////////////////////////////
/// @brief The greedy pairing succeeds on a preset without combining Z operators.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PairsGreedily) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const std::size_t pairCount = checks.logicalQubitCount / 2;
  const std::optional<BivariateBicyclePairing> pairing =
      PairBivariateBicycleOperatorsGreedily(families.commutation, pairCount);
  ASSERT_TRUE(pairing.has_value());
  EXPECT_EQ(pairing->zCombination, Mod2Identity(pairCount));
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, *pairing)));
}

////////////////////////////////////////////////////////////
/// @brief The pairing by inversion gives a valid basis on a preset.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PairsByInversion) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  const BivariateBicyclePairing pairing =
      PairBivariateBicycleOperatorsByInversion(families.commutation, checks.logicalQubitCount / 2);
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, pairing)));
}

////////////////////////////////////////////////////////////
/// @brief The basis of a preset is the same on every call and equals the stored fingerprint.
///
/// Fault data on disk refers to logical qubits by index, so a changed fingerprint makes such data invalid.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, HasReproducibleBasis) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis first = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const BivariateBicycleLogicalBasis second = BuildBivariateBicycleLogicalBasis(parameters, checks);
  EXPECT_NO_THROW(ValidateBivariateBicycleLogicalBasis(checks, first));
  EXPECT_EQ(first.logicalX, second.logicalX);
  EXPECT_EQ(first.logicalZ, second.logicalZ);
  EXPECT_EQ(Fingerprint(first), GetParam().fingerprint);
}

////////////////////////////////////////////////////////////
/// @brief Runs the preset tests on all six presets.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    Presets,
    BivariateBicyclePresetTest,
    testing::Values(
        BivariateBicyclePresetCase{"18", 4, 4, "3|3|x1+1+y2|y1+1+x2|4", 0x8972bb8a9b966319ULL},
        BivariateBicyclePresetCase{"72", 12, 6, "6|6|x3+y1+y2|y3+x1+x2|6", 0x7ba8b1471d9aa845ULL},
        BivariateBicyclePresetCase{"90", 8, 10, "15|3|x9+y1+y2|1+x2+x7|10", 0x3e578c4a32f2db9dULL},
        BivariateBicyclePresetCase{"108", 8, 10, "9|6|x3+y1+y2|y3+x1+x2|10", 0x189398f339208551ULL},
        BivariateBicyclePresetCase{"144", 12, 12, "12|6|x3+y1+y2|y3+x1+x2|12", 0x345edc0360bfd44dULL},
        BivariateBicyclePresetCase{"288", 12, 18, "12|12|x3+y2+y7|y3+x1+x2|18", 0x4eb1d86be7b75f89ULL}),
    [](const testing::TestParamInfo<BivariateBicyclePresetCase>& info) { return "N" + info.param.name; });

////////////////////////////////////////////////////////////
/// @brief Whitespace, omitted exponents and unreduced exponents normalize, and mixed monomials are kept.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, NormalizesCustomText) {
  const auto Normalize = [](const std::string& text) {
    return FormatBivariateBicycleParameters(ParseBivariateBicycleParameters(text));
  };
  EXPECT_EQ(Normalize(" 12 | 6 | x3 + y + y2 | y9 + x + x14 | 12 "), "144");
  EXPECT_EQ(Normalize("12|6|x3+y+y2|y3+x+x2|11"), "12|6|x3+y1+y2|y3+x1+x2|11");
  EXPECT_EQ(Normalize("5|7|x5+x2y+xy3|x0y7+x+y|3"), "5|7|1+x2y1+x1y3|1+x1+y1|3");
}

////////////////////////////////////////////////////////////
/// @brief The order of the terms is kept: it changes the neighbor tables and the name but not the check matrices.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, KeepsTermOrder) {
  const BivariateBicycleParameters preset = ParseBivariateBicycleParameters("144");
  const BivariateBicycleParameters swapped = ParseBivariateBicycleParameters("12|6|y1+x3+y2|y3+x1+x2|12");
  EXPECT_NE(preset, swapped);
  EXPECT_EQ(FormatBivariateBicycleParameters(swapped), "12|6|y1+x3+y2|y3+x1+x2|12");

  const BivariateBicycleCheckMatrices presetChecks = BuildBivariateBicycleCheckMatrices(preset);
  const BivariateBicycleCheckMatrices swappedChecks = BuildBivariateBicycleCheckMatrices(swapped);
  EXPECT_EQ(presetChecks.hx, swappedChecks.hx);
  EXPECT_EQ(presetChecks.hz, swappedChecks.hz);
  EXPECT_EQ(presetChecks.aNeighbors[0], swappedChecks.aNeighbors[1]);
  EXPECT_EQ(presetChecks.aNeighbors[1], swappedChecks.aNeighbors[0]);
  EXPECT_NE(presetChecks.aNeighbors[0], swappedChecks.aNeighbors[0]);
}

////////////////////////////////////////////////////////////
/// @brief Malformed text, unknown presets and repeated terms are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, RejectsInvalidText) {
  for (const char* text :
       {"",
        "100",
        "0",
        "-72",
        "12|6|x3+y1+y2|y3+x1+x2",
        "12|6|x3+y1+y2|y3+x1+x2|12|3",
        "0|6|x3+y1+y2|y3+x1+x2|12",
        "12|0|x3+y1+y2|y3+x1+x2|12",
        "12|6|x3+y1+y2|y3+x1+x2|0",
        "12|6|x3+y1|y3+x1+x2|12",
        "12|6|x3+y1+y2+1|y3+x1+x2|12",
        "12|6|x3+y1+|y3+x1+x2|12",
        "12|6|x3+y1+z2|y3+x1+x2|12",
        "12|6|x3+y1+y2x1|y3+x1+x2|12",
        "12|6|x3+y1+x-1|y3+x1+x2|12",
        "12|6|x3+y1+y7|y3+x1+x2|12",
        "12|6|x3+y1+y2|1+x12+x2|12"}) {
    EXPECT_THROW(ParseBivariateBicycleParameters(text), std::invalid_argument) << text;
  }
}

////////////////////////////////////////////////////////////
/// @brief A block of the largest supported size is accepted; larger blocks, also when l m overflows, are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, LimitsBlockSize) {
  EXPECT_NO_THROW(ParseBivariateBicycleParameters("128|128|x3+y1+y2|y3+x1+x2|12"));
  EXPECT_THROW(ParseBivariateBicycleParameters("129|128|x3+y1+y2|y3+x1+x2|12"), std::overflow_error);
  EXPECT_THROW(ParseBivariateBicycleParameters("4294967296|4294967296|x3+y1+y2|y3+x1+x2|12"), std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief Parameters that are filled in directly are checked for zero values, unreduced exponents, repeated terms and
/// size.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleParametersTest, ValidatesParametersFilledInDirectly) {
  const BivariateBicycleParameters valid = ParseBivariateBicycleParameters("144");
  EXPECT_NO_THROW(ValidateBivariateBicycleParameters(valid));
  EXPECT_THROW(ValidateBivariateBicycleParameters({}), std::invalid_argument);

  for (std::size_t BivariateBicycleParameters::* const field :
       {&BivariateBicycleParameters::l, &BivariateBicycleParameters::m, &BivariateBicycleParameters::distance}) {
    BivariateBicycleParameters zeroField = valid;
    zeroField.*field = 0;
    EXPECT_THROW(ValidateBivariateBicycleParameters(zeroField), std::invalid_argument);
  }

  BivariateBicycleParameters unreducedX = valid;
  unreducedX.aTerms[0].xExponent = valid.l;
  EXPECT_THROW(ValidateBivariateBicycleParameters(unreducedX), std::invalid_argument);

  BivariateBicycleParameters unreducedY = valid;
  unreducedY.bTerms[2].yExponent = valid.m;
  EXPECT_THROW(ValidateBivariateBicycleParameters(unreducedY), std::invalid_argument);

  BivariateBicycleParameters repeatedTerm = valid;
  repeatedTerm.bTerms[2] = repeatedTerm.bTerms[0];
  EXPECT_THROW(ValidateBivariateBicycleParameters(repeatedTerm), std::invalid_argument);

  BivariateBicycleParameters largeBlock = valid;
  largeBlock.l = BIVARIATE_BICYCLE_MAX_BLOCK_SIZE;
  EXPECT_THROW(ValidateBivariateBicycleParameters(largeBlock), std::overflow_error);
}

////////////////////////////////////////////////////////////
/// @brief The zero polynomial gives the zero matrix, and a polynomial of the wrong length is rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicyclePolynomialMatrixTest, HandlesZeroAndRejectsWrongLength) {
  EXPECT_TRUE(BuildBivariateBicyclePolynomialMatrix(Mod2Vector::Zero(12), 4, 3).isZero());
  EXPECT_THROW(BuildBivariateBicyclePolynomialMatrix(Mod2Vector::Zero(11), 4, 3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief A code without logical qubits is rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCheckMatricesTest, RejectsCodeWithoutLogicalQubits) {
  EXPECT_THROW(
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters("5|5|1+x1+x2|1+y1+y2|2")),
      std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Polynomials that are published for the 144-qubit code and their monomials n_i and m_i give a valid basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, AcceptsPublishedOperatorsOfTheGrossCode) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters("144"));
  BivariateBicycleLogicalPolynomials polynomials;
  polynomials.f = MakePolynomial(
      {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 0}, {1, 3}, {5, 3}, {7, 3}, {11, 3}}, 12, 6);
  polynomials.g = MakePolynomial({{1, 0}, {2, 1}, {0, 2}, {1, 2}, {2, 3}, {0, 4}}, 12, 6);
  polynomials.h = MakePolynomial({{0, 0}, {0, 1}, {1, 1}, {0, 2}, {0, 3}, {1, 3}}, 12, 6);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(polynomials, 12, 6);

  BivariateBicyclePairing pairing;
  pairing.xRows = {0, 1, 13, 17, 20, 24};
  pairing.zRows = {1, 5, 7, 0, 24, 32};
  pairing.zCombination = Mod2Identity(6);
  EXPECT_NO_THROW(
      ValidateBivariateBicycleLogicalBasis(checks, AssembleBivariateBicycleLogicalBasis(families, pairing)));
}

////////////////////////////////////////////////////////////
/// @brief A code on which the greedy pairing fails still gets a valid basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, FallsBackToInversion) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("28|14|x26+y6+y8|y7+x9+x20|24");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  EXPECT_EQ(checks.logicalQubitCount, 24);
  const BivariateBicycleOperatorFamilies families = BuildBivariateBicycleOperatorFamilies(
      FindBivariateBicycleLogicalPolynomials(parameters, checks), parameters.l, parameters.m);
  EXPECT_FALSE(PairBivariateBicycleOperatorsGreedily(families.commutation, 12).has_value());
  EXPECT_NO_THROW(BuildBivariateBicycleLogicalBasis(parameters, checks));
}

////////////////////////////////////////////////////////////
/// @brief Inversion combines Z operators where no direct pairing exists and rejects a rank that is too low.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, InvertsAMatrixWithoutADirectPairing) {
  // Rows 0 and 1 and columns 0 and 1 are the only independent pairs, and they form no permutation matrix.
  Mod2Matrix commutation(3, 3);
  commutation << 1, 1, 0, 1, 0, 0, 0, 0, 0;
  EXPECT_FALSE(PairBivariateBicycleOperatorsGreedily(commutation, 2).has_value());
  const BivariateBicyclePairing pairing = PairBivariateBicycleOperatorsByInversion(commutation, 2);
  Mod2Matrix block(2, 2);
  for (Eigen::Index row = 0; row < 2; ++row) {
    for (Eigen::Index column = 0; column < 2; ++column) {
      block(row, column) = commutation(
          static_cast<Eigen::Index>(pairing.xRows[static_cast<std::size_t>(row)]),
          static_cast<Eigen::Index>(pairing.zRows[static_cast<std::size_t>(column)]));
    }
  }
  EXPECT_EQ(Mod2Multiply(block, pairing.zCombination.transpose()), Mod2Identity(2));
  EXPECT_NE(pairing.zCombination, Mod2Identity(2));
  EXPECT_THROW(PairBivariateBicycleOperatorsByInversion(commutation, 3), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The search reports polynomials that cannot reach the stated number of logical qubits.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, ReportsMissingPolynomials) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  checks.logicalQubitCount += 2;
  EXPECT_THROW(FindBivariateBicycleLogicalPolynomials(parameters, checks), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Validation rejects a missing row, a broken commutation relation, a wrong pairing and an empty basis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, RejectsInvalidBasis) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis valid = BuildBivariateBicycleLogicalBasis(parameters, checks);
  ASSERT_NO_THROW(ValidateBivariateBicycleLogicalBasis(checks, valid));

  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, {}), std::runtime_error);

  BivariateBicycleLogicalBasis missingRow = valid;
  missingRow.logicalX = valid.logicalX.topRows(valid.logicalX.rows() - 1);
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, missingRow), std::runtime_error);

  BivariateBicycleLogicalBasis flippedZEntry = valid;
  flippedZEntry.logicalZ(0, 0) ^= 1;
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, flippedZEntry), std::runtime_error);

  BivariateBicycleLogicalBasis flippedXEntry = valid;
  flippedXEntry.logicalX(0, 0) ^= 1;
  try {
    ValidateBivariateBicycleLogicalBasis(checks, flippedXEntry);
    ADD_FAILURE() << "a logical X operator that anticommutes with a Z check was accepted";
  } catch (const std::runtime_error& error) {
    // The flipped entry can also break the pairing, so the message shows which check rejected the basis.
    EXPECT_NE(std::string(error.what()).find("logical X operator anticommutes with a Z check"), std::string::npos)
        << error.what();
  }

  BivariateBicycleLogicalBasis swappedRows = valid;
  swappedRows.logicalX.row(0) = valid.logicalX.row(1);
  swappedRows.logicalX.row(1) = valid.logicalX.row(0);
  EXPECT_THROW(ValidateBivariateBicycleLogicalBasis(checks, swappedRows), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @class BivariateBicycleCodeTestAccess
/// @brief Exposes the parts from which the encoding builds its circuits.
////////////////////////////////////////////////////////////
class BivariateBicycleCodeTestAccess : public BivariateBicycleCode {
  public:
    using BivariateBicycleCode::ApplyLogicalCorrections;
    using BivariateBicycleCode::BivariateBicycleCode;
    using BivariateBicycleCode::BuildSyndromeRound;
    using BivariateBicycleCode::ComputeFaultOutcomes;
    using BivariateBicycleCode::DecodeLogicalRegisters;
    using BivariateBicycleCode::distancePreservingDecoderIdentifiers;
    using BivariateBicycleCode::encodedIdealObservableCircuits;
    using BivariateBicycleCode::EncodeObservable;
    using BivariateBicycleCode::ExtractDetectorFlips;
    using BivariateBicycleCode::ExtractObservableFlips;
    using BivariateBicycleCode::RegisterRoundDetectors;

    ////////////////////////////////////////////////////////////
    /// @brief Tag to report instead of that of the logical basis, if set.
    ////////////////////////////////////////////////////////////
    std::optional<std::string> replacementTag;

    ////////////////////////////////////////////////////////////
    /// @brief Whether calibration tracks random results symbolically instead of repeating simulations.
    ////////////////////////////////////////////////////////////
    bool symbolicCalibration = true;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the calibration method selected by the test.
    ///
    /// @return Value of symbolicCalibration.
    ////////////////////////////////////////////////////////////
    bool UsesSymbolicFaultCalibration() const override {
      return symbolicCalibration;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Gets the replacement tag, or else that of the logical basis.
    ///
    /// @return Calibration model tag.
    ////////////////////////////////////////////////////////////
    std::string GetCalibrationModelTag() const override {
      return replacementTag.value_or(BivariateBicycleCode::GetCalibrationModelTag());
    }

    ////////////////////////////////////////////////////////////
    /// @brief Prepares a state and returns the executed gates.
    ///
    /// @param initialization Logical Pauli eigenstates.
    /// @param noise Noise object.
    /// @return Prepared state and its execution record.
    ////////////////////////////////////////////////////////////
    std::pair<Simulator, SimulatorBase::ExecutionRecord> EncodeStateWithRecord(
        const PauliEigenstate& initialization,
        Noise& noise) {
      SimulatorBase::ExecutionRecord record;
      preparationRecord = &record;
      Simulator state = EncodeState(initialization, noise, "StabilizerState");
      preparationRecord = nullptr;
      state().SetExecutionRecord(nullptr);
      return {std::move(state), std::move(record)};
    }
};

////////////////////////////////////////////////////////////
/// @brief Builds a noise object for tests in which the noise is not used.
///
/// @return Circuit-level depolarizing noise.
////////////////////////////////////////////////////////////
static Noise MakeTestNoise() {
  return Noise("Depolarizing[CircuitLevel]", {1e-3, 1e-3, 1});
}

////////////////////////////////////////////////////////////
/// @brief Initializes an encoding with an idle logical circuit.
///
/// @param code Encoding to initialize.
/// @param initialization Logical Pauli eigenstates to prepare.
/// @param logicalQubitCount Number of logical qubits in the circuit.
/// @param noise Noise object.
/// @param noisyInitialization Whether the logical preparation is noisy.
/// @param noisyReadout Whether the logical readout is noisy.
/// @param observable Logical observable; empty for fidelity readout.
////////////////////////////////////////////////////////////
static void InitializeMemory(
    BivariateBicycleCode& code,
    const PauliEigenstate& initialization,
    const std::size_t logicalQubitCount,
    Noise& noise,
    const bool noisyInitialization = false,
    const bool noisyReadout = false,
    const PauliOperator& observable = {false, {}}) {
  InstructionCycle idle;
  for (std::size_t index = 0; index < logicalQubitCount; ++index) {
    idle["I"].push_back({static_cast<std::uint16_t>(index), 0});
  }
  code.Initialize(
      {{"Test", {idle}}}, {{initialization, {{observable, "Test"}}}}, noise, noisyInitialization, noisyReadout);
}

////////////////////////////////////////////////////////////
/// @brief Prepares every logical qubit in the same Pauli eigenstate.
///
/// @param logicalQubitCount Number of logical qubits.
/// @param axis Pauli axis.
/// @param plusEigen Whether to select the +1 eigenstate.
/// @return Eigenstate of logical qubits {i, 0}.
////////////////////////////////////////////////////////////
static PauliEigenstate MakeUniformEigenstate(
    const std::size_t logicalQubitCount,
    const char axis,
    const bool plusEigen) {
  PauliEigenstate initialization;
  for (std::size_t index = 0; index < logicalQubitCount; ++index) {
    initialization[{static_cast<std::uint16_t>(index), 0}] = {axis, plusEigen};
  }
  return initialization;
}

////////////////////////////////////////////////////////////
/// @brief Builds the physical operator X, Z, or i X Z of one X row and one Z row.
///
/// The product i X Z of overlapping supports has w letters Y. Each is i X Z of its qubit, so the sign is
/// i / i^w = (-1)^((w - 1) / 2) for odd w.
///
/// @param xRow Support of X, or an empty vector for none.
/// @param zRow Support of Z, or an empty vector for none.
/// @return Signed Pauli operator on the data qubits, which follow the X check qubits.
////////////////////////////////////////////////////////////
static PauliOperator MakePhysicalPauli(const Mod2Vector& xRow, const Mod2Vector& zRow) {
  const Eigen::Index columns = std::max(xRow.size(), zRow.size());
  PauliOperator pauli{false, {}};
  std::size_t overlap = 0;
  for (Eigen::Index column = 0; column < columns; ++column) {
    const bool hasX = ((xRow.size() > 0) && (xRow(column) != 0));
    const bool hasZ = ((zRow.size() > 0) && (zRow(column) != 0));
    if (!hasX && !hasZ) {
      continue;
    }
    overlap += ((hasX && hasZ) ? 1 : 0);
    pauli.second[{static_cast<std::uint16_t>(columns / 2 + column), 0}] = (hasX ? (hasZ ? 'Y' : 'X') : 'Z');
  }
  pauli.first = (overlap % 4 == 3);
  return pauli;
}

////////////////////////////////////////////////////////////
/// @brief Checks the checks and logical operators of a prepared state.
///
/// @param state Prepared state.
/// @param checks Check matrices of the code.
/// @param basis Logical basis of the code.
/// @param initialization Expected eigenstate of logical qubits {i, 0}.
////////////////////////////////////////////////////////////
static void ExpectLogicalEigenstate(
    const Simulator& state,
    const BivariateBicycleCheckMatrices& checks,
    const BivariateBicycleLogicalBasis& basis,
    const PauliEigenstate& initialization) {
  const auto Expectation = [&](const PauliOperator& pauli) {
    return (pauli.first ? -1.0 : 1.0) * state().PeekPauliExpectation({false, pauli.second});
  };
  const Mod2Vector none;
  for (Eigen::Index row = 0; row < checks.hx.rows(); ++row) {
    ASSERT_DOUBLE_EQ(Expectation(MakePhysicalPauli(checks.hx.row(row).transpose(), none)), 1.0) << "X check " << row;
    ASSERT_DOUBLE_EQ(Expectation(MakePhysicalPauli(none, checks.hz.row(row).transpose())), 1.0) << "Z check " << row;
  }
  for (const auto& [qubit, target] : initialization) {
    const Mod2Vector xRow = basis.logicalX.row(qubit[0]).transpose();
    const Mod2Vector zRow = basis.logicalZ.row(qubit[0]).transpose();
    const std::map<char, PauliOperator> logicals = {
        {'X', MakePhysicalPauli(xRow, none)},
        {'Y', MakePhysicalPauli(xRow, zRow)},
        {'Z', MakePhysicalPauli(none, zRow)}};
    for (const auto& [axis, logical] : logicals) {
      const double expected = ((axis == target.first) ? (target.second ? 1.0 : -1.0) : 0.0);
      ASSERT_DOUBLE_EQ(Expectation(logical), expected) << "logical " << axis << " of qubit " << qubit[0];
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Every preset prepares all six uniform Pauli eigenstates and states that mix them.
///
/// One mixed state holds all six eigenstates if there are enough logical qubits. Otherwise two states share them.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PreparesLogicalPauliEigenstates) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis basis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::size_t k = GetParam().logicalQubitCount;

  std::vector<PauliEigenstate> initializations;
  std::vector<PauliEigenstate> mixed((k < 6) ? 2 : 1);
  ASSERT_GE(k * mixed.size(), 6U);
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool plusEigen : {true, false}) {
      const std::size_t index = initializations.size();
      initializations.push_back(MakeUniformEigenstate(k, axis, plusEigen));
      mixed[index / k][{static_cast<std::uint16_t>(index % k), 0}] = {axis, plusEigen};
    }
  }
  initializations.insert(initializations.end(), mixed.begin(), mixed.end());

  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, initializations.front(), k, noise);
  for (std::size_t index = 0; index < initializations.size(); ++index) {
    SCOPED_TRACE("initialization " + std::to_string(index));
    const Simulator state = code.EncodeState(initializations[index], noise, "StabilizerState");
    PauliEigenstate expected = initializations[index];
    for (std::size_t qubit = 0; qubit < k; ++qubit) {
      expected.try_emplace({static_cast<std::uint16_t>(qubit), 0}, 'Z', true);
    }
    ExpectLogicalEigenstate(state, checks, basis, expected);
  }
}

////////////////////////////////////////////////////////////
/// @brief The preparation has no measurements or resets, uses only data qubits, and repeats exactly.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, PreparesStatesWithReproducibleGates) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  const PauliEigenstate initialization = MakeUniformEigenstate(12, 'Y', false);
  InitializeMemory(code, initialization, 12, noise);
  const auto [first, firstRecord] = code.EncodeStateWithRecord(initialization, noise);
  const auto [second, secondRecord] = code.EncodeStateWithRecord(initialization, noise);

  ASSERT_FALSE(firstRecord.operations.empty());
  ASSERT_EQ(firstRecord.operations.size(), secondRecord.operations.size());
  const std::set<std::string> allowedGates = {"H", "CNOT", "S", "Z"};
  std::map<std::uint64_t, std::set<QubitCoordinates>> usedByCycle;
  for (std::size_t index = 0; index < firstRecord.operations.size(); ++index) {
    const auto& operation = firstRecord.operations[index];
    EXPECT_EQ(operation.label, secondRecord.operations[index].label);
    EXPECT_EQ(operation.qubits, secondRecord.operations[index].qubits);
    EXPECT_TRUE(allowedGates.contains(operation.label)) << operation.label;
    for (const QubitCoordinates& qubit : operation.qubits) {
      EXPECT_TRUE((qubit[0] >= 36) && (qubit[0] < 108)) << "qubit " << qubit[0] << " is not a data qubit";
      EXPECT_TRUE(usedByCycle[operation.cycle].insert(qubit).second) << "qubit " << qubit[0] << " is used twice";
    }
  }
  EXPECT_TRUE(first().GetMeasurementRegister().empty());
  EXPECT_EQ(
      static_cast<std::string>(dynamic_cast<const StabilizerState&>(first())),
      static_cast<std::string>(dynamic_cast<const StabilizerState&>(second())));
}

////////////////////////////////////////////////////////////
/// @brief Measures every check of one type with its check qubit and resets the check qubits.
///
/// @param state State to measure; the check qubits must be in |0>.
/// @param checkMatrix Check matrix with one check per row and one column per data qubit.
/// @param measuresX Whether the checks are X checks, whose qubits come first; Z check qubits come last.
/// @return One entry per check, equal to 1 for the outcome -1.
////////////////////////////////////////////////////////////
static Mod2Vector MeasureChecks(Simulator& state, const Mod2Matrix& checkMatrix, const bool measuresX) {
  const Eigen::Index blockSize = checkMatrix.rows();
  const Eigen::Index firstCheckQubit = (measuresX ? 0 : 3 * blockSize);
  std::vector<QubitCoordinates> checkQubits;
  CircuitLayout gates;
  for (Eigen::Index row = 0; row < blockSize; ++row) {
    const QubitCoordinates checkQubit = {static_cast<std::uint16_t>(firstCheckQubit + row), 0};
    checkQubits.push_back(checkQubit);
    for (Eigen::Index column = 0; column < checkMatrix.cols(); ++column) {
      if (checkMatrix(row, column) != 0) {
        const QubitCoordinates dataQubit = {static_cast<std::uint16_t>(blockSize + column), 0};
        gates.push_back(
            {{"CNOT",
              (measuresX ? std::vector<QubitCoordinates>{checkQubit, dataQubit}
                         : std::vector<QubitCoordinates>{dataQubit, checkQubit})}});
      }
    }
  }
  if (measuresX) {
    gates.insert(gates.begin(), {{"H", checkQubits}});
    gates.push_back({{"H", checkQubits}});
  }
  gates.push_back({{"MZ", checkQubits}});
  state().Evolve(gates);
  const QubitOutcomes outcomes = state().GetMeasurementRegister().crbegin()->second;
  state().Evolve({{{"RZ", checkQubits}}});

  Mod2Vector syndrome(blockSize);
  for (Eigen::Index row = 0; row < blockSize; ++row) {
    syndrome(row) = ((outcomes.at(checkQubits[static_cast<std::size_t>(row)]) < 0) ? 1 : 0);
  }
  return syndrome;
}

////////////////////////////////////////////////////////////
/// @brief Finds data qubits whose flips produce a syndrome.
///
/// @param checkMatrix Check matrix.
/// @param syndrome Syndrome in the column space of @p checkMatrix.
/// @return Vector e with checkMatrix * e = syndrome (mod 2).
////////////////////////////////////////////////////////////
static Mod2Vector SolveSyndrome(const Mod2Matrix& checkMatrix, const Mod2Vector& syndrome) {
  const Mod2RowEchelonResult reduced = Mod2RowEchelon(checkMatrix, true);
  const Mod2Vector reducedSyndrome = Mod2MultiplyVector(reduced.transform, syndrome);
  Mod2Vector solution = Mod2Vector::Zero(checkMatrix.cols());
  for (std::size_t row = 0; row < reduced.rank; ++row) {
    solution(static_cast<Eigen::Index>(reduced.pivotColumns[row])) = reducedSyndrome(static_cast<Eigen::Index>(row));
  }
  return solution;
}

////////////////////////////////////////////////////////////
/// @brief The preparation gives the same state as projecting a product state onto the code space.
///
/// Logical |0> starts from data qubits in |0> and measures the X checks. Logical |+> starts from data qubits in |+> and
/// measures the Z checks. Pauli gates of the other type then turn every outcome to +1.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, PreparationMatchesProjection) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const std::size_t blockSize = parameters.l * parameters.m;
  std::vector<QubitCoordinates> allQubits;
  for (std::size_t index = 0; index < 4 * blockSize; ++index) {
    allQubits.push_back({static_cast<std::uint16_t>(index), 0});
  }
  const std::vector<QubitCoordinates> dataQubits(
      allQubits.begin() + static_cast<std::ptrdiff_t>(blockSize),
      allQubits.begin() + static_cast<std::ptrdiff_t>(3 * blockSize));

  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  InitializeMemory(code, {}, checks.logicalQubitCount, noise);
  for (const char axis : {'Z', 'X'}) {
    Simulator encoded =
        code.EncodeState(MakeUniformEigenstate(checks.logicalQubitCount, axis, true), noise, "StabilizerState");
    encoded().RegisterQubits(allQubits);

    const bool measuresX = (axis == 'Z');
    const Mod2Matrix& measuredChecks = (measuresX ? checks.hx : checks.hz);
    for (const std::uint32_t seed : {1U, 2U, 3U}) {
      SCOPED_TRACE(std::string("logical ") + axis + ", seed " + std::to_string(seed));
      Simulator projected("StabilizerState", 4 * blockSize, std::mt19937(seed));
      projected().RegisterQubits(allQubits);
      if (!measuresX) {
        projected().Evolve({{{"H", dataQubits}}});
      }
      const Mod2Vector syndrome = MeasureChecks(projected, measuredChecks, measuresX);
      ASSERT_FALSE(syndrome.isZero()) << "the correction is not exercised";
      const Mod2Vector correction = SolveSyndrome(measuredChecks, syndrome);
      std::vector<QubitCoordinates> flippedQubits;
      for (std::size_t column = 0; column < dataQubits.size(); ++column) {
        if (correction(static_cast<Eigen::Index>(column)) != 0) {
          flippedQubits.push_back(dataQubits[column]);
        }
      }
      projected().Evolve({{{(measuresX ? "Z" : "X"), flippedQubits}}});
      EXPECT_TRUE(MeasureChecks(projected, measuredChecks, measuresX).isZero());

      // A complete set of generators fixes the state, so equal signs on all of them mean equal states.
      const std::vector<PauliOperator> generators =
          dynamic_cast<const StabilizerState&>(projected()).GetStabilizerGenerators();
      ASSERT_EQ(generators.size(), allQubits.size());
      for (const PauliOperator& generator : generators) {
        ASSERT_DOUBLE_EQ((generator.first ? -1.0 : 1.0) * encoded().PeekPauliExpectation(generator), 1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The preparation rejects an axis that is not a Pauli axis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, RejectsUnknownPreparationAxis) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  InitializeMemory(code, {}, 12, noise);
  EXPECT_THROW(code.EncodeState({{{0, 0}, {'Q', true}}}, noise, "StabilizerState"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief The round count is an optional last field that is dropped when it equals the distance.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, NormalizesRoundCount) {
  EXPECT_EQ(BivariateBicycleCode::NormalizeArgumentFormat("144"), "144");
  EXPECT_EQ(BivariateBicycleCode::NormalizeArgumentFormat("144|12"), "144");
  EXPECT_EQ(BivariateBicycleCode::NormalizeArgumentFormat(" 144 | 6 "), "144|6");
  EXPECT_EQ(BivariateBicycleCode::NormalizeArgumentFormat("12|6|x3+y1+y2|y3+x1+x2|12"), "144");
  EXPECT_EQ(BivariateBicycleCode::NormalizeArgumentFormat("12|6|x3+y1+y2|y3+x1+x2|12|6"), "144|6");
  const std::string custom = "12|6|y1+x3+y2|y3+x1+x2|12";
  EXPECT_EQ(
      BivariateBicycleCode::NormalizeArgumentFormat(custom + "|12"),
      BivariateBicycleCode::NormalizeArgumentFormat(custom));
  EXPECT_EQ(
      BivariateBicycleCode::NormalizeArgumentFormat(custom + "|6"),
      BivariateBicycleCode::NormalizeArgumentFormat(custom) + "|6");
  for (const char* invalid : {"", "144|", "144|0", "144|-1", "144|x", "144|6|6", "|6"}) {
    EXPECT_THROW(BivariateBicycleCode::NormalizeArgumentFormat(invalid), std::invalid_argument) << invalid;
  }
  try {
    BivariateBicycleCode::NormalizeArgumentFormat("144|6|6");
    ADD_FAILURE() << "arguments with three fields were accepted";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("optionally followed by |r"), std::string::npos) << error.what();
  }
}

////////////////////////////////////////////////////////////
/// @brief The constructor sets the identifier, distances and supported decoders.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, ConstructsFromArguments) {
  const BivariateBicycleCode code("144|6");
  EXPECT_EQ(code.GetEncodingIdentifier(), "BivariateBicycleCode(144|6)");
  EXPECT_EQ(code.GetCodeDistances(), (std::unordered_map<char, std::uint16_t>{{'X', 12}, {'Z', 12}}));
  EXPECT_EQ(code.GetSupportedDecoderIdentifiers(), (std::unordered_set<std::string>{"BPOSD"}));
  EXPECT_EQ(code.Clone()->GetEncodingIdentifier(), code.GetEncodingIdentifier());
  EXPECT_THROW(BivariateBicycleCode("145"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Configurations outside ideal memory on all k logical qubits are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, RejectsUnsupportedConfigurations) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  EXPECT_NO_THROW(InitializeMemory(code, {}, 12, noise));
  EXPECT_THROW(InitializeMemory(code, {}, 11, noise), std::invalid_argument);
  EXPECT_THROW(InitializeMemory(code, {}, 13, noise), std::invalid_argument);
  EXPECT_THROW(InitializeMemory(code, {}, 12, noise, true, false), std::invalid_argument);
  EXPECT_THROW(InitializeMemory(code, {}, 12, noise, false, true), std::invalid_argument);
  EXPECT_THROW(InitializeMemory(code, {}, 12, noise, false, false, {false, {{{0, 0}, 'Z'}}}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Single-qubit logical observables match the logical basis and keep the requested sign.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, EncodesSingleQubitObservables) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleLogicalBasis basis =
      BuildBivariateBicycleLogicalBasis(parameters, BuildBivariateBicycleCheckMatrices(parameters));
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, {}, k, noise);

  const Mod2Vector none;
  for (std::size_t index = 0; index < k; ++index) {
    SCOPED_TRACE("logical qubit " + std::to_string(index));
    const QubitCoordinates qubit = {static_cast<std::uint16_t>(index), 0};
    const Mod2Vector xRow = basis.logicalX.row(static_cast<Eigen::Index>(index)).transpose();
    const Mod2Vector zRow = basis.logicalZ.row(static_cast<Eigen::Index>(index)).transpose();
    EXPECT_EQ(code.EncodeObservable({false, {{qubit, 'X'}}}), MakePhysicalPauli(xRow, none));
    EXPECT_EQ(code.EncodeObservable({false, {{qubit, 'Z'}}}), MakePhysicalPauli(none, zRow));
    const PauliOperator logicalY = MakePhysicalPauli(xRow, zRow);
    EXPECT_EQ(code.EncodeObservable({false, {{qubit, 'Y'}}}), logicalY);
    EXPECT_EQ(code.EncodeObservable({true, {{qubit, 'Y'}}}), (PauliOperator{!logicalY.first, logicalY.second}));
  }
}

////////////////////////////////////////////////////////////
/// @brief A joint observable has the product of the prepared signs, whichever axes it combines.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, EncodesJointObservables) {
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, {}, k, noise);

  for (std::size_t shift = 0; shift < 3; ++shift) {
    PauliEigenstate initialization;
    for (std::size_t index = 0; index < k; ++index) {
      initialization[{static_cast<std::uint16_t>(index), 0}] = {"XYZ"[(index + shift) % 3], (index % 4 != 1)};
    }
    const Simulator state = code.EncodeState(initialization, noise, "StabilizerState");
    PauliOperator observable{false, {}};
    double expected = 1.0;
    for (const auto& [qubit, target] : initialization) {
      observable.second[qubit] = target.first;
      expected *= (target.second ? 1.0 : -1.0);
      // The observable grows by one logical qubit at a time, so every prefix is checked.
      const PauliOperator encoded = code.EncodeObservable(observable);
      EXPECT_DOUBLE_EQ((encoded.first ? -1.0 : 1.0) * state().PeekPauliExpectation(encoded), expected)
          << "shift " << shift << ", " << observable.second.size() << " logical qubits";
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The empty observable is the identity, and unknown axes and logical qubits are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, HandlesEmptyAndInvalidObservables) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  InitializeMemory(code, {}, 12, noise);
  EXPECT_EQ(code.EncodeObservable({false, {}}), (PauliOperator{false, {}}));
  EXPECT_THROW(code.EncodeObservable({false, {{{0, 0}, 'Q'}}}), std::invalid_argument);
  EXPECT_THROW(code.EncodeObservable({false, {{{12, 0}, 'Z'}}}), std::out_of_range);
}

////////////////////////////////////////////////////////////
/// @brief The bases of the presets contain logical Y operators of both signs, so the tests cover the sign rule.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, PresetsCoverBothLogicalYSigns) {
  Noise noise = MakeTestNoise();
  std::set<bool> signs;
  for (const auto& [name, k] : std::map<std::string, std::size_t>{{"72", 12}, {"90", 8}, {"144", 12}}) {
    BivariateBicycleCodeTestAccess code(name);
    InitializeMemory(code, {}, k, noise);
    for (std::size_t index = 0; index < k; ++index) {
      signs.insert(code.EncodeObservable({false, {{{static_cast<std::uint16_t>(index), 0}, 'Y'}}}).first);
    }
  }
  EXPECT_EQ(signs, (std::set<bool>{false, true}));
}

////////////////////////////////////////////////////////////
/// @brief The basis hash repeats for equal bases and changes with any entry, the row order or the matrix sizes.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleLogicalBasisTest, HashIdentifiesTheBasis) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters("72");
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis basis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::uint64_t hash = HashBivariateBicycleLogicalBasis(basis);
  EXPECT_EQ(HashBivariateBicycleLogicalBasis(BuildBivariateBicycleLogicalBasis(parameters, checks)), hash);

  BivariateBicycleLogicalBasis changedX = basis;
  changedX.logicalX(0, 0) ^= 1;
  EXPECT_NE(HashBivariateBicycleLogicalBasis(changedX), hash);
  BivariateBicycleLogicalBasis changedZ = basis;
  changedZ.logicalZ(changedZ.logicalZ.rows() - 1, changedZ.logicalZ.cols() - 1) ^= 1;
  EXPECT_NE(HashBivariateBicycleLogicalBasis(changedZ), hash);

  // Swapping two logical qubits gives a valid basis of the same code.
  BivariateBicycleLogicalBasis swapped = basis;
  swapped.logicalX.row(0).swap(swapped.logicalX.row(1));
  swapped.logicalZ.row(0).swap(swapped.logicalZ.row(1));
  EXPECT_NO_THROW(ValidateBivariateBicycleLogicalBasis(checks, swapped));
  EXPECT_NE(HashBivariateBicycleLogicalBasis(swapped), hash);

  EXPECT_NE(
      HashBivariateBicycleLogicalBasis({Mod2Matrix::Zero(2, 3), Mod2Matrix::Zero(2, 3)}),
      HashBivariateBicycleLogicalBasis({Mod2Matrix::Zero(3, 2), Mod2Matrix::Zero(3, 2)}));
}

////////////////////////////////////////////////////////////
/// @brief The identities of stored fault data and cached decoders include the basis hash.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, IdentitiesIncludeTheLogicalBasis) {
  Noise noise = MakeTestNoise();
  const PauliEigenstate initialization = MakeUniformEigenstate(12, 'Z', true);
  BivariateBicycleCodeTestAccess code("72");
  InitializeMemory(code, initialization, 12, noise);
  const std::string faultIdentity = code.GetFaultCalibrationIdentity(noise, {initialization});
  const std::string decoderIdentity = code.GetDecoderCacheIdentity();
  EXPECT_NE(faultIdentity.find(code.GetCalibrationModelTag()), std::string::npos);
  EXPECT_NE(decoderIdentity.find(code.GetCalibrationModelTag()), std::string::npos);

  BivariateBicycleCodeTestAccess repeated("72");
  InitializeMemory(repeated, initialization, 12, noise);
  EXPECT_EQ(repeated.GetFaultCalibrationIdentity(noise, {initialization}), faultIdentity);
  EXPECT_EQ(repeated.GetDecoderCacheIdentity(), decoderIdentity);

  // The circuit and the prepared state stay the same, so only the tag can change the identities.
  repeated.replacementTag = "another basis";
  EXPECT_NE(repeated.GetFaultCalibrationIdentity(noise, {initialization}), faultIdentity);
  EXPECT_NE(repeated.GetDecoderCacheIdentity(), decoderIdentity);
}

////////////////////////////////////////////////////////////
/// @brief An encoding without a tag has no tag field in its identities.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, EmptyTagLeavesIdentitiesUnchanged) {
  Noise noise = MakeTestNoise();
  RepetitionCode code("Z|3");
  const PauliEigenstate initialization = {{{0, 0}, {'Z', true}}};
  code.Initialize({{"Test", {{{"I", {{0, 0}}}}}}}, {{initialization, {{{false, {}}, "Test"}}}}, noise, false, false);
  EXPECT_EQ(code.GetFaultCalibrationIdentity(noise, {initialization}).find("calibrationModelTag"), std::string::npos);
  EXPECT_EQ(code.GetDecoderCacheIdentity().find("calibrationModelTag"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Runs one syndrome round and reads its outcomes.
///
/// @param state State to measure; the Z check qubits must be in |0>.
/// @param round Syndrome round.
/// @param blockSize Number l m of checks of each type.
/// @return X and Z syndromes, with an entry of 1 for the outcome -1.
////////////////////////////////////////////////////////////
static std::pair<Mod2Vector, Mod2Vector> RunSyndromeRound(
    Simulator& state,
    const CircuitLayout& round,
    const std::size_t blockSize) {
  state().Evolve(round);
  // The Z checks are measured one layer before the X checks.
  auto measurements = state().GetMeasurementRegister().crbegin();
  const QubitOutcomes& xOutcomes = measurements->second;
  const QubitOutcomes& zOutcomes = (++measurements)->second;
  Mod2Vector xSyndrome(static_cast<Eigen::Index>(blockSize));
  Mod2Vector zSyndrome(static_cast<Eigen::Index>(blockSize));
  for (std::size_t check = 0; check < blockSize; ++check) {
    const Eigen::Index row = static_cast<Eigen::Index>(check);
    xSyndrome(row) = ((xOutcomes.at({static_cast<std::uint16_t>(check), 0}) < 0) ? 1 : 0);
    zSyndrome(row) = ((zOutcomes.at({static_cast<std::uint16_t>(3 * blockSize + check), 0}) < 0) ? 1 : 0);
  }
  return {xSyndrome, zSyndrome};
}

////////////////////////////////////////////////////////////
/// @brief The round has the published layers without repeated qubits, and its CNOTs are the entries of Hx and Hz.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, SyndromeRoundMatchesCheckMatrices) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  const Eigen::Index blockSize = checks.hx.rows();
  const CircuitLayout round = BivariateBicycleCodeTestAccess(GetParam().name).BuildSyndromeRound();

  const std::vector<std::set<std::string>> expectedLayers = {
      {"RX", "CNOT"}, {"CNOT"}, {"CNOT"}, {"CNOT"}, {"CNOT"}, {"CNOT"}, {"CNOT", "MZ"}, {"MX", "RZ"}};
  ASSERT_EQ(round.size(), expectedLayers.size());
  Mod2Matrix hx = Mod2Matrix::Zero(blockSize, 2 * blockSize);
  Mod2Matrix hz = Mod2Matrix::Zero(blockSize, 2 * blockSize);
  std::size_t cnotCount = 0;
  for (std::size_t layer = 0; layer < round.size(); ++layer) {
    SCOPED_TRACE("layer " + std::to_string(layer));
    EXPECT_NO_THROW(ValidateDisjointTargets(round[layer], layer));
    std::set<std::string> labels;
    for (const auto& [label, qubits] : round[layer]) {
      labels.insert(label);
      if (label != "CNOT") {
        const Eigen::Index firstCheck = ((label == "RX" || label == "MX") ? 0 : 3 * blockSize);
        ASSERT_EQ(qubits.size(), static_cast<std::size_t>(blockSize));
        for (Eigen::Index check = 0; check < blockSize; ++check) {
          EXPECT_EQ(
              qubits[static_cast<std::size_t>(check)],
              (QubitCoordinates{static_cast<std::uint16_t>(firstCheck + check), 0}));
        }
        continue;
      }
      for (std::size_t index = 0; index + 1 < qubits.size(); index += 2) {
        const Eigen::Index control = qubits[index][0];
        const Eigen::Index target = qubits[index + 1][0];
        ++cnotCount;
        if (control < blockSize) {
          ASSERT_TRUE((target >= blockSize) && (target < 3 * blockSize));
          hx(control, target - blockSize) = 1;
        } else {
          ASSERT_TRUE((control < 3 * blockSize) && (target >= 3 * blockSize));
          hz(target - 3 * blockSize, control - blockSize) = 1;
        }
      }
    }
    EXPECT_EQ(labels, expectedLayers[layer]);
  }
  EXPECT_EQ(cnotCount, static_cast<std::size_t>(12 * blockSize));
  EXPECT_EQ(hx, checks.hx);
  EXPECT_EQ(hz, checks.hz);
}

////////////////////////////////////////////////////////////
/// @brief Repeated noiseless rounds read +1 for every check and preserve the logical state.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, NoiselessRoundsPreserveLogicalStates) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis basis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::size_t k = GetParam().logicalQubitCount;
  PauliEigenstate initialization;
  for (std::size_t index = 0; index < k; ++index) {
    initialization[{static_cast<std::uint16_t>(index), 0}] = {"XYZ"[index % 3], (index % 2 == 0)};
  }
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, initialization, k, noise);
  const CircuitLayout round = code.BuildSyndromeRound();

  Simulator state = code.EncodeState(initialization, noise, "StabilizerState");
  for (std::size_t repetition = 0; repetition < 3; ++repetition) {
    SCOPED_TRACE("round " + std::to_string(repetition));
    const auto [xSyndrome, zSyndrome] = RunSyndromeRound(state, round, parameters.l * parameters.m);
    EXPECT_TRUE(xSyndrome.isZero());
    EXPECT_TRUE(zSyndrome.isZero());
  }
  ExpectLogicalEigenstate(state, checks, basis, initialization);
}

////////////////////////////////////////////////////////////
/// @brief Every single data error before a round gives its column of Hx or Hz as the syndrome.
///
/// A Y error is an X and a Z error on one qubit. Z checks report the X part and X checks the Z part, so one round per
/// data qubit covers all three errors.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, SyndromeRoundReportsEverySingleDataError) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  const std::size_t blockSize = static_cast<std::size_t>(checks.hx.rows());
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, {}, GetParam().logicalQubitCount, noise);
  const CircuitLayout round = code.BuildSyndromeRound();
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");

  for (std::size_t column = 0; column < 2 * blockSize; ++column) {
    Simulator state = prepared;
    state().Evolve({{{"Y", {{static_cast<std::uint16_t>(blockSize + column), 0}}}}});
    const auto [xSyndrome, zSyndrome] = RunSyndromeRound(state, round, blockSize);
    ASSERT_EQ(xSyndrome, checks.hx.col(static_cast<Eigen::Index>(column))) << "Z error on data qubit " << column;
    ASSERT_EQ(zSyndrome, checks.hz.col(static_cast<Eigen::Index>(column))) << "X error on data qubit " << column;
  }
}

////////////////////////////////////////////////////////////
/// @brief Several data errors before a round give the syndromes Hx z and Hz x, which repeat in the next round.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, SyndromeRoundReportsDataErrors) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const std::size_t blockSize = parameters.l * parameters.m;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name);
  InitializeMemory(code, {}, GetParam().logicalQubitCount, noise);
  const CircuitLayout round = code.BuildSyndromeRound();
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");

  std::mt19937_64 engine(7);
  for (std::size_t errorCount = 1; errorCount <= 5; ++errorCount) {
    SCOPED_TRACE(std::to_string(errorCount) + " errors of each type");
    Mod2Vector xErrors = Mod2Vector::Zero(static_cast<Eigen::Index>(2 * blockSize));
    Mod2Vector zErrors = xErrors;
    for (std::size_t index = 0; index < errorCount; ++index) {
      xErrors(static_cast<Eigen::Index>(DrawIndex(engine, 2 * blockSize))) = 1;
      zErrors(static_cast<Eigen::Index>(DrawIndex(engine, 2 * blockSize))) = 1;
    }
    Simulator state = prepared;
    for (std::size_t column = 0; column < 2 * blockSize; ++column) {
      const QubitCoordinates qubit = {static_cast<std::uint16_t>(blockSize + column), 0};
      if (xErrors(static_cast<Eigen::Index>(column)) != 0) {
        state().Evolve({{{"X", {qubit}}}});
      }
      if (zErrors(static_cast<Eigen::Index>(column)) != 0) {
        state().Evolve({{{"Z", {qubit}}}});
      }
    }
    for (std::size_t repetition = 0; repetition < 2; ++repetition) {
      const auto [xSyndrome, zSyndrome] = RunSyndromeRound(state, round, blockSize);
      EXPECT_EQ(xSyndrome, Mod2MultiplyVector(checks.hx, zErrors));
      EXPECT_EQ(zSyndrome, Mod2MultiplyVector(checks.hz, xErrors));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A round on a product state gives the same check signs as measuring the checks one CNOT at a time.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, SyndromeRoundMatchesSequentialMeasurement) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters("72"));
  const std::size_t blockSize = static_cast<std::size_t>(checks.hx.rows());
  const CircuitLayout round = BivariateBicycleCodeTestAccess("72").BuildSyndromeRound();
  Simulator state("StabilizerState", 4 * blockSize, std::mt19937(5));
  const auto [xSyndrome, zSyndrome] = RunSyndromeRound(state, round, blockSize);
  EXPECT_FALSE(xSyndrome.isZero()) << "the X checks of the all-zero state are random";
  EXPECT_TRUE(zSyndrome.isZero());

  // The sequential measurement needs the X check qubits in |0>; the round leaves them in an eigenstate of X.
  std::vector<QubitCoordinates> xChecks;
  for (std::size_t check = 0; check < blockSize; ++check) {
    xChecks.push_back({static_cast<std::uint16_t>(check), 0});
  }
  state().Evolve({{{"RZ", xChecks}}});
  EXPECT_EQ(MeasureChecks(state, checks.hx, true), xSyndrome);
  EXPECT_EQ(MeasureChecks(state, checks.hz, false), zSyndrome);
}

////////////////////////////////////////////////////////////
/// @brief Every round registers one detector per check, X checks first, identified by check qubit and round.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, RegistersOneDetectorPerCheckAndRound) {
  BivariateBicycleCodeTestAccess code("72");
  for (std::size_t round = 0; round < 3; ++round) {
    code.RegisterRoundDetectors(round);
  }
  const std::vector<Detector>& detectors = code.GetRegisteredDetectors();
  ASSERT_EQ(detectors.size(), 3U * 72U);
  for (std::size_t index = 0; index < detectors.size(); ++index) {
    const std::size_t check = index % 72;
    const bool isXCheck = (check < 36);
    Detector expected{{{static_cast<std::uint16_t>(isXCheck ? check : 72 + check), 0}, {index / 72}}};
    expected.family = (isXCheck ? DetectorFamily::X_CHECK : DetectorFamily::Z_CHECK);
    EXPECT_EQ(detectors[index], expected) << "detector " << index;
  }
}

////////////////////////////////////////////////////////////
/// @brief The encoded circuit is a starting layer followed by the rounds that the noise model needs.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, EncodesSyndromeRounds) {
  struct Case {
      std::string arguments;
      std::string noiseScheme;
      std::size_t rounds;
  };
  for (const Case& testCase :
       {Case{"72", "Depolarizing[CircuitLevel]", 6},
        Case{"72|2", "Depolarizing[CircuitLevel]", 2},
        Case{"72|2", "Depolarizing[CodeCapacity]", 1}}) {
    SCOPED_TRACE(testCase.arguments + " " + testCase.noiseScheme);
    Noise noise(testCase.noiseScheme, {1e-3, 1e-3, 1});
    BivariateBicycleCodeTestAccess code(testCase.arguments);
    InitializeMemory(code, {}, 12, noise);
    ASSERT_EQ(code.GetEncodedCircuit().size(), 1U);
    ASSERT_EQ(code.GetEncodedCircuit().front().size(), 1U);
    EXPECT_NO_THROW(ValidateDisjointTargets(code.GetEncodedCircuit()));

    const CircuitLayout& body = code.GetEncodedCircuit().front().front();
    const CircuitLayout round = code.BuildSyndromeRound();
    ASSERT_EQ(body.size(), 1 + testCase.rounds * round.size());
    ASSERT_EQ(body.front().size(), 2U);
    const std::vector<QubitCoordinates>& idle = body.front().at("I");
    ASSERT_EQ(idle.size(), 72U);
    for (std::size_t index = 0; index < idle.size(); ++index) {
      EXPECT_EQ(idle[index], (QubitCoordinates{static_cast<std::uint16_t>(36 + index), 0}));
    }
    EXPECT_EQ(body.front().at("RZ"), round.back().at("RZ"));
    for (std::size_t layer = 1; layer < body.size(); ++layer) {
      EXPECT_EQ(body[layer], round[(layer - 1) % round.size()]) << "layer " << layer;
    }

    // The ideal readout adds one round.
    const std::vector<Detector>& detectors = code.GetRegisteredDetectors();
    ASSERT_EQ(detectors.size(), 72 * (testCase.rounds + 1));
    EXPECT_EQ(detectors.back().at({143, 0}), std::vector<std::uint64_t>{testCase.rounds});

    // Encoding again replaces the circuit and the detectors.
    InitializeMemory(code, {}, 12, noise);
    EXPECT_EQ(code.GetRegisteredDetectors().size(), 72 * (testCase.rounds + 1));
  }
}

////////////////////////////////////////////////////////////
/// @brief Rounds are numbered consecutively over several logical cycles, and logical gates are rejected.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, EncodesIdleCyclesOnly) {
  Noise noise = MakeTestNoise();
  InstructionCycle idle;
  for (std::uint16_t index = 0; index < 12; ++index) {
    idle["I"].push_back({index, 0});
  }
  const CircuitConfigurationMap configurations = {{{}, {{{false, {}}, "Test"}}}};
  BivariateBicycleCodeTestAccess code("72|2");
  code.Initialize({{"Test", {idle, idle}}}, configurations, noise, false, false);
  EXPECT_EQ(code.GetEncodedCircuit().size(), 2U);
  const std::vector<Detector>& detectors = code.GetRegisteredDetectors();
  ASSERT_EQ(detectors.size(), 72U * 5U);
  for (std::size_t round = 0; round < 5; ++round) {
    EXPECT_EQ(detectors[72 * round].at({0, 0}), std::vector<std::uint64_t>{round});
  }

  const InstructionCycle hadamard = {{"H", idle.at("I")}};
  EXPECT_THROW(
      code.Initialize({{"Test", {idle, hadamard}}}, configurations, noise, false, false), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Without noise, every check reads +1 in each round and in the readout, and the logical state is preserved.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, NoiselessMemoryPreservesLogicalStates) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis basis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::size_t blockSize = parameters.l * parameters.m;
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  for (std::size_t shift = 0; shift < 3; ++shift) {
    SCOPED_TRACE("shift " + std::to_string(shift));
    PauliEigenstate initialization;
    for (std::size_t index = 0; index < k; ++index) {
      initialization[{static_cast<std::uint16_t>(index), 0}] = {"XYZ"[(index + shift) % 3], (index % 2 == 0)};
    }
    BivariateBicycleCodeTestAccess code(GetParam().name + "|2");
    InitializeMemory(code, initialization, k, noise);
    Simulator state = code.EncodeState(initialization, noise, "StabilizerState");
    state().Evolve(code.GetEncodedCircuit().front().front());
    state().Evolve(code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front());

    std::map<QubitCoordinates, std::size_t> measurementCounts;
    for (const auto& [cycle, outcomes] : state().GetMeasurementRegister()) {
      for (const auto& [qubit, outcome] : outcomes) {
        if ((qubit[0] < blockSize) || (qubit[0] >= 3 * blockSize)) {
          ++measurementCounts[qubit];
          EXPECT_GT(outcome, 0) << "check qubit " << qubit[0] << ", cycle " << cycle;
        }
      }
    }
    EXPECT_TRUE(code.ExtractDetectorFlips(state).empty());
    EXPECT_TRUE(code.ExtractObservableFlips(state, initialization).empty());
    EXPECT_EQ(measurementCounts.size(), 2 * blockSize);
    for (const auto& [qubit, count] : measurementCounts) {
      EXPECT_EQ(count, 3U) << "check qubit " << qubit[0];
    }
    ExpectLogicalEigenstate(state, checks, basis, initialization);
  }
}

////////////////////////////////////////////////////////////
/// @brief The ideal readout gives undetermined logical operators a definite sign and keeps every check at +1.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, ReadoutMeasuresLogicalOperators) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  for (const auto& [preparedAxis, readoutAxis] :
       std::vector<std::pair<char, char>>{{'Z', 'X'}, {'Z', 'Y'}, {'X', 'Z'}}) {
    SCOPED_TRACE(std::string("prepared ") + preparedAxis + ", read out in " + readoutAxis);
    const PauliEigenstate readout = MakeUniformEigenstate(k, readoutAxis, true);
    BivariateBicycleCodeTestAccess code(GetParam().name);
    InitializeMemory(code, readout, k, noise);
    Simulator state = code.EncodeState(MakeUniformEigenstate(k, preparedAxis, true), noise, "StabilizerState");
    const auto Expectation = [&](const PauliOperator& pauli) { return state().PeekPauliExpectation(pauli); };
    for (const auto& [qubit, target] : readout) {
      ASSERT_DOUBLE_EQ(Expectation(code.EncodeObservable({false, {{qubit, target.first}}})), 0.0);
    }
    state().Evolve(code.encodedIdealObservableCircuits.at({readout, {false, {}}}).front().front());
    for (const auto& [qubit, target] : readout) {
      EXPECT_DOUBLE_EQ(std::abs(Expectation(code.EncodeObservable({false, {{qubit, target.first}}}))), 1.0);
    }
    const Mod2Vector none;
    for (Eigen::Index row = 0; row < checks.hx.rows(); ++row) {
      EXPECT_DOUBLE_EQ(Expectation(MakePhysicalPauli(checks.hx.row(row).transpose(), none)), 1.0);
      EXPECT_DOUBLE_EQ(Expectation(MakePhysicalPauli(none, checks.hz.row(row).transpose())), 1.0);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Check qubits left in the wrong state by the last noisy round do not affect the ideal readout.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, ReadoutIgnoresFailedResets) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72");
  InitializeMemory(code, {}, 12, noise);
  Simulator state = code.EncodeState({}, noise, "StabilizerState");
  std::vector<QubitCoordinates> checkQubits;
  for (std::uint16_t check = 0; check < 36; ++check) {
    checkQubits.push_back({check, 0});
    checkQubits.push_back({static_cast<std::uint16_t>(108 + check), 0});
  }
  state().Evolve({{{"X", checkQubits}}});
  state().Evolve(code.encodedIdealObservableCircuits.at({PauliEigenstate{}, {false, {}}}).front().front());
  for (const auto& [cycle, outcomes] : state().GetMeasurementRegister()) {
    for (const auto& [qubit, outcome] : outcomes) {
      EXPECT_GT(outcome, 0) << "qubit " << qubit[0] << ", cycle " << cycle;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Check qubit index and round of each fired detector.
////////////////////////////////////////////////////////////
using DetectorLabels = std::set<std::pair<std::size_t, std::uint64_t>>;

////////////////////////////////////////////////////////////
/// @brief Runs an initialized memory experiment with Pauli errors inserted after one layer.
///
/// @param code Encoding initialized with @p initialization and one logical cycle.
/// @param prepared State prepared by the encoding.
/// @param initialization Logical Pauli eigenstates.
/// @param errorLayer Layer of the encoded circuit after which the errors act.
/// @param errors Error gates.
/// @return State after the ideal readout.
////////////////////////////////////////////////////////////
static Simulator RunWithErrors(
    const BivariateBicycleCodeTestAccess& code,
    const Simulator& prepared,
    const PauliEigenstate& initialization,
    const std::size_t errorLayer,
    const InstructionCycle& errors) {
  const CircuitLayout& body = code.GetEncodedCircuit().front().front();
  const auto split = body.begin() + static_cast<std::ptrdiff_t>(errorLayer) + 1;
  Simulator state = prepared;
  state().Evolve(CircuitLayout(body.begin(), split));
  state().Evolve(CircuitLayout{errors});
  state().Evolve(CircuitLayout(split, body.end()));
  state().Evolve(code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front());
  return state;
}

////////////////////////////////////////////////////////////
/// @brief Runs an initialized memory experiment with one Pauli error inserted.
///
/// @param code Encoding initialized with @p initialization and one logical cycle.
/// @param prepared State prepared by the encoding.
/// @param initialization Logical Pauli eigenstates.
/// @param errorLayer Layer of the encoded circuit after which the error acts.
/// @param pauli Error gate.
/// @param qubit Index of the physical qubit with the error.
/// @return State after the ideal readout.
////////////////////////////////////////////////////////////
static Simulator RunWithError(
    const BivariateBicycleCodeTestAccess& code,
    const Simulator& prepared,
    const PauliEigenstate& initialization,
    const std::size_t errorLayer,
    const std::string& pauli,
    const std::size_t qubit) {
  return RunWithErrors(code, prepared, initialization, errorLayer, {{pauli, {{static_cast<std::uint16_t>(qubit), 0}}}});
}

////////////////////////////////////////////////////////////
/// @brief Lists the fired detectors and checks that each has the family of its check qubit.
///
/// @param code Encoding that defines the detectors.
/// @param state State after the ideal readout.
/// @param blockSize Number l m of X checks, whose qubits come first.
/// @return Labels of the fired detectors.
////////////////////////////////////////////////////////////
static DetectorLabels GetFiredDetectors(
    const BivariateBicycleCodeTestAccess& code,
    const Simulator& state,
    const std::size_t blockSize) {
  DetectorLabels labels;
  for (const Detector& detector : code.ExtractDetectorFlips(state)) {
    EXPECT_EQ(detector.size(), 1U);
    const auto& [qubit, rounds] = *detector.begin();
    EXPECT_EQ(detector.family, (qubit[0] < blockSize) ? DetectorFamily::X_CHECK : DetectorFamily::Z_CHECK);
    EXPECT_EQ(rounds.size(), 1U);
    EXPECT_TRUE(labels.emplace(qubit[0], rounds.front()).second);
  }
  return labels;
}

////////////////////////////////////////////////////////////
/// @brief A data error between rounds fires the checks in its columns of Hx and Hz, once, in the next round.
///
/// Covers every data qubit of the two smallest presets and a sample for the others, before each round and the readout.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, DataErrorsFireTheirChecksOnce) {
  const BivariateBicycleCheckMatrices checks =
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name));
  const std::size_t blockSize = static_cast<std::size_t>(checks.hx.rows());
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name + "|2");
  InitializeMemory(code, {}, GetParam().logicalQubitCount, noise);
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");
  const std::size_t step = ((blockSize <= 36) ? 1 : blockSize / 4 + 1);
  for (std::size_t round = 0; round <= 2; ++round) {
    for (std::size_t column = 0; column < 2 * blockSize; column += step) {
      DetectorLabels expected;
      for (std::size_t check = 0; check < blockSize; ++check) {
        const Eigen::Index row = static_cast<Eigen::Index>(check);
        if (checks.hx(row, static_cast<Eigen::Index>(column)) != 0) {
          expected.emplace(check, round);
        }
        if (checks.hz(row, static_cast<Eigen::Index>(column)) != 0) {
          expected.emplace(3 * blockSize + check, round);
        }
      }
      ASSERT_EQ(expected.size(), 6U);
      const Simulator state = RunWithError(code, prepared, {}, 8 * round, "Y", blockSize + column);
      ASSERT_EQ(GetFiredDetectors(code, state, blockSize), expected) << "data qubit " << column << ", round " << round;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief A data error during a round is seen in that round by the checks whose CNOT is still to come, and in the next
/// round by the others.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, DataErrorsDuringARoundSplitOverTwoRounds) {
  constexpr std::size_t blockSize = 36;
  constexpr std::size_t errorRound = 1;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72|3");
  InitializeMemory(code, {}, 12, noise);
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");
  const CircuitLayout round = code.BuildSyndromeRound();
  std::size_t splitCount = 0;
  for (std::size_t errorLayer = 0; errorLayer < round.size(); ++errorLayer) {
    for (std::size_t data = blockSize; data < 3 * blockSize; ++data) {
      DetectorLabels expected;
      for (std::size_t layer = 0; layer < round.size(); ++layer) {
        const auto gates = round[layer].find("CNOT");
        if (gates == round[layer].end()) {
          continue;
        }
        for (std::size_t index = 0; index < gates->second.size(); index += 2) {
          const std::size_t control = gates->second[index][0];
          const std::size_t target = gates->second[index + 1][0];
          if ((control == data) || (target == data)) {
            expected.emplace((control == data) ? target : control, errorRound + ((layer > errorLayer) ? 0 : 1));
          }
        }
      }
      ASSERT_EQ(expected.size(), 6U);
      splitCount += ((expected.begin()->second != expected.rbegin()->second) ? 1 : 0);
      const Simulator state = RunWithError(code, prepared, {}, 1 + 8 * errorRound + errorLayer, "Y", data);
      ASSERT_EQ(GetFiredDetectors(code, state, blockSize), expected) << "qubit " << data << ", layer " << errorLayer;
    }
  }
  EXPECT_GT(splitCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief A wrong measurement fires its check in that round and the next, and a failed reset of a Z check one round
/// later. A failed reset after the last round has no effect.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, CheckQubitErrorsFireTwoRounds) {
  constexpr std::size_t blockSize = 36;
  constexpr std::size_t roundCount = 3;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72|3");
  InitializeMemory(code, {}, 12, noise);
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");
  for (std::size_t round = 0; round < roundCount; ++round) {
    const std::size_t firstLayer = 1 + 8 * round;
    for (std::size_t check = 0; check < blockSize; ++check) {
      SCOPED_TRACE("check " + std::to_string(check) + ", round " + std::to_string(round));
      const std::size_t zCheck = 3 * blockSize + check;
      // Z checks are measured in layer 6 of a round and reset in layer 7, in which X checks are measured.
      EXPECT_EQ(
          GetFiredDetectors(code, RunWithError(code, prepared, {}, firstLayer + 5, "X", zCheck), blockSize),
          (DetectorLabels{{zCheck, round}, {zCheck, round + 1}}));
      EXPECT_EQ(
          GetFiredDetectors(code, RunWithError(code, prepared, {}, firstLayer + 6, "Z", check), blockSize),
          (DetectorLabels{{check, round}, {check, round + 1}}));
      EXPECT_EQ(
          GetFiredDetectors(code, RunWithError(code, prepared, {}, firstLayer + 7, "X", zCheck), blockSize),
          ((round + 1 == roundCount) ? DetectorLabels{} : DetectorLabels{{zCheck, round + 1}, {zCheck, round + 2}}));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Predicts the detectors of a check qubit error from Pauli propagation rules, without a simulator.
///
/// A CNOT copies X from control to target and Z from target to control. A reset clears both. MZ is flipped by X and MX
/// by Z.
///
/// @param round Layers of one syndrome round.
/// @param roundCount Number of rounds, including that of the readout.
/// @param errorRound Round with the error.
/// @param errorLayer Layer of the round after which the error acts.
/// @param pauli Error letter, X or Z.
/// @param qubit Index of the check qubit with the error.
/// @return Labels of the detectors that should fire.
////////////////////////////////////////////////////////////
static DetectorLabels PredictFiredDetectors(
    const CircuitLayout& round,
    const std::size_t roundCount,
    const std::size_t errorRound,
    const std::size_t errorLayer,
    const char pauli,
    const std::size_t qubit) {
  std::set<std::size_t> xErrors;
  std::set<std::size_t> zErrors;
  ((pauli == 'X') ? xErrors : zErrors).insert(qubit);
  const auto Toggle = [](std::set<std::size_t>& errors, const std::size_t index) {
    if (errors.erase(index) == 0) {
      errors.insert(index);
    }
  };

  DetectorLabels fired;
  std::set<std::size_t> previousFlips;
  for (std::size_t roundIndex = errorRound; roundIndex < roundCount; ++roundIndex) {
    std::set<std::size_t> flips;
    for (std::size_t layer = ((roundIndex == errorRound) ? errorLayer + 1 : 0); layer < round.size(); ++layer) {
      for (const auto& [gate, qubits] : round[layer]) {
        if (gate == "CNOT") {
          for (std::size_t index = 0; index < qubits.size(); index += 2) {
            const std::size_t control = qubits[index][0];
            const std::size_t target = qubits[index + 1][0];
            if (xErrors.contains(control)) {
              Toggle(xErrors, target);
            }
            if (zErrors.contains(target)) {
              Toggle(zErrors, control);
            }
          }
          continue;
        }
        for (const QubitCoordinates& coordinates : qubits) {
          const std::size_t index = coordinates[0];
          if (gate == "MZ" || gate == "MX") {
            if (((gate == "MZ") ? xErrors : zErrors).contains(index)) {
              flips.insert(index);
            }
          } else if (gate == "RZ" || gate == "RX") {
            xErrors.erase(index);
            zErrors.erase(index);
          } else {
            ADD_FAILURE() << "unexpected gate " << gate;
          }
        }
      }
    }
    std::set<std::size_t> changes;
    std::ranges::set_symmetric_difference(flips, previousFlips, std::inserter(changes, changes.end()));
    for (const std::size_t check : changes) {
      fired.emplace(check, roundIndex);
    }
    previousFlips = std::move(flips);
  }
  return fired;
}

////////////////////////////////////////////////////////////
/// @brief X and Z errors on every check qubit after every layer of a round fire the predicted detectors.
///
/// Includes errors that spread to several data qubits.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, CheckQubitErrorsSpreadAsPredicted) {
  constexpr std::size_t blockSize = 36;
  constexpr std::size_t errorRound = 1;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72|3");
  InitializeMemory(code, {}, 12, noise);
  const Simulator prepared = code.EncodeState({}, noise, "StabilizerState");
  const CircuitLayout round = code.BuildSyndromeRound();
  std::size_t spreadCount = 0;
  std::size_t splitCount = 0;
  for (std::size_t errorLayer = 0; errorLayer < round.size(); ++errorLayer) {
    for (std::size_t check = 0; check < 2 * blockSize; ++check) {
      const std::size_t qubit = ((check < blockSize) ? check : check + 2 * blockSize);
      for (const char pauli : {'X', 'Z'}) {
        const DetectorLabels expected = PredictFiredDetectors(round, 4, errorRound, errorLayer, pauli, qubit);
        const bool spreads = std::ranges::any_of(expected, [&](const auto& label) { return label.first != qubit; });
        const bool split =
            std::ranges::any_of(expected, [&](const auto& label) { return label.second != expected.begin()->second; });
        spreadCount += (spreads ? 1 : 0);
        splitCount += ((spreads && split) ? 1 : 0);
        const Simulator state =
            RunWithError(code, prepared, {}, 1 + 8 * errorRound + errorLayer, std::string(1, pauli), qubit);
        ASSERT_EQ(GetFiredDetectors(code, state, blockSize), expected)
            << pauli << " on qubit " << qubit << " after layer " << errorLayer;
      }
    }
  }
  // Each check has six CNOTs, so an error can spread after the reset and after each of the first five.
  EXPECT_GE(spreadCount, 5 * 2 * blockSize);
  EXPECT_GT(splitCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Each logical operator fires no detector and flips only its own qubit, if its axis is affected.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, LogicalErrorsFlipOnlyTheirQubit) {
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  for (std::size_t shift = 0; shift < 3; ++shift) {
    PauliEigenstate initialization;
    for (std::size_t index = 0; index < k; ++index) {
      initialization[{static_cast<std::uint16_t>(index), 0}] = {"XYZ"[(index + shift) % 3], (index % 2 == 0)};
    }
    BivariateBicycleCodeTestAccess code(GetParam().name + "|1");
    InitializeMemory(code, initialization, k, noise);
    const Simulator prepared = code.EncodeState(initialization, noise, "StabilizerState");
    for (const auto& [qubit, target] : initialization) {
      for (const char error : {'X', 'Z'}) {
        SCOPED_TRACE(std::string("logical ") + error + " on qubit " + std::to_string(qubit[0]) + " in " + target.first);
        Simulator state = prepared;
        std::vector<QubitCoordinates> support;
        for (const auto& [physicalQubit, letter] : code.EncodeObservable({false, {{qubit, error}}}).second) {
          EXPECT_EQ(letter, error);
          support.push_back(physicalQubit);
        }
        state().Evolve({{{std::string(1, error), support}}});
        state().Evolve(code.GetEncodedCircuit().front().front());
        state().Evolve(code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front());
        EXPECT_TRUE(code.ExtractDetectorFlips(state).empty());
        QubitPauliCorrections expected;
        if (error != target.first) {
          expected[qubit] = {(target.first == 'X') ? 'Z' : 'X'};
        }
        EXPECT_EQ(code.ExtractObservableFlips(state, initialization), expected);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Missing check measurements and logical operators without a definite sign are reported.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, ExtractionRejectsIncompleteStates) {
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72|2");
  InitializeMemory(code, {}, 12, noise);
  Simulator state = code.EncodeState({}, noise, "StabilizerState");
  state().Evolve(code.GetEncodedCircuit().front().front());
  EXPECT_THROW(code.ExtractDetectorFlips(state), std::runtime_error);
  EXPECT_TRUE(code.ExtractObservableFlips(state, {}).empty());
  EXPECT_THROW(code.ExtractObservableFlips(state, {{{4, 0}, {'X', true}}}), std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief The code distance is reported, but no decoder is said to preserve it.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, ClaimsNoDistancePreservingDecoder) {
  const BivariateBicycleCodeTestAccess code("144");
  EXPECT_EQ(code.GetCodeDistances(), (std::unordered_map<char, std::uint16_t>{{'X', 12}, {'Z', 12}}));
  EXPECT_TRUE(code.distancePreservingDecoderIdentifiers.empty());
}

////////////////////////////////////////////////////////////
/// @brief A correction flips the logical sign once for each letter that anticommutes with the readout axis.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, CorrectionsFlipAnticommutingAxes) {
  Noise noise = MakeTestNoise();
  const PauliEigenstate initialization = {{{0, 0}, {'X', true}}, {{1, 0}, {'Y', true}}, {{2, 0}, {'Z', false}}};
  BivariateBicycleCodeTestAccess code("72|1");
  InitializeMemory(code, initialization, 12, noise);
  QubitOutcomes signs;
  for (std::uint16_t index = 0; index < 12; ++index) {
    signs[{index, 0}] = ((index % 2 == 0) ? std::int8_t{1} : std::int8_t{-1});
  }
  EXPECT_EQ(code.ApplyLogicalCorrections(signs, {}, initialization), signs);

  // Qubit 3 is not in the initialization, so it is read in Z.
  const std::string axes = "XYZZ";
  for (std::uint16_t index = 0; index < 4; ++index) {
    for (const std::string letters : {"I", "X", "Y", "Z", "XX", "XZ"}) {
      SCOPED_TRACE(letters + " on qubit " + std::to_string(index));
      QubitOutcomes expected = signs;
      for (const char letter : letters) {
        if (letter != 'I' && letter != axes[index]) {
          expected[{index, 0}] = static_cast<std::int8_t>(-expected[{index, 0}]);
        }
      }
      const QubitPauliCorrections corrections = {{{index, 0}, {letters.begin(), letters.end()}}};
      EXPECT_EQ(code.ApplyLogicalCorrections(signs, corrections, initialization), expected);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Applies logical corrections to a state as physical logical operators.
///
/// @param code Encoding that defines the logical operators.
/// @param state State to correct.
/// @param corrections Logical Pauli letters by logical qubit; I is skipped.
////////////////////////////////////////////////////////////
static void ApplyPhysicalCorrections(
    const BivariateBicycleCodeTestAccess& code,
    Simulator& state,
    const QubitPauliCorrections& corrections) {
  for (const auto& [logicalQubit, letters] : corrections) {
    for (const char letter : letters) {
      if (letter == 'I') {
        continue;
      }
      InstructionCycle physicalCorrection;
      for (const auto& [qubit, pauli] : code.EncodeObservable({false, {{logicalQubit, letter}}}).second) {
        physicalCorrection[std::string(1, pauli)].push_back(qubit);
      }
      state().Evolve({physicalCorrection});
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Correcting the signs in software gives the signs measured after applying the corrections to the state.
///
/// The physical logical operators act between the syndrome rounds and the readout. Across all shifts, each logical
/// qubit receives every correction, while the other qubits receive different ones.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, CorrectionsMatchPhysicalLogicalOperators) {
  const std::vector<std::string> letterChoices = {"I", "X", "Y", "Z", "XX", "XZ"};
  const std::size_t k = GetParam().logicalQubitCount;
  Noise noise = MakeTestNoise();
  // Decoders are not called without fired detectors.
  Decoding decoding({"BPOSD"});
  for (std::size_t axisShift = 0; axisShift < 4; ++axisShift) {
    PauliEigenstate initialization;
    for (std::size_t index = 0; index < k; ++index) {
      // Every fourth qubit is omitted, so it is prepared in +Z and read in Z.
      const std::size_t axis = (index + axisShift) % 4;
      if (axis < 3) {
        initialization[{static_cast<std::uint16_t>(index), 0}] = {"XYZ"[axis], (index % 3 != 0)};
      }
    }
    BivariateBicycleCodeTestAccess code(GetParam().name + "|1");
    InitializeMemory(code, initialization, k, noise);
    const CircuitLayout& readout =
        code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front();
    Simulator body = code.EncodeState(initialization, noise, "StabilizerState");
    body().Evolve(code.GetEncodedCircuit().front().front());
    // No detector fires, so the decoded signs are the measured ones.
    const auto MeasureSigns = [&](Simulator state) -> QubitOutcomes {
      state().Evolve(readout);
      EXPECT_TRUE(code.ExtractDetectorFlips(state).empty());
      return code.DecodeLogicalRegisters(decoding, state, {false, {}}, initialization)
          .at(decoding.GetDecoderIdentifiers().front());
    };
    const QubitOutcomes signs = MeasureSigns(body);
    ASSERT_EQ(signs.size(), k);

    std::size_t changedCount = 0;
    for (std::size_t letterShift = 0; letterShift < letterChoices.size(); ++letterShift) {
      SCOPED_TRACE("axis shift " + std::to_string(axisShift) + ", letter shift " + std::to_string(letterShift));
      QubitPauliCorrections corrections;
      Simulator corrected = body;
      for (std::size_t index = 0; index < k; ++index) {
        const QubitCoordinates logicalQubit = {static_cast<std::uint16_t>(index), 0};
        const std::string& letters = letterChoices[(index + letterShift) % letterChoices.size()];
        corrections[logicalQubit] = {letters.begin(), letters.end()};
      }
      ApplyPhysicalCorrections(code, corrected, corrections);
      const QubitOutcomes measured = MeasureSigns(corrected);
      changedCount += ((measured != signs) ? 1 : 0);
      EXPECT_EQ(code.ApplyLogicalCorrections(signs, corrections, initialization), measured);
    }
    // With few logical qubits, some shifts give every qubit a correction that keeps its sign.
    EXPECT_GE(changedCount, (k < 6) ? 1U : letterChoices.size());
  }
}

////////////////////////////////////////////////////////////
/// @brief Without fired detectors, the logical signs are returned as they are: those prepared, or flipped by a logical
/// error, which no detector sees.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, DecodesWithoutFiredDetectors) {
  const std::size_t k = GetParam().logicalQubitCount;
  PauliEigenstate initialization;
  QubitOutcomes expected;
  for (std::size_t index = 0; index < k; ++index) {
    const QubitCoordinates qubit = {static_cast<std::uint16_t>(index), 0};
    initialization[qubit] = {"ZXY"[index % 3], (index % 4 < 2)};
    expected[qubit] = ((index % 4 < 2) ? std::int8_t{1} : std::int8_t{-1});
  }
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name + "|1");
  InitializeMemory(code, initialization, k, noise);
  const CircuitLayout& body = code.GetEncodedCircuit().front().front();
  const CircuitLayout& readout = code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front();
  // Decoders are not called without fired detectors.
  Decoding decoding({"BPOSD"});
  Simulator state = code.EncodeState(initialization, noise, "StabilizerState");
  Simulator flipped = state;
  state().Evolve(body);
  state().Evolve(readout);
  const auto registers = code.DecodeLogicalRegisters(decoding, state, {false, {}}, initialization);
  ASSERT_EQ(registers.size(), 1U);
  EXPECT_EQ(registers.at(decoding.GetDecoderIdentifiers().front()), expected);

  std::vector<QubitCoordinates> support;
  for (const auto& [qubit, letter] : code.EncodeObservable({false, {{{0, 0}, 'X'}}}).second) {
    EXPECT_EQ(letter, 'X');
    support.push_back(qubit);
  }
  flipped().Evolve({{{"X", support}}});
  flipped().Evolve(body);
  flipped().Evolve(readout);
  expected[{0, 0}] = static_cast<std::int8_t>(-expected[{0, 0}]);
  EXPECT_EQ(
      code.DecodeLogicalRegisters(decoding, flipped, {false, {}}, initialization)
          .at(decoding.GetDecoderIdentifiers().front()),
      expected);
}

////////////////////////////////////////////////////////////
/// @brief Fired detectors reach the decoder, and its correction restores the logical sign.
///
/// The decoder knows one fault, which fires two detectors of one Z check and flips logical qubits 3 and 5.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, DecoderCorrectionRestoresLogicalSign) {
  constexpr std::size_t zCheck = 3 * 36 + 7;
  const QubitCoordinates checkQubit = {static_cast<std::uint16_t>(zCheck), 0};
  Noise noise = MakeTestNoise();
  const PauliEigenstate initialization = {{{5, 0}, {'X', true}}};
  BivariateBicycleCodeTestAccess code("72|2");
  InitializeMemory(code, initialization, 12, noise);
  Simulator prepared = code.EncodeState(initialization, noise, "StabilizerState");
  std::vector<QubitCoordinates> support;
  for (const auto& [qubit, letter] : code.EncodeObservable({false, {{{3, 0}, 'X'}}}).second) {
    EXPECT_EQ(letter, 'X');
    support.push_back(qubit);
  }
  prepared().Evolve({{{"X", support}}});
  const Simulator state = RunWithError(code, prepared, initialization, 6, "X", zCheck);
  const std::vector<Detector> fired = code.ExtractDetectorFlips(state);
  ASSERT_EQ(fired.size(), 2U);
  ASSERT_EQ(code.ExtractObservableFlips(state, initialization), (QubitPauliCorrections{{{3, 0}, {'X'}}}));

  FaultEvent fault;
  fault.faultOperationType = "X";
  fault.circuitLocation = {0, "I", {checkQubit}};
  // The X correction on qubit 5 has no effect, because that qubit is read in X.
  fault.outcomes.push_back({0.1, fired, {{{3, 0}, {'X'}}, {{5, 0}, {'X'}}}});
  Decoding decoding({"BPOSD"});
  decoding.Initialize({fault}, noise);
  QubitOutcomes expected;
  for (std::uint16_t index = 0; index < 12; ++index) {
    expected[{index, 0}] = 1;
  }
  EXPECT_EQ(
      code.DecodeLogicalRegisters(decoding, state, {false, {}}, initialization)
          .at(decoding.GetDecoderIdentifiers().front()),
      expected);
}

////////////////////////////////////////////////////////////
/// @brief Decoding gives the signs measured after applying the decoder's corrections to the state.
///
/// The decoders know three faults: errors on two Z checks and one X check, before these are measured. The logical flips
/// assigned to them are arbitrary, because the comparison holds for any correction, right or wrong. When the first two
/// faults occur together and k = 12, some qubit of each readout axis receives no correction, X, Z, and both.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, DecodedSignsMatchPhysicalCorrections) {
  const std::size_t k = GetParam().logicalQubitCount;
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const std::size_t blockSize = parameters.l * parameters.m;
  PauliEigenstate initialization;
  QubitOutcomes preparedSigns;
  std::array<QubitPauliCorrections, 3> logicalFlips;
  // The pattern for larger codes would leave some faults without effect on the signs of so few qubits.
  const bool isSmall = (k < 6);
  for (std::size_t index = 0; index < k; ++index) {
    const QubitCoordinates logicalQubit = {static_cast<std::uint16_t>(index), 0};
    const bool plusEigen = (index % 4 < 2);
    initialization[logicalQubit] = {"XYZ"[index % 3], plusEigen};
    preparedSigns[logicalQubit] = (plusEigen ? std::int8_t{1} : std::int8_t{-1});
    if (isSmall ? (index == 1) : ((index / 3) % 2 == 1)) {
      logicalFlips[0][logicalQubit] = {'X'};
    }
    if (isSmall ? (index == 0) : (index / 6 == 1)) {
      logicalFlips[1][logicalQubit] = {'Z'};
    }
    if (index % 2 == 0) {
      logicalFlips[2][logicalQubit] = {'X'};
    }
  }
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code(GetParam().name + "|2");
  InitializeMemory(code, initialization, k, noise);
  const Simulator prepared = code.EncodeState(initialization, noise, "StabilizerState");
  const CircuitLayout& body = code.GetEncodedCircuit().front().front();
  const CircuitLayout& readout = code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front();

  // After this layer, Z checks are about to be measured, and a Z error on an X check no longer spreads.
  constexpr std::size_t errorLayer = 6;
  const std::array<std::pair<std::string, std::size_t>, 3> errors = {
      {{"X", 3 * blockSize + 7}, {"Z", 4}, {"X", 3 * blockSize + 20 % blockSize}}};
  std::vector<FaultEvent> faults;
  for (std::size_t index = 0; index < errors.size(); ++index) {
    const auto& [pauli, qubit] = errors[index];
    const std::vector<Detector> fired =
        code.ExtractDetectorFlips(RunWithError(code, prepared, initialization, errorLayer, pauli, qubit));
    ASSERT_EQ(fired.size(), 2U);
    FaultEvent fault;
    fault.faultOperationType = pauli;
    fault.circuitLocation = {errorLayer, "I", {{static_cast<std::uint16_t>(qubit), 0}}};
    fault.outcomes.push_back({0.1, fired, logicalFlips[index]});
    faults.push_back(std::move(fault));
  }
  Decoding decoding({"MWPM", "BPOSD"});
  decoding.Initialize(faults, noise);

  // Each bit of the mask selects one of the faults.
  for (std::size_t mask = 1; mask < (std::size_t{1} << errors.size()); ++mask) {
    SCOPED_TRACE("fault mask " + std::to_string(mask));
    InstructionCycle errorCycle;
    for (std::size_t index = 0; index < errors.size(); ++index) {
      if (((mask >> index) & 1) != 0) {
        errorCycle[errors[index].first].push_back({static_cast<std::uint16_t>(errors[index].second), 0});
      }
    }
    const auto split = body.begin() + static_cast<std::ptrdiff_t>(errorLayer) + 1;
    Simulator beforeReadout = prepared;
    beforeReadout().Evolve(CircuitLayout(body.begin(), split));
    beforeReadout().Evolve(CircuitLayout{errorCycle});
    beforeReadout().Evolve(CircuitLayout(split, body.end()));

    Simulator uncorrected = beforeReadout;
    uncorrected().Evolve(readout);
    const std::vector<Detector> fired = code.ExtractDetectorFlips(uncorrected);
    const auto correctionsByDecoder = decoding.Decode(fired);
    const auto registers = code.DecodeLogicalRegisters(decoding, uncorrected, {false, {}}, initialization);
    ASSERT_EQ(registers.size(), decoding.GetDecoderIdentifiers().size());
    for (const std::string& decoder : decoding.GetDecoderIdentifiers()) {
      SCOPED_TRACE(decoder);
      Simulator corrected = beforeReadout;
      ApplyPhysicalCorrections(code, corrected, correctionsByDecoder.at(decoder));
      corrected().Evolve(readout);
      // Logical operators commute with the checks, so decoding this state would apply the correction again. The signs
      // are therefore read without a decoder.
      EXPECT_EQ(code.ExtractDetectorFlips(corrected), fired);
      QubitOutcomes measured = preparedSigns;
      for (const auto& [logicalQubit, letters] : code.ExtractObservableFlips(corrected, initialization)) {
        (void)(letters);
        measured[logicalQubit] = static_cast<std::int8_t>(-measured[logicalQubit]);
      }
      // The errors flip no logical sign themselves, so any difference comes from the correction.
      EXPECT_NE(measured, preparedSigns);
      EXPECT_EQ(registers.at(decoder), measured);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief The Encoding factory builds the code from its identifier and rejects malformed arguments.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, IsRegisteredAsEncoding) {
  const Encoding encoding("BivariateBicycleCode(144|12)");
  EXPECT_NE(dynamic_cast<const BivariateBicycleCode*>(&encoding()), nullptr);
  EXPECT_EQ(encoding().GetEncodingIdentifier(), "BivariateBicycleCode(144)");
  EXPECT_EQ(encoding().GetSupportedDecoderIdentifiers(), std::unordered_set<std::string>{"BPOSD"});
  EXPECT_EQ(
      Encoding::ConstructEncodingIdentifier("BivariateBicycleCode(12|6|x3+y+y2|y3+x+x2|12)"),
      "BivariateBicycleCode(144)");
  EXPECT_EQ(Encoding::ConstructEncodingIdentifier("BivariateBicycleCode(72|3)"), "BivariateBicycleCode(72|3)");
  EXPECT_THROW(Encoding("BivariateBicycleCode(73)"), std::invalid_argument);
  EXPECT_THROW(Encoding("BivariateBicycleCode"), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Code-capacity noise acts once on each data qubit and on no check qubit.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, CodeCapacityNoiseActsOnDataQubits) {
  Encoding encoding("BivariateBicycleCode(" + GetParam().name + ")");
  Noise noise("Depolarizing[CodeCapacity]", {1e-3, 1e-3, 1});
  InitializeMemory(dynamic_cast<BivariateBicycleCode&>(encoding()), {}, GetParam().logicalQubitCount, noise);
  noise.localization().Initialize(encoding, noise);
  std::set<std::size_t> noisyQubits;
  for (const auto& [location, channel] : noise.localization().GetEncodedLocalizedSchedule()) {
    (void)(channel);
    EXPECT_EQ(location.cycleIndex, 0U);
    ASSERT_EQ(location.qubits.size(), 1U);
    EXPECT_TRUE(noisyQubits.insert(location.qubits.front()[0]).second);
  }
  const std::size_t blockSize = static_cast<std::size_t>(
      BuildBivariateBicycleCheckMatrices(ParseBivariateBicycleParameters(GetParam().name)).hx.rows());
  ASSERT_EQ(noisyQubits.size(), 2 * blockSize);
  EXPECT_EQ(*noisyQubits.begin(), blockSize);
  EXPECT_EQ(*noisyQubits.rbegin(), 3 * blockSize - 1);
}

////////////////////////////////////////////////////////////
/// @brief Fault calibration finds the detectors and logical flips of the same errors inserted into the circuit.
///
/// Takes a sample of the circuit-level fault locations, of one and two qubits.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, CalibrationMatchesInsertedErrors) {
  constexpr std::size_t blockSize = 36;
  PauliEigenstate initialization;
  for (std::uint16_t index = 0; index < 12; ++index) {
    initialization[{index, 0}] = {(index % 2 == 0) ? 'X' : 'Z', (index % 4 < 2)};
  }
  // The argument 1 selects two-qubit errors after CNOTs instead of separate errors on both qubits.
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
  BivariateBicycleCodeTestAccess code("72|1");
  InitializeMemory(code, initialization, 12, noise);
  const Simulator prepared = code.EncodeState(initialization, noise, "StabilizerState");
  Encoding encoding("BivariateBicycleCode(72|1)");
  auto& calibrated = dynamic_cast<BivariateBicycleCode&>(encoding());
  InitializeMemory(calibrated, initialization, 12, noise);
  noise.localization().Initialize(encoding, noise);

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labels = GetSerializedFaultOperationLabelIndexMap();
  const std::array<std::vector<std::string>, 2> letters = {{{"X", "Y", "Z"}, {"X|X", "Z|Z", "X|Z", "I|Y", "Z|I"}}};
  std::array<std::size_t, 2> testedCounts = {};
  std::size_t logicalFlipCount = 0;
  for (std::size_t site = 0; site < schedule.size(); site += 13) {
    const CircuitLocation& location = schedule[site].first;
    const std::size_t arity = location.qubits.size();
    ASSERT_TRUE((arity == 1) || (arity == 2));
    const auto& choices = letters[arity - 1];
    const std::string& label = choices[testedCounts[arity - 1]++ % choices.size()];
    const bool before = (noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE);
    SCOPED_TRACE(label + " at " + location.operationType + ", location " + std::to_string(site));
    SampledFaultConfiguration configuration;
    auto& cycle = configuration[location.cycleIndex];
    auto& slot = (before ? cycle.first : cycle.second);
    slot.first.push_back(site);
    slot.second.push_back(labels.at(label));
    const std::vector<FaultOutcome> outcomes =
        calibrated.ComputeFaultConfigurationOutcomes(configuration, noise, initialization, {false, {}});

    InstructionCycle errors;
    for (std::size_t index = 0; index < arity; ++index) {
      const char letter = label[2 * index];
      if (letter != 'I') {
        errors[std::string(1, letter)].push_back(location.qubits[index]);
      }
    }
    ASSERT_TRUE(!before || (location.cycleIndex > 0));
    const Simulator state =
        RunWithErrors(code, prepared, initialization, location.cycleIndex - (before ? 1 : 0), errors);
    ASSERT_EQ(outcomes.size(), 1U);
    EXPECT_DOUBLE_EQ(outcomes.front().probability, 1.0);
    DetectorLabels calibratedLabels;
    for (const Detector& detector : outcomes.front().detectors) {
      calibratedLabels.emplace(detector.begin()->first[0], detector.begin()->second.front());
    }
    EXPECT_EQ(calibratedLabels, GetFiredDetectors(code, state, blockSize));
    EXPECT_EQ(outcomes.front().observables, code.ExtractObservableFlips(state, initialization));
    logicalFlipCount += outcomes.front().observables.size();
  }
  EXPECT_GT(testedCounts[0], 0U);
  EXPECT_GT(testedCounts[1], 0U);
  EXPECT_GT(logicalFlipCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Symbolic calibration gives the same outcomes as one simulation per random measurement result.
///
/// Pauli faults have one outcome. H faults have several, which depend on random results.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, SymbolicCalibrationMatchesRepeatedSimulation) {
  PauliEigenstate initialization;
  for (std::uint16_t index = 0; index < 12; ++index) {
    initialization[{index, 0}] = {"XYZ"[index % 3], (index % 2 == 0)};
  }
  Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
  Encoding encoding("BivariateBicycleCode(72|1)");
  InitializeMemory(dynamic_cast<BivariateBicycleCode&>(encoding()), initialization, 12, noise);
  noise.localization().Initialize(encoding, noise);
  BivariateBicycleCodeTestAccess symbolic("72|1");
  BivariateBicycleCodeTestAccess repeated("72|1");
  repeated.symbolicCalibration = false;
  InitializeMemory(symbolic, initialization, 12, noise);
  InitializeMemory(repeated, initialization, 12, noise);

  using Distribution = std::map<std::pair<DetectorLabels, std::map<QubitCoordinates, std::vector<char>>>, double>;
  const auto GetDistribution = [](const std::vector<FaultOutcome>& outcomes) {
    Distribution distribution;
    for (const FaultOutcome& outcome : outcomes) {
      DetectorLabels fired;
      for (const Detector& detector : outcome.detectors) {
        fired.emplace(detector.begin()->first[0], detector.begin()->second.front());
      }
      distribution[{fired, {outcome.observables.begin(), outcome.observables.end()}}] += outcome.probability;
    }
    return distribution;
  };
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& labels = GetSerializedFaultOperationLabelIndexMap();
  const std::array<std::vector<std::string>, 2> letters = {{{"X", "H", "Z", "Y"}, {"X|Y", "Z|X", "Y|Z", "X|I"}}};
  std::array<std::size_t, 2> testedCounts = {};
  std::size_t randomCount = 0;
  for (std::size_t site = 0; site < schedule.size(); site += 17) {
    const CircuitLocation& location = schedule[site].first;
    const std::size_t arity = location.qubits.size();
    const std::string& label = letters[arity - 1][testedCounts[arity - 1]++ % letters[arity - 1].size()];
    SCOPED_TRACE(label + " at " + location.operationType + ", location " + std::to_string(site));
    SampledFaultConfiguration configuration;
    auto& cycle = configuration[location.cycleIndex];
    auto& slot =
        ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                  : cycle.second);
    slot.first.push_back(site);
    slot.second.push_back(labels.at(label));
    const Distribution distribution =
        GetDistribution(symbolic.ComputeFaultConfigurationOutcomes(configuration, noise, initialization, {false, {}}));
    EXPECT_EQ(
        distribution,
        GetDistribution(repeated.ComputeFaultConfigurationOutcomes(configuration, noise, initialization, {false, {}})));
    if (label != "H") {
      EXPECT_EQ(distribution.size(), 1U);
    }
    randomCount += ((distribution.size() > 1) ? 1 : 0);
  }
  EXPECT_GT(testedCounts[0], 0U);
  EXPECT_GT(testedCounts[1], 0U);
  EXPECT_GT(randomCount, 0U);
}

////////////////////////////////////////////////////////////
/// @brief Single faults that fire the same detectors flip the same logical qubits.
///
/// A fault that fires no detector flips none. Otherwise no decoder could correct every single fault. Covers all
/// circuit-level faults of the two smallest presets for logical |0> and |+>.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, SingleFaultsAreDistinguishable) {
  for (const auto& [name, logicalQubitCount, axis] : std::vector<std::tuple<std::string, std::size_t, char>>{
           {"18|1", 4, 'Z'}, {"18|1", 4, 'X'}, {"72|1", 12, 'Z'}, {"72|1", 12, 'X'}}) {
    SCOPED_TRACE(name + ", logical " + axis);
    const PauliEigenstate initialization = MakeUniformEigenstate(logicalQubitCount, axis, true);
    Noise noise("Depolarizing[CircuitLevel(1)]", {1e-3, 1e-3, 1});
    Encoding encoding("BivariateBicycleCode(" + name + ")");
    InitializeMemory(dynamic_cast<BivariateBicycleCode&>(encoding()), initialization, logicalQubitCount, noise);
    noise.localization().Initialize(encoding, noise);
    BivariateBicycleCodeTestAccess code(name);
    InitializeMemory(code, initialization, logicalQubitCount, noise);
    const std::vector<FaultEvent> events =
        code.ComputeFaultOutcomes(noise, initialization, {false, {}}, DecoderFaultModelMode::ADAPTIVE);
    std::size_t expectedCount = 0;
    for (const auto& [location, channel] : noise.localization().GetEncodedLocalizedSchedule()) {
      (void)(channel);
      expectedCount += ((location.qubits.size() == 2) ? 15 : 3);
    }

    std::map<DetectorLabels, QubitPauliCorrections> flipsByDetectors = {{{}, {}}};
    std::size_t faultCount = 0;
    std::size_t logicalFlipCount = 0;
    for (const FaultEvent& event : events) {
      // Artificial events, which give each detector a boundary for matching decoders, are not faults.
      if (event.synthetic) {
        continue;
      }
      ++faultCount;
      ASSERT_EQ(event.outcomes.size(), 1U);
      const FaultOutcome& outcome = event.outcomes.front();
      DetectorLabels fired;
      for (const Detector& detector : outcome.detectors) {
        fired.emplace(detector.begin()->first[0], detector.begin()->second.front());
      }
      const auto [known, isNew] = flipsByDetectors.emplace(fired, outcome.observables);
      (void)(isNew);
      ASSERT_EQ(known->second, outcome.observables)
          << event.faultOperationType << " at " << event.circuitLocation.operationType << ", cycle "
          << event.circuitLocation.cycleIndex << ", qubit " << event.circuitLocation.qubits.front()[0];
      logicalFlipCount += (outcome.observables.empty() ? 0 : 1);
    }
    EXPECT_EQ(faultCount, expectedCount);
    EXPECT_GT(logicalFlipCount, 0U);
  }
}

////////////////////////////////////////////////////////////
/// @brief An H error on a data qubit acts as X or Z at random, and fires the detectors of that error only.
///
/// The affected checks have random signs, which the simulator records with a different magnitude.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, RandomCheckSignsFireOnlyWhenTheyChange) {
  constexpr std::size_t blockSize = 36;
  Noise noise = MakeTestNoise();
  BivariateBicycleCodeTestAccess code("72|2");
  InitializeMemory(code, {}, 12, noise);
  Simulator prepared = code.EncodeState({}, noise, "StabilizerState");
  for (std::size_t qubit = blockSize; qubit < 3 * blockSize; qubit += 5) {
    const DetectorLabels xError = GetFiredDetectors(code, RunWithError(code, prepared, {}, 0, "X", qubit), blockSize);
    const DetectorLabels zError = GetFiredDetectors(code, RunWithError(code, prepared, {}, 0, "Z", qubit), blockSize);
    std::map<DetectorLabels, std::size_t> counts;
    for (std::uint64_t seed = 0; seed < 24; ++seed) {
      prepared.ReseedMeasurementRNG(seed);
      ++counts[GetFiredDetectors(code, RunWithError(code, prepared, {}, 0, "H", qubit), blockSize)];
    }
    EXPECT_EQ(counts.size(), 2U);
    EXPECT_TRUE(counts.contains(xError));
    EXPECT_TRUE(counts.contains(zError));
  }
}

////////////////////////////////////////////////////////////
/// @class BPOSDColumnAccess
/// @brief Gives the tests access to the matrices of BPOSD and the columns it finds.
////////////////////////////////////////////////////////////
class BPOSDColumnAccess : public BPOSD {
  public:
    using BPOSD::BPOSD;
    using BPOSD::FindColumns;
    using BPOSD::matrices;
};

////////////////////////////////////////////////////////////
/// @brief The faults found by BPOSD fire the observed detectors and flip the predicted logical qubits in the circuit.
///
/// Random faults e are inserted into one copy of the circuit. BPOSD decodes the detectors that fire, and the faults it
/// finds are inserted into a second copy, one for each column. For the error type decoded, both copies must fire the
/// same detectors, and the logical flips of the second must be the predicted ones. They may differ from those of e, in
/// which case the decoder guessed wrong.
///
/// The second run is needed because comparing the answer with the decoding matrix only shows that it fits the matrix.
/// Running it shows that the matrix fits the circuit. The faults are inserted where they occur, not at the end, because
/// their detectors depend on when they happen. The two sets go into separate copies, because in one circuit a fault of
/// each could fall on the same location and would have to be combined. The run with e is needed anyway to obtain the
/// detectors.
///
/// Half of the logical qubits are prepared in Z and half in X, so both error types are decoded. The test also checks
/// that decoding a circuit run with a single fault gives back the prepared signs.
////////////////////////////////////////////////////////////
TEST(BivariateBicycleCodeTest, FaultsFoundByBPOSDReproduceTheDetectors) {
  for (const auto& [name, logicalQubitCount] :
       std::vector<std::pair<std::string, std::uint16_t>>{{"18|2", 4}, {"72|2", 12}}) {
    SCOPED_TRACE(name);
    PauliEigenstate initialization;
    for (std::uint16_t index = 0; index < logicalQubitCount; ++index) {
      initialization[{index, 0}] = {(index % 2 == 0) ? 'Z' : 'X', true};
    }
    Noise noise("Depolarizing[CircuitLevel(1)]", {3e-3, 3e-3, 1});
    BivariateBicycleCodeTestAccess code(name);
    InitializeMemory(code, initialization, logicalQubitCount, noise);
    const Simulator prepared = code.EncodeState(initialization, noise, "StabilizerState");
    Encoding encoding("BivariateBicycleCode(" + name + ")");
    InitializeMemory(dynamic_cast<BivariateBicycleCode&>(encoding()), initialization, logicalQubitCount, noise);
    noise.localization().Initialize(encoding, noise);
    BPOSDColumnAccess decoder(encoding(), noise, "Test");
    const std::vector<DecoderColumnDescriptor>& faults = decoder.matrices->outcomeDescriptors;

    std::map<std::string, bool> actsBefore;
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      actsBefore[DecoderCircuitLocationKey(schedule[site].first)] =
          (noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE);
    }
    const CircuitLayout& body = code.GetEncodedCircuit().front().front();
    const auto RunWithFaults = [&](const std::vector<std::size_t>& indices) {
      // Each layer is followed by the faults after it and those before the next one.
      std::map<std::size_t, std::vector<InstructionCycle>> errors;
      for (const std::size_t index : indices) {
        const CircuitLocation& location = faults[index].circuitLocation;
        InstructionCycle error;
        for (std::size_t position = 0; position < location.qubits.size(); ++position) {
          const char letter = faults[index].operationLabel.at(2 * position);
          if (letter != 'I') {
            error[std::string(1, letter)].push_back(location.qubits[position]);
          }
        }
        const bool before = actsBefore.at(DecoderCircuitLocationKey(location));
        errors[location.cycleIndex - (before ? 1 : 0)].push_back(error);
      }
      Simulator state = prepared;
      for (std::size_t layer = 0; layer < body.size(); ++layer) {
        state().Evolve(CircuitLayout{body[layer]});
        for (const InstructionCycle& error : errors[layer]) {
          state().Evolve(CircuitLayout{error});
        }
      }
      state().Evolve(code.encodedIdealObservableCircuits.at({initialization, {false, {}}}).front().front());
      return state;
    };
    const auto SelectFlips = [](const QubitPauliCorrections& flips, const char letter) {
      std::set<QubitCoordinates> qubits;
      for (const auto& [qubit, letters] : flips) {
        if (std::count(letters.begin(), letters.end(), letter) % 2 == 1) {
          qubits.insert(qubit);
        }
      }
      return qubits;
    };

    // A single fault is always corrected, which gives back the prepared signs.
    std::mt19937_64 generator(3);
    Decoding decoding({"BPOSD"});
    decoding.Initialize(encoding, noise, "Test");
    QubitOutcomes preparedSigns;
    for (const auto& [qubit, eigenstate] : initialization) {
      preparedSigns[qubit] = (eigenstate.second ? std::int8_t{1} : std::int8_t{-1});
    }
    for (std::size_t trial = 0; trial < 20; ++trial) {
      const Simulator state = RunWithFaults({generator() % faults.size()});
      EXPECT_EQ(
          code.DecodeLogicalRegisters(decoding, state, {false, {}}, initialization)
              .at(decoding.GetDecoderIdentifiers().front()),
          preparedSigns);
    }

    std::size_t flippedCount = 0;
    std::size_t multipleCount = 0;
    for (std::size_t trial = 0; trial < 20; ++trial) {
      SCOPED_TRACE("trial " + std::to_string(trial));
      std::vector<std::size_t> inserted;
      for (std::size_t draw = 0; draw < 2 + trial % 5; ++draw) {
        inserted.push_back(generator() % faults.size());
      }
      const std::vector<Detector> fired = code.ExtractDetectorFlips(RunWithFaults(inserted));
      const QubitPauliCorrections predicted = decoder.Decode(fired);
      for (std::size_t index = 0; index < 2; ++index) {
        const BPOSDErrorTypeMatrices& errorType = decoder.matrices->errorTypes[index];
        SCOPED_TRACE(std::string("errors ") + errorType.correctionLetter);
        const auto SelectRows = [&](const std::vector<Detector>& detectors) {
          std::vector<std::uint8_t> syndrome(errorType.rowDetectors.size(), 0);
          for (const Detector& detector : detectors) {
            if (detector.family == errorType.detectorFamily) {
              syndrome[errorType.detectorRows.at({detector.begin(), detector.end()})] ^= 1;
            }
          }
          return syndrome;
        };
        const std::vector<std::uint8_t> syndrome = SelectRows(fired);
        std::vector<std::size_t> found;
        for (const std::size_t column : decoder.FindColumns(index, syndrome)) {
          found.push_back(errorType.columnOutcomes[column].front());
        }
        const Simulator state = RunWithFaults(found);
        EXPECT_EQ(SelectRows(code.ExtractDetectorFlips(state)), syndrome);
        const std::set<QubitCoordinates> flips = SelectFlips(predicted, errorType.correctionLetter);
        EXPECT_EQ(SelectFlips(code.ExtractObservableFlips(state, initialization), errorType.correctionLetter), flips);
        flippedCount += flips.size();
        multipleCount += ((found.size() > 1) ? 1 : 0);
      }
    }
    EXPECT_GT(flippedCount, 0U);
    EXPECT_GT(multipleCount, 0U);
  }
}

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
///
/// Author: Lim Hua En with the aid of Claude
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/BivariateBicycleCode.hpp>
#include <Simulation/Encoding/RepetitionCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <map>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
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
/// @brief Runs the preset tests on all five presets.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    Presets,
    BivariateBicyclePresetTest,
    testing::Values(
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
/// @brief Exposes the state preparation and logical operators without encoding a circuit body.
////////////////////////////////////////////////////////////
class BivariateBicycleCodeTestAccess : public BivariateBicycleCode {
  public:
    using BivariateBicycleCode::BivariateBicycleCode;
    using BivariateBicycleCode::EncodeObservable;

    ////////////////////////////////////////////////////////////
    /// @brief Tag to report instead of that of the logical basis, if set.
    ////////////////////////////////////////////////////////////
    std::optional<std::string> replacementTag;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the replacement tag, or else that of the logical basis.
    ///
    /// @return Calibration model tag.
    ////////////////////////////////////////////////////////////
    std::string GetCalibrationModelTag() const override {
      return replacementTag.value_or(BivariateBicycleCode::GetCalibrationModelTag());
    }

    ////////////////////////////////////////////////////////////
    /// @brief Leaves the encoded circuit empty, so that Initialize() only prepares states.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise&) override {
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
/// @brief Every preset prepares all six uniform Pauli eigenstates and a state that mixes them.
////////////////////////////////////////////////////////////
TEST_P(BivariateBicyclePresetTest, PreparesLogicalPauliEigenstates) {
  const BivariateBicycleParameters parameters = ParseBivariateBicycleParameters(GetParam().name);
  const BivariateBicycleCheckMatrices checks = BuildBivariateBicycleCheckMatrices(parameters);
  const BivariateBicycleLogicalBasis basis = BuildBivariateBicycleLogicalBasis(parameters, checks);
  const std::size_t k = GetParam().logicalQubitCount;

  std::vector<PauliEigenstate> initializations;
  PauliEigenstate mixed;
  for (const char axis : {'X', 'Y', 'Z'}) {
    for (const bool plusEigen : {true, false}) {
      const std::size_t index = initializations.size();
      initializations.push_back(MakeUniformEigenstate(k, axis, plusEigen));
      mixed[{static_cast<std::uint16_t>(index), 0}] = {axis, plusEigen};
    }
  }
  initializations.push_back(mixed);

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
